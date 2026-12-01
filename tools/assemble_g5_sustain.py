"""Build the G5 sustain update from a v1.4.0 bank into an existing bank copy."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import compose, helper
import torch
import torch.nn.functional as F


class Acoustic(torch.nn.Module):
    def forward(self, mel, raw, tokens, durations, f0):
        end = durations.cumsum(1)
        t = torch.arange(mel.shape[1], device=mel.device)
        # Only the evaluated vowel and register; note boundaries come from the score.
        active = ((t[:, None] >= (end - durations)) & (t[:, None] < end) &
                  (tokens == 3) & (durations >= 65)).any(1)
        control = mel[2]
        age = t - control[:, 1]
        gate = active * (1 - (f0[0] - 783.99084).abs() / 22).clamp(0, 1)
        change = ((age >= 17) & (age < 20)) * gate
        donor = mel[1] + change[:, None] * (raw[0] - mel[1])
        # Channel 127 in the control plane is reserved here for this vocoder.
        control = torch.cat((control[:, :127], gate[:, None]), 1)
        return torch.stack((mel[0], donor, control))


class Vocoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        k = np.arange(256) - 127.5
        window = np.hanning(256)
        phase = (2*np.pi*783.99084/44100) * np.arange(2, 13)[:, None] * k
        basis = np.concatenate((np.cos(phase), np.sin(phase))) * window
        self.register_buffer('analysis', torch.tensor(basis[:,None]/window.sum(), dtype=torch.float))
        self.register_buffer('synthesis', torch.tensor(2*basis[:,None]*32/window.sum(), dtype=torch.float))
        smooth = torch.hann_window(197, periodic=False)
        self.register_buffer('smooth', (smooth / smooth.sum()).reshape(1,1,-1).repeat(11,1,1))

    def forward(self, wave, control):
        hop = 512
        t = torch.arange(control.shape[0], device=wave.device)
        start = control[:,1].long()
        age = t - start
        gate = control[:,127]
        onset = ((age-8)/3).clamp(0,1) * ((28-age)/4).clamp(0,1) * gate
        def expand(x, ratio):
            return F.interpolate(x.reshape(1,1,-1), scale_factor=float(ratio),
                                 mode='linear',align_corners=False).reshape(1,-1)
        power = wave.reshape(1,-1,hop).square().mean(2)
        target = sum(power.index_select(1,(start+i).clamp(0,power.shape[1]-1)) for i in (8,9,10))/3
        energy = F.avg_pool1d(F.pad(wave[:,None].square(),(208,208),mode='replicate'),448,32)[:,0]
        gain = ((expand(target,16)+1e-8)/(energy+1e-8)).sqrt().clamp(.6,2.5)
        wave = wave * (1 + expand((gain-1)*expand(onset,16),32))
        # Overlapping local sinusoidal projections retain phase and untouched residual.
        components = F.conv1d(wave[:,None],self.analysis,stride=32,padding=112)
        real, imag = components.chunk(2, dim=1)
        log_amp = .5 * torch.log((real.square()+imag.square()).clamp_min(1e-14))
        slow = F.conv1d(F.pad(log_amp,(98,98),mode='replicate'),self.smooth,groups=11)
        change = ((slow-log_amp)*.72).clamp(-.46052,.46052).exp()-1
        delta = F.conv_transpose1d(components*torch.cat((change,change),1),
                                   self.synthesis,stride=32,padding=112)[:,0]
        weight = torch.minimum((age-40)/10, (control[:,2]-t-8)/10).clamp(0,1)
        weight = (.5-.5*torch.cos(np.pi*weight))*gate
        return wave + delta*expand(weight,hop)


def append(model, module, sources, args, axes):
    graph = model.graph
    name = graph.output[0].name
    before = 'g5_original'
    producer, = [n for n in graph.node if name in n.output]
    producer.output[list(producer.output).index(name)] = before
    with TemporaryDirectory() as d:
        file = Path(d)/'filter.onnx'
        names = ['x'+str(i) for i in range(len(args))]
        torch.onnx.export(module, args, str(file), opset_version=18, input_names=names,
                          output_names=['result'],dynamo=False,
                          dynamic_axes=dict(zip(names+['result'],axes)))
        branch = compose.add_prefix(onnx.load(file),'g5/').graph
    graph.initializer.extend(branch.initializer)
    for src, dst in zip([before]+sources,branch.input):
        graph.node.append(helper.make_node('Identity',[src],[dst.name]))
    if isinstance(module, Vocoder):
        graph.initializer.extend([
            helper.make_tensor('g5_channel',onnx.TensorProto.INT64,[],[127]),
            helper.make_tensor('g5_zero',onnx.TensorProto.FLOAT,[],[0]),
        ])
        graph.node.extend([
            helper.make_node('Gather',[sources[0],'g5_channel'],['g5_gate'],axis=1),
            helper.make_node('ReduceMax',['g5_gate'],['g5_max'],keepdims=0),
            helper.make_node('Greater',['g5_max','g5_zero'],['g5_needed']),
        ])
        output_info = helper.make_tensor_value_info('g5_bypass',onnx.TensorProto.FLOAT,[1,'samples'])
        bypass = helper.make_graph([helper.make_node('Identity',[before],['g5_bypass'])],
                                   'bypass',[],[output_info])
        process = helper.make_graph(branch.node,'process',[],branch.output)
        graph.node.append(helper.make_node('If',['g5_needed'],[name],
                                           then_branch=process,else_branch=bypass))
    else:
        graph.node.extend(branch.node)
        graph.node.append(helper.make_node('Identity',[branch.output[0].name],[name]))
    onnx.checker.check_model(model)


def build(bank):
    a = next(bank.glob('*.tokine.onnx'))
    v = next((bank/'dsvocoder').glob('*.onnx'))
    expected = ((a, '9813b834bf7c65002eff09072f804a1389ae2c9f7d384836602034b5e132912d'),
                (v, 'ae5a73dbcd9a4ff5895e337a414501031c71fa446e47b4df53a6ba09707a66ec'))
    for path, digest in expected:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected unmodified v1.4.0 model: {path.name}")
    n = 72
    frames = {1:'frames'}
    notes = {1:'phones'}
    m = onnx.load(a)
    append(m,Acoustic(),['donor_mel','tokens','durations','f0'],
           (torch.ones(3,n,128),torch.ones(1,n,128),torch.tensor([[3]]),
            torch.tensor([[n]]),torch.full((1,n),784.)),[frames,frames,notes,notes,frames,frames])
    onnx.save(m,a)
    m = onnx.load(v)
    samples = {1:'samples'}
    append(m,Vocoder(),['rp_control'],(torch.ones(1,n*512),torch.zeros(n,128)),
           [samples,{0:'frames'},samples])
    onnx.save(m,v)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    build(parser.parse_args().bank)
