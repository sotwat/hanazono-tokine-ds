"""Attach Chiaki to both decoder branches of the AP-enabled production bank."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import onnx
from onnx import compose, helper, version_converter
import yaml


def build(source, chiaki, terms, destination):
    subprocess.run(['/bin/cp', '-cR', str(source), str(destination)], check=True)
    vocoder = destination / 'dsvocoder'
    config_path = vocoder / 'vocoder.yaml'
    config = yaml.safe_load(config_path.read_text())
    other = yaml.safe_load((chiaki / 'vocoder.yaml').read_text())
    for key in ('sample_rate', 'hop_size', 'fft_size', 'win_size', 'num_mel_bins',
                'mel_fmin', 'mel_fmax', 'mel_base', 'mel_scale', 'pitch_controllable'):
        assert config[key] == other[key], key
    previous = vocoder / config['model']
    model = onnx.load(previous)
    decoder = version_converter.convert_version(onnx.load(chiaki / other['model']), 18)
    model.ir_version = max(model.ir_version, decoder.ir_version)
    branches = {
        'baseline': ('original_mel', 'rp_normalized', 'original_/'),
        'donor_wave': ('donor_mel', 'source_f0', 'donor_/'),
    }
    old_prefixes = tuple(item[2] for item in branches.values())
    graph = model.graph
    old_nodes = list(graph.node)
    del graph.node[:]
    for node in old_nodes:
        if len(node.output) == 1 and node.output[0] in branches:
            output = node.output[0]
            mel, f0, _ = branches[output]
            prefix = 'chiaki_' + output + '/'
            sub = compose.add_prefix(decoder, prefix).graph
            assert [v.name for v in sub.input] == [prefix+'mel', prefix+'f0']
            graph.initializer.extend(sub.initializer)
            graph.node.extend([
                helper.make_node('Identity', [mel], [prefix+'mel']),
                helper.make_node('Identity', [f0], [prefix+'f0']),
                *sub.node,
                helper.make_node('Identity', [sub.output[0].name], [output]),
            ])
        elif not any(name.startswith(old_prefixes) for name in node.output):
            graph.node.append(node)
    used = {name for n in graph.node for name in n.input}
    keep = [i for i in graph.initializer if i.name in used or not i.name.startswith(old_prefixes)]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    values = [i for i in graph.value_info if not i.name.startswith(old_prefixes)]
    del graph.value_info[:]
    graph.value_info.extend(values)
    onnx.checker.check_model(model)
    config.update(name='tokine_chiaki_2026.11.1', model='tokine_chiaki_2026.11.1.onnx')
    onnx.save(model, vocoder / config['model'])
    previous.unlink()
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    (vocoder / 'NOTICE.txt').rename(vocoder / 'OPENVPI-NOTICE.txt')
    for name in ('LICENSE', 'NOTICE.txt'):
        shutil.copyfile(chiaki / name, vocoder / name)
    shutil.copyfile(terms, destination / 'TERMS.md')
    manifest = json.loads((destination / 'version.json').read_text())
    manifest['source_revision'] = '2026-12-01-chiaki-ap'
    manifest['files'] = {
        str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(destination.rglob('*')) if p.is_file() and p.name != 'version.json'
    }
    (destination / 'version.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'chiaki', 'terms', 'destination'):
        parser.add_argument(arg, type=Path)
    build(**vars(parser.parse_args()))
