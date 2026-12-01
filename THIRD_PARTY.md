# 第三者素材の帰属

## 補助学習データ

NIT SONG070 F001 — HTS Working Group／Nagoya Institute of Technology、CC BY 3.0。
出典：https://hts.sp.nitech.ac.jp/archives/2.3/HTS-demo_NIT-SONG070-F001.tar.bz2
249区間を補助学習に使用し、花園トキネの声へ固定してモデルを書き出しました。原録音は再配布していません。

## ボコーダー

PC-NSF-HiFiGAN 2025.02 — OpenVPI Community、CC BY-NC-SA 4.0。
出典：https://openvpi.github.io/vocoders/
ライセンス：https://creativecommons.org/licenses/by-nc-sa/4.0/
ボコーダー重みは無改変。完全な帰属表示は配布ZIPの dsvocoder/NOTICE.txt に収録しています。

## 参照UST

サムライハート：968103。ノーダウト：いろあい。staple stable：ivyleaf33 (Vyx Le)。staple stableの非商用条件を尊重します。Tell Your World：GowitheBeat。UST・歌詞・原録音は配布ZIPに含みません。

## v1.4.0のボコーダー

歌声波形の生成にChiaki.CのChiaki Vocoder 2026.11.1（Apache-2.0）を使用します。OpenUtau用ONNXをトキネの合成グラフに統合し、入力に合わせて接続とONNX演算仕様を調整しました。`dsvocoder/LICENSE`、`dsvocoder/NOTICE.txt` を同梱します。上記のOpenVPIボコーダーの説明はv1.3.1以前に対応します。
