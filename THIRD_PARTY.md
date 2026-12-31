# Third-party source and model inventory

This document covers the integrated `src/volleymole` package. It does **not**
relicense all dependencies or model weights as MIT. No upstream GUI/server,
training pipeline, model weight or match video is included in the package.

## Incorporated source

| Module | Origin / pinned base | License | Local adaptation |
| --- | --- | --- | --- |
| `state_model.py` | `masouduut94/volleyball-ml-models`, `2374bfd859d6a03c78780d0aa1bae3d3a30dea83`, `models/GameStatusClassifierModule.py` | MIT, Copyright 2025 Masoud Masoumi Moghadam | Retains BGR/RGB preprocessing, uniform 16-frame sampling and classification. Includes local strict-checkpoint loading fix; removes logger/settings/UI dependencies; CPU uses FP32; errors propagate; probabilities retained. |
| `vball_primitives.py`, sequence handling in `tracker.py` | `asigatchov/fast-volleyball-tracking-inference`, `637c217b6589be50eba77687d3f5fa5ca103c175`, `src/inference_onnx_seq_gray_v2.py` | MIT, Copyright 2025 Alexander Sigatchov | Retains grayscale seq9 heatmap centroid and radius filtering. Includes local corrected short-tail alignment; removes independent reader/UI/pandas writes/relative CUDA paths; adds explicit device proof and confidence. |
| `camera.py` | same tracking repository, `src/make_reels.py` | same MIT | Only deployed moving-average and clamped crop paths retained; rendering/timestamps/audio remain VolleyMole code. |
| `panns.py` | [Qiuqiang Kong's PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn), `Cnn14_DecisionLevelMax`; reference source SHA-256 pinned in `scripts/verify_sound_model_reference.py` | MIT | Inference-only TorchScript architecture, checkpoint-owned STFT/mel coefficients, explicit short-input padding and time cropping; no separate torchlibrosa runtime dependency. |

Full copyright/permission notices are included in the installed package:
[`volleyball-ml-models-MIT.txt`](src/volleymole/licenses/volleyball-ml-models-MIT.txt),
[`tracking-MIT.txt`](src/volleymole/licenses/tracking-MIT.txt),
[`PANNs-MIT.txt`](src/volleymole/licenses/PANNs-MIT.txt).
The local source files differed from the pinned upstream commits. Their exact
SHA-256 before integration:

```
GameStatusClassifierModule.py  5ba4b72cff8beb76d5bea74db117e9cd7992dd6d62ced1aae60307c4298be737
inference_onnx_seq_gray_v2.py   4c2620efea136e87bb3c0d90c1834076edf7fe49068873741de613f738936e7b
make_reels.py                  2cb5421f01bb57a16304dd11f6fa5686ab085a80e525b03483153078e81f096a
```

The analytical model loaders and batched JSON conversion are package-owned;
the analytics application's unlicensed local `run_sample.py` and
`run_batch_video.py` helpers are not imported or copied.

## Dependencies are not covered by the source MIT notices

Runtime wheels are separately resolved and hash-pinned in `uv.lock`. In particular:

- Ultralytics carries [AGPL-3.0 terms](https://github.com/ultralytics/ultralytics/blob/main/LICENSE),
  not MIT. Using a MIT adapter does not erase this dependency's obligations.
  Do not claim this combined application is permissive-only or cleared for
  closed-source redistribution. Review the intended distribution/service mode
  and applicable licensing before release.
- PyTorch, Transformers, ONNX Runtime, OpenCV, PyAV, NumPy, SciPy, Pillow, FontTools and the
  CUDA runtime wheels retain their respective notices in the installed distributions.
  CUDA libraries are not re-exported as VolleyMole assets.
- FFmpeg/FFprobe are external executables. The current encoder is `libx264`;
  any binary redistribution must follow the actual FFmpeg build's license.

VolleyMole's first-party code is licensed under the [MIT License](LICENSE).
That license does not relicense third-party code, dependencies, model weights,
or separately licensed assets. This inventory is provenance, not a legal
clearance opinion.

## Presentation asset distribution

Complete illustrations, font binaries, branding and transition plates are distributed
separately in the versioned `assets-v3` GitHub Release. The source repository and
wheel include the pinned `asset_manifest.json`, source records and license notices;
`volleymole assets fetch` installs the pack into the user cache and validates hashes.
The archive preserves all font notices below. Model weights, datasets and match
recordings are not part of this asset pack. Documentation previews are committed
separately so the repository pages remain viewable without installing assets.

## Weights and artwork

`model_manifest.json` records download sources, exact byte lengths, hashes and
allowed archive members. Inference is offline and verifies hashes before load.
Only the selected files are copied to the ignored `models/` store; optimizer
states and unrelated training artifacts are excluded.

The independent ML source's MIT license does not itself establish a separate
license for the volleyball fine-tuned weights or their training data. The
current archive does not contain an explicit weight-license grant; do not
redistribute these weights as MIT. Public URLs identify provenance, not blanket
rights. The source downloader's Drive ID is used because the older README lists
a different ID. Every member and the full archive are pinned to the local
validated bytes, so an upstream replacement fails closed.

VballNet is acquired from the pinned tracking repository, person pose weights
from an Ultralytics release. No weight is
included in Git or a wheel. Availability and hash verification are tested
separately from licensing conclusions.

The optional PANNs SED checkpoint is published under CC BY 4.0 in the
[author's Zenodo record](https://zenodo.org/records/3987831). Its official MD5
and pinned SHA-256 are checked before export. Retrieval mirrors, exact model
and label hashes, attribution and numerical parity results are recorded in
the ignored `audio/panns_cnn14_sed.manifest.json` file under the original
model directory (`models/legacy/` in organized workspaces or `models/` in flat installations).

The optional local action spotter uses the official torchvision ImageNet
[ResNet18 checkpoint](https://download.pytorch.org/models/resnet18-f37072fd.pth),
SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
The frozen encoder is called through the installed torchvision package; the
temporal GRU adapter is independently implemented and trained using original
VNL-STES train/validation annotations. Neither this backbone nor the resulting
local checkpoint is included in Git or wheels. No STES author's trained
volleyball checkpoint is claimed or redistributed. Model and data provenance
are documented in [the local action experiment](docs/开发与验证.md#action-model);
the project's source license does not relicense ImageNet or match footage.

Public benchmark audio, video frames and annotations remain in ignored
`data/public_benchmarks/` with original notices and provenance manifests.
ESC-50, FSD50K, VNL-STES and SVHighlights have separate dataset or clip terms;
neither downloading original labels nor reconstructing silent videos changes
those terms. Sources and evaluation scope are documented in
[the public-data evaluation record](docs/开发与验证.md#data).

Artwork retains the existing asset README and generation prompts. The user's
`volleymole.svg` is included unchanged with its derived PNG; no rights in that
user-supplied logo are granted by the third-party MIT notices. ZCOOL KuaiLe font
is bundled with its OFL notice under `assets/fonts/`. The bilingual title
templates additionally bundle Noto Sans CJK SC Bold, Noto Serif CJK SC Regular,
Noto Sans Bold/Bold Italic and Noto Serif Regular under SIL OFL 1.1. The SC
faces were extracted from the installed Noto CJK collections without glyph
subsetting; Latin font files were copied unchanged. Original font metadata
is preserved. See `assets/fonts/NOTICE-Noto-CJK.txt` and
`assets/fonts/NOTICE-Noto-Core.txt` for the distribution notices and font
license text. These fonts are not relicensed under the project's MIT license.

The five transition material plates in `assets/transitions/` were generated
individually with Codex's built-in `image_gen` tool, not copied from a motion
template marketplace. Original PNGs are preserved; prompts and SHA-256 values
are recorded in that directory's `prompts.json`. The transition code creates
animation masks and optional alpha-video exports at runtime. This provenance
record is not a guarantee of exclusive copyright in AI-generated artwork.

The complete design suites reuse those original illustrations and transition
plates. `assets/design_suites/aurora-ball.png` is an additional transparent
glass-volleyball illustration generated with the same built-in tool; its
unaltered PNG, prompt and hash are retained in `assets/design_suites/`.
Typography, suite layouts, animation masks and generated transition sound
envelopes are code-native; no third-party motion-template pack is bundled.

## AR PL UKai

The sumi Chinese title template uses face 0 (AR PL UKai CN) from the complete, unmodified `ukai.ttc` collection distributed in the Debian/Ubuntu `fonts-arphic-ukai` package. The font is included in `assets-v3`, `assets-v2` and the frozen sumi template bundle. It retains the ARPHIC PUBLIC LICENSE; see `src/volleymole/assets/fonts/ARPHICPL.TXT` and `NOTICE-UKai.txt`. The project MIT license does not replace the font license.


## Ma Shan Zheng brush headlines

The current sumi template pairs large Chinese brush headings in Ma Shan Zheng with
AR PL UKai supporting text. `assets/fonts/MaShanZheng-Regular.ttf` is the unmodified
upstream file from [googlefonts/mashanzheng](https://github.com/googlefonts/mashanzheng),
commit `6bfdbe288f5935c6e9072cdd6ab1aa102a006aab`, SHA-256
`b844c59bf20bf530e41c20d6ff12b383b23a2e553b9b68cc89f070869213155d`.
Copyright 2018 The Ma Shan Zheng Project Authors. It retains SIL OFL 1.1; see
`assets/fonts/OFL-MaShanZheng.txt` and `MaShanZheng.source.json`. The `assets-v3`
release includes this font and its notice. The older `assets-v2` and sumi v2.0.0 remain unchanged.

## Studio 3D and Side Out

The `studio3d` images and joint metadata are project artwork for title cards.
The local inventory pins each layer in [manifest.json](src/volleymole/assets/studio3d/manifest.json).
The optional Side Out kit contains pre-rendered venue shots, project music and
sound mixes using short court sounds, synthesized effects and reverb. It retains
the ball markings visible in the original venue production. Product markings
belong to their respective owners. No sponsorship is implied. The project's MIT
license covers its code. It grants no separate trademark, music or font licenses.
The kit includes the original font notices. It excludes match recordings,
production projects and trained weights.
