<div align="center">
  <img src="src/volleymole/assets/branding/volleymole.svg" width="360" alt="VolleyMole">
  <h1>VolleyMole · Volleyball highlight editor</h1>
  <p>Turn single-camera match footage into a vertical top five, top ten or blooper reel.</p>
  <p><a href="README.md">中文</a> · <a href="https://github.com/rudykon/VolleyMole/releases/tag/v0.5.0">Download v0.5.0</a> · <a href="CHANGELOG.md">Release history</a></p>
  <img src="docs/media/studio3d.gif" width="500" alt="The same diving save with Sunlit Court and Pop Rally graphics">
</div>

VolleyMole detects rallies, ranks plays across sets and crops around the ball. The edit keeps the original court audio and can add slow-motion replays. Every pick links back to a source file and timestamp. The Python CLI and Chinese-language web workspace use the same pipeline.

[Watch the 20-second Side Out preview](https://github.com/rudykon/VolleyMole/releases/download/side-out-v2.1.0/Side-Out-preview.mp4) · [Compare the two animated title cards](https://github.com/rudykon/VolleyMole/releases/download/v0.4.0/VolleyMole-studio3d.mp4)

## Annual film · v0.5.0

Cut a landscape season film from selected clips or a previous match edit. The `annual` command groups plays into nine optional chapters, adds brush titles, and applies freezes or ping-pong replays only at marked moments. Supply your own soundtrack to duck it under court sound and fade it out before the closing exchange.

![A silent animated court with chapter titles, a freeze and a ping-pong replay](docs/media/annual.gif)

After installing the project and a CJK font, try the offline sample. It runs on CPU without models or API keys.

```bash
volleymole annual demo --output runs/first-year
volleymole annual check --story runs/first-year/story.json
volleymole annual render --story runs/first-year/story.json --quality 1080p --output runs/second-cut
```

Open `film.mp4` and inspect `review.jpg` and `timeline.json`. To start from your own material, run `volleymole annual init --input-dir data/season` on preselected clips, or `volleymole annual picks --from-run runs/my-match --output data/season` to extract original highlights. Use a new output directory each time. Check serves and complete attacks yourself before rendering. Times in the story refer to the individual source files.

[Editable project](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-demo.zip) · [19.3-second preview](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-preview.mp4) · [Project format and examples in Chinese](docs/annual.md)

## First edit

Use Linux x86-64, Python 3.12, [uv](https://docs.astral.sh/uv/), FFmpeg and FFprobe. The lockfile includes CUDA 12.8 wheels. GPU inference needs a compatible driver.

```bash
git clone https://github.com/rudykon/VolleyMole.git
cd VolleyMole
uv sync --locked
source .venv/bin/activate
volleymole assets fetch
volleymole assets verify
volleymole models --directory models fetch
volleymole models --directory models verify

# Replace the input path with your own match recording.
volleymole run --video data/match.mp4 --ranker rules \
  --template kinetic --design-language en --output runs/my-match
```

The output directory contains the MP4, edit decisions and validation reports. Run `volleymole web --open` for the local workspace at [127.0.0.1:8765](http://127.0.0.1:8765). For multiple sets, name inputs like `2026.9.15.1.mp4` and `2026.9.15.2.mp4`, then run the following commands.

```bash
volleymole match --input-dir data/matches --list
volleymole match --input-dir data/matches --date 2026-09-15 \
  --ranker rules --template matchday --design-language en --output runs/matches
```

## Templates and offline use

| Package | Contents |
| --- | --- |
| [assets-v3](https://github.com/rudykon/VolleyMole/releases/tag/assets-v3) | Seven presets at 1080 × 1920 by default. Use `matchday`, `atelier`, `sumi`, `aurora`, `archive`, `sunlit` or `kinetic`. Includes fonts and 24 animated scenes. |
| [Side Out v2.1.0](https://github.com/rudykon/VolleyMole/releases/tag/side-out-v2.1.0) | Optional venue intros, ranking transitions and audio mixes for `side-out`. Defaults to 2160 × 3840. |

For an offline install, run `volleymole assets import-file /path/to/volleymole-assets-v3.zip`. If upgrading, unset any `VOLLEYMOLE_ASSETS` override pointing at v2. Web downloads use `data/visual-assets/assets-v3/`. The application preserves existing user presets.

For Side Out, verify the ZIP against its release checksum and extract it. Run `python3 side-out-v2.1.0/side_out.py --verify`. Set `VOLLEYMOLE_SIDE_OUT_ROOT` to the absolute path of the extracted `media` directory for CLI edits. For web use, copy `media/outputs/venues/broadcast` into your workspace under `outputs/venues/` and restart the server. Keep existing installations intact. The venue tour and production archive are separate local projects.

![Template gallery in the web workspace](docs/media/workbench.png)

## Models and privacy

- With the assets and core models installed, `--ranker rules` with default replay settings runs offline. Use `volleymole models list` to check the active model IDs and download status.
- Fresh installations use the original models. The optional four-model pipeline handles court perception, rally and action timing, crowd reactions and Chinese narration transcription. Training and evaluation code is included. Retrained weights, training data and match recordings are excluded.
- The CLI defaults to `--ranker auto`. Optional semantic ranking and replay review send sampled frames to the configured API. Event analysis may include synchronized audio. Only enable these features for footage you have permission to share. Copy [llm_api.example.json](llm_api.example.json) to `llm_api.json` locally to configure the service.
- Use `--collection both --analysis-mode events --ranker auto` for two lists. Highlight scoring favors strong attacks and extended rallies. Service faults are excluded from bloopers. Technical checks do not measure how entertaining an edit is.

[Detailed guide in Chinese](docs/README.md) · [Model evaluation](docs/README.md#四模型的功能分工) · [Contributing](CONTRIBUTING.md) · [MIT license for project code](LICENSE) · [Third-party notices](THIRD_PARTY.md)
