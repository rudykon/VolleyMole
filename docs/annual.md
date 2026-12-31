# 《不落》年度混剪

把不同场次的片段剪成一部横屏短片。你来决定哪一球值得留下、该在哪个瞬间定格。VolleyMole 按章节整理顺序、排标题、保留现场声并导出复核图。年度工程通过 `annual` 命令单独运行，原有八套比赛模板继续用于 `run` 和 `match`。

[下载可编辑工程](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-demo.zip) · [观看完整示例 · 19.3 秒](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-preview.mp4) · [安装指南](README.md#install)

![合成球场上的片头、重扣定格、趣味往返和片尾问答](media/annual.gif)

## 先试一遍

按安装指南准备 Python 3.12、FFmpeg、FFprobe 和 VolleyMole。年度命令仅用 CPU，不需要下载模型或配置 API。标题优先使用 [assets-v3](https://github.com/rudykon/VolleyMole/releases/tag/assets-v3) 里的马善政毛笔字体。没有素材包时可用系统中文字体，例如 Ubuntu 的 `fonts-noto-cjk`。字体不同会影响排版。

```bash
volleymole annual demo --output runs/first-year
volleymole annual check --story runs/first-year/story.json
```

打开 `runs/first-year/film.mp4`。示例是无声的合成球场动画，用来观察章节、标题和特效时机。把 `story.json` 里的“刚才不算”改成你们队里的口头禅，然后再导出一次。每次导出都需要一个新目录。

```bash
volleymole annual render --story runs/first-year/story.json --quality 720p --output runs/second-cut
```

也可以从网页的 **专业工具 → 年度混剪 · 不落** 运行示例、导入选球、检查时间线和渲染。输出目录留空时，网页会在 `runs/annual/` 中新建目录。任务完成后到 **我的成片** 播放。编辑工程时在本地用文本编辑器打开 JSON，保留 UTF-8 编码。

### 只安装年度命令

如果只想试用 `annual`，可在独立的 Linux x86-64 环境安装 [v0.5.0 wheel](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/volleymole-0.5.0-py3-none-any.whl) 和三项 Python 依赖。仍需系统提供 FFmpeg、FFprobe 和中文字体。网页工作台、模型推理及其他命令请使用完整安装。

```bash
uv venv --python 3.12 .venv-annual
source .venv-annual/bin/activate
uv pip install numpy==2.3.5 pillow==12.3.0 fonttools==4.64.0
uv pip install --no-deps ./volleymole-0.5.0-py3-none-any.whl
volleymole --version
volleymole annual demo --output runs/annual-lite
```

## 使用自己的素材

### 从已有的比赛剪辑单开始

选择一个包含 `match_manifest.json` 和 `edit_decision.json` 的任务目录，保留原片、轨迹和关键帧。多局任务使用具体日期的结果目录。双榜任务分别选择精彩榜或趣味榜的结果目录。

```bash
volleymole annual picks --from-run runs/my-match --output data/season
```

导入会校验剪辑单和原片 SHA-256，按原片的时间范围截取入选段，重新编码为独立 MP4。工程默认把精彩榜放在 `rally`，趣味榜放在 `blooper`。可按动作重新分章。`origins.json` 记录对应的回合编号、原片摘要和原始起止秒数。此后编辑时间以新片段的起点为零。多个工程可把片段分别放进同一目录下的不同子目录，再按下一节建表。

### 从预选片段开始

把已经挑好的素材放到专用目录。文件名或第一层子目录用下表中的两位数字开头，如 `02-发球/A.mp4` 或 `05-救球.mp4`。扫描会把未编号的文件归入 `rally`，把每个文件的全长写入 `story.json`。整场录像建议先用 `run` 或 `match` 选球。

```bash
volleymole annual init --input-dir data/season
```

同一个目录只需用一种方式建表。`init` 不覆盖已存在的 `story.json`。支持 MP4、MOV、M4V、MKV、WebM、AVI、MTS 和 M2TS。所有素材引用都相对于 JSON 所在目录，不能使用绝对路径、上级目录、网络 URL 或指向目录外的链接。

| 前缀 | chapter | 画面与复核重点 |
| --- | --- | --- |
| 01 | `opening` | 上场、系鞋带、热身。片头默认为“不落” |
| 02 | `serve` | 成功发球。填写 `server` 代号并确认 `successful`，相邻发球人须不同 |
| 03 | `spike` | 确认二传、助跑、起跳和扣球都在镜头内，再把 `complete_attack` 设为 `true` |
| 04 | `block` | 起跳、封网、落点 |
| 05 | `save` | 救球前因与回球去向 |
| 06 | `blooper` | 趣味瞬间和队友反应 |
| 07 | `rally` | 整段拉锯，保留攻防转换 |
| 08 | `celebrate` | 得分、击掌和欢呼 |
| 09 | `outro` | 尾声的第一段依次显示问句和回答，配乐在进入本章前淡出 |

空章自动跳过。同章按 `clips` 列表顺序播放，仅首段显示章标题。程序检查发球和进攻标记是否填写正确，动作本身由剪辑者复核。为片尾问答留足阅读时间，建议选 3 秒以上的镜头。

## 编辑工程

以下例子假设 `court.mp4` 至少有 18 秒，可以直接套用示例工程中的同名原片。

```json
{
  "version": 1,
  "titles": {"opening": "不落", "outro": "还打吗？"},
  "answer": "打！",
  "clips": [
    {"chapter": "opening", "source": "court.mp4", "start": 0, "end": 2},
    {"chapter": "serve", "source": "court.mp4", "start": 2, "end": 4, "server": "A", "successful": true},
    {"chapter": "spike", "source": "court.mp4", "start": 4, "end": 6, "complete_attack": true,
     "effect": "freeze", "peak": 5, "caption": "定格在这一秒"},
    {"chapter": "blooper", "source": "court.mp4", "start": 10, "end": 12,
     "effect": "pingpong", "peak": 11, "caption": "倒回去看看"},
    {"chapter": "outro", "source": "court.mp4", "start": 14, "end": 18}
  ]
}
```

- `start`、`end`、`peak` 都是 **当前源文件中的秒数**。上例重扣从第 4 秒开始，在原片第 5 秒定格。省略起止时间时使用整段。每段至少 15 帧，时间线按 30 fps 取整。
- `effect` 默认 `none`，按原速播放。`freeze` 在指定帧后插入 15 帧黑白定格。`pingpong` 插入 12 帧倒放和 12 帧正放，峰值前至少保留 0.4 秒。两种效果都要提供 `peak`，其后至少留一帧。额外帧期间现场声暂停，随后从原位置继续。
- `titles` 可只改部分章名，`answer` 默认为“打！”。标题和回答最多 18 字。`caption` 是可选的短字幕，最多 28 字。建议只在少数关键镜头使用特效和字幕。
- 要配乐，可在顶层加入 `"music": "audio/bed.wav"` 并提供自己有权使用的本地音频，支持 WAV、FLAC、MP3、M4A、AAC 和 OGG。音轨较短时循环播放。程序依据现场声音量压低配乐，最大衰减约 6 dB。整个 `outro` 只保留现场声。没有音轨的片段自动补静音。

## 预览和交付

```bash
volleymole annual check --story data/season/story.json
volleymole annual render --story data/season/story.json --quality 720p --output runs/season-preview
volleymole annual render --story data/season/story.json --quality 2160p --output runs/season-4k
```

`check` 用 FFprobe 检查素材、时长和字段，输出以帧为单位的时间线。`offset` 是片段在成片中的起始帧，`frames` 已包含特效追加帧，`peak_frame` 从片段开头计数。实际渲染还会检查字体、编码和完整解码。4K 导出时请为中间片段和成片预留磁盘空间。

| 文件 | 用途 |
| --- | --- |
| `film.mp4` | 16∶9 横屏 H.264，30 fps，48 kHz 双声道 AAC。支持 720p、1080p 和 2160p，默认 1080p。保留画面比例，空白处补黑边 |
| `review.jpg` | 抽看各章首段以及带特效、字幕的片段，截图下方是成片秒数 |
| `timeline.json` | 时间线、帧数、分辨率、成片 SHA-256、全片解码状态、实测响度和真峰值 |

响度目标为 −13.5 LUFS。AAC 编码后重新测量，真峰值超过 −1.15 dBTP 时提示复核。纯静音的测量值为 `null`。发布前请听一遍人声、配乐和片尾，复核画面中的人物及授权范围。工程和复核报告可能包含本地文件名，分享前请检查。

## 制作人物对应图

准备封面和队友照片，在同目录写一份 `roster.json`。每个 `box` 是封面按 EXIF 方向转正后的左、上、右、下像素坐标。按列表顺序排版，每行最多三组。程序根据给定坐标裁剪，不做身份识别。

```json
{
  "title": "封面人物对应图",
  "cover": "cover.jpg",
  "people": [
    {"name": "队员 A", "photo": "a.jpg", "box": [120, 60, 420, 480]},
    {"name": "队员 B", "photo": "b.jpg", "box": [500, 90, 810, 500]}
  ]
}
```

```bash
volleymole annual card --roster data/season/roster.json --output runs/season-cast
```

`cast.png` 为白底无边框，左图是原照，右图是封面裁剪，黑字居中。优先用思源宋体风格的 Noto Serif CJK。可在顶层指定 `"font": "fonts/song.ttf"` 使用本地有授权的字体。下载包只含合成球场和示例工程，队员照片、个人录像、配乐和商业字体均由使用者自行准备。
