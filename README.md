<div align="center">
  <img src="src/volleymole/assets/branding/volleymole.svg" alt="VolleyMole" width="360">
  <h1>VolleyMole · 排球视频自动剪辑</h1>
  <p>从单机位比赛录像剪出五佳球、十佳球和趣味集锦，保留完整攻防与现场原声。</p>
  <p><a href="README_EN.md">English</a> · <a href="https://github.com/rudykon/VolleyMole/releases/tag/v0.5.0">下载 v0.5.0</a> · <a href="#快速开始">快速开始</a> · <a href="docs/README.md">使用指南</a> · <a href="CHANGELOG.md">更新记录</a></p>
</div>

<p align="center">
  <img src="docs/media/studio3d.gif" width="500" alt="同一次鱼跃救球在晴空木场与潮玩波普两套排名卡中的动态预览">
</p>
<p align="center">
  <a href="https://github.com/rudykon/VolleyMole/releases/download/v0.4.0/VolleyMole-studio3d.mp4">3D 标题卡对比 · 3 秒</a> ·
  <a href="https://github.com/rudykon/VolleyMole/releases/download/side-out-v2.1.0/Side-Out-preview.mp4">Side Out 场馆片头与排名转场 · 20 秒</a>
</p>

## 年度混剪《不落》

<p align="center">
  <a href="https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-preview.mp4"><img src="docs/media/annual.gif" width="608" alt="年度短片片头、黑白定格、往返和片尾问答"></a>
</p>

把一年的好球剪成横屏短片。可以从已有比赛剪辑单截取原片，也可以自己挑片段、改章名、指定定格和往返时刻。现场声会压低配乐，片尾留给球场上的对话。支持 720p 预览和 4K 输出。

按[快速开始](#快速开始)安装后，运行 `volleymole annual demo --output runs/first-year`，也可以在网页打开 **专业工具 → 年度混剪 · 不落**。示例使用无声合成球场，不需要模型或 API。请安装中文字体或视觉素材包。

[工程指南](docs/annual.md) · [可编辑示例 ZIP](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-demo.zip) · [完整预览 · 19.3 秒](https://github.com/rudykon/VolleyMole/releases/download/v0.5.0/VolleyMole-annual-preview.mp4)

## 选球与剪辑

- **按完整回合选球。** 从一段录像或同日多局中统一排名。精彩榜偏好有充分攻防证据的扣球和长回合。五大囧排除发球失误，单独判断接发失误。
- **竖屏跟球。** 平滑移动裁切窗口，球轨迹不可靠时退回居中构图。原速回合保留现场声，慢回放可复核动作准备、触球和后续。
- **能追溯，也能重剪。** 剪辑单保留原片、时间戳、评分与入选理由。使用同一组分析结果可以换模板、重渲染或另做配音版。
- **本地运行。** 网页和命令行共用 Python 流程。装好资源后，规则排名可离线使用。可选视觉 API 支持语义排序、事件双榜和回放复核。

## 八套模板

| 赤线竞技 | 纸上球场 | 墨间回合 | 极光棱镜 |
| :---: | :---: | :---: | :---: |
| ![赤线竞技](src/volleymole/web/static/previews/matchday.png) | ![纸上球场](src/volleymole/web/static/previews/atelier.png) | ![墨间回合](src/volleymole/web/static/previews/sumi.png) | ![极光棱镜](src/volleymole/web/static/previews/aurora.png) |
| `matchday` | `atelier` | `sumi` | `aurora` |
| **胶片纪事** | **晴空木场** | **潮玩波普** | **场馆 4K** |
| ![胶片纪事](src/volleymole/web/static/previews/archive.png) | ![晴空木场](src/volleymole/web/static/previews/sunlit.png) | ![潮玩波普](src/volleymole/web/static/previews/kinetic.png) | ![场馆 4K](src/volleymole/web/static/previews/side-out.png) |
| `archive` | `sunlit` | `kinetic` | `side-out` |

前七套使用 [assets-v3](https://github.com/rudykon/VolleyMole/releases/tag/assets-v3)，默认 1080 × 1920。晴空木场与潮玩波普共用 24 个动画场景和 36 组角色骨架。[Side Out](docs/side-out.md) 另装场馆剪辑包，默认 2160 × 3840，按实际入选数量匹配栏目片头。两种画幅均为 30 fps、H.264 和 AAC。

水墨和场馆模板可在成片验收后生成解说草稿。核对脚本后，用另装的 Qwen3-TTS 合成语音、混合原声。详见[模板与配音](docs/模板与配音.md)。

## 快速开始

使用 Linux x86-64、Python 3.12、[uv](https://docs.astral.sh/uv/)、FFmpeg 和 FFprobe。锁文件包含 CUDA 12.8 版 PyTorch，使用 GPU 时需要兼容驱动。

```bash
git clone https://github.com/rudykon/VolleyMole.git
cd VolleyMole
uv sync --locked
source .venv/bin/activate

# 安装并校验七套常规模板的素材和原版核心模型
volleymole assets fetch
volleymole assets verify
volleymole models --directory models fetch
volleymole models --directory models verify

# 将 data/match.mp4 替换成你的录像路径
volleymole run --video data/match.mp4 --ranker rules \
  --template sunlit --output runs/my-match
```

单视频默认五佳球。多局文件按 `年.月.日.局号.mp4` 命名，例如 `2026.9.15.1.mp4`，用下面的命令生成整场十佳球。

```bash
volleymole match --input-dir data/matches --list
volleymole match --input-dir data/matches --date 2026-09-15 \
  --ranker rules --template matchday --output runs/matches
```

输出目录中保留 MP4、`edit_decision.json` 和验证报告。切换模板时可保留原输出目录并加 `--rerun-from render`。更多示例见[多局剪辑](docs/README.md#match)、[回放复核](docs/README.md#replay)和[自定义模板](docs/模板与配音.md#custom-template)。

## 网页工作台

```bash
volleymole web --open
```

默认地址为 [127.0.0.1:8765](http://127.0.0.1:8765)。可上传录像、编辑预设、管理任务和预览成片。后台缓存位于 `runs/`，正式收录的成片位于 `outputs/published/`。[工作台指南](docs/README.md#web)

![空工作区中的成片模板选择页面](docs/media/workbench.png)

## 运行模式与数据去向

| 需要什么 | 参数 | 外部服务 |
| --- | --- | --- |
| 先剪一版 | `--ranker rules` | 默认回放设置下无需 API |
| 辅助挑选完整回合 | `--ranker auto --analysis-mode rallies` | 使用抽样画面和证据，可回退到规则排名 |
| 精彩榜和趣味榜 | `--collection both --analysis-mode events --ranker auto` | 需视觉 API，证据不足时允许少选 |
| 强制逐球回放复核 | `--replay-review required` | 需视觉 API 或合格的已有记录，适用于 lively 精彩榜 |

CLI 默认 `ranker=auto`，网页创建页默认规则排名。启用语义服务前，复制 [llm_api.example.json](llm_api.example.json) 为本机 `llm_api.json`，并确认你有权发送抽样画面及选用的同步音频。详见[接口与分析模式](docs/README.md#api)。

## 模型与评测

```mermaid
flowchart LR
  A["单机位录像"] --> B["球场感知<br/>球 · 人 · 姿态"]
  A --> C["时序分析<br/>回合 · 触球候选"]
  A -.-> D["现场反应<br/>欢呼 · 笑声"]
  B --> E["选球与复核"]
  C --> E
  D -.-> E
  E --> F["剪辑单 → 跟球与回放 → 成片"]
  F -.-> G["可选解说与转写质检"]
```

**新安装使用可下载的原版核心模型。** `volleymole models list` 显示实际选用的模型、版本与可下载状态。重训八模型及合并四模型的推理、训练和评测代码随仓库提供，训练数据与权重需自行准备。完整的 `models/match-analysis-four/` 存在时默认选择该包，显式指定 `--models models` 可以选回原版。

合并方案将八项任务交给四个可独立部署的模型。以下数据来自本地重训版对照，衡量单项任务和权重体积。最终集锦的观感仍需人工判断。

| 对照项目 | 重训八模型 | 合并四模型 |
| --- | ---: | ---: |
| 学习权重总量 | 1,346,550,287 字节 | 1,297,523,883 字节 |
| 动作检测 mAP50–95，140 张标注图 | 0.2351 | 0.4497 |
| 两项时序任务热推理中位数，RTX 3090、300 帧 | 0.426 秒 | 0.451 秒 |

[模型分工与评测范围](docs/README.md#四模型的功能分工) · [模型身份清单](src/volleymole/model_catalog.json) · [剪辑原理](docs/自动化剪辑原理与流程.md) · [研究脚本](scripts/README.md)

## 下载与开发

| 下载 | 内容 |
| --- | --- |
| [v0.5.0](https://github.com/rudykon/VolleyMole/releases/tag/v0.5.0) | 源码、wheel、《不落》示例工程、预览 MP4 和 SHA-256 |
| [assets-v3](https://github.com/rudykon/VolleyMole/releases/tag/assets-v3) | 约 167 MiB，支持[离线导入](docs/模板与配音.md#assets) |
| [Side Out v2.1.0](https://github.com/rudykon/VolleyMole/releases/tag/side-out-v2.1.0) | 可选 4K 剪辑包，含镜头、混音和独立校验入口 |

[贡献指南](CONTRIBUTING.md) · [开发与验证](docs/开发与验证.md) · [更新记录](CHANGELOG.md) · [MIT 代码许可](LICENSE) · [第三方来源与素材说明](THIRD_PARTY.md)
