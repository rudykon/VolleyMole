# 使用指南

本指南适用于 VolleyMole v0.5.0。新安装默认使用原版模型，重训模型需要单独提供。系统从单机位排球录像生成竖屏五佳球、十佳球，支持多局合并、完整回合、慢回放和模板呈现。趣味事件分析及梗配音按需启用。

按任务选择指南。

| 文档 | 内容 |
| --- | --- |
| [使用指南](README.md)（本文） | 安装、网页、剪辑、API、回放、成片与排错 |
| [自动化剪辑原理与流程](自动化剪辑原理与流程.md) | 八大步骤、本地模型、API 分工、协议与能力边界 |
| [模板与配音](模板与配音.md) | 统一模板库、设计、水墨定稿、字体素材、梗与混音 |
| [年度混剪 · 不落](annual.md) | 从预选片段或已有剪辑单制作九章横屏影片、重点特效和人物对应图 |
| [Side Out](side-out.md) | 安装可选剪辑包、生成场馆片头和排名卡 |
| [开发与验证](开发与验证.md) | 测试、性能、研究数据、评测、复现入口与清理对照 |

<a id="install"></a>

## 安装与资源准备

当前锁定环境为 Linux x86-64、Python 3.12、FFmpeg / FFprobe。GPU 依赖锁使用 PyTorch 2.11.0、torchvision 0.26.0 和 CUDA 12.8 对应发行包，需要兼容驱动；安装不修改驱动。CPU 可运行，当前没有另行精简的 CPU 发行包。

从项目根目录执行：

```bash
uv sync --locked
python3 scripts/check_workspace_paths.py --prepare-venv .venv
source .venv/bin/activate
volleymole --help
volleymole models --directory models fetch
volleymole models --directory models verify
volleymole assets fetch
volleymole assets verify
```

模型、字体和视觉素材先安装，之后本地规则剪辑可离线运行。素材固定版本为 `assets-v3`，含水墨毛笔字与 3D 角色，迁移见[素材管理](模板与配音.md#assets)。使用项目锁安装，避免无锁重解依赖引入不兼容的 CUDA 库或两个 OpenCV 包。

入口脚本因环境迁移失效时，源码环境可运行 `PYTHONPATH=src .venv/bin/python -m volleymole --help`。FFmpeg / FFprobe 须在进程的 `PATH` 中。

运行 `volleymole models list` 可以查看实际使用的模型 ID、底座、方法和文件路径。原版可从官方来源获取，重训版使用本地训练产物。离线导入时指定对应版本的 ID。

```bash
volleymole models --directory models import-file ball-tracking-vballnetv1-seq9 /path/to/VballNetV1_seq9_grayscale_330_h288_w512.onnx
```

### 选择本地重训版

在包含八模型训练产物的工作区，用包内的 `use-models` 启动原命令即可选用该版。它同时设置模型目录 `VOLLEYMOLE_MODELS` 和对应的清单 `VOLLEYMOLE_MODEL_MANIFEST`。本机默认选择四模型包，新安装的工作区在未选择本地包时使用原版清单。共享给其他工作区时，模型目录和对应清单需要配套使用。

```bash
runs/optimize-models/bundle/use-models volleymole models list
runs/optimize-models/bundle/use-models volleymole models verify crowd-reaction-panns-cnn14-context
runs/optimize-models/bundle/use-models volleymole web
```

在已整理的工作区，原版权重与兼容文件位于 `models/legacy/`。原有 `--directory models` 和 `--models models` 参数仍选择原版。未设置 `legacy/` 的工作区继续使用原来的平铺目录。直接读取 `models/ball.pt` 等固定路径的历史实验，可以在原命令前加 `python scripts/with_legacy_models.py`，运行时会临时复制所需的原版文件。日常剪辑无需这个步骤。

下表中的历史路径相对于原版模型目录。新 ID 适用于 CLI、网页资源页和运行来源记录。VideoMAE 的权重、配置与预处理文件组成一个模型，按模型 ID 校验时会同时检查三项。

#### 四模型的功能分工

| 本地模型 | 输入和输出 | 共享的计算与保留的专家 |
| --- | --- | --- |
| 球场感知 | 连续画面 → 球心轨迹、漏球补框、球员关键点、逐人动作框 | YOLO26x 的特征金字塔同时供姿态、发球、接球和传球检测使用。九帧追球头读取共享卷积。球框、扣球、拦网保留 YOLOv8n 专家，前两路缺少球时才调用分割补检专家。 |
| 回合状态与动作定位 | 连续画面和原片时间戳 → 比赛状态、六类动作时间点 | VideoMAE Base 状态专家和 ResNet18 + 双向 GRU 动作专家共同使用从两者首层学习到的局部 RGB 投影基底。加载时将基底与专家系数合成为卷积，分别使用原有空间分辨率和时间采样。 |
| 现场反应 | 场边录音 → 笑声、掌声、欢呼等声音证据 | 沿用重训版 PANNs CNN14、标签和阈值。 |
| 中文解说转写 | 解说录音 → 中文文本 | 沿用解码器微调后的 Whisper Small、分词器和生成配置。 |

这里按可独立部署的学习模型计数。球场模型有多个专用计算分支，时序模型也保留两个深层专家。逐帧动作框描述谁在什么位置做动作，时序动作头在原片时钟上给出动作发生的时间。时序动作沿用原模型验证过的连续 25 fps 输入，其他帧率仍可输出追球、姿态和比赛状态。

本机直接读取 `models/match-analysis-four/`，命令行和网页资源页使用同一选择。其他工作区可复制整个四模型目录并用 `--models` 或 `VOLLEYMOLE_MODELS` 指定。模型权重与训练数据按项目惯例保存在本机。

单卡用 `--device cuda:0`。四卡共享推理用 `--devices cuda:0,cuda:1,cuda:2,cuda:3`，顺序对应状态、时序动作、球场感知、追球。四模型按已验证的精度推理，运行时使用默认的 `--pipeline-depth`、`--vball-engine` 和辅助设备设置。

```bash
volleymole models verify
volleymole infer --kind shared --video 比赛.mp4 --output runs/本场推理 --device cuda:0
volleymole run --video 比赛.mp4 --output runs/本场剪辑 --device cuda:0 --ranker rules
```

同设备、同数据对照原八模型，四模型通过 19 组评测。20 段视频的 6,552 个标注帧在两档补球阈值下逐帧判定相同。140 张动作标注图的 mAP50–95 从 0.2351 提升到 0.4497，扣球和拦网的逐类 AP 持平。512 张 COCO 图的姿态输出相同。状态模型在 148 个窗口的逐类概率一致，110 个 VNL 回合的 904 条动作候选与另一场奥地利联赛上的 413 条候选逐条一致。两项音频的权重、标签、阈值、分词器及推理配置均已核验。本地验收报告见 `runs/consolidate-models/audit/fidelity-final/comparison.json`

八模型全部学习权重共 1,346,550,287 字节，四模型为 1,297,523,883 字节，减少 3.64%。试验中另训的深层共享 VideoMAE 在最后留出的 40 个 VNL 回合上提升了总体 F1，但拦网 F1 从 0.308 降至 0.182，因此正式包选用了保留动作专家的架构。深层共享版对照见 `runs/consolidate-models/audit/class-routed-final/comparison.json`

RTX 3090 上对同一段 300 帧录像连续计时，原版两项时序任务的热推理中位数为 0.426 秒，正式四模型中的时序专家为 0.451 秒，两者峰值显存均约 705 MiB。首次加载从 2.80 秒增加到 4.80 秒，其中包含无损解压和恢复首层卷积。原版计时见 `runs/consolidate-models/temporal-experts/benchmark-original.json` · 四模型计时见 `runs/consolidate-models/temporal-experts/benchmark-shared-patch.json`

旧研究脚本还支持直接用动作框置信度猜动作时间。在 6 个开发回合上，合并版常规动作框在各自选定阈值下的总体 F1 从 0.137 提升到 0.234，召回率从 0.630 降至 0.333。该诊断默认选择四模型中保留的原动作框专家，1,036 帧的逐类置信度与旧模型完全相同；显式指定 `--box-head routed` 可复查常规框。正式剪辑的动作时间来自独立的时序专家。两种动作框的实测对照见 `runs/consolidate-models/fidelity-replay/action-box-temporal-proxy.json`

在保有训练产物和评测数据的本工作区，可用 `.venv/bin/python scripts/package_consolidated_models.py` 重建四模型目录，并用 `.venv/bin/python scripts/evaluate_model_consolidation.py` 复核验收结果。

| 历史权重入口 | 原版模型 ID | 对应重训模型 ID |
| --- | --- | --- |
| `vball.onnx` | `ball-tracking-vballnetv1-seq9` | `ball-tracking-vballnetv1-seq9-temporal` |
| `ball.pt` | `ball-fallback-yolov8n-seg` | `ball-fallback-yolov8n-seg-calibrated` |
| `action.pt` | `player-action-detection-yolov8n` | `player-action-detection-yolov8n-partial-label` |
| `person.pt` | `player-pose-yolo11l` | `player-pose-yolo26x-oks` |
| `state/` | `rally-state-videomae-base` | `rally-state-videomae-base-ridge` |
| `actions/vnl_resnet18_gru.pt` | `action-spotting-resnet18-bigru` | `action-spotting-resnet18-bigru-soft-targets` |
| `audio/panns_cnn14_sed.pt` | `crowd-reaction-panns-cnn14-decisionlevelmax` | `crowd-reaction-panns-cnn14-context` |
| 历史质检脚本的 `openai/whisper-base`、旧训练包的 `asr/` | `narration-asr-whisper-base` | `narration-asr-whisper-small-decoder-ft` |

哈希用于识别同名历史文件实际对应的版本。研究报告保留评测时的路径和权重哈希。正式模型及其出处见[模型身份清单](../src/volleymole/model_catalog.json)和[第三方许可说明](../THIRD_PARTY.md)。

<a id="web"></a>

## 网页操作

```bash
volleymole web --open
volleymole web --workspace /path/to/VolleyMole --port 8787
```

默认访问 `http://127.0.0.1:8765`，不需要 Node.js 或前端构建。

1. 在“导入比赛录像”上传或选择已有源片，多局先核对日期和局号。
2. 选择五佳／十佳、竞技／趣味／双榜和模板。
3. 检查确认摘要；设备、缓存、回放、API 等在高级设置中。
4. 在任务中心查看阶段和日志，完成后播放、检查、下载。

**网页默认本地规则排名；CLI 默认 `--ranker auto`。** 网页选择趣味或双榜时切换到事件理解与 API。明确填写的选项覆盖模板，留空使用模板或命令默认值。

任务串行排队。关闭浏览器不停止任务，正常关闭服务器会取消未完成任务；重启核对进程身份，不假报成功。“任务完成”“可播放”“成片检查通过”是不同状态。

局域网示例中的 IP 应替换为实际服务器地址：

```bash
volleymole web --host 127.0.0.1 --host 192.168.1.50 --port 8787
```

服务面向可信网络内共享工作区，没有多用户登录与权限隔离。也可保持本机监听，通过 `ssh -L 8765:127.0.0.1:8765 user@server` 转发。

<a id="match"></a>

## 单视频与整场多局

```bash
# 单视频默认五佳；本例明确使用规则排名
volleymole run --video data/match.mp4 --ranker rules --template sumi --output runs/my-match
# 扫描日期，不运行模型
volleymole match --input-dir data/matches --list
# 按日期生成整场十佳球
volleymole match --input-dir data/matches --date 2026-09-29 \
  --ranker rules --template sumi --output runs/matches
```

`run` 默认五佳，`match` 默认十佳，使用 `--top-k 5` 或 `--top-k 10` 调整。

多局文件按 `年.月.日.局号.mp4` 命名，例如 `2026.9.29.1.mp4`、`2026.9.29.2.mp4`。递归扫描、按日期分组、按整数局号排序；重复日期与局号报错，缺失局号不补造。同日不同比赛应放入不同输入目录。

每局先分析，再合并全场候选排名，没有“每局必须入选几球”的配额。每段保留来源局与原始时间，直接从对应原片渲染。

默认输出 1080×1920、30 FPS、H.264 / AAC；`--quality` 可选 `720p`、`1080p`、`1440p`、`2160p`。完整回合路线不足指定数量的有效、不重叠回合时报错；事件路线允许不足数量输出。

<a id="api"></a>

## 规则、语义与事件模式

| 需求 | 参数 | 行为 |
| --- | --- | --- |
| 离线选球 | `--ranker rules` | 本地证据与规则评分 |
| 完整回合语义排序 | `--ranker auto --analysis-mode rallies` | 预筛后发关键帧，失败可规则兜底 |
| 竞技事件分析 | `--ranker auto --analysis-mode events --collection highlights` | 全场粗读、密集复核、程序评分 |
| 趣味榜或双榜 | `--ranker auto --collection bloopers` 或 `both` | 默认分析模式下启用事件路线 |

仅 `--ranker auto` 不启用全场事件理解；`rallies` 只支持精彩榜。规则排名配合默认回放策略不发 API 请求，显式要求 `--replay-review required` 时可能另行调用回放模型。

以 [llm_api.example.json](../llm_api.example.json) 为起点保存本地 `llm_api.json`。主流程读取 `llm` 节点的兼容服务地址、模型与密钥，也支持 `VOLLEYMOLE_API_KEY`、`VOLLEYMOLE_MODEL` 等环境变量及对应参数覆盖。密钥不放入命令行、文档或版本库。

主流程使用 OpenAI 兼容 Chat 接口，模型由配置决定。关键帧排序发送抽样图片；事件模式默认发送图片与同步音频，仅支持图片时显式使用 `--semantic-modality frames`。实际发送范围和请求记录应可核对。

事件预算默认每个源视频 1800 秒，至少 40% 留给复核，多局各有独立预算。它不包含全部本地等待、渲染与验证，也不是整个命令的硬终止时限。失败或不完整不能当作“没有精彩片段”，见[事件理解](自动化剪辑原理与流程.md#events)。

<a id="replay"></a>

## 每球慢回放

默认 2/3 倍速，`--replay-speed` 支持 0.5–1.0。

| 参数 | 结果 |
| --- | --- |
| `--replay-review auto` | 非 rules 排名且有配置时自动复核，无法确认可省略；规则排名默认不发请求，不保证每球慢放 |
| `--replay-review required` | 每球必须有合格复核记录，否则停止渲染 |
| `--replay-review off` | 不自动复核，使用有效旧记录或本地动作候选 |
| `--no-replays` | 关闭回放与自动复核，不能同时 `required` |

要求每球回放：

```bash
volleymole match --input-dir data/matches --date 2026-09-29 \
  --template sumi --replay-review required --output runs/matches-reviewed
```

需要已配置视觉模型，或与本次原片、剪辑单匹配的有效逐球复核记录。现有任务可只复核、重渲染和验收：

```bash
volleymole review-replays --run runs/my-match
python -m volleymole.media_worker render --run runs/my-match --style lively
volleymole verify --run runs/my-match --style lively
```

`required` 保证流程门槛执行，不保证模型事实判断永远准确，见[回放原理](自动化剪辑原理与流程.md#replay)。

<a id="outputs"></a>

## 文件位置、收录与迁移

| 位置 | 职责 |
| --- | --- |
| `data/` | 原片和用户素材；上传分别进入 `uploads/sources/`、`uploads/materials/` |
| `models/` | 模型权重，独立于视觉素材 |
| `templates/` | 内置、个人配置和定稿包 |
| `runs/` | 中间证据、日志、验证报告和缓存 |
| `outputs/published/` | 网页“我的成片”使用的独立成片包 |
| `outputs/venues/` | [场馆重建与漫游](#venues)的完整交付目录 |

任务常用文件：`match_manifest.json` 保存候选和来源，`edit_decision.json` 保存选段与排名，`replay_reviews.json` 保存逐球复核，`verification_lively.json` 和 `alignment_verification_lively.json` 保存技术验收。多局另有 `parts/set-0001/` 等目录及 `match_summary.json`；双榜分别写入 `collections/highlights/`、`collections/bloopers/`。

成片包固定包含 `video.mp4`、`poster.jpg`、`manifest.json`。描述文件保存标题、日期、榜单、属性、完整 SHA-256、名次摘要和验证状态，不复制源片路径、密钥或后台日志。三者齐全且描述有效才列入媒体库，完整复制该目录即可迁移。

网页成功剪辑后自动收录。CLI 任务可在网页任务报告点击“收录成片”，或运行：

```bash
python -m volleymole.web.films --workspace /path/to/VolleyMole \
  --run runs/my-match --title "周末联赛 · 十佳球"
```

收录只整理本地文件，不外部发布、不删除后台原件。已收录成片独立于 `runs/` 播放；重新分析、渲染仍需要原片和证据。任务输出不要直接指向 `outputs/published/`。

`verification=passed` 要求报告与当前成片哈希匹配；混音新文件不继承旧视频的验证状态。可播放不代表动作理解正确。完整字段以 [web/films.py](../src/volleymole/web/films.py) 为准。

<a id="venues"></a>

## 场馆重建与漫游

这是本地制作工作区的可选功能。公开发行包不含场馆影片、原片、工程或私人链接。

《馆内余温》是基于本地比赛素材重建的排球馆项目。打开工作台的 **场馆漫游**（`/#venues`），可播放 60 秒夜场正片和 22 秒日光长镜头《过廊入场》。两部影片都保留 3840 × 2160 横屏、24 帧每秒和立体声。也可以从 **媒体库 → 我的成片 → 影片详情** 回到场馆。

- **自由漫游** 支持在三维空间中行走、升降和换机位。浏览器需要支持 WebGL 2。实时模型取自夜场第 173 帧，细节和光照做了简化。
- **六站全景** 可在六幅固定视点的全景中环视，适合观察材质和反光。场馆页另有四组同机位日夜对照，支持拖动和键盘方向键。
- **制作档案** 可复制工作台所在电脑上的工程和资料路径。使用 Blender 4.5.5 LTS 打开 `馆内余温.blend`，另存到制作目录中继续编辑。制作记录 PDF、源包、工程与原片对照仅供本地查阅。

| 工作区相对路径 | 内容与用途 |
| --- | --- |
| `volleyball-hall/` | 排球馆三维重建工作区。包含 `src/` 生成脚本、`assets/` 自制素材、`study/` 勘测与迭代证据。保留在项目根目录，脚本据此定位同级的 `data/样例视频/` |
| `outputs/venues/after-practice/` | 完整交付目录。包含工程、两部影片、ProRes 母版、声音、剧照、离线展映、制作记录和 `SHA256SUMS`。搬迁时保持内部结构 |
| `outputs/published/<编号>/` | 每部影片独立的工作台播放包，按源 MP4 的 SHA-256 前 24 位编号 |
| `runs/venues/after-practice/` | 生产日志、阶段展映和接入记录。只保留后台资料 |

场馆脚本直接使用上表的交付目录和运行目录。目录名按场馆用途命名，作品名《馆内余温》用于展映和交付。备份制作现场时要同时保留上表中的制作、交付、运行目录及原始输入。若只在另一台机器上看片和漫游，复制完整交付目录到同一相对位置，再执行收录即可。单独复制 `outputs/published/` 也能播放影片。

在激活 Python 环境后，从工作区根目录执行以下命令。三个命令均支持 `--workspace`。

```bash
python -m volleymole.venues list     # 查看场馆入口、档案和已收录影片
python -m volleymole.venues verify   # 核对交付清单、缺失文件、额外文件和 SHA-256
python -m volleymole.venues publish  # 校验、完整解码并收录两部影片到本地媒体库
```

收录复用[成片打包流程](../src/volleymole/web/films.py)，以流复制方式重新封装 MP4，并从影片生成封面。重复收录相同文件会复用已有编号。场馆影片使用 `collection=venue`，不参与回合排名。校验未通过时先核对交付目录及备份，保留原始清单。

[场馆模块](../src/volleymole/venues.py)随源码分发。场馆资产按工作区单独管理，未安装任何场馆交付包时导航会隐藏。网页只提供已收录影片、剧照预览、独立浏览页和已校验的片头与转场素材。不要把制作目录、局域网分享凭据、原始比赛录像放入公开源码或静态文件目录。

<a id="broadcast"></a>

## 场馆片头与转场

公开发布的 [Side Out 剪辑包](side-out.md) 支持剪辑与拼接。以下选片页、试听代理、分轨下载和工程文件依赖完整场馆制作目录，常规安装不含这些内容。

剪新比赛时可直接在 **创建剪辑 → 选择成片风格** 选 **Side Out · 场馆 4K**。CLI 使用 `--template side-out`。模板会在生成时间线时加入片头、动态排名和转场配乐。详见[场馆模板与离线包](模板与配音.md#side-out)。已有成片可使用本节下方的专业工具单独处理。

场馆动态包装《Side Out》是可选的本地交付包。完整保留 `outputs/venues/broadcast/`，从 **场馆漫游 → 片头与转场** 进入，也可以直接打开该目录里的 `index.html`。选片页可逐帧查看，切换 720p 和 4K，比较四首常规曲、四首《五大囧》专属喜剧短曲与场馆声。下载按钮提供对应的 4K 版本。横版合辑用 28 秒展示局部剪辑，竖版合辑把六个场景剪成连续的 16 秒。片头、转场和排名卡都可以单独下载横版或竖版。音乐剪辑包各有 40 条 MP4 和 35 条 WAV，场馆声版有 24 条 MP4 和 18 条 WAV。还可在合辑下方选择 **全部 WAV** 下载 134 条分轨与混音。离线包内的文件名为 `audio/album.zip`。

| 需要的素材 | 使用方法 |
| --- | --- |
| 每期常用片头 | 在 `portrait/` 或 `landscape/` 取 `rush.mp4`。夜间一镜穿场，4 秒。长版 `flight.mp4` 跟球过网到落地，8 秒 |
| 栏目片头 | 《十佳球》用 `top10`，可搭配「决胜」。《五大囧》用 `fun5`，默认「踩空半拍」。同为四秒夜场，两套文字有独立的入场次序、回弹和扫光。切换三款四秒片头时会保留当前帧 |
| 一秒转场 | `spin` 迎面来球、`tape` 沿网飞掠、`line` 贴线冲刺、`dive` 高空俯冲。MP4 可直接插入。要覆盖原有切点，取 `overlays/` 中同名 ProRes 4444，把第 15 与 16 帧之间对准切点，使用直接透明通道 |
| 三秒排名卡 | `cards/` 的底片已有所选声音。30 帧/秒时间线上共 90 帧，第 13 至 78 帧留给名次和标题 |
| 单独套用片名 | `titles/` 的透明片名带所选配乐。放在比赛画面上方，或与无字幕母版对齐首帧。栏目片名都用 `rush` 底片。场馆声版的透明片名静音，另取 `scores/court/audio/mix/` 中的 WAV |
| 再剪辑 | `masters/` 的 ProRes 422 HQ 去掉片名和转场图形，保留场馆音效及球面印字。`open-gate/` 用于二次构图。`audio/` 提供 48 kHz、24 位的混音、配乐与音效 |

### 选择声音

选择 **连听五版** 即可用同一镜头比较五种声音。离线包内的文件名为 `examples/audition.mp4`。选片页可以随时换曲，击球、落地、出字的时刻保持一致。

| 声音 | 建议用途 | 命令行选项 |
| --- | --- | --- |
| 强攻 · 120 BPM | 电子铜管与重拍，常规开场 | `pulse` |
| 跳步 · 90 BPM | 电钢琴与切分贝斯，轻松回合 | `pocket` |
| 决胜 · 150 BPM | 弦乐、圆号和大鼓，决赛与关键球 | `decider` |
| 快攻 · 180 BPM | 电吉他与架子鼓，短促快切 | `surge` |
| 场馆声 | 保留脚步、击球和场馆回响，便于另配解说 | `court` |

《五大囧》有独立的[五版连听](http://127.0.0.1:8765/venue/broadcast/examples/fun5-audition.mp4)，离线包内的文件名为 `examples/fun5-audition.mp4`。`--intro fun5` 搭配 `--score pulse` 选择《踩空半拍》，`pocket` 为《反手一滑》，`decider` 为《小题大奏》，`surge` 为《摇滚急刹》。`court` 单听场馆声。四套的 `audio/mix/fun5.wav` 和 `audio/music/fun5.wav` 用于片头，动效取 `audio/effects/rush.wav`。比赛球沿用场馆的 MIKASA 印刷，片名沿用 VolleyMole 原标。

`--score` 选择片头配乐。排名卡的 `--card-score` 可用表内任一种声音，也可用 `follow` 跟随片头的配乐组，或用 `rotate` 依次轮换四首配乐。《五大囧》的跟随和轮换会选用喜剧版，显式指定曲目代号可改用常规版。场馆声搭配跟随时保留现场声，搭配轮换时从该组第一首开始。选片页的转场也可在通用版和[五大囧版](http://127.0.0.1:8765/static/broadcast.html#portrait/line/pulse/fun5)之间切换。转场机位和音乐可分别轮换。默认的 `rush`、`pulse` 和 `follow` 适合直接开场。

### 用工作台另存场馆版

在选片页点 **将片头用于成片**，或进入 **专业工具 → 场馆片头与转场**。选择原始 MP4 和片头。若要替换排名卡，请选未改名的原始导出文件和同次剪辑的 `render_report_lively.json`。输出留空时会自动在 `runs/broadcast/` 下建立新目录。运行后可在任务中心查看进度，通过校验的副本会收录到“我的成片”。也可以从已有成片的详情页选择 **加入场馆片头**。

默认的 **适配比赛响度** 在导出时先跳过将要替换的旧排名卡，测量比赛节目响度。新排名卡向比赛响度靠拢，片头可高出 1 LU。每段只做衰减，最多 6 dB。遇到无声原片或剩余声音不足 0.4 秒，保留原混音。命令行设置为 `--mix-level match-game`。也可选 `as-mixed` 保留原混音，或 `lower-6` 把新片段统一降低 6 dB。三种设置均保留回合的原有音量，逐段调整写入输出报告的 `loudness` 字段。

### 用命令行另存场馆版

从工作区根目录运行以下命令。例子中的输入路径请换成对应成片和它的原始报告。仅需片头时省略 `--report`，只替换排名卡时加 `--intro none`。保留原剪辑和报告，以便日后直接换用另一种片头。

```bash
python -m volleymole broadcast verify
python -m volleymole broadcast assemble --movie outputs/match.mp4 \
  --report outputs/highlights/render_report_lively.json \
  --intro top10 --score decider --transition cycle --card-score rotate --mix-level match-game \
  --out outputs/match-side-out.mp4
```

[接入工具](../src/volleymole/broadcast_edit.py)接受恒定 30 帧/秒的 9∶16 或 16∶9 SDR MP4，最高支持 4K。`cycle` 依次轮换四款排名卡，也可以固定为上表中的单个英文名。工具核查成片名称、帧数、回合次序和 90 帧排名卡区间，再按报告中的名次和标题逐字制作进场动画与扫光。回合、回放和预告保留原帧数。片头和排名卡区间使用新混音，其余区间沿用成片的第一条音轨。若有配音落在原排名卡内，请在换卡后再混入。

导出按原片分辨率编码为 BT.709 SDR，未标注色彩的输入默认按 BT.709 处理。新混音在切点内侧用 3 毫秒衔接比赛原声。输出包括 MP4 和 `.broadcast.json` 时间线记录。已存在的文件不会被覆盖。默认剪辑流程保持不变。场馆长片的交付包和这套包装可以独立迁移，各自有独立的校验清单。

交付包的 `project/` 下有三个独立的 Blender 工程。用 `side-out.blend` 修改球馆与机位，`lettering.blend` 修改通用片名，`series.blend` 修改栏目片名。要改字或改灯，请先另存副本，再按 `project/source.zip` 中的制作说明输出透明图层并合成。离线选片页下方的 **制作与迭代记录** 包含球面印刷、机位、配乐和文字动画的调整记录。

<a id="cache"></a>

## 缓存、恢复与更换模板

相同命令重跑时，仅输入、参数、代码和产物校验一致的成功阶段会复用，失败阶段重试。同源五佳／十佳共享分析证据，默认缓存在 `runs/.analysis-cache/`。

```bash
# 使用原输入、原输出目录，仅更换呈现
volleymole run --video data/match.mp4 --ranker rules \
  --template aurora --output runs/my-match --rerun-from render
```

`--stop-after manifest|rank|replay|render` 分阶段处理。`--rerun-from rank|render|verify` 指定重做起点，仍检查依赖是否匹配；`--no-analysis-cache` 强制新鲜分析，`--analysis-cache-dir` 改缓存位置。

更换字体、配色通常只需重渲染；更换原片、模型、排名或复核参数会影响对应阶段。不能把缓存复用时间当作新鲜推理耗时。

<a id="troubleshooting"></a>

## 常见问题

| 问题 | 检查方式 |
| --- | --- |
| 缺字或素材缺失 | `assets verify`；若单独缺少水墨字体，可运行 `assets fetch-sumi-font`，部署后重渲染 |
| 模型下载失败 | 检查来源连通性，或 `import-file` 导入匹配权重 |
| 没选够十球 | 查候选排除原因，不重复片段凑数 |
| API 失败仍出了视频 | 完整回合路线可能规则兜底，查 `ranking_log.json` |
| 回放未全覆盖 | `auto` 允许省略，全覆盖需 `required` 与逐球通过记录 |
| 模板改动没影响旧片 | 对原任务重渲染与验收，旧导出文件不会自动变化 |
| GPU 不平均或编码没用 GPU | 多卡按模型分工，编码仍使用 CPU `libx264` |

完整参数以 `volleymole <命令> --help` 为准。精彩度、真实动作和梗时机的判断仍需实际观看，技术验收不能替代内容检查。
