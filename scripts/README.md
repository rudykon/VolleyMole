# 脚本说明

从仓库根目录执行；除 `check_release.py` 外，通常使用项目 `.venv/bin/python`。

水墨模板的“毛笔字标题、国风辅助字体、激情幽默解说”已进入生产代码，后续剪辑统一使用 `--template sumi` 和 `volleymole narrate prepare/validate/synthesize/render/run`，无需复用某一场比赛的临时配音脚本。字体安装入口为 `volleymole assets fetch-sumi-font`，详细步骤见[模板与配音](../docs/模板与配音.md#sumi-editorial)。

| 脚本 | 用途与前提 |
| --- | --- |
| `install_sound_model.py` | 下载并校验 PANNs 作者权重，导出原版现场反应检测 `crowd-reaction-panns-cnn14-decisionlevelmax`；重训包使用 `crowd-reaction-panns-cnn14-context` |
| `prepare_public_audio.py` / `evaluate_sound_events.py` | 采集完整 ESC-50 原音频与标签，自动评测笑声和掌声片段分类 |
| `prepare_sound_calibration.py` | 用 FSD50K 原 dev/train 标签固定抽样，排除 ESC-50 源 ID；供独立阈值校准 |
| `calibrate_sound_thresholds.py` | 仅用固定开发集原标签选择候选发现阈值，输出与模型哈希绑定的侧文件；可复用 ESC-50 预测作非盲后续检查 |
| `verify_sound_model_reference.py` | 在隔离的参考依赖环境与作者原实现做数值一致性比较 |
| `acquire_volleyball_benchmark.py` | 采集 VNL-STES 原标签与连续帧，生成原 train/val/test 隔离目录和封存清单 |
| `evaluate_volleyball_actions.py` | 使用配置的视觉 API 对原测试动作做时间匹配评测，答案不进入请求；报告不完整请求 |
| `compare_action_understanding.py` | 在原 val 比较视觉理解方法；test 强制冻结配置和代码指纹，失败请求保留漏检 |
| `train_action_spotter.py` | 在冻结的 ResNet-18 特征上训练双层 BiGRU 定位动作时间点；评测时按权重哈希记录模型 ID |
| `evaluate_existing_action_detector.py` | 从所选模型目录提取逐帧动作框，支持四模型的球场感知分支与旧版 YOLOv8n，记录模型 ID 及哈希 |
| `export_action_evidence.py` | 流式导出与源 SHA 和真实 PTS 绑定的 25 FPS 动作候选；预算截止输出 partial |
| `package_consolidated_models.py` | 将两个多任务视觉权重以及经校验的 PANNs 和 Whisper 组装到本地四模型目录 |
| `with_legacy_models.py` | 已整理的工作区复跑历史实验时，在原命令前加 `python scripts/with_legacy_models.py`，临时复制原版文件。脚本退出时回收本次未改动的副本，遇到已有路径会停止 |
| `check_workspace_paths.py` | 检查整个项目中的软链接，包括隐藏目录。新建 Linux 环境后可加 `--prepare-venv .venv` 将解释器入口转为普通文件 |
| `evaluate_model_consolidation.py` | 核对四模型的实际权重、八项任务的配对成绩、逐类退化与跨比赛重放 |
| `run_consolidated_models.py` | 使用四模型单独运行视频分析、场边声音检测或中文解说转写 |
| `blooper_benchmark.py` | 生成匿名原速素材、空表与离线 HTML，导入独立真人评分并计算前五质量和一致性；不自动标注 |
| `prepare_blooper_review.py` / `build_blooper_review_report.py` | 为已有声音候选生成原声上下文与PTS时间帧，打包已有模型复核记录和可播放报告 |
| `review_local_blooper_api.py` / `transcribe_blooper_context.py` | 对已授权上传的本地候选进行有限视觉复核与音频转写；声音关联保留未知，转写不是笑声真值 |
| `prepare_svhighlights.py` / `evaluate_svhighlights.py` | 采集 40 场排球原集锦对齐标签，评测严格时间对齐的预测；提供原音量基线 |
| `evaluate_events.py` | 在有对应既有人工评分及运行记录时，按比赛评估候选、前五、解释、剪辑及耗时；动作标签不能替代主观评分 |
| `probe_event_models.py` | 对已授权上传的同一原片区间测试粗读/复核，使用与生产相同的严格事件 JSON Schema；支持显式推理强度，保留空响应、失败及结构化降级记录 |
| `replay_event_failures.py` | 使用生产 `frame_anchors_v3` 流程重放既有失败任务；固定 `glm-5.3-flash`、新目录和有限重试，保留失败与耗时；上传前须明确授权 |
| `build_asset_bundle.py` | 将本地视觉素材打包为固定版本 ZIP，并生成大小、逐文件 SHA-256 和 Release 附件；不打包模型或录像 |
| `check_release.py` | 仅使用 Python 标准库；检查待发布文件，支持 `--history` |
| `preview_art_themes.py` | 无需 GPU、模型或 API，检查透明素材并导出实际标题卡、角标及 HTML 图集 |
| `preview_title_templates.py` | 十二套中英标题与五套插画组合预览；无需 GPU、模型或 API |
| `freeze_side_out_template.py` / `side_out_frozen.py` | 从本地第二版场馆素材封存剪辑包，校验并复现样片。下载剪辑包后可以直接用包内入口 |
| `freeze_sumi_template.py` | 将确认版水墨模板连同源码、字体、素材和预览封存到 `templates/bundles/`，拒绝覆盖已有版本 |
| `sumi_frozen.py` | 复制进定稿包的入口，校验文件、复现预览并使用封存模板剪辑 |
| `preview_transitions.py` | 五套动画转场视频预览、编码校验与透明 ProRes 4444 导出；需要 FFmpeg，无需 GPU 或 API |
| `preview_design_suites.py` | 五套 Studio v2 与两套 3D 设计的动画、角标、总览图与图集；`--language en/zh/both` 选择语言，默认 1080p；支持单视频及多局参考运行，`--refresh-web-previews` 同步应用预览 |
| `preview_sumi_scenes.py` | 墨间回合八幕分镜、1080p 单幕动画与 29 秒样片；可接入已有比赛作为回放窗口，`--stills-only` 导出 PNG/PDF |
| `prepare_title_fonts.py` | 开发用字体集合 SC 字面提取，需要 FontTools；正常运行无需执行 |
| `benchmark_optimizations.py` | 顺序比较四种推理配置；需要四卡 CUDA、模型与录像 |
| `benchmark_render.py` | 同一剪辑单的串行/并行渲染对照；需要完整参考运行目录 |
| `compare_optimized_run.py` | 比较两次运行的检测、回合、预览和成片 |
| `compare_gpu_runs.py` | 四卡与已有分析结果对照；需要本地运行产物 |
| `compare_integration_runs.py` | 整合前后结果对照；需要本地基线 |
| `verify_installed_package.py` | 在隔离的已安装 wheel 环境验证真实推理；需要模型与素材 |
| `verify_real_resume.py` | 检查真实运行的断点恢复；需要已有运行目录 |
| `report_dependency_licenses.py` | 汇总当前安装依赖的许可元数据 |


性能复现命令及结果见 [性能优化与验证](../docs/开发与验证.md#performance)。所有新的基准实验应使用独立输出目录。

## 失败任务重放

`replay_event_failures.py` 读取已有单局目录中的 `event_timeline.json`、`match_manifest.json`、`audio_events.json`；复核任务还需要该局 `analytics/detections.jsonl`，存在球轨迹时按生产关联规则读取。优先恢复记录中的原任务；缺少请求记录时，按原 24 秒/4 秒重叠恢复粗读窗口，或按本地回合边界恢复复核上下文。此回退适用于本次采用默认粗读窗口且原清单未修改的三天重跑；其他历史运行若使用自定义窗口或修改过回合清单，不能据此声称恢复了相同上下文，应先取得原任务记录。它不重新运行整套本地推理，也不重新渲染三天成片。

仅在明确批准向 `llm_api.json` 当前服务上传该录像的抽样画面及本地证据摘要后运行；脚本固定 `glm-5.3-flash`、`frames` 模式，不上传原视频文件或 WAV。密钥只从配置读取，不放在命令行或报告中。示例中的任务 ID 应替换为相应单局失败记录中的 ID：

```bash
.venv/bin/python scripts/replay_event_failures.py \
  --run runs/my-match/parts/set-0001 \
  --jobs coarse_00013 rally_0013 \
  --model glm-5.3-flash --reasoning-effort low \
  --width 224 --max-tokens 4096 --timeout 240 --retries 1 \
  --concurrency 2 --output runs/event-failure-replay-new
```

输出目录必须完全不存在，连空目录也不复用。新的语义缓存与旧响应隔离；`summary.json` 和逐任务 JSON 记录模型、源身份、代码指纹、上下文、帧采样配置、耗时、实际尝试次数、重试历史和安全分类的失败信息。成功缓存保留原始 wire 锚点、转换后的 canonical 事件和时间推导规则。失败不是合法空事件，失败任务的事件数量为未知；`completed` 只说明选定任务均通过协议与业务校验，不代表识别准确或三天完整验收通过。CLI 仅在 `completed` 时退出 0；`completed_with_failures` 等未通过状态退出 1，不能只看脚本生成了报告就记为成功。

在上述原任务恢复前提下，重放范围是**相同源视频和上下文，不是字节相同的请求**：粗读使用保存的全源声音事件及全局 ID，历史粗读使用块内列表和局部 ID；提示词和协议修复也会改变请求。报告在 `replay_scope` 显式记录此差别：仅当全部任务来自原请求记录时，`same_source_and_context=true`，否则为 `null`（未知），每个任务的 `context_origin` 标记原记录、默认 24/4 重建或清单回合重建。计时覆盖此次证据准备和请求，不可与三天端到端耗时直接比较。重试共用任务截止时间，连接/分段读取超时不构成对 DNS 或所有底层连接阶段的硬中断保证。

## 四模型研究脚本

下列工具供已有训练产物的研究环境使用。安装应用、下载原版模型和剪辑比赛均不需要运行这些脚本。脚本的默认目录保留原实验布局，训练数据、特征缓存和验收报告需要自行准备。先查看各脚本的参数及输入清单。

| 阶段 | 脚本 |
| --- | --- |
| 球场感知 | `train_court_perception.py`、`train_court_experts.py`、`evaluate_court_perception.py` |
| 按类别选择模型 | `build_class_routed_court.py`、`build_routed_court_perception.py`、`calibrate_court_gate.py` |
| 时序特征与融合 | `extract_court_temporal_features.py`、`fit_court_temporal_head.py`、`calibrate_court_temporal_fusion.py` |
| 回合及触球定位 | `train_rally_sequence.py`、`train_rally_contact_head.py`、`calibrate_rally_sequence.py` |
| 共享特征与一致性 | `build_rally_experts.py`、`verify_rally_experts.py` |

[四模型对照结果](../docs/README.md#四模型的功能分工)区分了最终采用的模型与实验分支。若使用中文转写，还需要系统能加载 OpenCC 共享库和 `t2s.json` 词典。
