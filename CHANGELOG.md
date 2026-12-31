# 更新记录

## [v0.5.0](https://github.com/rudykon/VolleyMole/releases/tag/v0.5.0) · 2026-12-31

### 年度混剪《不落》

- 新增 [年度工程](docs/annual.md) 和网页工具。用 `annual init` 从预选片段建表，或用 `annual picks` 校验已有任务及原片并按剪辑单截取入选回合。支持单场、多局和趣味榜。
- 按九章顺序组织横屏短片，空章可省略。章名、问答和短字幕可编辑。定格与往返只作用于手动标记的时刻。
- 保留现场声，支持本地配乐自动压低和片尾淡出。导出 720p、1080p 或 2160p 后完整解码，记录帧数、响度、真峰值与 SHA-256，生成复核图。
- `annual card` 根据人物照片和封面坐标生成白底对应图。`annual demo` 在本地生成无声球场动画与可编辑工程。
- 沿用八套比赛模板、assets-v3 和可选的 Side Out v2.1.0。年度示例不含比赛录像、球员照片或第三方音乐。

## [v0.4.0](https://github.com/rudykon/VolleyMole/releases/tag/v0.4.0) · 2026-12-31

### 剪辑与模型

- 精彩榜对扣球和长回合按证据加分，保留基础分、偏好调整和排除原因。五大囧排除发球失误。
- 新增按模型 ID 查询与校验、旧目录兼容，以及合并四模型的推理、训练和对照工具。新安装仍可下载原版核心模型。重训权重由使用者自行提供。
- 与上次正式版相比，已移除球衣号码 OCR 与按号码筛选。此前依赖这些参数的脚本需要调整。

### 画面与声音

- 新增晴空木场、潮玩波普和 Side Out，共八套预设。前两套使用 24 个动画场景、36 组角色骨架。
- 水墨使用毛笔标题和楷体辅助字。水墨与 Side Out 可生成解说草稿，支持 Vivian 场边节奏和原版语速。语音合成需另装本地 TTS。
- 场馆剪辑包支持十佳球、五大囧、四款动态排名转场和独立成片拼接。网页按已安装内容展示剪辑功能与完整场馆库。

### 升级

1. 在项目根目录运行 `uv sync --locked` 并激活虚拟环境。
2. 若 `VOLLEYMOLE_ASSETS` 指向旧版，先取消或更新该设置。运行 `volleymole assets fetch` 和 `volleymole assets verify` 安装 [assets-v3](https://github.com/rudykon/VolleyMole/releases/tag/assets-v3)。素材包已含水墨标题字体。
3. 运行 `volleymole models list` 和 `volleymole models verify` 核对所选模型。首次使用原版可运行 `volleymole models --directory models fetch`。
4. 按需安装 [Side Out v2.1.0](docs/side-out.md)。离线包已同步当前解说预设，保留原第二版镜头与混音。

## [v0.3.0](https://github.com/rudykon/VolleyMole/releases/tag/v0.3.0) · 2026-09-30

统一命令行与网页的模板库，发布水墨定稿、楷体排版和 assets-v2。
