# Side Out · 场馆 4K

项目模板 `side-out` 复用第二版场馆渲染、VolleyMole 标志、原有 MIKASA 球面和栏目字动画。默认导出 2160 × 3840、30 fps、H.264 与 48 kHz 双声道 AAC。比赛细节受原片分辨率和竖屏取景范围限制。

## 安装剪辑包

下载 [Side Out v2.1.0](https://github.com/rudykon/VolleyMole/releases/tag/side-out-v2.1.0) 的 ZIP 和同页的 `SHA256SUMS`，放在同一目录。以下示例从项目根目录执行，假设附件已放到 `templates/bundles/`。首次安装请使用空的解压目录。

```bash
(cd templates/bundles && grep '  side-out-v2.1.0.zip$' SHA256SUMS | sha256sum --check - &&
 unzip -n side-out-v2.1.0.zip)
BUNDLE=templates/bundles/side-out-v2.1.0
python3 "$BUNDLE/side_out.py" --verify
```

在 CLI 中使用 `export VOLLEYMOLE_SIDE_OUT_ROOT="$PWD/$BUNDLE/media"` 可以直接读取包里的素材。网页和命令行共用场馆目录时，请在验证通过后将素材复制到工作区，再重启网页服务。已有场馆目录会保留。

```bash
mkdir -p outputs/venues
if [ ! -e outputs/venues/broadcast ] && [ ! -L outputs/venues/broadcast ]; then
  cp -R "$BUNDLE/media/outputs/venues/broadcast" outputs/venues/
fi
```

剪辑包支持模板、排名卡和独立拼接。选片页的代理视频、透明图层、独立分轨、场馆漫游与制作工程仅在配有完整制作素材的工作区提供。完整交付目录使用 `volleymole broadcast verify` 校验，剪辑包使用上述 `--verify`。内置模板的解说预设从 v2.1.0 起同步收录，已有 v2.0.0 归档保持原样。

## 在项目中使用

打开[本机模板页](http://127.0.0.1:8765/#templates/side-out)，点 **用此模板创建剪辑**。也可从 **创建剪辑 → 选择成片风格** 选择 **Side Out · 场馆 4K**。在展开的场馆选项中决定片头、排名卡、音乐和慢放转场。若要固定一套新选择，请在成片模板页改名后保存。

`templates/builtin/side-out.json` 保存可复用参数。项目版从 `outputs/venues/broadcast/` 读取素材，校验第二版清单和本次用到的文件。JSON 里没有录像、日期、路径或密钥。复制配置时请一起保留场馆交付目录，或使用下面的离线定稿包。

```bash
# 查看配置
volleymole templates show side-out

# 单段录像，竞技十佳，本地规则选球
volleymole run --template side-out --video data/match.mp4 --top-k 10 --ranker rules --output runs/venue-top10

# 同日多局，竞技十佳与五大囧。双榜依赖项目的事件理解服务
volleymole match --template side-out --input-dir data/sets --top-k 10 --collection both --ranker auto --analysis-mode events --output runs/venue-both

# 只做五大囧，换喜剧曲目，选择回放前的短转场
volleymole run --template side-out --video data/match.mp4 --collection bloopers --ranker auto --analysis-mode events --venue-score pocket --venue-replay cycle --output runs/venue-fun
```

## 模板规则

- 实际入选十球时播放 **十佳球**，趣味榜满五段时播放 **五大囧**。其他数量使用通用 **排球集锦**。片头替换原快切，每次只出现一个片头。
- 排名按倒序播放，每球前放一张 3 秒动态标题卡，完整文字保持 2 秒。中文标题沿用当次剪辑单。比赛回合保持完整。启用回放时默认半速，只回放符合动作复核规则的片段。
- 竞技榜默认以《决胜》开场，趣味榜默认以《踩空半拍》开场。排名卡从片头选曲开始轮换，趣味榜保留喜剧编曲。比赛时保留现场收音。短梗音效默认关闭。内置模板在成片验收后生成解说草稿，默认用 Vivian 快节奏女声。核对文案后另行合成和混音，详见[选择解说音色与节奏](模板与配音.md#选择解说音色与节奏)。
- `run` 默认选五球，`match` 默认选十球。趣味榜最多五段。模板不改变项目的选球模式。更换模板会重新渲染，已有分析结果依项目缓存规则复用。

| 选项 | 默认 | 可选值与作用 |
| --- | --- | --- |
| `--venue-intro` | `auto` | `rush` 4 秒通用，`flight` 8 秒追球，`top10` 和 `fun5` 为 4 秒栏目版。双榜使用自动或通用片头 |
| `--venue-transition` | `cycle` | 轮换四款镜头，或用 `spin` 迎面来球、`tape` 沿网飞掠、`line` 贴线冲刺、`dive` 高空俯冲 |
| `--venue-score` | `auto` | 可指定下表曲目。`court` 让片头、排名卡和短转场只保留场馆声 |
| `--venue-card-score` | `rotate` | `follow` 跟随片头，或固定指定曲目、场馆声 |
| `--venue-mix` | `match-game` | 根据所有正常速度回合的响度衰减包装声，最多降 6 dB。`as-mixed` 保留原混音，`lower-6` 固定降 6 dB |
| `--venue-replay` | `none` | 直接进入回放。`cycle` 或指定镜头可在每段实际回放前增加 1 秒短转场 |
| `--quality` | `2160p` | 可临时选用 `720p`、`1080p`、`1440p` 试剪 |

| 配乐键 | 竞技版 | 喜剧版 |
| --- | --- | --- |
| `pulse` | 强攻 | 踩空半拍 |
| `pocket` | 跳步 | 反手一滑 |
| `decider` | 决胜 | 小题大奏 |
| `surge` | 快攻 | 摇滚急刹 |

`flight` 使用配套的 8 秒常规编曲，趣味榜的排名卡仍使用喜剧编曲。选择 `court` 时各段保留环境声。工作区内的 `render_report_lively.json` 记录逐段镜头、音轨、增益、帧号和入选标题。

## 离线定稿包

本机归档目录为 `templates/bundles/side-out-v2.1.0/`。`preview.mp4` 是 20 秒竖屏试看片，涵盖两个栏目和四款排名转场。示例文字没有绑定比赛。旁边的 ZIP 用于迁移，解压后进入包目录。用 `python side_out.py --verify` 核对包内文件。校验只需标准库。剪辑和生成试看片需项目的 Python 3.12 依赖及 FFmpeg、FFprobe。分析比赛还需模型，趣味榜依赖事件理解服务。

```bash
# 在包外的工作目录运行，按本机情况设置解压目录
BUNDLE=templates/bundles/side-out-v2.1.0
python "$BUNDLE/side_out.py" --verify
python "$BUNDLE/side_out.py" demo runs/demo-4k.mp4 --quality 2160p
python "$BUNDLE/side_out.py" run --video data/match.mp4 --top-k 10 --ranker rules --output runs/frozen-top10
python "$BUNDLE/side_out.py" assemble --movie data/edited.mp4 --intro top10 --score decider --out runs/edited-open.mp4
```

定稿包保留 24 段 4K 视频、86 条混音 WAV、字体及许可、项目标志、剪辑源码、配置和 SHA-256 清单。它没有比赛录像、账号、模型权重或 Blender 制作工程。`template.json` 对应内置参数。`media/outputs/venues/broadcast/SHA256SUMS` 保留第二版来源清单。实际收录范围和校验值见包内 `manifest.json`。

`assemble` 处理已有的横屏或竖屏 SDR MP4，要求每秒 30 帧，保持输入尺寸。也可以配合旧版 `render_report_lively.json` 替换原有排名卡。已由场馆模板生成的成片无需再加片头。
