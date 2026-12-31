# 统一模板库

所有模板固定保存在这个目录。命令行与网页的读取、导入和保存遵循同一套规则。

```text
templates/
├── builtin/     八套内置模板
├── custom/      个人模板、网页保存的模板
└── bundles/     已确认的完整定稿包与校验记录
```

## 内置模板

| 名称 | 配置 |
| --- | --- |
| 赤线竞技 | [matchday.json](builtin/matchday.json) |
| 纸上球场 | [atelier.json](builtin/atelier.json) |
| 水墨 · 墨间回合 | [sumi.json](builtin/sumi.json) |
| 极光棱镜 | [aurora.json](builtin/aurora.json) |
| 胶片纪事 | [archive.json](builtin/archive.json) |
| 晴空木场 | [sunlit.json](builtin/sunlit.json) |
| 潮玩波普 | [kinetic.json](builtin/kinetic.json) |
| Side Out · 场馆 4K | [side-out.json](builtin/side-out.json) |

内置配置以 `builtin/` 为唯一源码位置。`custom/` 存放导入与网页保存的个人 JSON，通过名称选择即可使用。

前五套内置模板使用 Studio v2 排版与动效系统，详见[五套完整设计](../docs/模板与配音.md#design-suites)。晴空木场和潮玩波普使用 3D 球场。场馆 4K 使用本机的第二版 Side Out 实景还原素材。

在[本机模板页](http://127.0.0.1:8765/#templates/side-out)选择 **用此模板创建剪辑**，或用 `--template side-out`。默认 2160 × 3840，每秒 30 帧。模板没有绑定日期、原片或入选数量。十佳球和五大囧使用独立的栏目标题与编曲，其他数量使用通用片头。[设置与复用说明](../docs/模板与配音.md#side-out)

当前 `sumi` 固定三项规范：大主标题用毛笔字，副题及所有辅助文字用楷体等国风字体，解说采用有起伏、有感染力、善意幽默的表达。`typography.profile=sumi_brush_kai` 关联统一字体角色，`narration` 保存音色、情绪风格与混音默认值。成片验收后自动准备逐句文案草稿，核对后通过 `volleymole narrate` 本地合成并输出解说版。配置导出、导入和网页另存都会保留这些设置，详见[水墨字体与激情幽默解说](../docs/模板与配音.md#sumi-editorial)。

## 已确认的定稿包

[Side Out v2.1.0](https://github.com/rudykon/VolleyMole/releases/tag/side-out-v2.1.0) 的建议解压位置为 `bundles/side-out-v2.1.0/`。打开包内的 `preview.mp4` 查看 20 秒竖屏样片。剪辑包包含 24 个镜头、86 条混音、解说配置、字体和校验入口。安装与迁移见 [场馆模板指南](../docs/side-out.md)。

水墨 v2.0.0（2026-09-30）保存在 `bundles/sumi-v2.0.0/`，同目录的 `.zip` 为完整备份，`.sha256`、`.validation.json`、`.tests.log` 为校验与验证记录。包内 `preview.png` 是确认版预览；详细用法见[水墨模板定稿](../docs/模板与配音.md#sumi)。

```bash
# 在项目根目录校验
.venv/bin/python templates/bundles/sumi-v2.0.0/sumi.py --verify
```

内置配置和本文随源码保存，个人模板保留在本机，公开定稿包通过 Releases 独立分发。完整目录规则、独立安装与迁移说明见[模板目录](../docs/模板与配音.md#template-library)。
