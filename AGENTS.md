# 项目规则：cinekit ×《钟形之外》

本仓库包含两部分：`cinekit/` 是纯 Python 数学动画引擎；`episodes/` 存放频道《钟形之外》（BeyondTheBell）的各集工程。

## 目录约定

- 每一集都放在 `episodes/` 下，一集一个子目录，命名为 `SxxEyy_英文简名`，例如 `episodes/S1E03_central_limit_theorem/`。不要在仓库根目录新建单集目录。
- 该集的分镜、脚本、`work/` 中间产物、正式成片和 `DESCRIPTION.md` 都放在这个子目录里。
- 新建一集后，在 [episodes/README.md](episodes/README.md) 的索引表里补一行。
- 脚本里需要仓库根目录时，用 `Path(__file__).resolve().parents[2]`；引用其他集的素材时，用同级目录名，例如 `HERE.parent / "S1E01_law_of_large_numbers" / "assets"`。
- 新建一集时优先复用 `cinekit.episode` 的公共舞台原语（`aa_overlay`、`draw_axis`、`draw_dashed_line`、`draw_arrow_hi`、`load_archival_portrait`、`paste_portrait`、`render_scene_frame`）、旁白入口 `run_audio_cli` 和出片/审片入口 `EpisodeSpec` + `run_episode_cli`，不再从上一集复制整套样板代码。

## 动手前先读

- 频道定位、四季 27 集选题与单集制作 SOP 都在 [CHANNEL_ROADMAP.md](CHANNEL_ROADMAP.md)。做新一集、改选题或准备发布前，先读其中第三、四、五节。
- 当前这一集的画面、旁白和出处以该集目录下的 `STORYBOARD.md` 为准。

## 一集算“完成”的标准

以下三项全部满足，才能说这一集做完、可以发布：

1. 成片通过 `ck.run_hard_audit()` 硬质检，独立审片达到加权 ≥ 8.8 分，且 0 critical / 0 major。
2. 导出 AAC 单轨正式发布版。
3. **在该集目录下写好 `DESCRIPTION.md`（视频简介与发布文案）。**

**成片后必须写简介。** 渲染出正式成片后，不要停在“视频已导出”，要接着写 `DESCRIPTION.md`。没有简介，就不能报告这一集已完成。如果成片重剪，章节或时长发生变化，也要同步更新简介。

## `DESCRIPTION.md` 必须包含

完整要求见 CHANNEL_ROADMAP.md 第五节第 5 步，要点如下：

- **标题**：1 个主标题 + 2 个备选，副标题写「钟形之外 SxxEyy · 知识点」。
- **中文简介**：开头钩子 → 本集内容 3–5 条 → 章节时间戳 → 参考资料（附链接）→ 数据与素材声明 → 系列导航。
- **英文简介（YouTube）**：结构和时间戳与中文版一致，按英文习惯改写，不逐字直译。
- **标签**：8–12 个。
- **竖屏切片文案**：每个切片 1 句标题 + 2–3 句说明。

## 简介写作规则

- 章节时间戳必须从**定稿成片**的 `chapters.ffmeta`（或用 ffprobe 读出的章节）生成，格式为 `00:00 章节名`。不要凭分镜估算。
- 一集若有多个剪辑版本（例如正片和 `historical_cut`），简介要写明对应的是哪个成片文件。不确定哪个是发布版时，先问用户。
- 数字、年份、人名、术语和结论必须与旁白、分镜一致；不新增分镜里没有的说法。
- 示意数据与论文报告值要分开声明；肖像等图片要注明作者、年份和许可来源。
- 文风朴素克制，不用“颠覆”“震惊”“全网最”之类的夸大用语。正文最多写 1–2 个关键公式。
