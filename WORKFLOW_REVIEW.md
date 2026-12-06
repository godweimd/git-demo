# cinekit 镜头配方卡与独立审片打分闭环指南

本指南沉淀了 `cinekit` 的**工业化 AI 出片工作流**：用参数化镜头配方卡 + 防 PPT 微动相机快速成片，再通过**代码级硬质检闸门 + 独立只读审片子 Agent 盲审打分**自动迭代，直到达标交付。

---

## 一、镜头配方卡库（`cinekit.shots`）

通过 `ck.list_shots()` 可随时查看所有注册配方卡。AI 编排分镜时只需声明 `ShotSpec` 列表并交给 `Shotbook`：

| 配方卡 (`shot_type`) | 适用场景 | 关键特性 |
| :--- | :--- | :--- |
| `hero_title` | 开场片头 / 章节大标题 | 眉标胶囊 + 自适应换行衬线主标题 + 发光分割线 + 底部标签行 + 可选电影底图融合 |
| `kpi_metrics` | 核心实验数字 / 指标冲击 | 2~4 列玻璃大数卡 + 数值滚动计数动效 (`target_num`) + 趋势胶囊 + 底部结论 |
| `split_compare` | 传统方法 vs 新方法 / 优劣对比 | 左右双色玻璃栏 + 中央 VS 能量徽章 + 错峰入场要点 |
| `figure_spotlight` | 论文原图 / 界面截图聚焦解读 | 左 61% 高对比洁白画板（支持局部裁剪 + 脉动聚焦框）+ 右侧逐条高亮要点栈 |
| `step_pipeline` | 原理拆解 / 算法步骤流程 | 3~5 步玻璃卡片 + 发光贝塞尔流光连线 + 一句话直觉比喻横幅 |
| `formula_explainer` | 数学公式 / 机理拆解 | 居中发光公式舞台（支持 `_sub`/`^sup` 富文本或自定义回调）+ 符号含义卡片 |
| `quote_takeaway` | 章节金句 / 全片总结收束 | 大号衬线引号锚点 + 核心金句逐行渐显 + 行动要点胶囊 + 署名 |

### 防 PPT 微动相机（`CameraRig`）
所有镜头配方卡默认开启 `CameraRig("breathe")`，且微动**只作用在前景舞台层，不晃动顶部进度条、章节眉标和底部字幕**。可选预设：`"breathe"` / `"push_in"` / `"pull_out"` / `"drift_right"` / `"drift_left"` / `"none"`。

---

## 二、两级质检与独立审片闭环（`cinekit.qa`）

### 第一级：静态预览快迭代（秒级出图，先修构图与排版）

```python
import cinekit as ck

# 1) 抽帧生成关键帧与接触表
beats = shotbook.sample_beats()
sheet = ck.render_previews(shotbook.render_frame, beats, "work/previews")

# 2) 跑代码级硬质检（自动采集画面实际绘字零缺字 + 字幕长度/语速 + 帧曝光/撞边/字幕带对比度 + 反静帧检测）
hard = ck.run_hard_audit(
    stage="preview",
    texts=shotbook.collect_texts(),
    segments=shotbook.segments,
    preview_dir="work/previews",
    render_fn=shotbook.render_frame,
    duration=shotbook.total_duration,
)

# 3) 生成盲审任务包（产出 hard_audit.json / rubric.json / critic_prompt.md）
media_paths = [sheet] + sorted(p for p in (Path("work/previews")).glob("*.jpg") if p.stem != "contact_sheet")
packet = ck.build_review_packet(
    stage="preview",
    media_paths=media_paths,
    hard_audit=hard,
    out_dir="work/review",
    round_idx=1,
    target_score=8.8,
    min_dim_score=8.0,
)
```

### 第二级：全片成片终审（检查动效流畅度 + 音画同步 + 响度母带）

```python
hard_final = ck.run_hard_audit(
    stage="final",
    mp4_path="out/final.mp4",
    duration=shotbook.total_duration,
    expected_size=(1280, 720),   # Shotbook 通用项目可按实际分辨率与 30fps 配置；《钟形之外》正片常用 1280x720 @ 24fps
    expected_fps=24,
)
packet_final = ck.build_review_packet(
    stage="final",
    media_paths=["out/final.mp4", "work/previews/contact_sheet.jpg"],
    hard_audit=hard_final,
    out_dir="work/review_final",
    round_idx=1,
)
```

### 评分解析与收敛判定

把独立只读审片子 Agent 返回的 JSON 交给 `parse_and_evaluate_review`：

```python
decision = ck.parse_and_evaluate_review(
    critic_reply_text,
    stage="preview",            # 或 "final"
    target_score=8.8,           # cinekit.qa API 默认 8.5；《钟形之外》正片标准为 8.8
    min_dim_score=8.0,          # cinekit.qa API 默认 7.5；《钟形之外》正片标准为 8.0
    hard_audit=hard,
    history_path="work/review/review_history.jsonl",
    round_idx=1,
)
print(decision.passed, decision.weighted_score, decision.next_action)
```

只有同时满足以下 4 条才会放行 (`decision.passed == True`)：
1. 代码级硬质检 `hard_audit.passed == True`（0 个 `FAIL`）；
2. 加权总分 `weighted_score >= target_score`（API 默认 8.5，《钟形之外》正片要求 **≥ 8.8**）；
3. 所有启用维度单项分 `>= min_dim_score`（API 默认 7.5，《钟形之外》正片要求 **≥ 8.0**）；
4. 不存在任何 `critical` 级别问题（《钟形之外》正片同时要求 **0 major**，见 `AGENTS.md`）。

---

## 三、在 Antigravity CLI (`agy`) 里一键跑闭环

你只需要在当前 `agy` 终端直接这样吩咐主 Agent（无需手开第二个终端）：

> 请基于 `cinekit.shots` 制作视频。每轮修改后按 `WORKFLOW_REVIEW.md` 执行闭环：
> 1. 先跑 `render_previews` 和 `ck.run_hard_audit(stage="preview")` 并用 `ck.build_review_packet` 生成 `critic_prompt.md`；
> 2. 定义并调用一个**上下文完全独立的只读审片子 Agent**（`EnableWriteTools=False`），把 `critic_prompt.md` 发给它让它亲自读图打分；
> 3. 用 `ck.parse_and_evaluate_review` 判定是否达标（《钟形之外》加权 ≥ 8.8 且单项 ≥ 8.0、0 critical / 0 major），未达标就按 `blocking_issues` 修改代码并重审（最多 4 轮）；
> 4. 预览通过后再渲染 `.mp4`，并执行 `stage="final"` 终审闭环。

推荐模型搭配：
- **预览图快审子 Agent（1~3 轮）**：`flash` 档位（速度快、抓排版硬伤精准）；
- **终审成片子 Agent（看 `.mp4` + 听音轨）**：继承主模型 / `pro` 档位（Gemini 旗舰原生音视频理解）。
