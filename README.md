# cinekit — 纯 Python 电影级科普视频与数学动效引擎

`cinekit` 是一个**完全独立、无框架绑定、无固定版式束缚**的本地 Python 视频引擎包。它只沉淀经过实战验证的底层能力（光影、光学辉光、矢量数学排版、播客级去 AI 味旁白母带、物理合成原声配乐、多核零 IPC 分片渲染），把每一集的故事分镜和创意表达 100% 留给创作者。

## 安装与使用

你可以直接把整个 `cinekit/` 目录复制到电脑任意位置（例如 `D:\my_projiect\cinekit`）完全独立使用：

```powershell
# 方式一：本地可编辑安装（推荐，安装后全机任意脚本可直接 import cinekit）
pip install -e .
# 或使用 uv：
uv pip install -e .

# 如需在线神经语音旁白合成（可选）
pip install -e ".[tts]"

# 开发与测试依赖（pytest / ruff）
pip install -e ".[dev]"

# 方式二：零安装直接使用（在脚本开头加入路径或设置 PYTHONPATH）
# $env:PYTHONPATH = "D:\my_projiect\cinekit"
```

前提：系统已安装 `ffmpeg` / `ffprobe` 并在 PATH 中。

## 核心模块一览

| 模块 | 职责 |
| :--- | :--- |
| `cinekit.canvas` | 动态呼吸径向光场、缓存实验暗网、景深 bokeh 微粒、局部多层光学辉光（Bloom）、玻璃拟态卡片、发光胶囊 |
| `cinekit.media` | 真实人物像与电影剧照融合：Ken Burns 缓慢推拉运镜、暗夜蓝金统一胶片调色、边缘羽化背景融合、人物档案肖像框 |
| `cinekit.plot` | 2D 坐标系 `PlotArea`、零碰撞坐标轴、逐像素垂直渐变光幕、发光数学曲线、贝塞尔流光连线 |
| `cinekit.math_typeset` | 出版级矢量数学排版：真分式、矢量根号、矢量上横线（$\bar{X}$）、内联上下标（`Z^2_i`, `d_{1}`）与富文本徽章 |
| `cinekit.fonts` | 跨平台中英文字体自动发现、可变字重（Variable Font）加载、**缺字自检 `verify_glyphs()` 与绘字自动采集 `capture_drawn_text()`** |
| `cinekit.chrome` | 电影级顶部细进度条、章节眉标、无黑框底部渐变电影字幕、场景暗幕转场 |
| `cinekit.voice` | Edge-TTS 批量生成 + 播客/纪录片去 AI 味人声母带链（暖声 EQ / 去齿音 / 温和压限 / 微空间感）+ 精准时间轴清单 |
| `cinekit.audio` | 物理建模毡槌立式钢琴 + 丝绒弦乐铺底 + 柔和转场钟音 + 自动平滑侧链闪避（Sidechain Ducking）+ EBU R128 响度母带 |
| `cinekit.renderer` | **零 IPC 多核分片并行编码**、带指纹校验的断点续传（`parts/render_manifest.json` 记录场景代码、`assets/`、context 与渲染参数；任何一项变了就丢弃旧分片重渲，额外依赖可用 `fingerprint_paths=` 传入）、秒级关键帧预览与接触表生成、无损拼接混音 |
| `cinekit.shots` | **参数化镜头配方卡库**（标题/指标/双栏对比/论文图聚焦/步骤流/公式拆解/金句 + 3B1B 无框肖像/3D 粒子盒）+ **防 PPT 微动相机 `CameraRig`** + 声明式 `Shotbook` 编排器 |
| `cinekit.mascot` | **数理统计专属讲课宠物 `Little Sigma (σ)`**：3B1B 哑光扁平矢量、8 种情绪、实时眼神追踪 `look_at`、音频 RMS 同步口型、方差压缩形变与极简气泡 |
| `cinekit.qa` | **四级硬质检闸门**（自动采集画面绘字零缺字/字幕语速/帧撞边与对比度/反静帧检测/FFprobe 音画与响度审计）+ **独立审片子 Agent 标杆对比盲审闭环** |
| `cinekit.episode` | **单集通用基础设施**：3B1B 暗色舞台色板与绘图原语（`aa_overlay` / 坐标轴 / 虚线 / 箭头 / 档案肖像）、`render_scene_frame`、`run_audio_cli` 旁白与字幕长度硬检、章节封装、`EpisodeSpec` + `run_episode_cli` 统一单集出片与审片入口 |

## 快速上手（3 步出片）

```python
import numpy as np
import cinekit as ck

# 1) 定义任意创意的帧渲染函数（无任何模板限制）
def render_frame(t: float, ctx: dict):
    img = ck.make_cinematic_bg(t, ck.palette.CERULEAN)
    img = ck.draw_ambient_particles(img, t, ck.palette.CERULEAN_BRIGHT)

    plot = ck.PlotArea(160, 220, 1760, 820, -4.0, 4.0, 0.0, 0.48)
    img = ck.draw_axes(img, plot, [(-2, "-2"), (0, "0"), (2, "+2")], xlabel="x", ylabel="p(x)", zero_line=True)

    xs = np.linspace(-4.0, 4.0, 320)
    ys = np.exp(-0.5 * xs * xs) / np.sqrt(2 * np.pi)
    prog = ck.ease_in_out_cubic(ck.smoothstep(0.2, 2.5, t))
    img = ck.draw_glow_curve(img, plot, xs, ys, ck.palette.AMBER, progress=prog)

    img = ck.draw_badge_rich(img, 960, 160, "标准正态  N(0, 1)  ·  Z^2_i", ck.palette.AMBER)
    return ck.draw_cinema_chrome(
        img,
        chapter_tag="DEMO · CINEKIT",
        chapter_title="纯 Python 电影级科学可视化",
        accent=ck.palette.AMBER,
        subtitle="光影、数学排版、原声配乐与多核渲染全部开箱即用。",
        sub_alpha=1.0,
        total_progress=t / ctx["duration"],
    )

# 2) 秒级抽帧预览（审片满意再渲染全片）
# ck.render_previews(render_frame, [("beat1", 1.5), ("beat2", 3.0)], "work/previews", context={"duration": 4.0})

# 3) 10核零IPC分片并行渲染 + 音频混音
# ck.render_video(render_frame, duration=4.0, out_mp4="demo.mp4", work_dir="work", audio_path="work/audio.m4a", context={"duration": 4.0})
```

## 声明式镜头配方卡 + 审片闭环（v0.3+）

如果你希望由 AI 快速编排分镜并接入“硬质检闸门 + 独立只读子 Agent 打分迭代”，可以直接用 `Shotbook` + `cinekit.qa`（完整流程见 [WORKFLOW_REVIEW.md](WORKFLOW_REVIEW.md)）：

```python
import cinekit as ck

book = ck.Shotbook([
    ck.ShotSpec("intro", "hero_title", duration=3.5, accent=ck.palette.AMBER, params={
        "eyebrow": "CINEKIT · SHOTBOOK",
        "title": "用配方卡与审片闭环稳定出片",
        "subtitle": "安全区排版 · 防 PPT 微动相机 · 自动化质检闸门",
        "tags": ["7 套配方卡", "CameraRig 微动", "独立子 Agent 盲审"],
    }, show_header=False),
    ck.ShotSpec("kpi", "kpi_metrics", duration=4.0, chapter_tag="01 · METRICS", chapter_title="核心性能提升", accent=ck.palette.CERULEAN, params={
        "metrics": [
            {"label": "渲染加速", "target_num": 8.4, "num_fmt": "{:.1f}", "unit": "×", "delta": "零 IPC 分片", "highlight": True},
            {"label": "缺字率", "value": "0", "unit": "%", "delta": "发布前硬拦截"},
        ],
        "takeaway": "配方卡保证版式下限，自由画布保留创意上限",
    }),
])

sheet = ck.render_previews(book.render_frame, book.sample_beats(), "work/previews")
hard = ck.run_hard_audit(stage="preview", texts=book.collect_texts(), preview_dir="work/previews", render_fn=book.render_frame, duration=book.total_duration)
packet = ck.build_review_packet(stage="preview", media_paths=[sheet], hard_audit=hard, out_dir="work/review", round_idx=1)
```

## 运行测试

```powershell
# 安装 dev 依赖后可直接用 pytest 一键运行全部测试
pytest

# 或无额外依赖直接逐个运行
python tests/smoke_test.py
python tests/test_mascot.py
python tests/test_shots_and_qa.py
python tests/test_renderer_resume.py
python tests/test_drawn_glyphs.py
python tests/test_episode.py
```
