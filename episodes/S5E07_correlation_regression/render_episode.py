"""Render, audit, cover, and export S5E07 using CineKit's episode CLI."""

import sys
from pathlib import Path

from PIL import ImageDraw

from cinekit.episode import (
    BLUE, CORAL, FAINT, GOLD, MINT, MUTED, WHITE, EpisodeSpec,
    label, render_scene_frame, run_episode_cli, stage,
)
from cinekit.shots import CameraRig

from . import scenes
from .episode_audio import WORK
from .sim_check import LOW_REG

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E07_相关有多强回归线又能预测多准_相关与回归分析_钟形之外.mp4"

TITLES = {
    "hook": "高尔顿散点图：相关与斜率",
    "pearson_r": "皮尔逊相关系数与散点几何",
    "ols_slope": "一元线性回归与斜率关系",
    "slope_ci": "残差方差与斜率的 t 区间",
    "ci_vs_pi": "均值响应区间与新个体预测区间",
    "residuals_bio": "生统落地：残差检查与预测对象",
    "ai_contrast": "AI 对照：用连续特征预测模型评分",
    "mlr_adjust": "多元回归：基线与剂量联合预测",
    "outro": "相关到回归的地图与预告",
}

DRAWERS = {scene: getattr(scenes, scene) for scene in TITLES}

STILLS = [
    ("01_galton_hook", "hook", 1),
    ("02_trial_scatter", "hook", 2),
    ("03_opening_title", "hook", 4),
    ("04_pearson_quadrants", "pearson_r", 4),
    ("05_pearson_limits", "pearson_r", 6),
    ("06_ols_bridge", "ols_slope", 5),
    ("07_ols_asymmetry", "ols_slope", 6),
    ("08_residuals_sse", "slope_ci", 3),
    ("09_slope_t_ci", "slope_ci", 6),
    ("10_ci_vs_pi_50", "ci_vs_pi", 5),
    ("11_ci_vs_pi_extrap", "ci_vs_pi", 7),
    ("12_resid_triptych", "residuals_bio", 2),
    ("13_bio_target", "residuals_bio", 5),
    ("14_ai_rag_reg", "ai_contrast", 5),
    ("15_mlr_54_adjust", "mlr_adjust", 6),
    ("16_end_quote", "outro", 3),
]

RIG = CameraRig(preset="breathe", zoom_amount=0.012, pan_px=4.0, breath_hz=0.14)


def mascot(scene, step):
    beats = {
        "hook": ("curious", (500, 360)),
        "pearson_r": ("explain", (540, 360)),
        "ols_slope": ("explain", (560, 355)),
        "slope_ci": ("think", (560, 360)),
        "ci_vs_pi": ("eureka", (560, 355)),
        "residuals_bio": ("think", (560, 350)),
        "ai_contrast": ("explain", (580, 355)),
        "mlr_adjust": ("eureka", (560, 350)),
        "outro": ("happy", (640, 320)),
    }
    mood, gaze = beats[scene]
    if scene == "pearson_r" and step == 6:
        mood = "surprised"
    elif scene == "ols_slope" and step == 5:
        mood = "eureka"
    elif scene == "ci_vs_pi" and step < 4:
        mood = "curious"
    elif scene == "ci_vs_pi" and step == 7:
        mood = "surprised"
    elif scene == "mlr_adjust" and step < 3:
        mood = "curious"
    return mood, gaze


def render_frame(t, context):
    return render_scene_frame(
        t, context, TITLES, DRAWERS,
        episode_code="S5E07", mascot_fn=mascot, accent=GOLD, rig=RIG,
    )


def render_cover():
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    label(draw, (90, 56), "钟形之外", 28, WHITE, "serif_heavy")
    label(draw, (1190, 63), "S5E07  /  从样本到结论", 22, MUTED, anchor="rt")
    draw.line((90, 112, 1190, 112), fill=FAINT)

    label(draw, (88, 194), "相关有多强，", 66, WHITE, "serif_heavy")
    label(draw, (88, 286), "回归线又能预测多准？", 54, GOLD, "serif_heavy")
    label(draw, (92, 420), "相关分析与回归分析", 30, BLUE, "sans_bold")
    label(draw, (94, 472), "皮尔逊 r · 均值置信带 · 新个体预测带 · 多元调整", 20, MUTED)

    # Right showcase: Regression scatter + narrow CI band + wide PI band
    box = (696, 178, 1172, 548)
    x_lim, y_lim = (36.0, 68.0), (36.0, 72.0)
    scenes.draw_band(draw, box, x_lim, y_lim, LOW_REG, (38.5, 65.0), "pi", CORAL, fill_alpha=48, edge_alpha=225, reveal=1.0)
    scenes.draw_band(draw, box, x_lim, y_lim, LOW_REG, (38.5, 65.0), "ci", BLUE, fill_alpha=82, edge_alpha=240, reveal=1.0)
    scenes.draw_reg_line(draw, box, x_lim, y_lim, LOW_REG["b0"], LOW_REG["b1"], (38.5, 65.0), GOLD, width=4, reveal=1.0)
    scenes.draw_scatter_points(draw, box, list(zip(LOW_REG["x"], LOW_REG["y"])), x_lim, y_lim, fill=GOLD, radius=5.4, reveal=1.0)
    draw.line((box[0], box[3], box[2], box[3]), fill=FAINT, width=2)
    draw.line((box[0], box[1], box[0], box[3]), fill=FAINT, width=2)
    label(draw, (714, 194), "95% 预测带 PI", 18, CORAL, "sans_bold")
    label(draw, (714, 222), "95% 均值带 CI", 18, BLUE, "sans_bold")
    label(draw, (1156, 514), "r = 0.933", 22, MINT, "math_bold", "rb")

    draw.line((90, 631, 1190, 631), fill=FAINT)
    label(draw, (93, 657), "数理统计专题 · 第七集", 20, MUTED)
    image.convert("RGB").save(HERE / "cover.jpg", quality=95, subsampling=0)
    print(f"Saved cover: {HERE / 'cover.jpg'}", flush=True)


SPEC = EpisodeSpec(
    episode_code="S5E07",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILLS,
    render_fn=render_frame,
    context_notes=(
        "数理统计专题第七集：相关分析与回归分析（第 11 章 §11.1 相关、§11.2 一元线性回归、§11.3 多元回归基线调整）。"
        "重点核查：(1) 高尔顿肖像与散点构图无撞边；(2) 皮尔逊相关与最小二乘公式排版无重叠、无缺字；"
        "(3) 斜率 t 区间与均值 CI vs 个体 PI 双带可视化层次清晰；(4) 残差诊断三联图与 AI 评测双栏清晰；"
        "(5) 54 人三组平行线与调整前后对比条清晰，右下角小 σ 周围保持绝对净空。"
    ),
    fingerprint_paths=(
        Path(__file__),
        HERE / "scenes.py",
        HERE / "sim_check.py",
        scenes.GALTON,
        HERE.parent / "S5E04_parametric_hypothesis_testing" / "sim_check.py",
    ),
)


if __name__ == "__main__":
    if sys.argv[1:] == ["--cover"]:
        render_cover()
    else:
        run_episode_cli(SPEC)
