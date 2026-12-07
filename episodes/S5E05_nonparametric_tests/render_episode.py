"""Render, audit, cover, and export S5E05 using CineKit's episode CLI."""

import sys
from pathlib import Path

from PIL import ImageDraw

from cinekit.episode import (
    BLUE, CORAL, FAINT, GOLD, MINT, MUTED, WHITE, EpisodeSpec,
    color, draw_dashed_line, label, render_scene_frame, run_episode_cli, stage,
)
from cinekit.shots import CameraRig

from . import scenes
from .episode_audio import WORK
from .sim_check import GOF_EXP, GOF_OBS, GOF_SHORT, POOLED_ITEMS

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E05_数频数排个名_非参数假设检验_钟形之外.mp4"

TITLES = {
    "hook": "观察频数对不上模型",
    "gof_calc": "手算 Pearson 拟合优度",
    "gof_chi2": "自由度 2 与卡方右尾",
    "rank_merge": "两组混排与平均秩",
    "perm_null": "标签交换生成零分布",
    "robustness": "极端值压测与检验目标",
    "paired_hint": "配对数据：先做差再排秩",
    "ai_contrast": "AI 评测：输出频数与评分秩",
    "outro": "选尺子的路线图与预告",
}

DRAWERS = {scene: getattr(scenes, scene) for scene in TITLES}

STILLS = [
    ("01_hook_bars", "hook", 1),
    ("02_pearson_portrait", "hook", 2),
    ("03_opening_title", "hook", 4),
    ("04_gof_table", "gof_calc", 5),
    ("05_gof_k2_proof", "gof_calc", 4),
    ("06_chi2_tail", "gof_chi2", 6),
    ("07_rank_ties", "rank_merge", 4),
    ("08_mw_matrix", "rank_merge", 7),
    ("09_perm_shuffle", "perm_null", 3),
    ("10_perm_exact", "perm_null", 6),
    ("11_outlier_stress", "robustness", 4),
    ("12_paired_signrank", "paired_hint", 6),
    ("13_ai_gof", "ai_contrast", 3),
    ("14_ai_ranks", "ai_contrast", 6),
    ("15_roadmap_outro", "outro", 3),
    ("16_end_quote", "outro", 5),
]

RIG = CameraRig(preset="breathe", zoom_amount=0.012, pan_px=4.0, breath_hz=0.14)


def mascot(scene, step):
    beats = {
        "hook": ("curious", (520, 360)),
        "gof_calc": ("explain", (540, 370)),
        "gof_chi2": ("think", (560, 360)),
        "rank_merge": ("explain", (620, 340)),
        "perm_null": ("eureka", (610, 360)),
        "robustness": ("surprised", (660, 340)),
        "paired_hint": ("think", (560, 360)),
        "ai_contrast": ("explain", (580, 360)),
        "outro": ("happy", (640, 320)),
    }
    mood, gaze = beats[scene]
    if scene == "perm_null" and step < 5:
        mood = "curious"
    elif scene == "robustness" and step >= 4:
        mood = "eureka"
    elif scene == "gof_calc" and step == 6:
        mood = "eureka"
    return mood, gaze


def render_frame(t, context):
    return render_scene_frame(
        t, context, TITLES, DRAWERS,
        episode_code="S5E05", mascot_fn=mascot, accent=GOLD, rig=RIG,
    )


def render_cover():
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    label(draw, (90, 56), "钟形之外", 28, WHITE, "serif_heavy")
    label(draw, (1190, 63), "S5E05  /  从样本到结论", 22, MUTED, anchor="rt")
    draw.line((90, 112, 1190, 112), fill=FAINT)

    label(draw, (88, 198), "数频数、排个名", 70, WHITE, "serif_heavy")
    label(draw, (88, 296), "不靠钟形怎么检验？", 62, GOLD, "serif_heavy")
    label(draw, (92, 434), "非参数假设检验", 30, BLUE, "sans_bold")
    label(draw, (94, 486), "卡方拟合优度 · 秩和检验 · 精确置换", 21, MUTED)

    # Top-right: Goodness-of-fit mini bars (6,12,6) vs (3,12,9)
    base_y = 356
    draw.line((690, base_y, 1166, base_y), fill=FAINT, width=2)
    for cx, cat, e, o in zip((776, 928, 1080), GOF_SHORT, GOF_EXP, GOF_OBS):
        scenes.draw_bar_pair(draw, cx, base_y, 130, 14, e, o, cat, reveal=1.0, show_diff=False)

    # Bottom-right: Exact permutation histogram with coral tails
    scenes.draw_perm_hist(draw, 692, 1166, 566, 128, tail_cut=14.0, reveal=1.0)
    draw_dashed_line(draw, (929, 430), (929, 566), FAINT, width=2, dash=5, gap=5)

    draw.line((90, 631, 1190, 631), fill=FAINT)
    label(draw, (93, 657), "数理统计专题 · 第五集", 20, MUTED)
    image.convert("RGB").save(HERE / "cover.jpg", quality=95, subsampling=0)
    print(f"Saved cover: {HERE / 'cover.jpg'}", flush=True)


SPEC = EpisodeSpec(
    episode_code="S5E05",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILLS,
    render_fn=render_frame,
    context_notes=(
        "数理统计专题第五集：非参数假设检验（第 9 章 §9.1 拟合优度、§9.2 秩和检验、§9.3 配对数据提示）。"
        "重点核查：(1) 拟合优度表与 k=2 推导排版清晰无重叠；(2) 12 个合并平均秩与 6x6 U 矩阵辨识度；"
        "(3) 924 种标签交换零分布直方图与尾区清晰度；(4) 异常值压测双栏与右下角小 σ 净空；"
        "(5) 配对符号秩与 AI 对照页面元素是否拥挤或撞边。"
    ),
    fingerprint_paths=(
        Path(__file__),
        HERE / "scenes.py",
        HERE / "sim_check.py",
        scenes.PEARSON,
        HERE.parent / "S5E04_parametric_hypothesis_testing" / "sim_check.py",
    ),
)


if __name__ == "__main__":
    if sys.argv[1:] == ["--cover"]:
        render_cover()
    else:
        run_episode_cli(SPEC)
