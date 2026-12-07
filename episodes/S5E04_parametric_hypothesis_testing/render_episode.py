"""Render, audit and export S5E04 using CineKit's episode CLI."""

import sys
from pathlib import Path

from PIL import ImageDraw

from cinekit.episode import (
    BLUE, FAINT, GOLD, MINT, MUTED, WHITE, EpisodeSpec,
    draw_dashed_line, label, render_scene_frame, run_episode_cli, stage,
)
from cinekit.shots import CameraRig

from . import scenes
from .episode_audio import WORK
from .sim_check import DIFF, LOW_MEAN, PAIRED_CI, PAIRED_T, WELCH_CI

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E04_参数假设检验_钟形之外.mp4"
TITLES = {
    "tea": "八杯茶与零假设",
    "null": "双侧检验与两类错误",
    "paired": "同一人的前后变化",
    "tails": "双尾面积就是 p 值",
    "duality": "从检验反解置信区间",
    "groups": "把对照组请进来",
    "welch": "Welch 两独立样本检验",
    "benchmark": "AI 评测的同题与独立抽题",
    "outro": "同一条零线，两种问题",
}
DRAWERS = {scene: getattr(scenes, scene) for scene in TITLES}
STILLS = [
    ("01_tea", "tea", 1), ("01b_tea_to_curve", "tea", 4), ("02_opening_title", "tea", 5),
    ("03_hypotheses", "null", 4), ("04_paired", "paired", 5),
    ("05_tails", "tails", 2), ("06_decision", "tails", 5),
    ("07_duality", "duality", 5), ("08_trial", "groups", 0),
    ("09_group_means", "groups", 3), ("10_welch_derivation", "welch", 3),
    ("11_welch_result", "welch", 6), ("12_ai_pairing", "benchmark", 2),
    ("13_intervals", "outro", 1), ("14_end", "outro", 4),
]
RIG = CameraRig(preset="breathe", zoom_amount=0.017, pan_px=7, breath_hz=0.18)


def mascot(scene, step):
    beats = {
        "tea": ("curious", (886, 366)),
        "null": ("think", (616, 327)),
        "paired": ("explain", (705, 422)),
        "tails": ("eureka", (759, 429)),
        "duality": ("curious", (939, 370)),
        "groups": ("think", (699, 354)),
        "welch": ("explain", (678, 397)),
        "benchmark": ("curious", (494, 430)),
        "outro": ("happy", (692, 318)),
    }
    mood, gaze = beats[scene]
    if scene == "tails" and step < 2:
        mood = "curious"
    return mood, gaze


def render_frame(t, context):
    return render_scene_frame(
        t, context, TITLES, DRAWERS,
        episode_code="S5E04", mascot_fn=mascot, accent=GOLD, rig=RIG,
    )


def render_cover():
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    label(draw, (90, 56), "钟形之外", 28, WHITE, "serif_heavy")
    label(draw, (1190, 63), "S5E04  /  从样本到结论", 22, MUTED, anchor="rt")
    draw.line((90, 112, 1190, 112), fill=FAINT)
    label(draw, (88, 206), "试验组变了", 73, WHITE, "serif_heavy")
    label(draw, (88, 312), "对照组呢？", 84, GOLD, "serif_heavy")
    label(draw, (92, 463), "参数假设检验", 29, BLUE, "sans_bold")
    label(draw, (94, 515), "配对 t · 双侧 p 值 · Welch 检验", 21, MUTED)
    label(draw, (642, 165), "t 分布 · 双尾面积", 19, MUTED)
    scenes.density(draw, 635, 1180, 392, 209, PAIRED_T, axes=False)
    draw.line((638, 416, 1180, 416), fill=FAINT, width=1)
    label(draw, (642, 438), "95% 区间 · 变化量", 19, MUTED)
    px = scenes.line_chart(draw, 638, 1180, 573, -4, 10, [0, 5, 10])
    draw_dashed_line(draw, (px(0), 466), (px(0), 573), FAINT, width=2, dash=5, gap=6)
    scenes.interval(draw, px, 486, *PAIRED_CI, LOW_MEAN, GOLD)
    scenes.interval(draw, px, 536, *WELCH_CI, DIFF, MINT)
    draw.line((90, 631, 1190, 631), fill=FAINT)
    label(draw, (93, 657), "数理统计专题 · 第四集", 20, MUTED)
    image.convert("RGB").save(HERE / "cover.jpg", quality=95, subsampling=0)


SPEC = EpisodeSpec(
    episode_code="S5E04",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILLS,
    render_fn=render_frame,
    context_notes="从费雪女士品茶到参数假设检验。关注双尾密度、置信区间反解、低剂量组与对照组的统计对象、Welch 标准误和 AI 配对设计的阅读顺序。",
    fingerprint_paths=(
        Path(__file__), HERE / "scenes.py", HERE / "sim_check.py", scenes.FISHER,
        HERE.parent / "S5E03_confidence_intervals" / "sim_check.py",
    ),
)


if __name__ == "__main__":
    if sys.argv[1:] == ["--cover"]:
        render_cover()
    else:
        run_episode_cli(SPEC)
