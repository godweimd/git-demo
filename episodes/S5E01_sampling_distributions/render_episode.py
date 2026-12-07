"""Animate, audit, generate cover, and export the full CineKit S5E01 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S5E01_sampling_distributions.episode_audio
    python -m episodes.S5E01_sampling_distributions.render_episode --stills
    python -m episodes.S5E01_sampling_distributions.render_episode --cover
    python -m episodes.S5E01_sampling_distributions.render_episode --audit-preview
    python -m episodes.S5E01_sampling_distributions.render_episode
    python -m episodes.S5E01_sampling_distributions.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_benchmark_hook,
    draw_mean_var_derivation,
    draw_normal_geometry_dof,
    draw_population_vs_statistic,
    draw_sampling_dist_simulation,
    draw_three_distributions_map,
)
from .scenes_act3_4 import (
    draw_ai_benchmark_comparison,
    draw_biostat_trial_design,
    draw_low_dose_six_numbers,
    draw_outro_bridge,
)
from .styles import (
    BLUE,
    COLOR_MAP,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    draw_sampling_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E01_反复取样均值为什么不一样_抽样分布_钟形之外.mp4"

TITLES = {
    "benchmark_hook": "换一套题，均值怎么变了？",
    "population_vs_statistic": "总体参数 vs 样本统计量",
    "sampling_dist_simulation": "把每轮均值落成一点：抽样分布",
    "mean_var_derivation": "零跳步推导：均值与方差公式",
    "normal_geometry_dof": "正态样本几何：独立性与 n-1 自由度",
    "three_distributions_map": "一张图连起三大抽样分布",
    "ai_benchmark_comparison": "AI 对照：单题分差 vs 平均分差",
    "biostat_trial_design": "贯穿全系列的 54 人三中心试验",
    "low_dose_six_numbers": "手算六人变化：SD 与 SE 的边界",
    "outro_bridge": "全集收束与下集预告",
}

DRAWERS = {
    "benchmark_hook": draw_benchmark_hook,
    "population_vs_statistic": draw_population_vs_statistic,
    "sampling_dist_simulation": draw_sampling_dist_simulation,
    "mean_var_derivation": draw_mean_var_derivation,
    "normal_geometry_dof": draw_normal_geometry_dof,
    "three_distributions_map": draw_three_distributions_map,
    "ai_benchmark_comparison": draw_ai_benchmark_comparison,
    "biostat_trial_design": draw_biostat_trial_design,
    "low_dose_six_numbers": draw_low_dose_six_numbers,
    "outro_bridge": draw_outro_bridge,
}

# Representative (scene, step) beats covering every visual layout in S5E01
STILL_BEATS = [
    ("01_benchmark_hook", "benchmark_hook", 3),
    ("02_gosset_1908", "benchmark_hook", 4),
    ("03_pop_vs_stat", "population_vs_statistic", 6),
    ("04_sim_n6_hist", "sampling_dist_simulation", 5),
    ("05_sim_n6_vs_n24", "sampling_dist_simulation", 7),
    ("06_mean_var_proof", "mean_var_derivation", 6),
    ("07_normal_geometry", "normal_geometry_dof", 7),
    ("08_three_dists_map", "three_distributions_map", 7),
    ("09_ai_gap_compare", "ai_benchmark_comparison", 6),
    ("10_biostat_54_grid", "biostat_trial_design", 6),
    ("11_low_dose_six", "low_dose_six_numbers", 7),
    ("12_outro_teaser", "outro_bridge", 3),
    ("13_outro_quote", "outro_bridge", 4),
]

EXTRA_TEXTS = (
    "钟形之外",
    "S5E01",
    "反复取样，为什么每次算出的均值都不一样？",
    "数理统计专题第 1 集 · 抽样分布",
    "单次样本只是一张随机快照，",
    "抽样分布，才让我们看见样本背后晃动的尺度。",
)


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage episode cover (cover.jpg)."""
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Top branding bar
    label(draw, (84, 58), "钟形之外", 26, WHITE, role="serif_heavy")
    label(draw, (224, 62), "S5E01", 21, GOLD, role="math_bold")
    label(draw, (1196, 62), "数理统计专题 · 从样本到结论 01", 20, MUTED, role="sans", anchor="rt")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 166), "反复取样，均值", 58, WHITE, role="serif_heavy")
    label(draw, (84, 240), "为何次次不同？", 58, GOLD, role="serif_heavy")
    label(draw, (84, 336), "抽样分布 · 独立性与 n-1 自由度 · χ² / t / F 同源总图", 22, MUTED, role="sans")

    # Key equations
    formula(draw, (84, 434), r"\text{Var}(\bar{X}) = \frac{\sigma^2}{n}, \quad \text{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}", 32, WHITE, anchor="lm", color_map=COLOR_MAP)
    formula(draw, (84, 514), r"\chi^2_{n-1} \;\rightarrow\; t_{n-1} \;\rightarrow\; F_{n_1-1,n_2-1}", 26, BLUE, anchor="lm", color_map=COLOR_MAP)

    # Bottom subtitle line
    draw.line((84, 616, 1196, 616), fill=FAINT, width=1)
    label(draw, (84, 648), "从大模型榜单重抽到 54 人三中心临床试验 · 第 6 章零跳步可视化", 20, MINT, role="sans_bold")

    # Right hero emblem: population bell vs n=6 & n=24 sampling bells
    def _paint_emblem(d, m, s):
        draw_sampling_emblem_hi(d, m, s, 966.0, 354.0, 396.0, 250.0, phase=0.4, alpha=1.0)

    aa_overlay(draw, (740, 170, 1210, 520), _paint_emblem)

    # Little Sigma smiling on bottom-right
    image = ck.draw_sigma_creature(
        image,
        (1152, 580),
        scale=0.66,
        t=1.2,
        mood="eureka",
        look_at=(520, 320),
        talk_level=0.0,
        facing="left",
    )

    out_path = HERE / "cover.jpg"
    image.convert("RGB").save(out_path, quality=95)
    print(f"Saved cover: {out_path}", flush=True)


SPEC = EpisodeSpec(
    episode_code="S5E01",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "《钟形之外》数理统计专题第 1 集（S5E01）：抽样分布与统计量（第 6 章 §6.1–§6.2）。"
        "包含大模型榜单重抽、1908 戈塞特肖像、N(2,4²) 的 n=6 vs n=24 模拟抽样分布、Var(X̄)=σ²/n 零跳步推导、"
        "3D 正态正交几何分解（n-1 自由度与独立性）、χ²/t/F 三大分布同源总图、AI 单题 vs 平均分差对照、"
        "贯穿全系列的 54 人三中心虚构试验以及中心 1 低剂量组 6 人手算（均值 2，SD=√14≈3.742，SE≈1.528）。"
    ),
    extra_texts=EXTRA_TEXTS,
    fingerprint_paths=(
        HERE / "styles.py",
        HERE / "scenes_act1_2.py",
        HERE / "scenes_act3_4.py",
        HERE / "render_episode.py",
        HERE / "episode_audio.py",
    ),
)


if __name__ == "__main__":
    if "--cover" in sys.argv:
        render_cover()
    else:
        run_episode_cli(SPEC)
