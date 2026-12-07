"""Animate, audit, generate cover, and export the full CineKit S5E06 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S5E06_anova_multiple_comparisons.episode_audio
    python -m episodes.S5E06_anova_multiple_comparisons.render_episode --stills
    python -m episodes.S5E06_anova_multiple_comparisons.render_episode --cover
    python -m episodes.S5E06_anova_multiple_comparisons.render_episode --audit-preview
    python -m episodes.S5E06_anova_multiple_comparisons.render_episode
    python -m episodes.S5E06_anova_multiple_comparisons.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_anova_table_and_f_test,
    draw_fisher_three_groups_hook,
    draw_fwer_inflation_trap,
    draw_ss_decomposition_proof,
    draw_three_dose_data_setup,
    draw_tukey_simultaneous_ci,
)
from .scenes_act3_4 import (
    draw_ai_ablation_comparison,
    draw_biostat_comparison_hierarchy,
    draw_outro_bridge,
    draw_two_factor_interaction,
)
from .styles import (
    BLUE,
    COLOR_MAP,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    draw_anova_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E06_总体F显著以后哪几组有差异_方差分析与多重比较_钟形之外.mp4"

TITLES = {
    "fisher_three_groups_hook": "总体 F 显著后，谁和谁不同？",
    "three_dose_data_setup": "补齐高剂量组：三组 18 人亮相",
    "ss_decomposition_proof": "平方和分解：SST = SSB + SSW",
    "anova_table_and_f_test": "单因素方差表与 F 分布右尾",
    "fwer_inflation_trap": "为什么不能直接做一堆两两 t 检验？",
    "tukey_simultaneous_ci": "多重比较：Tukey 同时置信区间",
    "two_factor_interaction": "第二个因素登场：交互作用的几何",
    "ai_ablation_comparison": "AI 对照：多配置消融的同时比较",
    "biostat_comparison_hierarchy": "生统落地：三类比较的清晰边界",
    "outro_bridge": "全集收束与下集预告",
}

DRAWERS = {
    "fisher_three_groups_hook": draw_fisher_three_groups_hook,
    "three_dose_data_setup": draw_three_dose_data_setup,
    "ss_decomposition_proof": draw_ss_decomposition_proof,
    "anova_table_and_f_test": draw_anova_table_and_f_test,
    "fwer_inflation_trap": draw_fwer_inflation_trap,
    "tukey_simultaneous_ci": draw_tukey_simultaneous_ci,
    "two_factor_interaction": draw_two_factor_interaction,
    "ai_ablation_comparison": draw_ai_ablation_comparison,
    "biostat_comparison_hierarchy": draw_biostat_comparison_hierarchy,
    "outro_bridge": draw_outro_bridge,
}

# Representative (scene, step) beats covering every visual layout in S5E06
STILL_BEATS = [
    ("01_fisher_hook", "fisher_three_groups_hook", 5),
    ("02_three_dose_data", "three_dose_data_setup", 5),
    ("03_ss_decomp", "ss_decomposition_proof", 6),
    ("04_anova_f_tail", "anova_table_and_f_test", 6),
    ("05_fwer_trap", "fwer_inflation_trap", 5),
    ("06_tukey_ci", "tukey_simultaneous_ci", 6),
    ("07_two_factor_inter", "two_factor_interaction", 6),
    ("08_ai_ablation_trap", "ai_ablation_comparison", 3),
    ("09_ai_ablation_tukey", "ai_ablation_comparison", 5),
    ("10_biostat_hierarchy", "biostat_comparison_hierarchy", 5),
    ("11_outro_recap", "outro_bridge", 3),
    ("12_outro_quote", "outro_bridge", 4),
]

EXTRA_TEXTS = (
    "钟形之外",
    "S5E06",
    "总体 F 显著以后，哪几组有差异？如果还有第二个因素呢？",
    "数理统计专题第 6 集 · 方差分析与多重比较",
    "方差分析把混沌的总波动拆出秩序，",
    "多重比较与交互思维，守住从差异走向结论的最后关口。",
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
    label(draw, (224, 62), "S5E06", 21, VIOLET, role="math_bold")
    label(draw, (1196, 62), "数理统计专题 · 从样本到结论 06", 20, MUTED, role="sans", anchor="rt")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 162), "总体 F 显著以后", 58, WHITE, role="serif_heavy")
    label(draw, (84, 236), "哪几组真有差异？", 58, GOLD, role="serif_heavy")
    label(draw, (84, 330), "单因素方差分析 · Tukey 同时区间 · 二因素交互作用", 22, MUTED, role="sans")

    # Key equations
    formula(
        draw,
        (84, 424),
        r"SST = SSB + SSW, \quad F = \frac{MSB}{MSW} = 7.80",
        28,
        WHITE,
        anchor="lm",
        color_map=COLOR_MAP,
    )
    formula(
        draw,
        (84, 502),
        r"(\bar{x}_j - \bar{x}_i) \pm q_{\alpha, \;k, \;\nu} \;\sqrt{\frac{MSW}{n}}",
        26,
        BLUE,
        anchor="lm",
        color_map=COLOR_MAP,
    )

    # Bottom subtitle line
    draw.line((84, 616, 1196, 616), fill=FAINT, width=1)
    label(draw, (84, 648), "从洛桑麦田到三剂量试验与 AI 多配置消融 · 第 10 章可视化", 20, MINT, role="sans_bold")

    # Right hero emblem: three dose curves + Tukey simultaneous CI bars
    def _paint_emblem(d, m, s):
        draw_anova_emblem_hi(d, m, s, 932.0, 326.0, 384.0, 248.0, phase=0.4, alpha=1.0)

    aa_overlay(draw, (715, 165, 1185, 515), _paint_emblem)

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
    episode_code="S5E06",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "《钟形之外》数理统计专题第 6 集（S5E06）：方差分析与多重比较（第 10 章 §10.1–§10.3）。"
        "包含 1919 费雪洛桑实验站肖像、贯穿 54 人三中心试验中心 1 全部三剂量组（对照 -3 / 低剂量 +2 / 高剂量 +4，总均值 +1）、"
        "SST=SSB+SSW（306=156+150）零跳步推导、单因素 ANOVA 表与 F(2,15)=7.80 右尾 p=0.0048、"
        "一万轮全局零假设 FWER 膨胀模拟（11.5%/19.3%/33.8% vs Tukey 5%）、Tukey HSD 同时 95% 区间（半宽 4.74）、"
        "§10.3 两因素 2×2 交互均值图（平行 0 vs 非平行 +10）、AI 4 配置消融同时比较、以及生统三类比较层级（总体 F / Dunnett / Tukey / FDR）。"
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
