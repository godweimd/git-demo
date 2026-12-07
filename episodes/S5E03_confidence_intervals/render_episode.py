"""Animate, audit, generate cover, and export S5E03: Confidence Intervals.

Usage (from repository root):
    python -m episodes.S5E03_confidence_intervals.episode_audio
    python -m episodes.S5E03_confidence_intervals.render_episode --stills
    python -m episodes.S5E03_confidence_intervals.render_episode --cover
    python -m episodes.S5E03_confidence_intervals.render_episode --audit-preview
    python -m episodes.S5E03_confidence_intervals.render_episode
    python -m episodes.S5E03_confidence_intervals.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_coverage_100_sim,
    draw_misconception_and_knobs,
    draw_pivot_idea_z_to_t,
    draw_point_to_interval_hook,
    draw_t5_critical_and_calc,
    draw_t_pivot_inversion,
)
from .scenes_act3_4 import (
    draw_ai_benchmark_ci,
    draw_biostat_mean_ci_revisit,
    draw_outro_bridge,
    draw_proportion_ci_example,
)
from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    draw_ci_bar_hi,
    draw_dashed_line,
    formula,
    label,
    render_scene_frame,
    sim_data,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E03_95置信区间的95从哪来_区间估计_钟形之外.mp4"

TITLES = {
    "point_to_interval_hook": "点估计之后：这个数字有多准？",
    "pivot_idea_z_to_t": "枢轴量法：从已知 σ 到未知 σ",
    "t_pivot_inversion": "四行零跳步移项：构造均值区间",
    "t5_critical_and_calc": "手算低剂量六人：[-1.927, 5.927]",
    "coverage_100_sim": "模拟 100 条区间：95% 的真实含义",
    "misconception_and_knobs": "破除头号误解与区间宽度三旋钮",
    "ai_benchmark_ci": "AI 对照：逐题配对分差与区间",
    "biostat_mean_ci_revisit": "生统落地：解读小样本均值区间",
    "proportion_ci_example": "§7.4 总体率区间：20/100 短算例",
    "outro_bridge": "全集收束与下集预告",
}

DRAWERS = {
    "point_to_interval_hook": draw_point_to_interval_hook,
    "pivot_idea_z_to_t": draw_pivot_idea_z_to_t,
    "t_pivot_inversion": draw_t_pivot_inversion,
    "t5_critical_and_calc": draw_t5_critical_and_calc,
    "coverage_100_sim": draw_coverage_100_sim,
    "misconception_and_knobs": draw_misconception_and_knobs,
    "ai_benchmark_ci": draw_ai_benchmark_ci,
    "biostat_mean_ci_revisit": draw_biostat_mean_ci_revisit,
    "proportion_ci_example": draw_proportion_ci_example,
    "outro_bridge": draw_outro_bridge,
}

STILL_BEATS = [
    ("01_hook_portraits", "point_to_interval_hook", 5),
    ("02_pivot_z_to_t", "pivot_idea_z_to_t", 6),
    ("03_t_inversion", "t_pivot_inversion", 6),
    ("04_t5_worked_calc", "t5_critical_and_calc", 7),
    ("05_coverage_100", "coverage_100_sim", 7),
    ("06_misconception", "misconception_and_knobs", 6),
    ("07_ai_forest_ci", "ai_benchmark_ci", 6),
    ("08_biostat_ci", "biostat_mean_ci_revisit", 5),
    ("09_proportion_ci", "proportion_ci_example", 7),
    ("10_outro_duality", "outro_bridge", 3),
    ("11_outro_quote", "outro_bridge", 4),
]

EXTRA_TEXTS = (
    "钟形之外", "S5E03",
    "95% 置信区间的 95% 从哪来？",
    "数理统计专题《从样本到结论》第 3 集",
    "点估计给出最可能的落点，置信区间诚实丈量误差疆界；",
    "95% 的底气，藏在每一次重复抽样的长期秩序里。",
)


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage episode cover (cover.jpg)."""
    cov = sim_data()["coverage_sim"]
    intervals = cov["intervals_100"][:28]
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Top branding
    label(draw, (84, 58), "钟形之外", 26, WHITE, "serif_heavy")
    label(draw, (220, 62), "S5E03", 21, GOLD, "math_bold")
    label(draw, (1196, 62), "数理统计专题 · 从样本到结论 03", 20, MUTED, "sans", anchor="rt")
    draw.line((84, 108, 1196, 108), fill=FAINT, width=1)

    # Left main headline
    label(draw, (84, 174), "95% 置信区间的", 54, WHITE, "serif_heavy")
    label(draw, (84, 248), "95% 从哪来？", 56, GOLD, "serif_heavy")
    label(draw, (84, 342), "t 枢轴量移项 · 100 轮覆盖模拟 · 总体率对照", 23, MUTED, "sans")

    # Hero formula (strictly supported mini-LaTeX tokens only)
    formula(draw, (84, 434), r"\bar{X} \pm t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}", 38, WHITE, anchor="lm", color_map=COLOR_MAP)
    formula(draw, (84, 504), r"[-1.927,\; 5.927] \quad\cdot\quad [0.122,\; 0.278]", 25, MINT, anchor="lm", color_map=COLOR_MAP)

    # Bottom bar
    draw.line((84, 578, 1196, 578), fill=FAINT, width=1)
    label(draw, (84, 608), "教材第 7 章 §7.3–§7.4 · 大模型榜单区间与 54 人试验 · 零跳步可视化", 20, BLUE, "sans_bold")

    # Right hero visual: Glowing 28-round confidence interval cascade straddling fixed golden mu = 2
    bx0, by0, bx1, by1 = 720.0, 162.0, 1178.0, 520.0
    xmin, xmax = -6.0, 10.0

    def px(v: float) -> float:
        return bx0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * (bx1 - bx0)

    def _hero_ci(d, m, s):
        mx = px(2.0)
        draw_dashed_line(d, m(mx, by0), m(mx, by1), (*GOLD, 235), width=max(2, int(2.6 * s)), dash=8 * s, gap=6 * s)
        for idx, item in enumerate(intervals):
            ry = by0 + 12 + idx * ((by1 - by0 - 24) / (len(intervals) - 1))
            col = MINT if item["covered"] else CORAL
            draw_ci_bar_hi(
                d, m, s,
                px(item["lo"]), px(item["hi"]), px(item["mean"]), ry, col,
                alpha=0.92 if item["covered"] else 1.0,
                cap_h=3.6, line_w=2.4 if item["covered"] else 3.0, dot_r=3.0,
            )

    aa_overlay(draw, (708, 150, 1190, 534), _hero_ci)
    label(draw, (px(2.0), 146), "固定真值 μ = 2", 18, GOLD, "sans_bold", anchor="mm")
    label(draw, (948, 546), "绿 = 覆盖真值  ·  红 = 漏掉真值", 18, MUTED, anchor="mm")

    # Mascot in bottom-right
    image = ck.draw_sigma_creature(
        image,
        (1168, 616),
        scale=0.62,
        t=0.0,
        mood="eureka",
        look_at=(948, 340),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)


SPEC = EpisodeSpec(
    episode_code="S5E03",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes="S5E03 数理统计专题第 3 集：§7.3 正态总体均值区间估计（t 枢轴量四行移项、[-1.927, 5.927]、100 轮覆盖演示与误解拆解）、AI 榜单配对区间、54 人试验低剂量组解读与 §7.4 总体率短算例 [0.122, 0.278]。",
    extra_texts=EXTRA_TEXTS,
    fingerprint_paths=(
        HERE / "styles.py",
        HERE / "scenes_act1_2.py",
        HERE / "scenes_act3_4.py",
        HERE / "render_episode.py",
        HERE / "sim_check.py",
        HERE / "work" / "sim_data.json",
    ),
)


def main() -> None:
    if "--cover" in sys.argv:
        render_cover()
        return
    run_episode_cli(SPEC)


if __name__ == "__main__":
    main()
