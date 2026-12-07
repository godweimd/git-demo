"""Animate, audit, generate cover, and export S5E08: Experimental Design & Orthogonal Arrays.

Usage (from repository root):
    python -m episodes.S5E08_experimental_design.episode_audio
    python -m episodes.S5E08_experimental_design.render_episode --stills
    python -m episodes.S5E08_experimental_design.render_episode --cover
    python -m episodes.S5E08_experimental_design.render_episode --audit-preview
    python -m episodes.S5E08_experimental_design.render_episode
    python -m episodes.S5E08_experimental_design.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_anova_saturated_trap,
    draw_confounding_c_and_ab,
    draw_full_factorial_vs_l4,
    draw_hook_block_and_cube,
    draw_range_analysis_worked,
    draw_three_principles,
)
from .scenes_act3_4 import (
    draw_ai_config_screening,
    draw_biostat_workflow_design,
    draw_replicates_unlock_error,
    draw_series_finale_recap,
)
from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    CUBE_VERTS,
    FAINT,
    GOLD,
    L4_VERT_INDICES,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    draw_factorial_cube_hi,
    formula,
    label,
    project_3d,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E08_三个因素八种搭配做四种能看出什么_试验设计_钟形之外.mp4"

TITLES = {
    "hook_block_and_cube": "从三中心区组，到八个组合的难题",
    "three_principles": "§12.1 试验设计三原则：重复、随机、区组",
    "full_factorial_vs_l4": "§12.2 从 8 点全因子到正交表 L4(2³)",
    "range_analysis_worked": "§12.3 直观极差分析：手算 10、6、2",
    "confounding_c_and_ab": "省掉一半试验的代价：C 与 A×B 混杂",
    "anova_saturated_trap": "§12.4 为什么饱和正交表算不出 F 值？",
    "replicates_unlock_error": "加入独立重复：拆出纯误差与 F 检验",
    "ai_config_screening": "AI 对照：三项二水平配置的快速筛选",
    "biostat_workflow_design": "生统落地：曝光、平滑与阈值的正交校准",
    "series_finale_recap": "全集收束与《从样本到结论》完结地图",
}

DRAWERS = {
    "hook_block_and_cube": draw_hook_block_and_cube,
    "three_principles": draw_three_principles,
    "full_factorial_vs_l4": draw_full_factorial_vs_l4,
    "range_analysis_worked": draw_range_analysis_worked,
    "confounding_c_and_ab": draw_confounding_c_and_ab,
    "anova_saturated_trap": draw_anova_saturated_trap,
    "replicates_unlock_error": draw_replicates_unlock_error,
    "ai_config_screening": draw_ai_config_screening,
    "biostat_workflow_design": draw_biostat_workflow_design,
    "series_finale_recap": draw_series_finale_recap,
}

STILL_BEATS = [
    ("01_hook_fisher", "hook_block_and_cube", 3),
    ("02_hook_cube", "hook_block_and_cube", 5),
    ("03_three_principles", "three_principles", 6),
    ("04_l4_tetrahedron", "full_factorial_vs_l4", 7),
    ("05_range_10_6_2", "range_analysis_worked", 7),
    ("06_confounding_cube", "confounding_c_and_ab", 4),
    ("07_two_worlds", "confounding_c_and_ab", 7),
    ("08_saturated_trap", "anova_saturated_trap", 6),
    ("09_replicates_f_test", "replicates_unlock_error", 7),
    ("10_ai_screening", "ai_config_screening", 6),
    ("11_biostat_calib", "biostat_workflow_design", 7),
    ("12_finale_quote", "series_finale_recap", 5),
]

EXTRA_TEXTS = (
    "钟形之外", "S5E08",
    "三个因素有八种搭配，做四种能看出什么？",
    "数理统计专题《从样本到结论》第 8 集（收官）",
    "真正严谨的结论，从来不是事后算出来的，",
    "而是从设计第一个试验开始，就埋下了秩序。",
)


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage episode cover (cover.jpg)."""
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Top branding
    label(draw, (84, 58), "钟形之外", 26, WHITE, "serif_heavy")
    label(draw, (220, 62), "S5E08", 21, GOLD, "math_bold")
    label(draw, (1196, 62), "数理统计专题 · 从样本到结论 08（收官）", 20, MUTED, "sans", anchor="rt")
    draw.line((84, 108, 1196, 108), fill=FAINT, width=1)

    # Left main headline
    label(draw, (84, 168), "三个因素八种搭配，", 50, WHITE, "serif_heavy")
    label(draw, (84, 240), "做四种能看出什么？", 52, GOLD, "serif_heavy")
    label(draw, (84, 330), "正交表 L4(2³) · 极差 10/6/2 · 混杂与独立重复", 22, MUTED, "sans")

    # Hero formulas
    formula(draw, (84, 420), r"L_4(2^3):\; 8 \rightarrow 4,\quad C \equiv -A\times B", 30, WHITE, anchor="lm", color_map=COLOR_MAP)
    formula(draw, (84, 492), r"R = (10,\; 6,\; 2) \quad\cdot\quad F = (40.0,\; 14.4,\; 1.6)", 24, MINT, anchor="lm", color_map=COLOR_MAP)

    # Bottom bar (stops cleanly left of Little Sigma for generous clearance)
    draw.line((84, 578, 1040, 578), fill=FAINT, width=1)
    label(draw, (84, 608), "教材第 12 章 §12.1–12.4 · 大模型筛选与成像校准 · 零跳步可视化", 20, BLUE, "sans_bold")

    # Right hero visual: Glowing 3D factorial cube with inscribed L4(2^3) golden tetrahedron
    cx, cy, sc = 898.0, 314.0, 98.0
    yaw, pitch = 0.62, 0.36

    def _hero_cube(d, m, s):
        draw_factorial_cube_hi(
            d, m, s, cx, cy, sc,
            yaw=yaw, pitch=pitch,
            highlight_l4=1.0,
            show_tetra=1.0,
            show_axes=True,
            dim_non_l4=True,
        )

    aa_overlay(draw, (648, 118, 1170, 520), _hero_cube)

    # Axis & tetrahedron legend
    p_a = project_3d(1.34, -1.12, -1.12, cx, cy, sc, yaw=yaw, pitch=pitch)
    p_b = project_3d(-1.12, 1.34, -1.12, cx, cy, sc, yaw=yaw, pitch=pitch)
    p_c = project_3d(-1.12, -1.12, 1.34, cx, cy, sc, yaw=yaw, pitch=pitch)
    label(draw, (p_a[0], p_a[1]), "A", 21, GOLD, "math_bold", anchor="mm")
    label(draw, (p_b[0], p_b[1]), "B", 21, BLUE, "math_bold", anchor="mm")
    label(draw, (p_c[0], p_c[1]), "C", 21, MINT, "math_bold", anchor="mm")

    l4_y_tags = [(0, "y=10", (0, 24)), (3, "y=14", (-4, -24)), (5, "y=18", (28, -18)), (6, "y=26", (28, 20))]
    for v_idx, ytxt, (ox, oy) in l4_y_tags:
        vx, vy, vz = CUBE_VERTS[v_idx]
        sx, sy, _ = project_3d(vx, vy, vz, cx, cy, sc, yaw=yaw, pitch=pitch)
        label(draw, (sx + ox, sy + oy), ytxt, 17, GOLD, "math_bold", anchor="mm")

    label(draw, (868, 546), "金点 = L4(2³) 四组试验  ·  蓝点 = 省去的四组", 17, MUTED, anchor="mm")

    # Mascot in bottom-right (clean clearance below bottom rule & away from legend/A-axis)
    image = ck.draw_sigma_creature(
        image,
        (1176, 636),
        scale=0.55,
        t=0.0,
        mood="eureka",
        look_at=(915, 326),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)


SPEC = EpisodeSpec(
    episode_code="S5E08",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S5E08 数理统计专题第 8 集（收官）：第 12 章试验设计 §12.1 三原则（54 人三中心随机区组）、"
        "§12.2 全因子 8 点立方体与正交表 L4(2^3) 内接正四面体、§12.3 响应 (10,14,18,26) 手算极差 (10,6,2)、"
        "C 与 A×B 混杂及两不可区分世界、§12.4 饱和表 df_e=0 与独立重复 r=2 解锁 MS_e=5.0 及 F 检验、"
        "AI 三配置筛选与验证、生物统计成像曝光/平滑/阈值正交校准，以及《从样本到结论》八集收官地图。"
    ),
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
