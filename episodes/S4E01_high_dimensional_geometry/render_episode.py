"""Animate, audit, generate cover, and export the full CineKit S4E01 episode.

Uses `cinekit.episode.EpisodeSpec` and `run_episode_cli` for unified preview,
hard audit, review packet creation, parallel render, and chapter export.

Usage (from repository root):
    python -m episodes.S4E01_high_dimensional_geometry.episode_audio
    python -m episodes.S4E01_high_dimensional_geometry.render_episode --cover
    python -m episodes.S4E01_high_dimensional_geometry.render_episode --stills
    python -m episodes.S4E01_high_dimensional_geometry.render_episode --audit-preview
    python -m episodes.S4E01_high_dimensional_geometry.render_episode
    python -m episodes.S4E01_high_dimensional_geometry.render_episode --audit-final
"""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, find_reference_stills, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_almost_orthogonal,
    draw_distance_collapse,
    draw_gaussian_soap_bubble,
    draw_jl_lemma_proof,
    draw_jl_lemma_statement,
    draw_orange_peel_paradox,
    draw_sphere_cube_corner,
)
from .scenes_act3_4 import (
    draw_llm_embedding_superposition,
    draw_outro,
    draw_scrna_curse,
    draw_scrna_pipeline_rescue,
    draw_takeaway,
)
from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    HEIGHT,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    WIDTH,
    aa_overlay,
    draw_dashed_line,
    draw_glow_polyline_hi,
    formula,
    label,
    render_scene_frame,
    rich_label,
    sim_data,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E01_高维空间的反直觉几何_钟形之外.mp4"

TITLES = {
    "orange_peel_paradox": "高维橘子几乎全是皮",
    "sphere_cube_corner": "捅穿盒子的中心小球",
    "gaussian_soap_bubble": "高斯肥皂泡：密度最高处空无一物",
    "distance_collapse": "距离坍塌：最近邻与最远邻一样远",
    "almost_orthogonal": "维度奇迹：随机向量几乎两两正交",
    "jl_lemma_statement": "1984 JL 引理：与原维度无关的奇迹",
    "jl_lemma_proof": "零跳步证明 JL 引理：三步封盘",
    "llm_embedding_superposition": "4096 维大模型 Embedding 与叠加假说",
    "scrna_curse": "单细胞 20,000 维空间：欧氏距离失灵",
    "scrna_pipeline_rescue": "单细胞破局：HVG → PCA → 局部邻域图",
    "takeaway": "灾难与奇迹：同一枚硬币的两面",
    "outro": "结语",
}

DRAWERS = {
    "orange_peel_paradox": draw_orange_peel_paradox,
    "sphere_cube_corner": draw_sphere_cube_corner,
    "gaussian_soap_bubble": draw_gaussian_soap_bubble,
    "distance_collapse": draw_distance_collapse,
    "almost_orthogonal": draw_almost_orthogonal,
    "jl_lemma_statement": draw_jl_lemma_statement,
    "jl_lemma_proof": draw_jl_lemma_proof,
    "llm_embedding_superposition": draw_llm_embedding_superposition,
    "scrna_curse": draw_scrna_curse,
    "scrna_pipeline_rescue": draw_scrna_pipeline_rescue,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every distinct visual layout in S4E01
STILL_BEATS = [
    ("01_orange_peel_morph", "orange_peel_paradox", 1),
    ("02_orange_peel_bellman", "orange_peel_paradox", 3),
    ("03_sphere_cube_ratio", "sphere_cube_corner", 1),
    ("04_corner_ball_poke", "sphere_cube_corner", 3),
    ("05_gaussian_soap_bubble", "gaussian_soap_bubble", 3),
    ("06_distance_collapse", "distance_collapse", 2),
    ("07_almost_orthogonal", "almost_orthogonal", 3),
    ("08_jl_statement", "jl_lemma_statement", 2),
    ("09_jl_proof_emp", "jl_lemma_proof", 3),
    ("10_llm_superposition", "llm_embedding_superposition", 2),
    ("11_scrna_curse", "scrna_curse", 2),
    ("12_scrna_knn_rescue", "scrna_pipeline_rescue", 3),
    ("13_takeaway", "takeaway", 1),
    ("14_outro", "outro", 1),
]


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage Season 4 Premiere cover (cover.jpg)."""
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Top branding
    label(draw, (84, 58), "钟形之外", 26, WHITE, "serif_heavy")
    label(draw, (220, 62), "S4E01 · 第四季首播 · 高维空间的反直觉几何", 20, BLUE, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 148), "1000 维橘子，", 56, WHITE, "serif_heavy")
    label(draw, (84, 224), "99.996% 全是皮？", 56, GOLD, "serif_heavy")
    label(draw, (84, 316), "从高斯肥皂泡、JL 引理证明到 4096 维大模型与单细胞测序", 22, MUTED, "sans")

    # Signature glowing JL + almost-orthogonal formula
    formula(draw, (84, 408), r"k = O\left(\frac{\ln N}{\varepsilon^2}\right) \quad\quad \text{SD}(\cos\theta) = \frac{1}{\sqrt{d}}", 28, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 514), "维度灾难   ·   高斯肥皂泡   ·   JL 引理证明   ·   大模型叠加   ·   单细胞降维", 18, BLUE, "sans_bold")

    # Right hero visual: Glowing High-D Gaussian Soap Bubble + 4096D Angle Needle Overlay
    cx, cy, R = 972, 318, 132
    rng = np.random.default_rng(40100)
    angles = rng.uniform(0.0, 2.0 * math.pi, size=180)
    jit = rng.normal(0.0, 3.6, size=180)

    def _paint_hero(d, m, s):
        # Outer glowing soap-bubble band
        d.ellipse((*m(cx - R - 10, cy - R - 10), *m(cx + R + 10, cy + R + 10)), outline=(*VIOLET, 62), width=max(8, int(22 * s)))
        d.ellipse((*m(cx - R, cy - R), *m(cx + R, cy + R)), outline=(*GOLD, 240), width=max(2, int(2.8 * s)))
        # Almost-orthogonal crossing rays inside the hollow core
        for ang_deg, col_r in ((-12, BLUE), (78, MINT), (-102, BLUE), (168, MINT)):
            rad = math.radians(ang_deg)
            p1 = (cx + (R - 14) * math.cos(rad), cy + (R - 14) * math.sin(rad))
            draw_dashed_line(d, m(cx, cy), m(*p1), (*col_r, 155), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))
        # Glowing samples tightly hugging the shell
        for ang, rj in zip(angles, jit):
            rr = R + rj
            px = cx + rr * math.cos(ang)
            py = cy + rr * math.sin(ang)
            col_p = MINT if abs(rj) < 3.0 else GOLD
            d.ellipse((*m(px - 2.4, py - 2.4), *m(px + 2.4, py + 2.4)), fill=(*col_p, 235))
        # Hollow origin cross
        d.line((*m(cx - 8, cy), *m(cx + 8, cy)), fill=(*CORAL, 240), width=max(2, int(2.2 * s)))
        d.line((*m(cx, cy - 8), *m(cx, cy + 8)), fill=(*CORAL, 240), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (812, 158, 1134, 478), _paint_hero)
    label(draw, (cx, cy + 28), "中心空无一物", 16, CORAL, role="sans_bold", anchor="mm")
    rich_label(draw, (cx, 480), "高斯肥皂泡 √d  ×  几乎两两正交 90°", 18, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(972, 318),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


def build_spec() -> EpisodeSpec:
    refs = find_reference_stills(
        HERE.parent,
        candidates=(
            ("S3E07_adaptive_trials_bandits/work/episode/stills", ("contact_sheet.jpg",)),
            ("S3E06_causal_inference_simpson_paradox/work/episode/stills", ("contact_sheet.jpg",)),
        ),
        limit=2,
    )
    return EpisodeSpec(
        episode_code="S4E01",
        episode_dir=HERE,
        work_dir=WORK,
        final_mp4_name=FINAL_MP4_NAME,
        titles=TITLES,
        still_beats=STILL_BEATS,
        render_fn=render_frame,
        reference_stills=refs,
        extra_texts=(
            "钟形之外",
            "S4E01",
            "高维橘子几乎全是皮",
            "捅穿盒子的中心小球",
            "高斯肥皂泡：密度最高处空无一物",
            "距离坍塌：最近邻和最远邻一样远",
            "维度奇迹：随机向量几乎两两正交",
            "1984 JL 引理：与原维度无关的奇迹",
            "零跳步证明 JL 引理：三步封盘",
            "4096 维 Embedding：塞下人类语义的魔法",
            "单细胞 20,000 维空间：欧氏距离为何失灵？",
            "单细胞破局三板斧：HVG → PCA → 局部邻域图",
            "灾难与奇迹：同一枚硬币的两面",
            "“三维直觉让我们畏惧高维的荒原；",
            "唯有几何与概率，能看见荒原尽头的奇迹。”",
            "Richard Bellman",
            "Johnson & Lindenstrauss",
            "Anthropic",
            "BeyondTheBell",
        ),
        context_notes=(
            "S4E01《高维空间的反直觉几何：维度灾难与奇迹》（第四季首播）："
            "含高维橘子皮 (1-0.01)^1000=0.0043% 与 1961 Bellman 徽章；"
            "超球体积 d=5 达峰 (5.264) 归零、球盒比断崖与 10 维角球中心小球 r=2.162>2 捅穿外盒动画；"
            "高斯肥皂泡卡方集中律与 d=1000 径向针尖（95.5% 浮在 √d±√2）；"
            "Beyer/Aggarwal 距离坍塌（N=400 实测 D_max/D_min 从 77.3× 暴跌至 1.07×）；"
            "高维几乎正交性推导与 4096D 实测（SD=0.89°，2000 向量最大偏离仅 4.75°）及指数容量；"
            "1984 JL 引理声明与三步零跳步证明（旋转不变性消去 d + 卡方切尔诺夫界 + 联合界），"
            "以及 20,000D→k={50,200,800} 盲投实测（k=800 时 100% 锁入 ±10%）；"
            "4096D 大模型叠加假说（2D 五边形 vs 4096D 四倍过载 ReLU 滤除串扰）与余弦检索；"
            "单细胞 20,000 维免疫细胞仿真（Raw 59.8% → HVG 82.5% → PCA 10D + kNN 97.8% 及四群发光流形网络）。"
        ),
        fingerprint_paths=(
            HERE / "styles.py",
            HERE / "scenes_act1_2.py",
            HERE / "scenes_act3_4.py",
            HERE / "render_episode.py",
            HERE / "work" / "sim_data.json",
        ),
    )


def main():
    argv = list(sys.argv[1:])
    if "--cover" in argv:
        render_cover()
        argv = [a for a in argv if a != "--cover"]
        if not argv:
            return
    run_episode_cli(build_spec(), argv=argv)


if __name__ == "__main__":
    main()
