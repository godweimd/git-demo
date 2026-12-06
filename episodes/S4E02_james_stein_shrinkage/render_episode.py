"""Animate, audit, generate cover, and export the full CineKit S4E02 episode.

Reuses `EpisodeSpec` and `run_episode_cli` from `cinekit.episode`.

Usage (from repository root):
    python -m episodes.S4E02_james_stein_shrinkage.episode_audio
    python -m episodes.S4E02_james_stein_shrinkage.render_episode --stills
    python -m episodes.S4E02_james_stein_shrinkage.render_episode --cover
    python -m episodes.S4E02_james_stein_shrinkage.render_episode --audit-preview
    python -m episodes.S4E02_james_stein_shrinkage.render_episode
    python -m episodes.S4E02_james_stein_shrinkage.render_episode --audit-final
"""

import argparse
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_baseball_1970,
    draw_empirical_bayes_view,
    draw_geometry_overlength,
    draw_js_formula_intro,
    draw_risk_dominance_proof,
    draw_stein_lemma_proof,
    draw_stein_paradox_hook,
)
from .scenes_act3_4 import (
    draw_bio_deseq2_lfc,
    draw_bio_limma_eb,
    draw_llm_shrinkage_modern,
    draw_outro,
    draw_ridge_weight_decay,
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
    draw_shrinkage_emblem_hi,
    formula,
    label,
    render_s4e02_frame,
    sim_data,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E02_JamesStein悖论与收缩估计_钟形之外.mp4"

TITLES = {
    "stein_paradox_hook": "1956 斯坦因的惊世悖论",
    "baseball_1970": "1970 棒球 18 人收缩奇迹",
    "geometry_overlength": "高维几何：观测为何必然过长？",
    "js_formula_intro": "James-Stein 公式与正部修正",
    "stein_lemma_proof": "斯坦因引理：分部积分消去真值",
    "risk_dominance_proof": "三行绝杀：一致风险占优证明",
    "empirical_bayes_view": "经验贝叶斯与“克莱门特难题”",
    "ridge_weight_decay": "岭回归与大模型 Weight Decay",
    "llm_shrinkage_modern": "大模型里的现代收缩家族",
    "bio_limma_eb": "基因芯片与 limma 调节 t 统计量",
    "bio_deseq2_lfc": "RNA-seq 与 DESeq2 倍数收缩",
    "takeaway": "一张蓝图：高维收缩",
    "outro": "结语",
}

DRAWERS = {
    "stein_paradox_hook": draw_stein_paradox_hook,
    "baseball_1970": draw_baseball_1970,
    "geometry_overlength": draw_geometry_overlength,
    "js_formula_intro": draw_js_formula_intro,
    "stein_lemma_proof": draw_stein_lemma_proof,
    "risk_dominance_proof": draw_risk_dominance_proof,
    "empirical_bayes_view": draw_empirical_bayes_view,
    "ridge_weight_decay": draw_ridge_weight_decay,
    "llm_shrinkage_modern": draw_llm_shrinkage_modern,
    "bio_limma_eb": draw_bio_limma_eb,
    "bio_deseq2_lfc": draw_bio_deseq2_lfc,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every major visual layout in S4E02
STILL_BEATS = [
    ("01_stein_hook_gate", "stein_paradox_hook", 2),
    ("02_century_timeline", "stein_paradox_hook", 3),
    ("03_baseball_1970", "baseball_1970", 2),
    ("04_geometry_overlen", "geometry_overlength", 3),
    ("05_js_formula_pos", "js_formula_intro", 3),
    ("06_stein_lemma", "stein_lemma_proof", 2),
    ("07_risk_dominance", "risk_dominance_proof", 3),
    ("08_empirical_bayes", "empirical_bayes_view", 2),
    ("09_clemente_problem", "empirical_bayes_view", 3),
    ("10_ridge_adamw", "ridge_weight_decay", 2),
    ("11_llm_shrinkage", "llm_shrinkage_modern", 2),
    ("12_bio_limma", "bio_limma_eb", 3),
    ("13_bio_deseq2", "bio_deseq2_lfc", 3),
    ("14_takeaway_s4", "takeaway", 1),
    ("15_outro", "outro", 1),
]

EXTRA_TEXTS = [
    "钟形之外",
    "S4E02",
    "三维以上，样本均值不再最优？",
    "1970 棒球 18 人：向均值收缩的奇迹",
    "高维几何破案：观测为何必然过长？",
    "James-Stein 公式与正部修正",
    "斯坦因引理：一行分部积分消去真值",
    "三行绝杀：风险处处严格低于样本均值",
    "经验贝叶斯：为什么“借力”真的有效？",
    "岭回归与大模型 Weight Decay",
    "现代大模型里的收缩家族",
    "基因芯片与 limma：向群体借方差",
    "RNA-seq 与 DESeq2：倍数变化收缩",
    "一张蓝图：高维收缩贯通三个世界",
    "“在喧嚣的高维世界里，向群体适度低头，",
    "不是妥协，而是抵御噪声的智慧。”",
]


def render_frame(t, context):
    return render_s4e02_frame(t, context, TITLES, DRAWERS)


def render_cover():
    """Render a clean 1280x720 3B1B dark-stage cover (cover.jpg) for S4E02."""
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image

    # Top branding bar
    label(draw, (84, 56), "钟形之外", 26, WHITE, "serif_heavy")
    label(draw, (220, 60), "S4E02 · 第四季 · James-Stein 悖论与收缩估计", 20, BLUE, "sans_bold")
    draw.line((84, 100, 1196, 100), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 146), "三维以上，", 60, WHITE, "serif_heavy")
    label(draw, (84, 224), "样本均值不再最优？", 56, GOLD, "serif_heavy")
    label(draw, (84, 316), "1956 斯坦因悖论 · 三行风险绝杀 · AdamW 与 limma / DESeq2", 21, MUTED, "sans")

    # Signature semantic-colored James-Stein equation
    formula(
        draw,
        (84, 412),
        r"\hat{\theta}_{JS} = \left(1 - \frac{(p-2)\sigma^2}{‖X‖^2}\right) X",
        31,
        WHITE,
        anchor="lm",
    )

    # Bottom keywords
    draw.rounded_rectangle((84, 514, 90, 552), radius=3, fill=MINT)
    label(draw, (106, 533), "1970 棒球实证  ·  经验贝叶斯  ·  岭回归  ·  转录组收缩", 19, BLUE, "sans_bold", anchor="lm")

    # Right hero visual: Concentric shrinkage hypersphere emblem + exact risk curves inset
    rc = sim_data()["risk_curves"]
    s_grid = rc["s_grid"]
    curves = rc["curves"]
    bx0, by0, bx1, by1 = 768, 174, 1170, 444

    def _paint_hero(d, m, s):
        # Subtle shrinkage emblem cleanly seated in the open lower-right dark area below the curves
        draw_shrinkage_emblem_hi(d, 1084, 344, 62, m, s, alpha=128, phase=0.8)

        # Risk axes & MLE = 1.0 red ceiling
        d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 225), width=max(2, int(2.2 * s)))
        d.line((*m(bx0, by0), *m(bx0, by1)), fill=(*FAINT, 225), width=max(2, int(2.2 * s)))
        draw_dashed_line(d, m(bx0, by0), m(bx1, by0), (*CORAL, 240), width=max(2, int(2.6 * s)), dash=int(9 * s), gap=int(6 * s))

        for p_str, col_c, w_c in (("3", BLUE, 2.4), ("5", VIOLET, 2.6), ("10", GOLD, 3.0), ("20", MINT, 3.8)):
            pts = [
                m(bx0 + (bx1 - bx0) * (xv / 3.0), by1 - (by1 - by0) * yv)
                for xv, yv in zip(s_grid, curves[p_str]["js"])
            ]
            draw_glow_polyline_hi(d, pts, col_c, s, width=w_c, alpha=250, glow=(p_str == "20"))

    aa_overlay(draw, (754, 156, 1188, 460), _paint_hero)
    label(draw, (bx1 - 4, by0 - 16), "样本均值 MLE = 1.00", 17, CORAL, role="sans_bold", anchor="rb")
    label(draw, (bx0 + 18, by0 + 28), "p = 3", 15, BLUE, role="math_bold")
    label(draw, (bx0 + 162, by1 - 66), "p = 10  (-80%)", 16, GOLD, role="math_bold")
    label(draw, (bx0 + 162, by1 - 36), "p = 20  (-90%)", 17, MINT, role="math_bold")
    label(draw, (968, 472), "任意真值 θ 下，收缩风险全线压在红线之下", 18, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(968, 310),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S4E02",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    extra_texts=EXTRA_TEXTS,
    context_notes=(
        "S4E02《James-Stein 悖论：三维以上，样本均值不再最优》：涵盖 1956 Stein 不可容许性震动与 1809 高斯 / "
        "1950 沃德 / 1956-61 斯坦因与詹姆斯 / 1975 埃弗隆百年时间轴；1970 MLB 18 名球员真实数据收缩"
        "（SSE 0.0753 → 0.0213，下降 71.7%，3.53×，16/18 更准）；高维噪声正交与勾股过长几何证明（p=10 93.5%, p=50 100%）；"
        "James-Stein 公式、(p-2) 三维门槛与 Baranchik 正部截断 JS+；Stein 引理零跳步分部积分证明；"
        "SURE 恒等式三行绝杀风险一致占优证明与 p=3,5,10,20 精确非中心卡方风险曲线；"
        "Efron & Morris 经验贝叶斯层次图解与克莱门特难题；高维岭回归 SVD 主轴收缩、n=75/p=45 仿真（MSE 2.347→1.254，-46.6%）与 AdamW；"
        "大模型现代收缩家族（标签平滑、LoRA 衰减、多任务/MoE 借力）；"
        "20,000 基因 n=3/组 limma 经验贝叶斯调节 t 统计量（Top-500 假阳性 155→70，Top-1000 真阳性 +126，AUC 0.916→0.943）；"
        "2,500 基因 RNA-seq DESeq2 动态 MA-plot（低计数假尖峰 37→0 清零，高计数幅值保留 89.0%，LFC MSE -45.8%）；"
        "一张蓝图与第四季路线图（预告 S4E03 PCA/SVD）及纯黑金句收束。"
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
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--cover", action="store_true", help="Render 1280x720 episode cover.jpg")
    known, remaining = pre.parse_known_args()
    if known.cover:
        render_cover()
        if not remaining:
            return
    run_episode_cli(SPEC, remaining)


if __name__ == "__main__":
    main()
