"""Animate, audit, generate cover, and export the full CineKit S4E06 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S4E06_scaling_laws.episode_audio
    python -m episodes.S4E06_scaling_laws.render_episode --stills
    python -m episodes.S4E06_scaling_laws.render_episode --cover
    python -m episodes.S4E06_scaling_laws.render_episode --audit-preview
    python -m episodes.S4E06_scaling_laws.render_episode
    python -m episodes.S4E06_scaling_laws.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_lagrange_compute_optimal,
    draw_loss_anatomy_6nd,
    draw_optimal_exponents_envelope,
    draw_why_power_laws_spectrum,
    draw_zipf_power_law_hook,
)
from .scenes_act3_4 import (
    draw_data_wall_repetition,
    draw_inference_optimal_overtraining,
    draw_kaplan_vs_chinchilla,
    draw_outro,
    draw_protein_scaling_esm2,
    draw_single_cell_scaling_bottleneck,
    draw_takeaway,
)
from .styles import (
    BLUE,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    draw_scaling_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E06_大模型的ScalingLaws算力数据与幂律_钟形之外.mp4"

TITLES = {
    "zipf_power_law_hook": "1935 齐夫定律与双对数直线",
    "loss_anatomy_6nd": "损失三分解与算力 6ND",
    "lagrange_compute_optimal": "拉格朗日求解最优算力分配",
    "optimal_exponents_envelope": "最优幂指数与包络线定理",
    "why_power_laws_spectrum": "为什么误差恰好服从幂律？",
    "kaplan_vs_chinchilla": "Kaplan vs Chinchilla 世纪修正",
    "inference_optimal_overtraining": "超越 Chinchilla：推理经济学",
    "data_wall_repetition": "高质量数据墙与重复饱和",
    "protein_scaling_esm2": "蛋白质大模型 ESM-2 的进化幂律",
    "single_cell_scaling_bottleneck": "单细胞基础模型：噪声底板与瓶颈",
    "takeaway": "一张蓝图：算力、数据与秩序",
    "outro": "结语",
}

DRAWERS = {
    "zipf_power_law_hook": draw_zipf_power_law_hook,
    "loss_anatomy_6nd": draw_loss_anatomy_6nd,
    "lagrange_compute_optimal": draw_lagrange_compute_optimal,
    "optimal_exponents_envelope": draw_optimal_exponents_envelope,
    "why_power_laws_spectrum": draw_why_power_laws_spectrum,
    "kaplan_vs_chinchilla": draw_kaplan_vs_chinchilla,
    "inference_optimal_overtraining": draw_inference_optimal_overtraining,
    "data_wall_repetition": draw_data_wall_repetition,
    "protein_scaling_esm2": draw_protein_scaling_esm2,
    "single_cell_scaling_bottleneck": draw_single_cell_scaling_bottleneck,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S4E06
STILL_BEATS = [
    ("01_zipf_power_law", "zipf_power_law_hook", 2),
    ("02_shannon_timeline", "zipf_power_law_hook", 3),
    ("03_loss_6nd_stack", "loss_anatomy_6nd", 2),
    ("04_lagrange_tangent", "lagrange_compute_optimal", 3),
    ("05_envelope_frontier", "optimal_exponents_envelope", 3),
    ("06_spectrum_integral", "why_power_laws_spectrum", 3),
    ("07_kaplan_chinchilla", "kaplan_vs_chinchilla", 3),
    ("08_inference_llama3", "inference_optimal_overtraining", 2),
    ("09_data_wall_epochs", "data_wall_repetition", 3),
    ("10_protein_esm2", "protein_scaling_esm2", 3),
    ("11_single_cell_floor", "single_cell_scaling_bottleneck", 3),
    ("12_takeaway", "takeaway", 1),
    ("13_outro", "outro", 1),
]

EXTRA_TEXTS = (
    "钟形之外", "S4E06",
    "1935 · 齐夫定律与双对数直线",
    "损失三分解与算力总账 6ND",
    "拉格朗日求解最优算力分配",
    "最优幂指数与包络线定理",
    "为什么误差恰好服从幂律？",
    "Kaplan vs Chinchilla 世纪修正",
    "超越 Chinchilla：推理经济学与过训练",
    "高质量数据墙与多轮重复饱和",
    "进化尺度上的幂律：蛋白质大模型 ESM-2",
    "亿级单细胞模型：为何撞上噪声底板？",
    "一张蓝图：算力、数据与秩序的边界",
    "“堆砌规模并不是盲目的暴力，",
    "真正决定天花板的，是数据里尚未被读懂的秩序。”",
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
    label(draw, (220, 62), "S4E06 · 大模型的 Scaling Laws：算力、数据与幂律", 20, GOLD, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 148), "算力放大百万倍，", 54, WHITE, "serif_heavy")
    label(draw, (84, 224), "损失为何走出直线？", 54, GOLD, "serif_heavy")
    label(draw, (84, 316), "从齐夫幂律、拉格朗日最优分配到 Chinchilla、数据墙与生物基础模型", 21, MUTED, "sans")

    # Signature glowing Scaling Law formula
    formula(draw, (84, 414), r"L(N, D) \;=\; E \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}", 34, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 520), "6ND 算力账   ·   拉格朗日推导   ·   Chinchilla 修正   ·   数据墙   ·   ESM-2 / 单细胞", 18, BLUE, "sans_bold")

    # Right hero visual: Glowing log-log power-law envelope emblem
    def _paint_hero(d, m, s):
        draw_scaling_emblem_hi(d, m, s, 964, 316, 166, 112, phase=0.55, alpha=1.0)

    aa_overlay(draw, (780, 180, 1170, 460), _paint_hero)
    label(draw, (964, 476), "多尺度训练曲线托出金色幂律下包络", 17, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(964, 310),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S4E06",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S4E06《大模型的 Scaling Laws：算力、数据与幂律》：包含 1935 齐夫定律双对数直线与尺度不变性、"
        "1951 克劳德·香农 MIT 1958 公有领域肖像与百年时间轴；C≈6ND 前向 2N + 反向 4N 算力拆解与 "
        "L(N,D)=E+A/N^α+B/D^β 三层误差堆叠；零跳步拉格朗日乘子推导黄金平衡 αA/N^α = βB/D^β 及等算力相切等高线；"
        "闭式推导 a=β/(α+β)、b=α/(α+β) 与多尺度训练曲线下包络直线；重尾特征谱尾积分证明幂律误差（γ=1.5/2.0/2.5 斜率精确核验）与流形维数 4/d；"
        "2020 Kaplan (C^0.73) vs 2022 Chinchilla (C^0.50, 20 tok/param) 世纪修正与同算力 Gopher 280B (60.0%) vs Chinchilla 70B (67.5%) 对决；"
        "全生命周期推理经济学 C_total=6ND_train+2ND_infer 最优尺寸左移仿真与 Meta Llama 3 8B (15T, 94× 过训练)；"
        "Epoch AI (ICML 2024) 300T 文本数据墙与 Muennighoff (NeurIPS 2023) 多轮重复饱和曲线（4 轮 93.1%，渐近上限 16.39×）；"
        "蛋白质大模型 ESM-2 (Science 2023, 8M→15B) 困惑度下降与 ESMFold 3D 折叠涌现（CAMEO 0.83 / CASP14 0.68）及 Cheng et al. (NeurIPS 2024) 宏基因组多样性实证；"
        "单细胞基础模型 10k→100M 细胞对比仿真（高散粒噪声底板 E_shot=0.68 + 冗余仅降 5.0% vs 深测序+扰动多样性大降 21.4%）；"
        "四柱蓝图总结、全系列终章 S4E07《共形预测》预告与极简发光包络结语。"
    ),
    extra_texts=EXTRA_TEXTS,
    fingerprint_paths=[
        HERE / "styles.py",
        HERE / "scenes_act1_2.py",
        HERE / "scenes_act3_4.py",
        HERE / "render_episode.py",
        HERE / "work" / "sim_data.json",
    ],
)


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--cover" in raw_argv:
        render_cover()
        raw_argv = [a for a in raw_argv if a != "--cover"]
        if not raw_argv:
            return
    run_episode_cli(SPEC, argv=raw_argv)


if __name__ == "__main__":
    main()
