"""Animate, audit, generate cover, and export the full CineKit S4E05 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S4E05_contrastive_learning_mutual_info.episode_audio
    python -m episodes.S4E05_contrastive_learning_mutual_info.render_episode --stills
    python -m episodes.S4E05_contrastive_learning_mutual_info.render_episode --cover
    python -m episodes.S4E05_contrastive_learning_mutual_info.render_episode --audit-preview
    python -m episodes.S4E05_contrastive_learning_mutual_info.render_episode
    python -m episodes.S4E05_contrastive_learning_mutual_info.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_alignment_uniformity,
    draw_contrastive_hook,
    draw_infonce_formula,
    draw_mi_lower_bound_proof,
    draw_nce_partition_trick,
    draw_temperature_batch_dynamics,
)
from .scenes_act3_4 import (
    draw_bio_crossmodal_sim,
    draw_bio_multimodal_bridge,
    draw_outro,
    draw_rag_vector_retrieval,
    draw_simclr_clip_architecture,
    draw_takeaway,
)
from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    draw_hypersphere_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E05_对比学习与互信息_让图像文字和蛋白说同一种语言_钟形之外.mp4"

TITLES = {
    "contrastive_hook": "2010→2021：万物如何同语",
    "nce_partition_trick": "绕开配分函数：噪声对比估计",
    "infonce_formula": "InfoNCE 损失：从二分类到 N 选 1",
    "mi_lower_bound_proof": "零跳步绝杀：互信息严格下界",
    "alignment_uniformity": "超球面几何：对齐性与均匀性",
    "temperature_batch_dynamics": "温度系数 τ 与大 Batch 生死线",
    "simclr_clip_architecture": "双塔崛起：从 SimCLR 到 CLIP",
    "rag_vector_retrieval": "给大模型装外脑：向量检索与 RAG",
    "bio_multimodal_bridge": "生命跨模态：蛋白、分子与病理",
    "bio_crossmodal_sim": "实测：病理切片与空间转录组对齐",
    "takeaway": "一张蓝图：对比学习的统一法则",
    "outro": "结语",
}

DRAWERS = {
    "contrastive_hook": draw_contrastive_hook,
    "nce_partition_trick": draw_nce_partition_trick,
    "infonce_formula": draw_infonce_formula,
    "mi_lower_bound_proof": draw_mi_lower_bound_proof,
    "alignment_uniformity": draw_alignment_uniformity,
    "temperature_batch_dynamics": draw_temperature_batch_dynamics,
    "simclr_clip_architecture": draw_simclr_clip_architecture,
    "rag_vector_retrieval": draw_rag_vector_retrieval,
    "bio_multimodal_bridge": draw_bio_multimodal_bridge,
    "bio_crossmodal_sim": draw_bio_crossmodal_sim,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S4E05
STILL_BEATS = [
    ("01_hook_modalities", "contrastive_hook", 2),
    ("02_decade_timeline", "contrastive_hook", 3),
    ("03_nce_partition", "nce_partition_trick", 2),
    ("04_infonce_sphere", "infonce_formula", 2),
    ("05_infonce_matrix", "infonce_formula", 3),
    ("06_mi_lower_bound", "mi_lower_bound_proof", 4),
    ("07_align_uniform", "alignment_uniformity", 3),
    ("08_tau_tradeoff", "temperature_batch_dynamics", 3),
    ("09_simclr_clip", "simclr_clip_architecture", 3),
    ("10_rag_retrieval", "rag_vector_retrieval", 2),
    ("11_bio_bridge", "bio_multimodal_bridge", 3),
    ("12_bio_spatial_sim", "bio_crossmodal_sim", 3),
    ("13_takeaway", "takeaway", 1),
    ("14_outro", "outro", 1),
]

EXTRA_TEXTS = (
    "钟形之外",
    "S4E05",
    "2010→2021 · 万物如何说同一种语言",
    "绕开配分函数：噪声对比估计 NCE",
    "InfoNCE 损失：从二分类到 N 选 1",
    "零跳步绝杀：推导出互信息严格下界",
    "超球面几何：对齐性与均匀性",
    "温度系数 τ 与大 Batch 的生死线",
    "双塔崛起：从 SimCLR 到 CLIP",
    "给大模型装外脑：向量检索与 RAG",
    "生命跨模态：蛋白、分子与病理切片",
    "实测：病理切片与空间转录组对齐",
    "一张蓝图：对比学习的统一法则",
    "“表象千差万别，",
    "共同的语义，终会在对比的引力中彼此认出。”",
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
    label(draw, (220, 62), "S4E05 · 对比学习与互信息", 20, BLUE, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 146), "对比学习与互信息：", 52, WHITE, "serif_heavy")
    label(draw, (84, 222), "让万物说同一种语言", 52, GOLD, "serif_heavy")
    label(draw, (84, 310), "零跳步推导出 InfoNCE 互信息下界、温度 τ、CLIP、RAG 与生命跨模态", 20, MUTED, "sans")

    # Signature glowing formula (unified semantic coloring with episode frames)
    formula(draw, (84, 410), r"I(X; Y) \;\ge\; \log N \;-\; \mathcal{L}_{\text{InfoNCE}}", 34, WHITE, anchor="lm")

    # Bottom tags
    label(draw, (84, 518), "NCE   ·   InfoNCE   ·   对齐与均匀   ·   CLIP / RAG   ·   ProtST / BLEEP", 17, BLUE, "sans_bold")

    # Right hero visual: Glowing Hypersphere Cross-Modal Alignment Emblem
    def _paint_hero(d, m, s):
        draw_hypersphere_emblem_hi(d, m, s, 962, 294, r=138, phase=0.28, alpha=1.0)

    aa_overlay(draw, (780, 128, 1146, 464), _paint_hero)
    label(draw, (962, 466), "图像 · 文字 · 蛋白  ≡  共享超球面", 17, GOLD, "sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(962, 294),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S4E05",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S4E05《对比学习与互信息：让图像、文字和蛋白说同一种语言》：包含 2010 Gutmann & Hyvärinen 噪声对比估计 NCE"
        "绕开配分函数 Z(θ) 的 1D 双峰能量模型实测（零积分估出 log Z = 2.194 vs 真值 2.240，误差 2.06%）；"
        "2018 InfoNCE 公式拆解、超球面引力斥力与 N×N 对角矩阵点亮；"
        "无需大 N 近似、借 S2E04 吉布斯不等式 D_KL ≥ 0 与链式法则四步严格证出 I(X;Y) ≥ log N - L_InfoNCE，"
        "并在 4 维相关高斯(ρ=0.92，真实 I=3.747 nats) 实测 N=4→2048 捕获率 34.6%→98.6%；"
        "Wang & Isola (ICML 2020) 对齐性与均匀性公式 + S^1 圆周实测（无负样本坍缩 32.5% vs InfoNCE 100.0%）；"
        "温度系数 τ 硬负样本梯度权重分布（τ=0.03 Top-1 独吞 93.1% vs τ=0.07 68.5% vs τ=1.00 11.1%）与含假负样本的倒 U 型准确率曲线；"
        "SimCLR（4,096 批次、ImageNet 线性评估 76.5%）与 CLIP（4 亿图文对、32,768 批次、零样本 76.2%）双塔架构；"
        "RAG 向量检索 300 篇含干扰库实测（Recall@1 20.0% → 82.7% → 98.0%，假段落误导 80.0% → 2.0%）；"
        "生命科学跨模态三大里程碑（ProtST 54.9 万蛋白-文本、MoleculeSTM 28 万+ 分子-文本、CONCH 117 万+ 病理图文 & BLEEP 空间组学）；"
        "480 肿瘤微环境点位 H&E ↔ 空间转录组教学仿真（12×12 热图对齐前 Recall@10 6.7% → 对齐后 75.0%，4 标志基因预测平均 r 0.608 → 0.750）；"
        "四柱蓝图 + S4E06 Scaling Laws 预告与结语。"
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
