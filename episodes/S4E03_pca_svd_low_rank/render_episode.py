"""Animate, audit, generate cover, and export the full CineKit S4E03 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S4E03_pca_svd_low_rank.episode_audio
    python -m episodes.S4E03_pca_svd_low_rank.render_episode --stills
    python -m episodes.S4E03_pca_svd_low_rank.render_episode --cover
    python -m episodes.S4E03_pca_svd_low_rank.render_episode --audit-preview
    python -m episodes.S4E03_pca_svd_low_rank.render_episode
    python -m episodes.S4E03_pca_svd_low_rank.render_episode --audit-final
"""

import sys
import math
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_eckart_young_theorem,
    draw_lagrange_eigen_proof,
    draw_pca_two_faces_pythagoras,
    draw_pearson_1901_hook,
    draw_rank_energy_spectrum,
    draw_svd_geometry_dance,
)
from .scenes_act3_4 import (
    draw_lora_gpt3_and_sim,
    draw_lora_intrinsic_rank,
    draw_outro,
    draw_scrna_alra_gene_modules,
    draw_scrna_svd_mp_law,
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
    draw_svd_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E03_PCA_SVD与低秩世界的奥秘_钟形之外.mp4"

TITLES = {
    "pearson_1901_hook": "1901 皮尔逊的垂直拟合",
    "pca_two_faces_pythagoras": "勾股定理：最小误差即最大方差",
    "lagrange_eigen_proof": "拉格朗日乘子与特征分解",
    "svd_geometry_dance": "奇异值分解：旋转、拉伸、再旋转",
    "eckart_young_theorem": "Eckart–Young 最佳低秩定理",
    "rank_energy_spectrum": "低秩压缩与奇异值骤降实测",
    "lora_intrinsic_rank": "大模型微调之谜与 LoRA 骨架",
    "lora_gpt3_and_sim": "LoRA 实测：万倍压缩反超全量",
    "scrna_svd_mp_law": "单细胞去噪与 Marchenko–Pastur",
    "scrna_alra_gene_modules": "ALRA 保留真零与基因模块",
    "takeaway": "一张蓝图：低秩世界的秩序",
    "outro": "结语",
}

DRAWERS = {
    "pearson_1901_hook": draw_pearson_1901_hook,
    "pca_two_faces_pythagoras": draw_pca_two_faces_pythagoras,
    "lagrange_eigen_proof": draw_lagrange_eigen_proof,
    "svd_geometry_dance": draw_svd_geometry_dance,
    "eckart_young_theorem": draw_eckart_young_theorem,
    "rank_energy_spectrum": draw_rank_energy_spectrum,
    "lora_intrinsic_rank": draw_lora_intrinsic_rank,
    "lora_gpt3_and_sim": draw_lora_gpt3_and_sim,
    "scrna_svd_mp_law": draw_scrna_svd_mp_law,
    "scrna_alra_gene_modules": draw_scrna_alra_gene_modules,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S4E03
STILL_BEATS = [
    ("01_pearson_orth", "pearson_1901_hook", 2),
    ("02_century_timeline", "pearson_1901_hook", 3),
    ("03_pythagoras_pca", "pca_two_faces_pythagoras", 2),
    ("04_lagrange_eigen", "lagrange_eigen_proof", 3),
    ("05_svd_dance", "svd_geometry_dance", 3),
    ("06_eckart_young", "eckart_young_theorem", 3),
    ("07_rank_gallery", "rank_energy_spectrum", 2),
    ("08_lora_arch", "lora_intrinsic_rank", 3),
    ("09_lora_gpt3_sim", "lora_gpt3_and_sim", 3),
    ("10_scrna_mp_gd", "scrna_svd_mp_law", 3),
    ("11_scrna_alra_mod", "scrna_alra_gene_modules", 3),
    ("12_takeaway", "takeaway", 1),
    ("13_outro", "outro", 1),
]

EXTRA_TEXTS = (
    "钟形之外", "S4E03",
    "1901 · 皮尔逊的垂直拟合",
    "勾股定理：最小误差即最大方差",
    "拉格朗日乘子与协方差特征分解",
    "奇异值分解：旋转、拉伸、再旋转",
    "Eckart–Young 最佳低秩逼近定理",
    "低秩压缩与奇异值骤降实测",
    "大模型微调之谜与 LoRA 低秩骨架",
    "LoRA 实测：万倍压缩为何反超全量？",
    "单细胞矩阵去噪与 Marchenko–Pastur 边界",
    "ALRA 保留生物真零与基因共表达模块",
    "一张蓝图：低秩世界的底层秩序",
    "“高维表象千头万绪，",
    "真正的规律往往藏在极低的秩里。”",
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
    label(draw, (220, 62), "S4E03 · PCA、SVD 与低秩世界的奥秘", 20, BLUE, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 148), "只训万分之一参数，", 54, WHITE, "serif_heavy")
    label(draw, (84, 224), "凭什么撬动千亿大模型？", 54, GOLD, "serif_heavy")
    label(draw, (84, 316), "从 1901 皮尔逊正交、Eckart–Young 定理到 LoRA 与单细胞去噪", 21, MUTED, "sans")

    # Signature glowing SVD low-rank formula
    formula(draw, (84, 412), r"X \;=\; U \Sigma V^T \;\approx\; \sum_{i=1}^{k} \sigma_i u_i v_i^T", 32, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 520), "PCA 推导   ·   SVD 几何   ·   Eckart–Young 证明   ·   LoRA 微调   ·   单细胞 ALRA", 18, BLUE, "sans_bold")

    # Right hero visual: Glowing SVD Ellipse + Singular Value Cliff Bars
    def _paint_hero(d, m, s):
        draw_svd_emblem_hi(d, m, s, 964, 286, 152, 62, -0.34, alpha=1.0)
        # Compact glowing singular value cliff below ellipse
        svs = [1.0, 0.72, 0.48, 0.30, 0.14, 0.08, 0.06, 0.05]
        bx0, by1 = 816, 466
        for i, v in enumerate(svs):
            x = bx0 + i * 38
            bh = v * 72
            col_b = GOLD if i < 4 else CORAL
            d.rectangle((*m(x, by1 - bh), *m(x + 24, by1)), fill=(*col_b, 220 if i < 4 else 115))
        d.line((*m(bx0 - 10, by1), *m(bx0 + 8 * 38, by1)), fill=(*FAINT, 215), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (780, 140, 1170, 488), _paint_hero)
    label(draw, (964, 490), "低秩奇异谱：前 k 项锁住几乎全部规律", 17, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(964, 290),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S4E03",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S4E03《PCA、SVD 与低秩世界的奥秘》：包含 1901 卡尔·皮尔逊垂直拟合 vs OLS 对比与 1910 真迹肖像、"
        "百年低秩时间轴；勾股定理统一最小垂直误差与最大投影方差（动态扫角）；零跳步拉格朗日乘子推导出 Su=λu 与"
        "协方差椭圆（PC1 90.2%）；3B1B 三步 SVD 几何华尔兹（旋转 Vᵀ → 拉伸 Σ → 再旋转 U）；"
        "1936 Eckart-Young 最佳低秩定理及四行维度交集证明；72×72 矩阵 Rank 1/3/6 压缩画廊（Rank 6 以 16.8% 存储锁住 98.5% 能量）；"
        "2021 Aghajanyan 内在维度与 LoRA 架构（冻结 W₀，A 高斯 B 零初始化，推理零延迟合并）；"
        "Hu et al. (ICLR 2022) GPT-3 175B 真实战绩（4.7M 参数即 0.0027%，MNLI 91.7% 反超全量 89.5%）+ d=64 有限样本微调 U 曲线"
        "（Rank 4 测试 MSE 0.0182 vs 全量过拟合 0.0990 恶化 5.4×）；"
        "400 细胞 × 800 基因单细胞 Marchenko-Pastur 噪声海（16.90）+ Gavish-Donoho 阈值（19.59）精准揪出 5 根生物尖峰（RMSE 直降 86.3%）；"
        "2022 Linderman ALRA 负尾镜像阈值将生物真零保留从普通 SVD 的 0.3% 拉回 95.0%（脱落 100% 找回、相关 0.954）+ 右奇异向量 V 基因共表达模块与 U 免疫细胞散点；"
        "四柱蓝图总结与 S4E04《Attention 的统计真相》预告。"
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
