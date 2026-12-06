"""Animate, audit, generate cover, and export the full CineKit S4E04 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S4E04_attention_kernel_regression.episode_audio
    python -m episodes.S4E04_attention_kernel_regression.render_episode --stills
    python -m episodes.S4E04_attention_kernel_regression.render_episode --cover
    python -m episodes.S4E04_attention_kernel_regression.render_episode --audit-preview
    python -m episodes.S4E04_attention_kernel_regression.render_episode
    python -m episodes.S4E04_attention_kernel_regression.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_bandwidth_bias_var,
    draw_kde_to_nw_proof,
    draw_nw_1964_hook,
    draw_nw_is_attention,
    draw_softmax_gradient_death,
    draw_sqrt_d_variance_proof,
)
from .scenes_act3_4 import (
    draw_attention_learnable_kernel,
    draw_grn_attention_perturbation,
    draw_kernel_trick_linear_attn,
    draw_outro,
    draw_single_cell_gene_sentence,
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
    draw_kernel_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E04_Attention的统计真相_核回归重生_钟形之外.mp4"

TITLES = {
    "nw_1964_hook": "1964 地球两端的核回归",
    "kde_to_nw_proof": "零跳步：从核密度到核回归",
    "bandwidth_bias_var": "带宽与温度：偏方差拉锯战",
    "nw_is_attention": "一行变形：核回归就是 Attention",
    "sqrt_d_variance_proof": "为什么要除以 √d？方差推导",
    "softmax_gradient_death": "Softmax 饱和与梯度死亡实测",
    "attention_learnable_kernel": "从固定核到可学习多头投影",
    "kernel_trick_linear_attn": "核技巧突围：突破 N² 复杂度",
    "single_cell_gene_sentence": "细胞即句子：Geneformer 与 scFoundation",
    "grn_attention_perturbation": "基因调控网络与虚拟敲除实测",
    "takeaway": "一张蓝图：跨世纪的平滑哲学",
    "outro": "结语",
}

DRAWERS = {
    "nw_1964_hook": draw_nw_1964_hook,
    "kde_to_nw_proof": draw_kde_to_nw_proof,
    "bandwidth_bias_var": draw_bandwidth_bias_var,
    "nw_is_attention": draw_nw_is_attention,
    "sqrt_d_variance_proof": draw_sqrt_d_variance_proof,
    "softmax_gradient_death": draw_softmax_gradient_death,
    "attention_learnable_kernel": draw_attention_learnable_kernel,
    "kernel_trick_linear_attn": draw_kernel_trick_linear_attn,
    "single_cell_gene_sentence": draw_single_cell_gene_sentence,
    "grn_attention_perturbation": draw_grn_attention_perturbation,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S4E04
STILL_BEATS = [
    ("01_nw_1964_fit", "nw_1964_hook", 2),
    ("02_century_timeline", "nw_1964_hook", 3),
    ("03_kde_to_nw", "kde_to_nw_proof", 3),
    ("04_bandwidth_u", "bandwidth_bias_var", 2),
    ("05_nw_is_attn", "nw_is_attention", 3),
    ("06_sqrt_d_var", "sqrt_d_variance_proof", 3),
    ("07_softmax_death", "softmax_gradient_death", 3),
    ("08_multihead_asym", "attention_learnable_kernel", 3),
    ("09_linear_kernel", "kernel_trick_linear_attn", 2),
    ("10_gene_sentence", "single_cell_gene_sentence", 3),
    ("11_grn_rescue", "grn_attention_perturbation", 3),
    ("12_takeaway", "takeaway", 1),
    ("13_outro", "outro", 1),
]

EXTRA_TEXTS = (
    "钟形之外", "S4E04",
    "1964 · 地球两端的核回归",
    "零跳步：从核密度到核回归",
    "带宽与温度：偏方差拉锯战",
    "一行变形：核回归就是 Attention",
    "为什么要除以 √d？方差推导",
    "Softmax 饱和与梯度死亡实测",
    "从固定核到可学习多头投影",
    "核技巧突围：突破 N² 复杂度",
    "细胞即句子：Geneformer 与 scFoundation",
    "基因调控网络与虚拟敲除实测",
    "一张蓝图：跨世纪的平滑哲学",
    "“算法迭代半个世纪，",
    "不变的是在高维噪声中，寻找最值得信赖的邻居。”",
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
    label(draw, (220, 62), "S4E04 · Attention 的统计真相", 20, BLUE, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 148), "Attention 的统计真相：", 52, WHITE, "serif_heavy")
    label(draw, (84, 224), "1964 年的核回归重生", 52, GOLD, "serif_heavy")
    label(draw, (84, 314), "零跳步推导出核平滑等价、√d 救活梯度、线性核与单细胞基因大模型", 20, MUTED, "sans")

    # Signature glowing formula
    formula(draw, (84, 412), r"\text{Attention}(Q,K,V) \;=\; \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V", 29, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 520), "Nadaraya–Watson   ·   除以 √d 推导   ·   线性注意力   ·   Geneformer   ·   scFoundation", 17, BLUE, "sans_bold")

    # Right hero visual: Glowing Gaussian Kernel-Attention Emblem
    def _paint_hero(d, m, s):
        draw_kernel_emblem_hi(d, m, s, 962, 296, rx=158, ry=98, phase=0.22, alpha=1.0)

    aa_overlay(draw, (776, 136, 1152, 460), _paint_hero)
    label(draw, (962, 456), "高斯核局部加权  ≡  缩放点积注意力", 17, GOLD, "sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(962, 296),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S4E04",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S4E04《Attention 的统计真相：1964 年的核回归重生》：包含 1964 年 Nadaraya 与 Watson 地球两端独立提出"
        "非参数核回归的对比实测（OLS MSE 0.5456 vs NW 0.0606 降 88.9%）与 1964→2015→2017→2019 半世纪时间轴；"
        "零跳步四行微积分从条件期望与 Parzen–Rosenblatt 联合核密度推出 Nadaraya–Watson 加权平均 + 二维切片图；"
        "44 组带噪样本三带宽对比（h=0.045 过拟合 0.1107 / h*=0.191 最优 0.0606 / h=1.05 欠拟合 0.3491）与偏方差 U 型曲线；"
        "一行高斯核平方展开与模长约消瞬间变身 Attention，d=16 机器精度验证误差仅 2.78e-17；"
        "零跳步证明 Var(qᵀk)=d（直接呼应 S1E01/E03）与两万次采样分布爆炸（d=512 方差 505.6 → 除以 √d 稳守 0.988）；"
        "d=512 Softmax 独热坍缩实测（未缩放单点 99.97%、归一化熵暴跌至 0.048、梯度范数跌至 0.088 vs 缩放稳守 0.870 与 0.241）；"
        "可学习非对称投影 W_Q/W_K/W_V 与多头并行核回归；核特征映射 φ(q)ᵀφ(k) 结合律突破 O(N²) 内存墙（N=19,264 基因降 301×）；"
        "单细胞生物基础模型 Geneformer（Nature 2023，~3,000 万细胞排名编码）与 scFoundation（Nature Methods 2024，5,000 万细胞、1 亿参数、19,264 基因）；"
        "600 模拟心肌细胞 × 12 基因 GRN 实测（皮尔逊 AUROC 0.860、MYH6–TNNT2 假相关 0.777 vs 自注意力 AUROC 0.985 锁定 GATA4 0.384）"
        "与虚拟敲除逆转排行前四锁定主控 TF；四柱蓝图与 S4E05《对比学习与互信息》预告。"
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
