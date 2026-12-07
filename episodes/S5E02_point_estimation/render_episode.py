"""Animate, audit, generate cover, and export the full CineKit S5E02 episode.

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S5E02_point_estimation.sim_check
    python -m episodes.S5E02_point_estimation.episode_audio
    python -m episodes.S5E02_point_estimation.render_episode --stills
    python -m episodes.S5E02_point_estimation.render_episode --cover
    python -m episodes.S5E02_point_estimation.render_episode --audit-preview
    python -m episodes.S5E02_point_estimation.render_episode
    python -m episodes.S5E02_point_estimation.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_hook_two_answers,
    draw_maximum_likelihood,
    draw_method_of_moments,
    draw_sampling_dist_race,
    draw_unbiased_correction,
)
from .scenes_act3_4 import (
    draw_ai_bounded_latency,
    draw_biostat_variance_n_vs_n1,
    draw_biostat_variance_tradeoff,
    draw_evaluation_criteria,
    draw_outro_bridge,
)
from .styles import (
    BLUE,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    draw_estimation_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S5E02_同一批数据为什么能估出不同的答案_点估计与评价_钟形之外.mp4"

TITLES = {
    "hook_two_answers": "同一批数据，怎么算出三个答案？",
    "method_of_moments": "矩估计：用样本矩对齐总体矩",
    "maximum_likelihood": "最大似然：为什么不能直接求导？",
    "unbiased_correction": "无偏校正：从最大值推出 8.75",
    "sampling_dist_race": "三条抽样分布同台对决",
    "evaluation_criteria": "估计量三把尺子与 MSE 分解",
    "ai_bounded_latency": "AI 对照：合成有界延迟的上界估计",
    "biostat_variance_n_vs_n1": "生统落地：方差为何除以 n−1？",
    "biostat_variance_tradeoff": "小样本代价：无偏、MSE 与置信口径",
    "outro_bridge": "全集收束与 S5E03 预告",
}

DRAWERS = {
    "hook_two_answers": draw_hook_two_answers,
    "method_of_moments": draw_method_of_moments,
    "maximum_likelihood": draw_maximum_likelihood,
    "unbiased_correction": draw_unbiased_correction,
    "sampling_dist_race": draw_sampling_dist_race,
    "evaluation_criteria": draw_evaluation_criteria,
    "ai_bounded_latency": draw_ai_bounded_latency,
    "biostat_variance_n_vs_n1": draw_biostat_variance_n_vs_n1,
    "biostat_variance_tradeoff": draw_biostat_variance_tradeoff,
    "outro_bridge": draw_outro_bridge,
}

# Representative (scene, step) beats covering every visual layout in S5E02
STILL_BEATS = [
    ("01_hook_three_answers", "hook_two_answers", 2),
    ("02_pearson_fisher", "hook_two_answers", 3),
    ("03_mom_balance", "method_of_moments", 2),
    ("04_mom_boundary_flaw", "method_of_moments", 3),
    ("05_mle_cliff", "maximum_likelihood", 3),
    ("06_unbiased_gaps", "unbiased_correction", 3),
    ("07_sampling_race", "sampling_dist_race", 3),
    ("08_criteria_decay", "evaluation_criteria", 2),
    ("09_mse_bars", "evaluation_criteria", 4),
    ("10_ai_latency_sim", "ai_bounded_latency", 3),
    ("11_biostat_n_vs_n1", "biostat_variance_n_vs_n1", 4),
    ("12_biostat_tradeoff", "biostat_variance_tradeoff", 3),
    ("13_outro_epigram", "outro_bridge", 2),
]

EXTRA_TEXTS = (
    "钟形之外",
    "S5E02",
    "同一批数据，为什么能估出不同的答案？",
    "第一招 · 矩估计：用样本矩对齐总体矩",
    "第二招 · 最大似然：为什么不能直接求导？",
    "第三招 · 无偏校正：从最大值推出 8.75",
    "三条抽样分布同台对决",
    "好估计量的三把尺子与均方误差（MSE）",
    "AI 对照：合成有界延迟的上界估计",
    "生统落地：方差估计为什么除以 n−1？",
    "小样本的代价：无偏、MSE 与置信口径",
    "下集预告 · S5E03：把一个点扩成区间",
    "单次样本只是随机世界投下的一道影子；",
    "评判一个估计量，永远要看它在重复抽样里画出的形状。",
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
    label(draw, (220, 62), "S5E02 · 数理统计专题第 2 集 · 点估计与估计量评价", 20, GOLD, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 148), "同一批数据，", 54, WHITE, "serif_heavy")
    label(draw, (84, 224), "为何估出三个答案？", 54, GOLD, "serif_heavy")
    label(draw, (84, 316), "矩估计、最大似然与无偏校正同台对决：看懂偏差、方差、MSE 与 n−1", 20, MUTED, "sans")

    # Signature glowing MSE decomposition formula
    formula(draw, (84, 414), r"\text{MSE}(\hat{\theta}) = \text{Var}(\hat{\theta}) + \text{Bias}(\hat{\theta})^2", 34, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 520), "矩估计 9   ·   最大似然 7   ·   无偏校正 8.75   ·   AI 有界延迟   ·   临床 n−1", 18, BLUE, "sans_bold")

    # Right hero visual: Glowing 3-estimator density emblem
    def _paint_hero(d, m, s):
        draw_estimation_emblem_hi(d, m, s, 964, 320, half_w=146, half_h=96, phase=0.55, alpha=1.0)

    aa_overlay(draw, (780, 170, 1150, 470), _paint_hero)
    label(draw, (964, 476), "三条抽样分布对齐真值 θ，一眼读出准与稳", 17, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(964, 320),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S5E02",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S5E02《同一批数据，为什么能估出不同的答案？》（数理统计专题第 2 集 · 第 7 章 §7.1–§7.2）："
        "开场用 4 个均匀样本 (2,4,5,7) 给出矩估计 9、最大似然 7、无偏校正 8.75 三个冲突答案，"
        "并排展示 1894 卡尔·皮尔逊（Pearson）与 1912–1922 费雪（Fisher）公有领域典藏肖像；"
        "矩估计用 U(0,θ) 重心天平推出 2x̄=9，并用 (1,1,1,9) 算出 6<9 暴露边界漏洞；"
        "最大似然画出 L(θ)=θ⁻⁴·1{θ≥7} 悬崖递减曲线，解释为何边界依赖参数时不能硬套导数为零；"
        "无偏校正零跳步推导 P(X_(n)≤x)=(x/θ)^n → f_M(x)=nx^{n-1}/θ^n → E[X_(n)]=nθ/(n+1) 与 n+1 段等长空隙几何图，推出 (5/4)×7=8.75；"
        "5000 轮模拟重复试验（θ=10, n=4）将三条精确抽样密度沿金色真值虚线垂直对齐，直观读出偏差与方差；"
        "§7.2 三把尺子（无偏性、有效性 1/n² vs 1/n、相合性）与 MSE=Var+Bias² 堆叠柱账本（8.33 vs 6.67 vs 4.17，附最优缩放 4.00）；"
        "AI 合成有界延迟仿真 U(0, 80 ms), n=8, 4000 轮对比 RMSE（16.3 / 11.9 / 8.9 ms）与 MLE 100% 低估超时 SLA 风险；"
        "生统主场回归 54 人三中心虚构试验中心 1 低剂量组 6 人 (-3,-1,1,3,5,7), SS=70，对比除以 6（11.67）与除以 5（14.00），"
        "零跳步证明 Σ(X_i−μ)²=Σ(X_i−x̄)²+n(x̄−μ)² ⇒ E[SS]=(n−1)σ²；"
        "5000 轮 N(2, 16) 验证缩放卡方密度、MSE 反转（78.2 vs 102.4）与 95% t₅ 置信区间覆盖率（93.5% vs 95.0%），并明确组内口径边界；"
        "结尾四柱复盘、预告 S5E03 置信区间 [-1.927, 5.927] 并以纯黑极简金句收尾。"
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
