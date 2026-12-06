"""Animate, audit, generate cover, and export the full CineKit S4E07 episode (Series Finale).

Reuses `cinekit.episode.EpisodeSpec` and `run_episode_cli`.

Usage (from repository root):
    python -m episodes.S4E07_conformal_prediction.episode_audio
    python -m episodes.S4E07_conformal_prediction.render_episode --stills
    python -m episodes.S4E07_conformal_prediction.render_episode --cover
    python -m episodes.S4E07_conformal_prediction.render_episode --audit-preview
    python -m episodes.S4E07_conformal_prediction.render_episode
    python -m episodes.S4E07_conformal_prediction.render_episode --audit-final
"""

import sys
from pathlib import Path

from PIL import ImageDraw

import cinekit as ck
from cinekit.episode import EpisodeSpec, run_episode_cli

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_adaptive_sets_aps_cqr,
    draw_exchangeability_idea,
    draw_finite_sample_proof,
    draw_nonconformity_split,
    draw_overconfident_hook,
    draw_shift_and_limits,
)
from .scenes_act3_4 import (
    draw_drug_toxicity_mondrian,
    draw_episode_takeaway,
    draw_llm_conformal_hallucination,
    draw_medical_pathology_triage,
    draw_outro,
    draw_series_finale_map,
)
from .styles import (
    BLUE,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    draw_conformal_emblem_hi,
    formula,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S4E07_给AI加上我不知道_共形预测_钟形之外.mp4"

TITLES = {
    "overconfident_hook": "99% 自信为何频频翻车？",
    "exchangeability_idea": "唯一假设：可交换性",
    "nonconformity_split": "切分校准与非一致性分数",
    "finite_sample_proof": "零跳步证明：有限样本覆盖定理",
    "adaptive_sets_aps_cqr": "让集合大小会说话：APS 与 CQR",
    "shift_and_limits": "魔法的边界：条件覆盖与分布漂移",
    "llm_conformal_hallucination": "治大模型幻觉：共形事实性与拒答",
    "medical_pathology_triage": "医疗影像分诊：移交人类医生",
    "drug_toxicity_mondrian": "药物毒性筛选：Mondrian 护栏",
    "episode_takeaway": "共形预测全图景：诚实边界",
    "series_finale_map": "钟形之外 · 四季 27 集全图景",
    "outro": "终章结语",
}

DRAWERS = {
    "overconfident_hook": draw_overconfident_hook,
    "exchangeability_idea": draw_exchangeability_idea,
    "nonconformity_split": draw_nonconformity_split,
    "finite_sample_proof": draw_finite_sample_proof,
    "adaptive_sets_aps_cqr": draw_adaptive_sets_aps_cqr,
    "shift_and_limits": draw_shift_and_limits,
    "llm_conformal_hallucination": draw_llm_conformal_hallucination,
    "medical_pathology_triage": draw_medical_pathology_triage,
    "drug_toxicity_mondrian": draw_drug_toxicity_mondrian,
    "episode_takeaway": draw_episode_takeaway,
    "series_finale_map": draw_series_finale_map,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S4E07
STILL_BEATS = [
    ("01_overconfident_rel", "overconfident_hook", 2),
    ("02_kolmogorov_timeline", "overconfident_hook", 3),
    ("03_exchangeability_nest", "exchangeability_idea", 2),
    ("04_split_scores_cut", "nonconformity_split", 3),
    ("05_finite_sample_proof", "finite_sample_proof", 3),
    ("06_aps_cqr_adaptive", "adaptive_sets_aps_cqr", 3),
    ("07_shift_weighted_aci", "shift_and_limits", 2),
    ("08_llm_factuality", "llm_conformal_hallucination", 3),
    ("09_pathology_triage", "medical_pathology_triage", 3),
    ("10_toxicity_mondrian", "drug_toxicity_mondrian", 3),
    ("11_episode_takeaway", "episode_takeaway", 1),
    ("12_series_finale_map", "series_finale_map", 2),
    ("13_outro_finale", "outro", 1),
]

EXTRA_TEXTS = (
    "钟形之外", "S4E07",
    "“99% 自信”为何频频翻车？",
    "1998 · 分布无关的有限样本护栏",
    "唯一假设：可交换性（Exchangeability）",
    "切分校准与非一致性分数",
    "零跳步证明：有限样本覆盖定理",
    "让集合大小会说话：APS 与 CQR",
    "魔法的边界：条件覆盖与分布漂移",
    "治大模型幻觉：共形事实性与拒答",
    "医疗影像分诊：何时必须移交医生？",
    "药物毒性筛选：Mondrian 分类护栏",
    "一张蓝图：有限样本的诚实数学",
    "钟形之外 · 四季 27 集全系列星图",
    "“真正的智能，不是永远给出唯一答案，",
    "而是在钟形之外，依然诚实地丈量未知的边界。”",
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
    label(draw, (220, 62), "S4E07 · 全系列终章 · 给 AI 加上“我不知道”：共形预测", 20, GOLD, "sans_bold")
    draw.line((84, 102, 1196, 102), fill=FAINT, width=1)

    # Left hero typography
    label(draw, (84, 148), "给 AI 加上一句", 54, WHITE, "serif_heavy")
    label(draw, (84, 224), "严谨的“我不知道”", 54, GOLD, "serif_heavy")
    label(draw, (84, 316), "零正态假设、零大样本渐近：四行证明有限样本覆盖定理与大模型/医疗护栏", 20, MUTED, "sans")

    # Signature glowing Conformal Prediction formula
    formula(draw, (84, 414), r"\mathbb{P}\left(Y_{n+1} \in C(X_{n+1})\right) \;\ge\; 1 - \alpha", 34, MINT, anchor="lm")

    # Bottom tags
    label(draw, (84, 520), "可交换性   ·   四行秩证明   ·   APS / CQR   ·   大模型防幻觉   ·   病理分诊 / 毒理", 18, BLUE, "sans_bold")

    # Right hero visual: Glowing Conformal Prediction Set emblem
    def _paint_hero(d, m, s):
        draw_conformal_emblem_hi(d, m, s, 964, 314, 126, phase=0.65, alpha=1.0)

    aa_overlay(draw, (800, 160, 1140, 470), _paint_hero)
    label(draw, (964, 476), "金色分位环锁住分布无关覆盖边界", 17, GOLD, role="sans_bold", anchor="mm")

    # Little Sigma mascot in bottom right corner
    image = ck.draw_sigma_creature(
        image,
        (1162, 626),
        scale=0.62,
        t=1.2,
        mood="eureka",
        look_at=(964, 314),
        talk_level=0.0,
        facing="left",
    )

    out = HERE / "cover.jpg"
    image.convert("RGB").save(out, quality=95)
    print(f"Saved cover: {out}", flush=True)
    return out


SPEC = EpisodeSpec(
    episode_code="S4E07",
    episode_dir=HERE,
    work_dir=WORK,
    final_mp4_name=FINAL_MP4_NAME,
    titles=TITLES,
    still_beats=STILL_BEATS,
    render_fn=render_frame,
    context_notes=(
        "S4E07《给 AI 加上“我不知道”：共形预测（Conformal Prediction）》（全系列 27 集大结局）："
        "包含现代深度网络过度自信校准可靠性图（自报 96.4% vs 实测 75.5%，ECE=0.212，呼应 Guo et al. ICML 2017）、"
        "1973 柯尔莫哥洛夫肖像（Konrad Jacobs, MFO, CC BY-SA 2.0 DE）与 1931 de Finetti → 1998 Vovk → 2002 切分共形 → 2024 大模型时间轴；"
        "可交换性排列对称动画与嵌套圆环（高斯 ⊂ 参数族 ⊂ i.i.d. ⊂ 可交换性）；"
        "切分共形流水线与 n=19, α=0.10 手算排序分数谱（k=18, q=0.480 切割线）；"
        "零跳步四行排列秩均匀证明双边不等式 1-α ≤ P(Y∈C) < 1-α+1/(n+1) 与 20,000 次非高斯重尾验证（实测 90.05% ∈ [90.0%, 90.5%)）；"
        "APS 分类自适应（清晰 |C|=1 vs 模糊 |C|=3）与 CQR 异方差回归包络（高噪区覆盖 76.0% → 89.0%）；"
        "分布漂移边界（IID 90.0% → 漂移 84.8% → 加权 CP 89.4%）与在线 ACI 反馈自救（静态 62.5% → ACI 83.8%）；"
        "大模型共形事实性原子陈述剪枝与 Mohri & Hashimoto (ICML 2024) GPT-4 战绩（FActScore 30→80%, NQ 78→93%, MATH 75→95%）；"
        "Olsson et al. (Nature Comms 2022) STHLM3 前列腺活检病理分诊（78% 自动放行 + 22% 移交医生，误诊 14→1 例降错 14×）；"
        "不平衡药物毒理筛选（95% 安全 vs 5% 有毒）：全局 CP 漏毒（36.0%）vs Mondrian 分类独立校准（92.5%）与三向湿实验分流；"
        "四柱总结、四季 27 集全系列星图（S1E01 伯努利黑罐 → S4E07 共形预测）与极简发光共形集终章结语。"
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
