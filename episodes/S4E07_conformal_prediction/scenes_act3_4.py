"""Act III, Act IV & Series Finale scene drawers for S4E07: Conformal Prediction.

Scenes:
  7. llm_conformal_hallucination — Atomic-claim pruning pipeline + Mohri & Hashimoto (ICML 2024) GPT-4 benchmarks
  8. medical_pathology_triage    — Olsson et al. (Nature Comms 2022) STHLM3 prostate biopsy triage & 14x error drop
  9. drug_toxicity_mondrian      — 95/5 imbalanced toxicity screening: Global CP failure vs Mondrian CP guardrails
 10. episode_takeaway            — Four-pillar synthesis of S4E07 Conformal Prediction
 11. series_finale_map           — BeyondTheBell 4-Season, 27-Episode complete grand intellectual map
 12. outro                       — Pure black minimalist stage + glowing Conformal Set emblem + series finale quote
"""

import math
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
    color,
    draw_arrow_hi,
    draw_axis,
    draw_conformal_emblem_hi,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_star_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: Controlling LLM Hallucinations — Conformal Language Modeling & Factuality
# ---------------------------------------------------------------------------
def draw_llm_conformal_hallucination(draw, step, elapsed, t):
    heading(draw, "治大模型幻觉：共形事实性与拒答", size=44)
    subheading(draw, "如何把分布无关的有限样本护栏，套进开放长文本大语言模型？", "ICLR 2024 · ICML 2024")

    p = progress(elapsed, 0.55)
    bms = sim_data()["applications"]["llm_benchmarks"]

    # Left: Atomic claim decomposition -> confidence scoring -> conformal pruning
    lx = 88
    label(draw, (lx, 224), "共形事实性流水线（黑盒 LLM 通用）", 21, VIOLET, role="sans_bold")

    # 3 atomic claims from an LLM paragraph with scores vs threshold tau_hat = 0.62
    claims = [
        ("陈述 ①：沃夫克 1998 年提出共形预测", 0.94, True, "保留"),
        ("陈述 ②：2002 年切分版大幅降低算力", 0.86, True, "保留"),
        ("陈述 ③：该论文发表于 1995 年《自然》", 0.31, False, "剪枝 / 拒答"),
    ]
    c_anim = p if step == 1 else (1.0 if step >= 1 else 0.45)
    prune_a = p if step == 2 else (1.0 if step > 2 else 0.0)

    def _paint_claims(d, m, s):
        for idx, (_, sc, keep, _) in enumerate(claims):
            yy = 270 + idx * 72
            bx0, bx1 = lx, lx + 476
            if step >= 2 and not keep:
                col = CORAL
                fill_a = int(34 * prune_a + 18)
                out_a = int(220 * prune_a + 35)
            elif step >= 2 and keep:
                col = MINT
                fill_a = int(42 * prune_a + 24)
                out_a = 225
            else:
                col = BLUE
                fill_a = int(36 * c_anim)
                out_a = int(190 * c_anim + 40)
            d.rectangle((*m(bx0, yy), *m(bx1, yy + 52)), fill=(*col, fill_a), outline=(*col, out_a), width=max(2, int(1.8 * s)))
            # Mini confidence bar inside bottom edge
            bar_w = (bx1 - bx0 - 24) * sc
            d.rectangle((*m(bx0 + 12, yy + 38), *m(bx0 + 12 + bar_w, yy + 44)), fill=(*col, 220))
            # Calibrated threshold marker at 0.62
            if step >= 2:
                tx = bx0 + 12 + (bx1 - bx0 - 24) * 0.62
                d.line((*m(tx, yy + 32), *m(tx, yy + 48)), fill=(*GOLD, int(245 * prune_a)), width=max(2, int(2.2 * s)))
                # Strikethrough on pruned hallucinated claim
                if not keep:
                    d.line((*m(bx0 + 14, yy + 20), *m(bx0 + 308, yy + 20)), fill=(*CORAL, int(235 * prune_a)), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (lx - 4, 264, lx + 486, 494), _paint_claims)

    for idx, (txt, sc, keep, status) in enumerate(claims):
        yy = 270 + idx * 72
        txt_col = MUTED if (step >= 2 and not keep) else WHITE
        label(draw, (lx + 14, yy + 10), txt, 16, txt_col, role="sans_bold")
        if step >= 2:
            st_col = MINT if keep else CORAL
            label(draw, (lx + 464, yy + 10), f"{sc:.2f} · {status}", 15, color(st_col, prune_a), role="sans_bold", anchor="rt")
        else:
            label(draw, (lx + 464, yy + 10), f"置信分 {sc:.2f}", 15, color(BLUE, c_anim), role="sans_bold", anchor="rt")

    if step >= 2:
        formula(draw, (lx, 514), r"\mathbb{P}\left(\text{保留陈述全为真}\right) \;\ge\; 1 - \alpha", 22, color(GOLD, prune_a), anchor="lm")
        label(draw, (lx, 548), "宁可少说一句，绝不把无把握的幻觉端给用户", 17, color(MINT, prune_a), role="sans_bold")

    draw.line((596, 224, 596, 566), fill=FAINT, width=1)

    # Right: Mohri & Hashimoto (ICML 2024) published GPT-4 benchmarks
    rx = 636
    r_a = p if step == 3 else (0.38 if step == 2 else 0.22)
    label(draw, (rx, 224), "实测战绩：GPT-4 共形事实性保障", 21, color(GOLD, max(0.45, r_a)), role="sans_bold")
    label(draw, (rx, 254), "Mohri & Hashimoto (ICML 2024) · 闭卷问答与数学推理", 15, color(MUTED, max(0.45, r_a)))

    bw_max = 330
    bx0 = rx + 10

    def _paint_llm_bars(d, m, s):
        for idx, bm in enumerate(bms):
            y_t = 318 + idx * 78
            w_base = bw_max * (bm["base"] / 100.0)
            w_cp = bw_max * (bm["conformal"] / 100.0) * (p if step == 3 else 1.0)
            d.rectangle((*m(bx0, y_t), *m(bx0 + w_base, y_t + 18)), fill=(*CORAL, int(185 * max(0.35, r_a))))
            d.rectangle((*m(bx0, y_t + 22), *m(bx0 + w_cp, y_t + 40)), fill=(*MINT, int(235 * max(0.35, r_a))))

    aa_overlay(draw, (bx0 - 4, 310, bx0 + bw_max + 12, 534), _paint_llm_bars)

    for idx, bm in enumerate(bms):
        y_t = 318 + idx * 78
        va = max(0.42, r_a)
        label(draw, (bx0, y_t - 22), bm["task"], 17, color(WHITE, va), role="sans_bold")
        w_base = bw_max * (bm["base"] / 100.0)
        w_cp = bw_max * (bm["conformal"] / 100.0)
        label(draw, (bx0 + w_base + 10, y_t + 9), f"基础 {bm['base']:.0f}%", 15, color(CORAL, va), role="sans_bold", anchor="lm")
        label(draw, (bx0 + w_cp + 10, y_t + 31), f"共形 {bm['conformal']:.0f}%", 16, color(MINT, va), role="sans_bold", anchor="lm")

    if step >= 3:
        label(draw, (rx, 548), "结合 Quach et al. (ICLR 2024)：采样停机规则严控风险", 16, color(BLUE, p), role="sans")


# ---------------------------------------------------------------------------
# Scene 8: Medical Pathology AI Triage — Olsson et al. (Nature Comms 2022)
# ---------------------------------------------------------------------------
def draw_medical_pathology_triage(draw, step, elapsed, t):
    heading(draw, "医疗影像分诊：何时必须移交医生？", size=44)
    subheading(draw, "Olsson et al. (Nature Communications 2022) · 瑞典 STHLM3 万例前列腺活检", "14 例误诊 → 仅 1 例（降错 14×）")

    p = progress(elapsed, 0.55)
    pa = sim_data()["applications"]["pathology"]

    # Left: Clinical Conformal Triage Flowchart
    lx = 88
    label(draw, (lx, 224), "临床共形分诊红绿灯（STHLM3 病理队列）", 20, BLUE, role="sans_bold")
    label(draw, (lx, 254), f"训练校准 {pa['train_biopsies']:,} 例（{pa['train_men']:,} 人） · 测试 {pa['test_biopsies']:,} 例", 15, MUTED)

    tri_a = p if step == 2 else (1.0 if step > 2 else 0.48)

    def _paint_triage(d, m, s):
        # Input node: New digitized biopsy slide
        d.rectangle((*m(lx, 294), *m(lx + 162, 370)), fill=(*BLUE, 56), outline=(*BLUE, 235), width=max(2, int(2.0 * s)))
        # Split arrows to two outcomes
        draw_arrow_hi(d, m(lx + 168, 320), m(lx + 226, 304), (*MINT, int(235 * tri_a)), width=max(2, int(2.4 * s)), head_len=10 * s)
        draw_arrow_hi(d, m(lx + 168, 348), m(lx + 226, 422), (*GOLD, int(235 * tri_a)), width=max(2, int(2.4 * s)), head_len=10 * s)
        # Branch 1: Singleton |C(x)| = 1 -> AI auto-report
        d.rectangle((*m(lx + 232, 282), *m(lx + 494, 366)), fill=(*MINT, int(52 * tri_a)), outline=(*MINT, int(235 * tri_a)), width=max(2, int(2.0 * s)))
        # Branch 2: Ambiguous |C(x)| >= 2 -> Human pathologist review
        d.rectangle((*m(lx + 232, 390), *m(lx + 494, 480)), fill=(*GOLD, int(52 * tri_a)), outline=(*GOLD, int(240 * tri_a)), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (lx - 4, 276, lx + 502, 488), _paint_triage)

    label(draw, (lx + 81, 322), "新前列腺切片", 16, WHITE, role="sans_bold", anchor="mm")
    label(draw, (lx + 81, 346), "AI 黑盒评估", 14, BLUE, role="sans", anchor="mm")

    label(draw, (lx + 246, 296), "绿灯 · 单标签 |C(x)| = 1", 17, color(MINT, tri_a), role="sans_bold")
    label(draw, (lx + 246, 322), f"占 {pa['auto_pct']:.0f}% 清晰切片 → AI 自动放行", 15, color(WHITE, tri_a))
    label(draw, (lx + 246, 344), "实测误诊仅 1 / 794 (≈ 0.1%)", 14, color(MINT, tri_a), role="sans_bold")

    label(draw, (lx + 246, 404), "黄灯 · 模糊集 |C(x)| ≥ 2", 17, color(GOLD, tri_a), role="sans_bold")
    label(draw, (lx + 246, 430), f"占 {pa['flagged_pct']:.0f}% ({pa['flagged_n']} 例) → “我不知道！”", 15, color(WHITE, tri_a))
    label(draw, (lx + 246, 452), "立即移交人类病理专家人工复核", 15, color(GOLD, tri_a), role="sans_bold")

    if step >= 3:
        label(draw, (lx, 514), "跨中心迁移优势：更换外部医院扫描仪，仅需少量", 16, color(MUTED, p))
        label(draw, (lx, 540), "本地切片重新校准门槛，无需重训整个深度网络！", 16, color(BLUE, p), role="sans_bold")

    draw.line((612, 224, 612, 562), fill=FAINT, width=1)

    # Right: Internal 794-biopsy dramatic error drop comparison
    rx = 650
    r_a = p if step == 3 else (0.55 if step >= 2 else 0.25)
    label(draw, (rx, 220), "癌症诊断误诊数对比（n = 794 切片）", 21, color(GOLD, max(0.45, r_a)), role="sans_bold")
    label(draw, (rx, 250), "同中心测试集：强行点预测 vs 共形分诊自动放行", 15, color(MUTED, max(0.45, r_a)))

    box = (690, 310, 1106, 488)
    bx0, by0, bx1, by1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.28, "传统 AI 点预测"), (0.74, "共形分诊放行")],
        y_ticks=[(0.0, "0"), (0.5, "8 例"), (1.0, "16 例")],
        y_label="癌症误诊例数",
    )

    def _paint_err(d, m, s):
        cx1 = bx0 + (bx1 - bx0) * 0.28
        cx2 = bx0 + (bx1 - bx0) * 0.74
        bw = 96
        h1 = (pa["std_errors"] / 16.0) * (by1 - by0) * max(0.35, r_a)
        h2 = (pa["cp_errors"] / 16.0) * (by1 - by0) * (p if step == 3 else max(0.35, r_a))
        d.rectangle((*m(cx1 - bw * 0.5, by1 - h1), *m(cx1 + bw * 0.5, by1)), fill=(*CORAL, 125), outline=(*CORAL, 240), width=max(2, int(2.2 * s)))
        d.rectangle((*m(cx2 - bw * 0.5, by1 - max(6, h2)), *m(cx2 + bw * 0.5, by1)), fill=(*MINT, 155), outline=(*MINT, 245), width=max(2, int(2.2 * s)))
        if step >= 3:
            # Curved drop arrow emphasizing 14x reduction
            draw_arrow_hi(d, m(cx1 + 56, by1 - h1 + 14), m(cx2 - 52, by1 - h2 - 36), (*GOLD, int(240 * p)), width=max(2, int(2.6 * s)), head_len=11 * s)

    aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_err)

    cx1 = bx0 + (bx1 - bx0) * 0.28
    cx2 = bx0 + (bx1 - bx0) * 0.74
    label(draw, (cx1, by1 - (pa["std_errors"] / 16.0) * (by1 - by0) - 20), "14 例 (~2%)", 19, color(CORAL, max(0.45, r_a)), role="sans_bold", anchor="mm")
    label(draw, (cx2, by1 - (pa["cp_errors"] / 16.0) * (by1 - by0) - 24), "仅 1 例 (~0.1%)", 19, color(MINT, max(0.45, r_a)), role="sans_bold", anchor="mm")
    if step >= 3:
        label(draw, ((cx1 + cx2) * 0.5 + 44, 344), "降错 14×！", 22, color(GOLD, p), role="sans_bold", anchor="mm")
        label(draw, (rx, 540), "用 22% 专家复核，换取 14 倍临床诊断安全", 17, color(WHITE, p), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: Drug Toxicity Screening & Mondrian (Class-Conditional) CP
# ---------------------------------------------------------------------------
def draw_drug_toxicity_mondrian(draw, step, elapsed, t):
    heading(draw, "药物毒性筛选：Mondrian 分类护栏", size=44)
    subheading(draw, "95% 安全 vs 5% 有毒极端不平衡：为何必须按类别独立校准？", "Norinder 2014 · Alvarsson 2021")

    p = progress(elapsed, 0.55)
    tx = sim_data()["applications"]["toxicity"]

    # Left: Global CP vs Mondrian dual-threshold explanation
    lx = 88
    label(draw, (lx, 224), "制药 QSAR 毒理库的极度失衡困境", 21, CORAL if step <= 1 else GOLD, role="sans_bold")

    # Imbalance proportion bar (95% Safe | 5% Toxic)
    by0, bh, tot_w = 266, 34, 468
    w_safe = tot_w * 0.95
    w_tox = tot_w * 0.05

    def _paint_imb(d, m, s):
        d.rectangle((*m(lx, by0), *m(lx + w_safe - 3, by0 + bh)), fill=(*BLUE, 72), outline=(*BLUE, 230), width=max(2, int(1.8 * s)))
        d.rectangle((*m(lx + w_safe, by0), *m(lx + tot_w, by0 + bh)), fill=(*CORAL, 165), outline=(*CORAL, 245), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (lx - 4, by0 - 4, lx + tot_w + 6, by0 + bh + 6), _paint_imb)
    label(draw, (lx + w_safe * 0.5, by0 + bh * 0.5), "95% 非毒性安全分子", 16, WHITE, role="sans_bold", anchor="mm")
    label(draw, (lx + tot_w, by0 + bh + 16), "5% 稀有有毒分子！", 15, CORAL, role="sans_bold", anchor="rt")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (lx, 342), "陷阱 · 全局单门槛（Global CP）", 19, color(CORAL, a1), role="sans_bold")
        label(draw, (lx + 10, 372), f"95% 多数类主导排序 → 门槛偏严 (q = {tx['q_global']:.2f})", 16, color(MUTED, a1))
        label(draw, (lx + 10, 398), "表面全局覆盖 90.1%，稀有有毒分子却大量漏网！", 16, color(CORAL, a1), role="sans_bold")

    if step >= 2:
        a2 = p if step == 2 else 1.0
        draw.line((lx, 430, 560, 430), fill=FAINT, width=1)
        label(draw, (lx, 446), "破局 · 蒙德里安共形预测（Mondrian CP）", 19, color(MINT, a2), role="sans_bold")
        label(draw, (lx + 10, 478), "按真实类别拆分校准集，各自独立算门槛：", 16, color(WHITE, a2))
        formula(
            draw,
            (lx + 10, 524),
            r"\mathbb{P}\left(Y \in C(X) \mid Y = y\right) \;\ge\; 1 - \alpha \quad (\forall y)",
            22,
            color(GOLD, a2),
            anchor="lm",
        )

    draw.line((594, 224, 594, 566), fill=FAINT, width=1)

    # Right: 4,000-molecule simulation coverage comparison + 3-way wet-lab routing bar
    rx = 634
    label(draw, (rx, 220), "4,000 分子毒理筛选仿真（α = 0.10）", 20, GOLD, role="sans_bold")

    box = (682, 280, 1084, 438)
    bx0, by0_c, bx1, by1_c = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.18, "全局总覆盖"), (0.50, "全局有毒类"), (0.82, "Mondrian有毒")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        y_label="覆盖率",
    )
    y_90 = by1_c - (by1_c - by0_c) * 0.90

    t_bars = [
        (0.18, tx["cov_global_all"], BLUE),
        (0.50, tx["cov_global_tox"], CORAL),
        (0.82, tx["cov_mond_tox"], MINT),
    ]
    n_tb = 2 if step <= 1 else 3

    def _paint_tox_bars(d, m, s):
        draw_dashed_line(d, m(bx0, y_90), m(bx1, y_90), (*GOLD, 225), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)
        for idx in range(n_tb):
            u_x, val, col = t_bars[idx]
            cx_b = bx0 + (bx1 - bx0) * u_x
            bw_b = 76
            anim = p if ((idx == 2 and step == 2) or (step == 3 and idx == 2)) else 1.0
            yt = by1_c - (by1_c - by0_c) * (val / 100.0) * anim
            d.rectangle((*m(cx_b - bw_b * 0.5, yt), *m(cx_b + bw_b * 0.5, by1_c)), fill=(*col, 118), outline=(*col, 240), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (bx0 - 6, by0_c - 6, bx1 + 6, by1_c + 6), _paint_tox_bars)
    label(draw, (bx1 + 8, y_90), "90%", 14, GOLD, role="sans_bold", anchor="lm")

    for idx in range(n_tb):
        u_x, val, col = t_bars[idx]
        cx_b = bx0 + (bx1 - bx0) * u_x
        yt = by1_c - (by1_c - by0_c) * (val / 100.0)
        label(draw, (cx_b, yt - 16), f"{val:.1f}%", 17, col, role="sans_bold", anchor="mm")

    # Bottom right: Mondrian 3-way routing stacked bar (Only Safe | Uncertain Wet-lab | Only Toxic)
    if step >= 3:
        label(draw, (rx, 476), "Mondrian 三向分流（兼顾安全与湿实验成本）", 17, color(WHITE, p), role="sans_bold")
        rb_x0, rb_y0, rb_w, rb_h = rx, 504, 430, 30
        p_safe = tx["set_only_safe_pct"] / 100.0
        p_both = tx["set_both_pct"] / 100.0
        p_tox = tx["set_only_tox_pct"] / 100.0

        def _paint_route(d, m, s):
            w1 = rb_w * p_safe * p
            w2 = rb_w * p_both * p
            w3 = rb_w * p_tox * p
            d.rectangle((*m(rb_x0, rb_y0), *m(rb_x0 + w1, rb_y0 + rb_h)), fill=(*MINT, 115), outline=(*MINT, 240), width=max(1, int(1.6 * s)))
            d.rectangle((*m(rb_x0 + w1 + 3, rb_y0), *m(rb_x0 + w1 + 3 + w2, rb_y0 + rb_h)), fill=(*GOLD, 115), outline=(*GOLD, 240), width=max(1, int(1.6 * s)))
            d.rectangle((*m(rb_x0 + w1 + w2 + 6, rb_y0), *m(rb_x0 + w1 + w2 + 6 + w3, rb_y0 + rb_h)), fill=(*CORAL, 145), outline=(*CORAL, 240), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (rb_x0 - 4, rb_y0 - 4, rb_x0 + rb_w + 16, rb_y0 + rb_h + 6), _paint_route)

        label(draw, (rb_x0 + rb_w * p_safe * 0.5, rb_y0 + 15), f"安全 {tx['set_only_safe_pct']:.1f}%", 14, WHITE, role="sans_bold", anchor="mm")
        label(draw, (rb_x0 + rb_w * (p_safe + p_both * 0.5) + 3, rb_y0 + 15), f"复测 {tx['set_both_pct']:.1f}%", 14, GOLD, role="sans_bold", anchor="mm")
        label(draw, (rb_x0 + rb_w * (p_safe + p_both + p_tox * 0.5) + 6, rb_y0 + 15), f"毒 {tx['set_only_tox_pct']:.1f}%", 12, WHITE, role="sans_bold", anchor="mm")
        label(draw, (rx, 548), "安全推进 · 模糊进湿实验 · 有毒直接淘汰", 15, color(MUTED, p))


# ---------------------------------------------------------------------------
# Scene 10: Episode Takeaway — Four-Pillar Blueprint of S4E07
# ---------------------------------------------------------------------------
def draw_episode_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图：有限样本的诚实数学", size=44)
    subheading(draw, "从可交换性对称到高风险 AI 安全阀，共形预测的四根支柱", "BeyondTheBell · S4E07")

    p = progress(elapsed, 0.55)
    pillars = [
        ("01 唯一前提", "可交换性对称", "无正态钟形假设\n无大样本渐近 · 任意黑盒", BLUE),
        ("02 四行封神", "排列秩均匀证明", "1−α ≤ P(Y∈C) < 1−α+1/(n+1)\n20,000 次非高斯实测 90.05%", GOLD),
        ("03 自适应与纠偏", "APS / CQR / ACI", "集合大小忠实度量难易\n加权与反馈抵御分布漂移", VIOLET),
        ("04 高风险落地", "LLM 与生物医药", "事实率 30→80% · 病理降错 14×\nMondrian 有毒覆盖 92.5%", MINT),
    ]

    xs = [92, 366, 640, 914]
    col_w = 248
    for idx, (tag, ttl, body, col) in enumerate(pillars):
        ap = progress(elapsed - idx * 0.10, 0.45) if step == 0 else 1.0
        px = xs[idx]
        draw.line((px, 238, px + col_w, 238), fill=color(col, ap), width=3)
        label(draw, (px, 254), tag, 17, color(col, ap), role="sans_bold")
        label(draw, (px, 286), ttl, 22, color(WHITE, ap), role="sans_bold")
        for li, line in enumerate(body.split("\n")):
            label(draw, (px, 324 + li * 26), line, 15, color(MUTED, ap))

    formula(
        draw,
        (610, 424),
        r"1-\alpha \;\le\; \mathbb{P}\left(Y_{n+1}\in C(X_{n+1})\right) \;<\; 1-\alpha+\frac{1}{n+1}",
        30,
        color(WHITE, 1.0 if step >= 1 else p),
        anchor="mm",
    )

    if step >= 1:
        draw.line((92, 476, 1080, 476), fill=FAINT, width=1)
        label(draw, (92, 498), "科学品格的补全", 19, color(GOLD, p), role="sans_bold")
        label(draw, (92, 530), "让人工智能不仅会给出高分预测，更拥有承认“我不知道”的数学勇气与精确标尺。", 19, color(WHITE, p))


# ---------------------------------------------------------------------------
# Scene 11: Series Finale Grand Map — All 4 Seasons, 27 Episodes of BeyondTheBell
# ---------------------------------------------------------------------------
def draw_series_finale_map(draw, step, elapsed, t):
    heading(draw, "钟形之外 · 四季 27 集全系列星图", size=44)
    subheading(draw, "从 1689 伯努利黑罐到 2024 共形预测：打通数理统计、AI 大模型与生物医药", "S1E01 → S4E07 · 全系列圆满收官")

    p = progress(elapsed, 0.55)
    seasons = [
        ("第一季 · 随机世界的基石", "S1E01–E06 · 6 集", "大数定律 · VC 维 · 中心极限定理\nt 分布 · 方差分析 F · 双下降", BLUE, 0),
        ("第二季 · 信息、似然与推断", "S2E01–E07 · 7 集", "MLE · Fisher 下界 · 贝叶斯 · KL 散度\nEM 与变分 · MCMC · 扩散模型", VIOLET, 1),
        ("第三季 · 检验、因果与生命科学", "S3E01–E07 · 7 集", "假设检验 · FDR · 逻辑回归 · 生存分析\nBootstrap · 因果图 · 多臂老虎机", MINT, 1),
        ("第四季 · 高维宇宙与基础模型", "S4E01–E07 · 7 集", "高维几何 · James-Stein · SVD/LoRA\nAttention · 对比学习 · Scaling · 共形预测", GOLD, 2),
    ]

    # 2x2 luminous constellation grid well clear of Little Sigma
    coords = [(92, 232), (610, 232), (92, 378), (610, 378)]
    card_w, card_h = 486, 122

    def _paint_constellation(d, m, s):
        # Connecting golden spine lines between seasons
        if step >= 1:
            draw_arrow_hi(d, m(582, 293), m(604, 293), (*FAINT, 210), width=max(2, int(2.0 * s)), head_len=8 * s)
            draw_arrow_hi(d, m(335, 356), m(335, 374), (*FAINT, 210), width=max(2, int(2.0 * s)), head_len=8 * s)
        if step >= 2:
            draw_arrow_hi(d, m(853, 356), m(853, 374), (*GOLD, int(225 * p)), width=max(2, int(2.2 * s)), head_len=9 * s)
            draw_arrow_hi(d, m(582, 439), m(604, 439), (*GOLD, int(235 * p)), width=max(2, int(2.4 * s)), head_len=9 * s)

        for idx, (_, _, _, col, req_step) in enumerate(seasons):
            cx0, cy0 = coords[idx]
            active = step >= req_step
            ap = p if step == req_step else (1.0 if active else 0.25)
            d.rectangle(
                (*m(cx0, cy0), *m(cx0 + card_w, cy0 + card_h)),
                fill=(*col, int((48 if idx == 3 and step >= 2 else 28) * ap)),
                outline=(*col, int(235 * ap)),
                width=max(2, int((2.6 if idx == 3 and step >= 2 else 1.8) * s)),
            )
            if idx == 3 and step >= 2:
                draw_star_hi(d, *m(cx0 + card_w - 22, cy0 + 22), 9.0 * s, GOLD, s, alpha=int(250 * p))

    aa_overlay(draw, (84, 224, 1110, 514), _paint_constellation)

    for idx, (s_ttl, s_code, s_body, col, req_step) in enumerate(seasons):
        cx0, cy0 = coords[idx]
        active = step >= req_step
        ap = p if step == req_step else (1.0 if active else 0.30)
        label(draw, (cx0 + 18, cy0 + 16), s_ttl, 20, color(col, ap), role="sans_bold")
        label(draw, (cx0 + card_w - 42 if idx == 3 else cx0 + card_w - 18, cy0 + 20), s_code, 15, color(MUTED, ap), role="math_bold", anchor="rt")
        for li, line in enumerate(s_body.split("\n")):
            label(draw, (cx0 + 18, cy0 + 54 + li * 26), line, 16, color(WHITE if active else MUTED, ap))

    if step >= 2:
        label(
            draw,
            (92, 534),
            "1689 伯努利黑罐（无穷大下的收敛）  →  2024 共形预测（钟形之外的有限样本诚实边界）",
            18,
            color(GOLD, p),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 12: Series Finale Outro — Minimalist Conformal Emblem & Closing Quote
# ---------------------------------------------------------------------------
def draw_outro(draw, step, elapsed, t):
    p = progress(elapsed, 0.72)

    # Center glowing Conformal Prediction Set emblem
    def _paint_emblem(d, m, s):
        draw_conformal_emblem_hi(d, m, s, 640, 266, 98, phase=t * 0.85, alpha=p if step == 0 else 1.0)

    aa_overlay(draw, (510, 146, 770, 386), _paint_emblem)

    q_a = p if step == 0 else 1.0
    label(draw, (640, 422), "“真正的智能，不是永远给出唯一答案，", 34, color(WHITE, q_a), role="serif_heavy", anchor="mm")
    label(draw, (640, 474), "而是在钟形之外，依然诚实地丈量未知的边界。”", 34, color(GOLD, q_a), role="serif_heavy", anchor="mm")

    if step >= 1:
        label(
            draw,
            (640, 540),
            "钟形之外 BeyondTheBell · 四季 27 集圆满收官 · 感谢一路同行",
            19,
            color(MUTED, p),
            role="sans",
            anchor="mm",
        )
