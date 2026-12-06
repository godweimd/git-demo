"""Act 3 & Act 4 animated scenes for S3E06 (AI/OOD Spurious Shortcuts, Propensity Score, JAMA RHC, Takeaway, Outro)."""

import math

import numpy as np

from .sim_check import propensity_score_sim, spurious_ood_sim
from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    INK,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dag_edge_hi,
    draw_dag_node_hi,
    draw_dashed_line,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: ai_spurious_ood (Cow on a Beach, ERM Collapse, LLM Counterfactuals)
# ---------------------------------------------------------------------------


def draw_ai_spurious_ood(draw, step, elapsed, t):
    heading(draw, "AI 与大模型的盲区：虚假相关与 OOD 翻车")
    subheading(draw, "从“海滩上的牛”到 LLM 反事实改写：为何停在因果阶梯第一层会崩塌？", "第三幕 · AI 与大模型")

    ood = spurious_ood_sim()
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.65) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.65)

    # Left Top: Spurious shortcut DAG (Animal Shape X_c <- Y <- Environment E -> Background B)
    p_e = (296, 228)
    p_y = (170, 304)
    p_b = (422, 304)
    r_s = 23

    def _paint_spurious_dag(d, m, s):
        draw_dag_edge_hi(d, p_e, p_y, r_s, r_s, m, s, GOLD, alpha=int(225 * a0), width=2.3)
        draw_dag_edge_hi(d, p_e, p_b, r_s, r_s, m, s, CORAL, alpha=int(235 * a0), width=2.5, pulse_phase=((t * 0.55) % 1.0) if step == 1 else None)
        # Spurious shortcut dashed link B -> Y_hat
        if step >= 1:
            draw_dashed_line(d, m(p_b[0] - r_s - 4, p_b[1]), m(p_y[0] + r_s + 4, p_y[1]), (*CORAL, int(235 * a1)), width=max(2, int(2.6 * s)), dash=int(7 * s), gap=int(5 * s))
        draw_dag_node_hi(d, p_e[0], p_e[1], r_s, m, s, GOLD, alpha=int(245 * a0))
        draw_dag_node_hi(d, p_y[0], p_y[1], r_s, m, s, MINT, alpha=int(245 * a0))
        draw_dag_node_hi(d, p_b[0], p_b[1], r_s, m, s, CORAL, alpha=int(245 * a0))

    aa_overlay(draw, (112, 198, 492, 344), _paint_spurious_dag)
    label(draw, p_e, "E", 19, color(GOLD, a0), role="math_bold", anchor="mm")
    label(draw, (p_e[0] + 32, p_e[1]), "拍摄环境", 14, color(GOLD, a0), role="sans", anchor="lm")
    label(draw, p_y, "Y", 19, color(MINT, a0), role="math_bold", anchor="mm")
    label(draw, (p_y[0], p_y[1] + 32), "真实物种", 14, color(MINT, a0), role="sans", anchor="mt")
    label(draw, p_b, "B", 19, color(CORAL, a0), role="math_bold", anchor="mm")
    label(draw, (p_b[0], p_b[1] + 32), "草地 / 沙漠背景", 14, color(CORAL, a0), role="sans", anchor="mt")
    if step >= 1:
        label(draw, (296, 294), "ERM 走背景捷径", 13, color(CORAL, a1), role="sans_bold", anchor="mb")

    # Left Bottom: 2,000-sample ERM vs Causal Invariant OOD accuracy bars (generous gap above 95.9%)
    gx0, gy0, gx1, gy1 = 136, 420, 514, 562
    draw_axis(
        draw,
        (gx0, gy0, gx1, gy1),
        x_ticks=[(0.26, "域内测试 (草地牛)"), (0.76, "域外 OOD (海滩牛)")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="",
        y_label="",
        show_y=True,
    )

    label(draw, (gx0, gy0 - 26), "2,000 样本准确率", 15, MUTED, role="sans", anchor="lb")
    label(draw, (324, gy0 - 26), "■ 标准 ERM", 14, CORAL, role="sans_bold", anchor="lb")
    label(draw, (426, gy0 - 26), "■ 因果不变", 14, MINT, role="sans_bold", anchor="lb")

    def _paint_ood_bars(d, m, s):
        # 50% random guessing dashed reference
        y50 = gy1 - (gy1 - gy0) * 0.50
        draw_dashed_line(d, m(gx0, y50), m(gx1, y50), (*FAINT, 190), width=max(1, int(1.5 * s)), dash=int(6 * s), gap=int(5 * s))

        bw = 38
        # Group 1: In-domain
        cx_id = gx0 + (gx1 - gx0) * 0.26
        cx_ood = gx0 + (gx1 - gx0) * 0.76

        if step >= 1:
            h_erm_id = (gy1 - gy0) * ood["acc_erm_id"] * a1
            h_erm_ood = (gy1 - gy0) * ood["acc_erm_ood"] * a1
            d.rounded_rectangle((*m(cx_id - bw - 4, gy1 - h_erm_id), *m(cx_id - 4, gy1)), radius=int(4 * s), fill=(*CORAL, int(230 * a1)))
            d.rounded_rectangle((*m(cx_ood - bw - 4, gy1 - h_erm_ood), *m(cx_ood - 4, gy1)), radius=int(4 * s), fill=(*CORAL, int(230 * a1)))

        if step >= 3:
            h_cau_id = (gy1 - gy0) * ood["acc_cau_id"] * a3
            h_cau_ood = (gy1 - gy0) * ood["acc_cau_ood"] * a3
            d.rounded_rectangle((*m(cx_id + 4, gy1 - h_cau_id), *m(cx_id + bw + 4, gy1)), radius=int(4 * s), fill=(*MINT, int(230 * a3)))
            d.rounded_rectangle((*m(cx_ood + 4, gy1 - h_cau_ood), *m(cx_ood + bw + 4, gy1)), radius=int(4 * s), fill=(*MINT, int(230 * a3)))

    aa_overlay(draw, (gx0 - 4, gy0 - 12, gx1 + 12, gy1 + 4), _paint_ood_bars)

    cx_id = gx0 + (gx1 - gx0) * 0.26
    cx_ood = gx0 + (gx1 - gx0) * 0.76
    if step >= 1:
        label(draw, (cx_id - 23, gy1 - (gy1 - gy0) * ood["acc_erm_id"] - 8), f"{ood['acc_erm_id']*100:.1f}%", 14, color(CORAL, a1), role="math_bold", anchor="mb")
        label(draw, (cx_ood - 23, gy1 - (gy1 - gy0) * ood["acc_erm_ood"] - 8), f"{ood['acc_erm_ood']*100:.1f}%", 14, color(CORAL, a1), role="math_bold", anchor="mb")
    if step >= 3:
        label(draw, (cx_id + 23, gy1 - (gy1 - gy0) * ood["acc_cau_id"] - 8), f"{ood['acc_cau_id']*100:.1f}%", 14, color(MINT, a3), role="math_bold", anchor="mb")
        label(draw, (cx_ood + 23, gy1 - (gy1 - gy0) * ood["acc_cau_ood"] - 8), f"{ood['acc_cau_ood']*100:.1f}%", 14, color(MINT, a3), role="math_bold", anchor="mb")

    # Right stage: Three structured AI/LLM causal insights
    rx = 568
    label(draw, (rx, 220), "为什么纯靠相关性训练的 AI 容易翻车？", 20, color(WHITE, a0), role="sans_bold")
    draw.line((rx, 252, 1152, 252), fill=FAINT, width=1)

    if step >= 1:
        label(draw, (rx, 270), "① 视觉捷径学习：Beery 等 (2018, ECCV) 海滩上的牛", 19, color(CORAL, a1), role="sans_bold")
        label(draw, (rx, 300), "训练集 96% 牛在绿草地 → ERM 死记背景色捷径；", 17, color(WHITE, a1), role="sans")
        label(draw, (rx, 328), "换到海滩背景后准确率从 95.9% 暴跌至 50.8%（近似盲猜）", 17, color(CORAL, a1), role="sans")

    if step >= 2:
        draw.line((rx, 366, 1152, 366), fill=FAINT, width=1)
        label(draw, (rx, 382), "② 大语言模型（LLM）：仍停在阶梯第一层条件概率", 19, color(VIOLET, a2), role="sans_bold")
        label(draw, (rx, 412), "海量语料的 Next-Token 预测本质是高维条件关联；", 17, color(WHITE, a2), role="sans")
        label(draw, (rx, 440), "一旦把经典物理/逻辑题做反事实改写，极易滑回语料共现记忆", 17, color(MUTED, a2), role="sans")

    if step >= 3:
        draw.line((rx, 478, 1152, 478), fill=FAINT, width=1)
        label(draw, (rx, 494), "③ 前沿破局：不变风险最小化（IRM）与外部 do-引擎", 19, color(MINT, a3), role="sans_bold")
        label(draw, (rx, 524), "过滤随环境漂移的虚假特征（域外稳守 91.6%）；", 17, color(WHITE, a3), role="sans")
        label(draw, (rx, 552), "借助代码执行器与仿真沙箱，让大模型真正做主动干预验证", 17, color(MINT, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 9: propensity_score_theory (Rosenbaum-Rubin 1983 + 2,000 RWD Sim)
# ---------------------------------------------------------------------------


def draw_propensity_score_theory(draw, step, elapsed, t):
    heading(draw, "真实世界数据与倾向性评分匹配（PSM）")
    subheading(draw, "Rosenbaum & Rubin (1983, Biometrika)：把几十维临床混杂压缩成一个标量", "第四幕 · 生物医药方法")

    ps = propensity_score_sim()
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.60) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.65)

    # Left Top: Propensity Score Overlap Density Curves (2,000-patient RWD sim)
    dx0, dy0, dx1, dy1 = 122, 236, 548, 342
    draw_axis(
        draw,
        (dx0, dy0, dx1, dy1),
        x_ticks=[(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")],
        y_ticks=[],
        x_label="",
        y_label="2,000 例队列评分分布与重叠区",
        show_y=True,
    )
    label(draw, (dx1, dy1 + 34), "倾向性评分 e(Z) = P(X=1 | Z)", 15, MUTED, role="sans", anchor="rt")
    label(draw, (372, 220), "— 用药组", 14, CORAL, role="sans_bold", anchor="lm")
    label(draw, (462, 220), "— 对照组", 14, BLUE, role="sans_bold", anchor="lm")

    def _paint_ps_overlap(d, m, s):
        centers = ps["hist_centers"]
        h1 = ps["hist_treated"]
        h0 = ps["hist_control"]
        ymax = max(float(h1.max()), float(h0.max())) * 1.12
        vis_p = a0 if step == 0 else 1.0

        pts1 = [m(dx0 + (dx1 - dx0) * cx, dy1 - (dy1 - dy0) * (yv / ymax) * vis_p) for cx, yv in zip(centers, h1)]
        pts0 = [m(dx0 + (dx1 - dx0) * cx, dy1 - (dy1 - dy0) * (yv / ymax) * vis_p) for cx, yv in zip(centers, h0)]
        pts_ov = [m(dx0 + (dx1 - dx0) * cx, dy1 - (dy1 - dy0) * (min(y1, y0) / ymax) * vis_p) for cx, y1, y0 in zip(centers, h1, h0)]

        # Overlap highlight polygon
        if step >= 2:
            poly_ov = [m(dx0 + (dx1 - dx0) * centers[0], dy1)] + pts_ov + [m(dx0 + (dx1 - dx0) * centers[-1], dy1)]
            d.polygon(poly_ov, fill=(*MINT, int(72 * a2)))

        d.polygon([m(dx0 + (dx1 - dx0) * centers[0], dy1)] + pts0 + [m(dx0 + (dx1 - dx0) * centers[-1], dy1)], fill=(*BLUE, int(42 * vis_p)))
        d.polygon([m(dx0 + (dx1 - dx0) * centers[0], dy1)] + pts1 + [m(dx0 + (dx1 - dx0) * centers[-1], dy1)], fill=(*CORAL, int(42 * vis_p)))
        d.line(pts0, fill=(*BLUE, int(235 * vis_p)), width=max(2, int(2.6 * s)))
        d.line(pts1, fill=(*CORAL, int(235 * vis_p)), width=max(2, int(2.6 * s)))

    aa_overlay(draw, (dx0 - 6, dy0 - 6, dx1 + 10, dy1 + 6), _paint_ps_overlap)
    if step >= 2:
        # Subtle dark backing strictly behind overlap label so red curve never cuts through text
        def _paint_ov_pill(d, m, s):
            d.rounded_rectangle((*m(254, 309), *m(426, 331)), radius=int(4 * s), fill=(*INK, int(205 * a2)))

        aa_overlay(draw, (250, 305, 430, 335), _paint_ov_pill)
        label(draw, (340, 320), "共同支撑区（1:1 匹配池）", 13, color(MINT, a2), role="sans_bold", anchor="mm")

    # Left Bottom: ATE Recovery Comparison (generous clearance above y=628 subtitle bar!)
    ex0, ey0, ex1, ey1 = 198, 420, 548, 536
    draw_axis(
        draw,
        (ex0, ey0, ex1, ey1),
        x_ticks=[(0.0, "-10"), (0.5, "0"), (1.0, "+10")],
        y_ticks=[],
        x_label="",
        y_label="",
        show_y=False,
    )
    label(draw, ((ex0 + ex1) / 2, ey1 + 38), "估计疗效 Δ（负值 = 降低风险）", 16, MUTED, role="sans", anchor="mt")

    def _ex(val):
        return ex0 + (ex1 - ex0) * ((val + 10.0) / 20.0)

    bars = [
        ("粗直接对比", ps["naive_diff"], CORAL, 440),
        ("PSM 匹配", ps["psm_ate"], MINT, 478),
        ("IPTW 加权", ps["iptw_ate"], BLUE, 516),
    ]

    def _paint_ate_bars(d, m, s):
        x_zero = _ex(0.0)
        x_true = _ex(ps["true_ate"])
        d.line((*m(x_zero, ey0), *m(x_zero, ey1)), fill=(*MUTED, 180), width=max(1, int(1.6 * s)))
        draw_dashed_line(d, m(x_true, ey0 - 6), m(x_true, ey1), (*GOLD, 235), width=max(2, int(2.2 * s)), dash=int(7 * s), gap=int(4 * s))

        if step >= 3:
            for _lbl, val, col, cy in bars:
                xv = x_zero + (_ex(val) - x_zero) * a3
                left_x, right_x = min(x_zero, xv), max(x_zero, xv)
                d.rounded_rectangle((*m(left_x, cy - 11), *m(right_x, cy + 11)), radius=int(4 * s), fill=(*col, int(230 * a3)))

    aa_overlay(draw, (ex0 - 8, ey0 - 12, ex1 + 12, ey1 + 8), _paint_ate_bars)
    label(draw, (_ex(ps["true_ate"]), ey0 - 14), "真实 ATE = -6.00", 14, GOLD, role="math_bold", anchor="mb")

    if step >= 3:
        x_zero = _ex(0.0)
        for lbl, val, col, cy in bars:
            label(draw, (ex0 - 10, cy), lbl, 15, color(WHITE, a3), role="sans_bold", anchor="rm")
            vx = _ex(val)
            if lbl == "PSM 匹配":
                # Render -5.72 cleanly INSIDE the negative mint bar (dark ink bold) so direction is 100% intuitive & never hits x=-6.00 dashed line!
                label(draw, (0.5 * (vx + x_zero), cy), f"{val:+.2f}", 15, color(INK, a3), role="math_bold", anchor="mm")
            elif val > 0:
                label(draw, (vx + 8, cy), f"{val:+.2f}", 15, color(col, a3), role="math_bold", anchor="lm")
            else:
                label(draw, (vx - 8, cy), f"{val:+.2f}", 15, color(col, a3), role="math_bold", anchor="rm")

    # Right stage: Rosenbaum-Rubin Balancing Theorem (compactly spaced for 40px+ gap above Love Plot)
    rx = 594
    label(draw, (rx, 204), "Rosenbaum & Rubin (1983) 平衡定理", 20, color(WHITE, a0 if step == 0 else 1.0), role="sans_bold")
    draw.line((rx, 232, 1148, 232), fill=FAINT, width=1)

    if step >= 1:
        formula(draw, (rx, 258), "e(Z) = P(X = 1 | Z) ∈ (0, 1)", 21, BLUE, anchor="lm", alpha=a1)
        label(draw, (rx, 282), "用逻辑回归把几十维协变量 Z 压缩成单一倾向分", 16, color(MUTED, a1), role="sans")

    if step >= 2:
        formula(draw, (rx, 318), "(Y(1), Y(0)) ⊥ X | Z   ⇒   (Y(1), Y(0)) ⊥ X | e(Z)", 19, MINT, anchor="lm", alpha=a2)
        label(draw, (rx, 344), "只需按一维 e(Z) 对齐，高维基线分布即刻全局拉平！", 16, color(GOLD, a2), role="sans_bold")

    # Right Bottom: Love Plot showing SMD collapse < 0.1 across 4 clinical covariates
    if step >= 3:
        draw.line((rx, 382, 1148, 382), fill=FAINT, width=1)
        lx0, ly0, lx1, ly1 = 708, 428, 1084, 538
        draw_axis(
            draw,
            (lx0, ly0, lx1, ly1),
            x_ticks=[(0.0, "0.0"), (0.125, "0.1"), (0.5, "0.4"), (1.0, "0.8")],
            y_ticks=[],
            x_label="",
            y_label="",
            show_y=True,
        )
        label(draw, (594, ly0 - 14), "基线均衡诊断 (Love Plot)", 15, MUTED, role="sans_bold", anchor="lb")
        label(draw, (916, ly0 - 14), "● 匹配前", 13, color(CORAL, a3), role="sans_bold", anchor="rb")
        label(draw, (lx1, ly0 - 14), "● 匹配后 (564对)", 13, color(MINT, a3), role="sans_bold", anchor="rb")
        label(draw, ((lx0 + lx1) / 2, ly1 + 38), "协变量标准均差 |SMD|（< 0.1 达标）", 15, MUTED, role="sans", anchor="mt")

        def _sx(v):
            return lx0 + (lx1 - lx0) * min(1.0, v / 0.80)

        def _paint_love(d, m, s):
            x01 = _sx(0.10)
            # Safe balance zone shading < 0.1
            d.rectangle((*m(lx0, ly0), *m(x01, ly1)), fill=(*MINT, int(35 * a3)))
            draw_dashed_line(d, m(x01, ly0), m(x01, ly1), (*MINT, int(230 * a3)), width=max(1, int(1.8 * s)), dash=int(6 * s), gap=int(4 * s))

            for idx, (sb, sa) in enumerate(zip(ps["smd_before"], ps["smd_after"])):
                cy = ly0 + 14 + idx * 26
                xb = _sx(sb)
                xa = _sx(sa)
                x_cur = xb + (xa - xb) * a3
                d.line((*m(xb, cy), *m(x_cur, cy)), fill=(*MUTED, int(180 * a3)), width=max(1, int(1.8 * s)))
                rb, ra = 4.8, 5.6
                d.ellipse((*m(xb - rb, cy - rb), *m(xb + rb, cy + rb)), fill=(*CORAL, int(235 * a3)))
                d.ellipse((*m(x_cur - ra, cy - ra), *m(x_cur + ra, cy + ra)), fill=(*MINT, int(250 * a3)))

        aa_overlay(draw, (lx0 - 6, ly0 - 6, lx1 + 10, ly1 + 6), _paint_love)
        for idx, name in enumerate(ps["cov_names"]):
            cy = ly0 + 14 + idx * 26
            label(draw, (lx0 - 10, cy), name, 14, color(WHITE, a3), role="sans", anchor="rm")


# ---------------------------------------------------------------------------
# Scene 10: rwd_rhc_clinical (Connors 1996 JAMA: 5,735 ICU Patients & RHC)
# ---------------------------------------------------------------------------


def draw_rwd_rhc_clinical(draw, step, elapsed, t):
    heading(draw, "临床实战：5,735 例重症监护与右心导管")
    subheading(draw, "Connors 等 (1996, JAMA) SUPPORT 研究：倾向性评分撼动二十年临床惯性", "第四幕 · 真实世界临床")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.60) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.65)

    # Left Top: Cohort flow pipeline (5,735 ICU -> PSM -> 1,008 Matched Pairs)
    def _paint_flow(d, m, s):
        # Box 1: 5,735 ICU
        d.rounded_rectangle((*m(96, 214), *m(536, 278)), radius=int(8 * s), fill=(*BLUE, int(26 * a0)), outline=(*BLUE, int(225 * a0)), width=max(2, int(2.0 * s)))
        if step >= 1:
            draw_arrow_hi(d, m(316, 280), m(316, 322), (*GOLD, int(235 * a1)), width=max(2, int(2.6 * s)), head_len=11 * s)
            d.rounded_rectangle((*m(96, 324), *m(536, 388)), radius=int(8 * s), fill=(*MINT, int(26 * a1)), outline=(*MINT, int(230 * a1)), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (88, 206, 548, 398), _paint_flow)
    label(draw, (316, 235), "SUPPORT 前瞻性队列（美国 5 大教学医院）", 15, color(MUTED, a0), role="sans", anchor="mm")
    label(draw, (316, 260), "N = 5,735 例 ICU 危重患者（1989–1994）", 19, color(BLUE, a0), role="sans_bold", anchor="mm")

    if step >= 1:
        label(draw, (316, 345), "多变量逻辑回归计算 RHC 倾向性评分 e(Z)", 15, color(MUTED, a1), role="sans", anchor="mm")
        label(draw, (316, 370), "1:1 精准病例匹配：1,008 对基线均衡患者", 19, color(MINT, a1), role="sans_bold", anchor="mm")

    # Left Bottom: 30-day Mortality Odds Ratio Forest Plot (OR = 1.24, 95% CI 1.03–1.49)
    fx0, fy0, fx1, fy1 = 122, 456, 534, 560
    draw_axis(
        draw,
        (fx0, fy0, fx1, fy1),
        x_ticks=[(0.0, "0.8"), (0.25, "1.0"), (0.5, "1.2"), (0.75, "1.4"), (1.0, "1.6")],
        y_ticks=[],
        x_label="30 天死亡率比值比 OR（右移 = 风险升高）",
        y_label="",
        show_y=False,
    )

    def _ox(or_val):
        return fx0 + (fx1 - fx0) * ((or_val - 0.80) / 0.80)

    def _paint_forest(d, m, s):
        x_null = _ox(1.0)
        pulse_null = 0.72 + 0.28 * math.sin(t * 2.6) if step == 0 else 1.0
        draw_dashed_line(d, m(x_null, fy0 - 8), m(x_null, fy1), (*MUTED, int(215 * pulse_null)), width=max(2, int(2.0 * s)), dash=int(7 * s), gap=int(5 * s))
        if step == 0:
            # Directional orientation hints appear progressively during 18s step-0 narration
            a_dir = progress(max(0.0, elapsed - 9.0), 0.75)
            if a_dir > 0.05:
                draw_arrow_hi(d, m(x_null - 8, 506), m(fx0 + 18, 506), (*MINT, int(190 * a_dir)), width=max(2, int(2.2 * s)), head_len=10 * s)
                draw_arrow_hi(d, m(x_null + 8, 506), m(fx1 - 36, 506), (*CORAL, int(190 * a_dir)), width=max(2, int(2.2 * s)), head_len=10 * s)
        if step >= 2:
            # Red harm region shading right of 1.0
            d.rectangle((*m(x_null, fy0), *m(fx1, fy1)), fill=(*CORAL, int(20 * a2)))
            cy = 506
            x_lo = _ox(1.03)
            x_hi = _ox(1.49)
            x_pt = _ox(1.24)
            # Animate whisker opening from x_pt
            xl_cur = x_pt - (x_pt - x_lo) * a2
            xh_cur = x_pt + (x_hi - x_pt) * a2
            w_line = max(2, int(3.2 * s))
            d.line((*m(xl_cur, cy), *m(xh_cur, cy)), fill=(*CORAL, int(250 * a2)), width=w_line)
            d.line((*m(xl_cur, cy - 10), *m(xl_cur, cy + 10)), fill=(*CORAL, int(250 * a2)), width=w_line)
            d.line((*m(xh_cur, cy - 10), *m(xh_cur, cy + 10)), fill=(*CORAL, int(250 * a2)), width=w_line)
            r_pt = 8.5 * a2
            d.polygon([m(x_pt, cy - r_pt), m(x_pt + r_pt, cy), m(x_pt, cy + r_pt), m(x_pt - r_pt, cy)], fill=(*GOLD, int(255 * a2)), outline=(*CORAL, int(255 * a2)))

    aa_overlay(draw, (fx0 - 8, fy0 - 12, fx1 + 12, fy1 + 8), _paint_forest)
    label(draw, (_ox(1.0), fy0 - 14), "OR = 1.0 (无差异)", 14, MUTED, role="sans", anchor="mb")
    if step == 0:
        a_dir = progress(max(0.0, elapsed - 9.0), 0.75)
        if a_dir > 0.05:
            label(draw, (fx0 + 48, 490), "降低死亡", 13, color(MINT, a_dir), role="sans", anchor="mb")
            label(draw, (_ox(1.30), 490), "升高死亡风险？", 13, color(CORAL, a_dir), role="sans", anchor="mb")
    if step >= 2:
        label(draw, (_ox(1.24), 482), "OR = 1.24 (95% CI: 1.03 – 1.49)", 16, color(GOLD, a2), role="math_bold", anchor="mb")

    # Right stage: Staged reveal during step 0 + clinical interpretation & scientific boundary warning
    rx = 588
    label(draw, (rx, 224), "为什么这项观察性研究震动全球 ICU？", 20, color(WHITE, a0), role="sans_bold")
    draw.line((rx, 254, 1152, 254), fill=FAINT, width=1)

    a_b1 = progress(max(0.0, elapsed - 3.0), 0.65) if step == 0 else 1.0
    a_b2 = progress(max(0.0, elapsed - 7.8), 0.65) if step == 0 else 1.0
    label(draw, (rx, 274), "• 临床背景：右心导管（Swan-Ganz）已在重症监护常规使用 20 年", 17, color(WHITE, a_b1), role="sans")
    label(draw, (rx, 304), "• 致命陷阱：医生专挑最危重病人插管 → 严重“适应症混杂”", 17, color(CORAL, a_b2), role="sans")

    if step >= 1:
        draw.line((rx, 344, 1152, 344), fill=FAINT, width=1)
        label(draw, (rx, 362), "PSM 破局：1,008 对同基线危重患者公平对比", 19, color(MINT, a1), role="sans_bold")
        label(draw, (rx, 394), "对齐病情评分、血流动力学、合并症等数十项高维基线协变量", 17, color(WHITE, a1), role="sans")

    if step >= 2:
        draw.line((rx, 436, 1152, 436), fill=FAINT, width=1)
        label(draw, (rx, 454), "核心发现：插管组 30 天死亡风险反而升高（OR = 1.24）", 19, color(GOLD, a2), role="sans_bold")
        label(draw, (rx, 486), "直接倒逼医学界启动多中心 RCT 重审指南，挽救无数危重患者。", 17, color(WHITE, a2), role="sans")
        label(draw, (rx, 524), "科学底线：PSM 只平衡“已观测”混杂，必须叠加灵敏度分析！", 17, color(CORAL, a2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: takeaway (Three-Column Blueprint + S3E07 Finale Teaser)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "因果推断的完整数学骨架与跨领域统一图景", "全集总结")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.55)

    cols = [
        (
            246, BLUE, "数学基石",
            [
                "• 辛普森反转：权重扭曲与混杂",
                "• 因果三阶梯与 DAG 链/叉/碰撞",
                "• 图手术与后门调整公式",
                "• Cornfield 下界与潜在结果",
            ],
        ),
        (
            626, VIOLET, "AI 与大模型",
            [
                "• 海滩上的牛：ERM 捷径崩塌",
                "• 域内 95.9% → 域外 50.8%",
                "• LLM 预训练停在关联第一层",
                "• 不变表征与工具 do-干预引擎",
            ],
        ),
        (
            1004, MINT, "生物医药主场",
            [
                "• 吸烟与肺癌：E-value = 17.49",
                "• 肾结石后门调整：+5.4 百分点",
                "• RWD 倾向性评分平衡定理",
                "• 5,735 例 ICU 匹配：OR = 1.24",
            ],
        ),
    ]

    # Staged column-by-column reveal synchronized with the 21s recap narration
    col_starts = (0.0, 6.2, 12.0)
    for idx, (cx, col, title, lines) in enumerate(cols):
        c_prog = progress(max(0.0, elapsed - col_starts[idx]), 0.65) if step == 0 else 1.0
        if c_prog > 0.02:
            label(draw, (cx, 232), title, 25, color(col, c_prog), role="sans_bold", anchor="mt")
            bar_half = 150 * c_prog
            draw.line((cx - bar_half, 272, cx + bar_half, 272), fill=color(col, c_prog), width=2)
            for li, text in enumerate(lines):
                item_p = progress(max(0.0, elapsed - col_starts[idx] - 0.55 - li * 0.95), 0.55) if step == 0 else 1.0
                if item_p > 0.02:
                    label(draw, (cx - 150, 298 + li * 44), text, 17, color(WHITE, item_p), role="sans", anchor="lt")
        if idx < 2:
            vx = cx + 190
            draw.line((vx, 230, vx, 480), fill=FAINT, width=1)

    if step >= 1:
        draw.line((96, 506, 1084, 506), fill=FAINT, width=1)
        label(draw, (96, 526), "第三季终章预告 · S3E07", 17, color(GOLD, a1), role="sans_bold")
        label(draw, (310, 525), "《自适应临床试验与多臂老虎机》——如何在救人与严谨之间动态平衡？", 18, color(WHITE, a1), role="sans")


# ---------------------------------------------------------------------------
# Scene 12: outro (Minimalist Pure-Black Philosophical Closing Quote)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.70) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.65)

    label(
        draw,
        (640, 286),
        "“数据只会忠实记录世界发生了什么；",
        38,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(
        draw,
        (640, 354),
        "只有因果，才能告诉我们改变它之后会发生什么。”",
        38,
        color(GOLD, a0),
        role="serif_heavy",
        anchor="mm",
    )

    line_half = 180 * a0
    draw.line((640 - line_half, 424, 640 + line_half, 424), fill=FAINT, width=2)

    if step >= 1:
        label(
            draw,
            (640, 466),
            "钟形之外 · BeyondTheBell · S3E06",
            22,
            color(MUTED, a1),
            role="sans",
            anchor="mm",
        )
