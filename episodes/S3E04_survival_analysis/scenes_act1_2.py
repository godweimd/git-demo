"""Act 1 & Act 2 animated scenes for S3E04 (Wald Bomber through Cox Partial Likelihood)."""

import math

import numpy as np

from .sim_check import (
    censoring_bias_cohort,
    cox_partial_likelihood_sim,
    toy_10_cohort,
)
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
    draw_bomber_hi,
    draw_censor_cross_hi,
    draw_dashed_line,
    draw_km_emblem_hi,
    draw_step_curve_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: wald_bomber (1943 Wald Bomber -> Right Censoring -> 3-Node Timeline)
# ---------------------------------------------------------------------------


def draw_wald_bomber(draw, step, elapsed, t):
    heading(draw, "弹孔、幸存者与右删失")
    subheading(draw, "从 1943 沃德的轰炸机弹孔图，到百年生存分析三大里程碑", "第一幕 · 历史谜题")

    if step <= 2:
        a0 = progress(elapsed, 0.65) if step == 0 else 1.0
        armor = 0.0 if step == 0 else (progress(elapsed, 0.70) if step == 1 else 1.0)

        def _paint_bomber(d, m, s):
            draw_bomber_hi(d, 286, 386, 152, m, s, alpha=int(248 * a0), armor_intensity=armor, pulse_t=t)

        aa_overlay(draw, (110, 212, 464, 560), _paint_bomber)
        label(draw, (286, 566), "1943 · 返航轰炸机弹孔分布示意", 16, color(MUTED, a0), role="sans", anchor="mt")

        rx = 528
        label(draw, (rx, 224), "Abraham Wald (1943) · Columbia Statistical Research Group", 17, MUTED, role="sans")
        draw.line((rx, 254, 1140, 254), fill=FAINT, width=1)

        label(draw, (rx, 276), "机翼 / 机身 / 尾翼", 18, color(MUTED, a0), role="sans")
        label(draw, (rx + 215, 274), "弹孔密布（能带伤返航）", 21, color(CORAL, a0), role="sans_bold")

        label(draw, (rx, 322), "引擎 / 驾驶舱", 18, color(MUTED, a0), role="sans")
        label(draw, (rx + 215, 320), "几乎零弹孔（中弹即坠毁）", 21, color(MINT if step >= 1 else BLUE, a0), role="sans_bold")

        if step >= 1:
            a1 = progress(elapsed, 0.55) if step == 1 else 1.0
            draw.line((rx, 366, 1140, 366), fill=FAINT, width=1)
            label(draw, (rx, 384), "沃德逆向洞察：装甲应加在空白处，而非弹孔处", 21, color(MINT, a1), role="sans_bold")
            label(draw, (rx, 418), "样本被“能否返航”截断——缺失的正是关键信息。", 18, color(WHITE, a1), role="sans")

        if step >= 2:
            a2 = progress(elapsed, 0.55)
            draw.line((rx, 462, 1140, 462), fill=FAINT, width=1)
            label(draw, (rx, 480), "医学随访的镜像难题：右删失（Right Censoring）", 21, color(GOLD, a2), role="sans_bold")
            label(draw, (rx, 514), "失访或研究截止时仍健在的患者，绝不能直接删除！", 18, color(WHITE, a2), role="sans")
    else:
        line_y = 468
        xs = [258, 610, 960]
        draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

        p1 = progress(elapsed, 0.65)
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=GOLD, width=3)
        p2 = progress(max(0.0, elapsed - 0.32), 0.65)
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=MINT, width=3)

        # Node 1: 1943 Abraham Wald
        a0 = progress(elapsed, 0.55)
        paste_portrait(draw, "wald", xs[0], 314, width=172, height=202, alpha=a0, ring_color=GOLD, ring_alpha=180)

        def _dot0(d, m, s):
            d.ellipse((*m(xs[0] - 7, line_y - 7), *m(xs[0] + 7, line_y + 7)), fill=(*GOLD, int(255 * a0)))

        aa_overlay(draw, (xs[0] - 12, line_y - 12, xs[0] + 12, line_y + 12), _dot0)
        label(draw, (xs[0], 492), "1943", 22, color(GOLD, a0), role="math_bold", anchor="mt")
        label(draw, (xs[0], 522), "亚伯拉罕 · 沃德", 21, color(WHITE, a0), role="sans_bold", anchor="mt")
        label(draw, (xs[0], 550), "幸存者偏差与不完整观测", 15, color(MUTED, a0), role="sans", anchor="mt")

        # Node 2: 1958 Kaplan & Meier
        a1 = progress(max(0.0, elapsed - 0.22), 0.55)

        def _node1(d, m, s):
            draw_km_emblem_hi(d, xs[1], 314, 172, 202, m, s, alpha=int(248 * a1))
            d.ellipse((*m(xs[1] - 7, line_y - 7), *m(xs[1] + 7, line_y + 7)), fill=(*MINT, int(255 * a1)))

        aa_overlay(draw, (xs[1] - 96, 204, xs[1] + 96, 484), _node1)
        label(draw, (xs[1], 492), "1958", 22, color(MINT, a1), role="math_bold", anchor="mt")
        label(draw, (xs[1], 522), "卡普兰 · 迈耶", 21, color(WHITE, a1), role="sans_bold", anchor="mt")
        label(draw, (xs[1], 550), "乘积极限估计（非参数）", 15, color(MUTED, a1), role="sans", anchor="mt")

        # Node 3: 1972 David Cox
        a2 = progress(max(0.0, elapsed - 0.48), 0.55)
        paste_portrait(draw, "cox", xs[2], 314, width=172, height=202, alpha=a2, ring_color=BLUE, ring_alpha=185)

        def _dot2(d, m, s):
            d.ellipse((*m(xs[2] - 7, line_y - 7), *m(xs[2] + 7, line_y + 7)), fill=(*BLUE, int(255 * a2)))

        aa_overlay(draw, (xs[2] - 12, line_y - 12, xs[2] + 12, line_y + 12), _dot2)
        label(draw, (xs[2], 492), "1972", 22, color(BLUE, a2), role="math_bold", anchor="mt")
        label(draw, (xs[2], 522), "大卫 · 考克斯", 21, color(WHITE, a2), role="sans_bold", anchor="mt")
        label(draw, (xs[2], 550), "比例风险模型与偏似然", 15, color(MUTED, a2), role="sans", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 2: censoring_trap (Swimmer Plot + 2,000-Patient Bias Comparison)
# ---------------------------------------------------------------------------


def draw_censoring_trap(draw, step, elapsed, t):
    heading(draw, "失访的人为什么不能删？")
    subheading(draw, "左：10 人随访泳道图（事件 vs 右删失） ｜ 右：2,000 人队列模拟检验两种错误做法", "第一幕 · 直觉冲突")

    toy = toy_10_cohort()
    bias = censoring_bias_cohort()

    # Left: 10-patient swimmer plot
    sx0, sy0, sx1, sy1 = 116, 232, 540, 546
    draw_axis(
        draw,
        (sx0, sy0, sx1, sy1),
        x_ticks=[(0.0, "0"), (0.25, "6"), (0.5, "12"), (0.75, "18"), (1.0, "24月")],
        y_ticks=[],
        x_label="随访时间",
        y_label="10 位患者随访轨迹",
        show_y=True,
    )

    a_swim = progress(elapsed, 0.70) if step == 0 else 1.0

    def _paint_swimmer(d, m, s):
        # Study cutoff dashed line at t = 24
        draw_dashed_line(d, m(sx1, sy0), m(sx1, sy1), (*FAINT, 190), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))
        for idx, (pid, month, ev, _reason) in enumerate(toy["patients"]):
            py = sy0 + 18 + idx * 30
            frac = (month / 24.0) * a_swim
            px_end = sx0 + (sx1 - sx0) * frac
            col = CORAL if ev == 1 else GOLD
            # Dim censored patients in step 1 to show "deleting them"
            line_alpha = 55 if (step == 1 and ev == 0) else 225
            d.line((*m(sx0, py), *m(px_end, py)), fill=(*col, line_alpha), width=max(2, int(3.0 * s)))
            if a_swim > 0.75:
                if ev == 1:
                    r = 5.0
                    d.ellipse((*m(px_end - r, py - r), *m(px_end + r, py + r)), fill=(*CORAL, 255))
                else:
                    draw_censor_cross_hi(d, px_end, py, 6.2, m, s, fill=(*GOLD, line_alpha), width=2.2)

    aa_overlay(draw, (sx0 - 12, sy0 - 12, sx1 + 18, sy1 + 12), _paint_swimmer)

    for idx, (pid, _m, ev, reason) in enumerate(toy["patients"]):
        py = sy0 + 18 + idx * 30
        dim = 0.35 if (step == 1 and ev == 0) else 1.0
        label(draw, (sx0 - 12, py), f"P{pid}", 14, color(MUTED, dim), role="math", anchor="rm")
        if step == 0 and idx in (0, 1, 9):
            px_end = sx0 + (sx1 - sx0) * (toy["patients"][idx][1] / 24.0)
            tag_x = min(sx1 - 6, px_end + 12) if idx != 9 else sx1 - 44
            label(draw, (tag_x, py - 10), reason, 13, CORAL if ev == 1 else GOLD, role="sans", anchor="lm")

    # Legend under swimmer plot
    label(draw, (sx0, 580), "● 发生终点事件", 15, CORAL, role="sans")
    label(draw, (sx0 + 148, 580), "+ 右删失（失访 / 截止仍活）", 15, GOLD, role="sans")

    # Right: 2,000-patient bias comparison survival plot (compact right margin for Little sigma clearance)
    rx0, ry0, rx1, ry1 = 634, 234, 1054, 496
    draw_axis(
        draw,
        (rx0, ry0, rx1, ry1),
        x_ticks=[(0.0, "0"), (0.25, "6"), (0.5, "12"), (0.75, "18"), (1.0, "24月")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="时间",
        y_label="生存率 S(t) · 2,000 人模拟",
    )

    ts_true = np.linspace(0.0, 24.0, 120)
    ss_true = np.exp(-bias["lam_t"] * ts_true)

    def _paint_bias_curves(d, m, s):
        # 50% median dashed line
        y50 = ry1 - (ry1 - ry0) * 0.5
        draw_dashed_line(d, m(rx0, y50), m(rx1, y50), (*FAINT, 180), width=max(1, int(1.5 * s)), dash=int(8 * s), gap=int(6 * s))

        # True survival curve (blue reference)
        pts_t = [m(rx0 + (rx1 - rx0) * (tv / 24.0), ry1 - (ry1 - ry0) * sv) for tv, sv in zip(ts_true, ss_true)]
        d.line(pts_t, fill=(*BLUE, 210), width=max(2, int(2.6 * s)))

        if step >= 1:
            p1 = progress(elapsed, 0.75) if step == 1 else 1.0
            draw_step_curve_hi(d, bias["km_drop"]["t"], bias["km_drop"]["s"], (rx0, ry0, rx1, ry1), 24.0, m, s, fill=(*CORAL, 240), width=2.8, reveal_t=24.0 * p1)
        if step >= 2:
            p2 = progress(elapsed, 0.75) if step == 2 else 1.0
            draw_step_curve_hi(d, bias["km_alive"]["t"], bias["km_alive"]["s"], (rx0, ry0, rx1, ry1), 24.0, m, s, fill=(*GOLD, 235), width=2.8, reveal_t=24.0 * p2)
        if step >= 3:
            p3 = progress(elapsed, 0.75)
            draw_step_curve_hi(d, bias["km"]["t"], bias["km"]["s"], (rx0, ry0, rx1, ry1), 24.0, m, s, fill=(*MINT, 255), width=3.4, reveal_t=24.0 * p3)

    aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_bias_curves)

    # Compact upper-right legend shifted cleanly above all curves (zero contact with gold curve)
    label(draw, (rx1, ry0 - 12), "— 真实：18.0月 · S(24)=39.7%", 14, BLUE, role="sans", anchor="rt")
    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        label(draw, (rx1, ry0 + 9), "— 删失访：7.9月（低估）", 14, color(CORAL, a1), role="sans_bold", anchor="rt")
    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        label(draw, (rx1, ry0 + 30), "— 当存活：S(24)=51.0%（虚高）", 14, color(GOLD, a2), role="sans_bold", anchor="rt")
    if step >= 3:
        a3 = progress(elapsed, 0.5)
        label(draw, (rx1, ry0 + 51), "— KM：17.6月 · S(24)=39.0%", 14, color(MINT, a3), role="sans_bold", anchor="rt")
        label(draw, (rx0, 566), "非信息性右删失：失访前留在分母，失访后退出", 16, color(MINT, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: survival_hazard (S(t), h(t), and S(t) = exp(-H(t)))
# ---------------------------------------------------------------------------


def draw_survival_hazard(draw, step, elapsed, t):
    heading(draw, "生存函数与瞬时风险率")
    subheading(draw, "为什么生存分析以风险函数 h(t) 为主角？一行微积分连通两大核心量", "第二幕 · 理论骨架")

    # Left column: zero-skip derivation stack
    lx = 92
    a0 = progress(elapsed, 0.5) if step == 0 else 1.0
    label(draw, (lx, 214), "1. 生存函数（活过时刻 t 的概率）", 18, color(BLUE, a0), role="sans_bold")
    formula(draw, (lx + 10, 260), r"S(t) = P(T > t) = 1 - F(t)", 27, color(WHITE, a0))

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 304), "2. 瞬时风险率（活过 t 后下一瞬的出事速率）", 18, color(CORAL, a1), role="sans_bold")
        formula(draw, (lx + 10, 360), r"h(t) = \lim_{\Delta t \to 0^+} \frac{P(t \le T < t+\Delta t \mid T \ge t)}{\Delta t} = \frac{f(t)}{S(t)}", 22, color(WHITE, a1))

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (lx, 412), "3. 代入 f(t) = -S'(t)，化作对数导数", 18, color(GOLD, a2), role="sans_bold")
        formula(draw, (lx + 10, 464), r"h(t) = -\frac{S'(t)}{S(t)} = -\frac{d}{dt}\ln S(t)", 26, color(WHITE, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (lx, 514), "4. 两边从 0 积到 t：黄金恒等式", 18, color(MINT, a3), role="sans_bold")
        formula(draw, (lx + 10, 566), r"S(t) = \exp\left(-\int_0^t h(u)\,du\right) = e^{-H(t)}", 26, color(WHITE, a3))

    # Right column: stacked paired graphs shifted cleanly left/up for Little sigma clearance
    rx0, rx1 = 682, 1054
    top_box = (rx0, 238, rx1, 356)
    bot_box = (rx0, 408, rx1, 534)

    draw_axis(draw, top_box, x_ticks=[], y_ticks=[(0.0, "0"), (1.0, "高")], y_label="瞬时风险率 h(t)")
    draw_axis(
        draw,
        bot_box,
        x_ticks=[(0.0, "0"), (0.5, "t"), (1.0, "时间")],
        y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
        y_label="生存函数 S(t) = exp(-H(t))",
    )

    ts = np.linspace(0.02, 5.0, 140)
    # 1) Constant hazard (Exponential)
    h_const = np.full_like(ts, 0.36)
    s_const = np.exp(-0.36 * ts)
    # 2) Increasing hazard (Weibull aging k=2.0)
    h_inc = 0.22 * ts
    s_inc = np.exp(-0.11 * ts ** 2)
    # 3) Decreasing hazard (Post-op early risk)
    h_dec = 0.12 + 0.78 * np.exp(-1.1 * ts)
    H_dec = 0.12 * ts + (0.78 / 1.1) * (1.0 - np.exp(-1.1 * ts))
    s_dec = np.exp(-H_dec)

    rev = progress(elapsed, 0.85) if step in (0, 3) else 1.0
    n_show = max(2, int(len(ts) * rev))

    def _paint_pair(d, m, s):
        def _curve(box, ys, ymax, col, w=2.8):
            x0, y0, x1, y1 = box
            pts = [
                m(x0 + (x1 - x0) * (ts[i] / 5.0), y1 - (y1 - y0) * min(1.0, ys[i] / ymax))
                for i in range(n_show)
            ]
            d.line(pts, fill=col, width=max(2, int(w * s)))

        if step >= 1:
            _curve(top_box, h_const, 1.32, (*BLUE, 235))
        _curve(bot_box, s_const, 1.0, (*BLUE, 235))

        if step >= 3:
            _curve(top_box, h_inc, 1.32, (*CORAL, 235))
            _curve(bot_box, s_inc, 1.0, (*CORAL, 235))
            _curve(top_box, h_dec, 1.32, (*MINT, 235))
            _curve(bot_box, s_dec, 1.0, (*MINT, 235))

    aa_overlay(draw, (rx0 - 6, 230, rx1 + 6, 542), _paint_pair)

    # Single-row horizontal legend cleanly above top_box so zero curves can ever cross text
    if step >= 1:
        label(draw, (rx0 + 148, 212), "— 恒定", 14, BLUE, role="sans_bold", anchor="lt")
    if step >= 3:
        a3 = progress(elapsed, 0.5)
        label(draw, (rx0 + 216, 212), "— 上升(老化)", 14, color(CORAL, a3), role="sans_bold", anchor="lt")
        label(draw, (rx0 + 318, 212), "— 下降(术后)", 14, color(MINT, a3), role="sans_bold", anchor="lt")


# ---------------------------------------------------------------------------
# Scene 4: km_derivation (Chain Rule + At-Risk Survival + NPMLE)
# ---------------------------------------------------------------------------


def draw_km_derivation(draw, step, elapsed, t):
    heading(draw, "Kaplan-Meier 乘积极限推导")
    subheading(draw, "1958 年 Kaplan & Meier：把长期生存拆成一场场闯关，无需假设寿命分布", "第二幕 · 非参数基石")

    # Top half: visual checkpoint chain along time axis
    y_line = 278
    xs = [150, 390, 650, 910]
    p_chain = progress(elapsed, 0.80) if step == 0 else 1.0

    def _paint_checkpoints(d, m, s):
        x_end = xs[0] + (1070 - xs[0]) * p_chain
        d.line((*m(xs[0], y_line), *m(x_end, y_line)), fill=(*FAINT, 220), width=max(2, int(2.6 * s)))
        if step >= 1:
            for a, b in zip(xs[:-1], xs[1:]):
                draw_arrow_hi(d, m(a + 14, y_line), m(b - 14, y_line), (*MINT, 230), width=max(2, int(2.8 * s)), head_len=int(12 * s))
        for idx, cx in enumerate(xs):
            col = BLUE if idx == 0 else CORAL
            r = 8.0
            d.ellipse((*m(cx - r, y_line - r), *m(cx + r, y_line + r)), fill=(*col, 255))
        # Gold right-censoring '+' quietly exiting between t1 and t2
        if step >= 2:
            a2 = progress(elapsed, 0.55) if step == 2 else 1.0
            cx_c = 520
            draw_censor_cross_hi(d, cx_c, y_line, 7.5, m, s, fill=(*GOLD, int(255 * a2)), width=2.4)
            draw_arrow_hi(d, m(cx_c, y_line - 10), m(cx_c, y_line - 44), (*GOLD, int(230 * a2)), width=max(2, int(2.0 * s)), head_len=int(10 * s))

    aa_overlay(draw, (120, 210, 1110, 330), _paint_checkpoints)

    for idx, (cx, expr) in enumerate(zip(xs, ("t_0 = 0", "t_1", "t_2", "t_k"))):
        formula(draw, (cx, y_line + 26), expr, 20, WHITE if idx == 0 else CORAL, anchor="mm")

    if step >= 1:
        label(draw, (270, y_line - 22), "闯过第 1 关", 16, MINT, role="sans", anchor="mb")
        label(draw, (585, y_line + 18), "第 2 关区间", 14, MUTED, role="sans", anchor="mt")
        label(draw, (780, y_line - 22), "⋯ 闯过第 k 关", 16, MINT, role="sans", anchor="mb")
    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        # Put censoring note cleanly centered above the gold arrow, and at-risk counts below t1 & tk (zero overlap!)
        label(draw, (520, 214), "中途删失 cj：悄悄退分母，不掉阶梯", 16, color(GOLD, a2), role="sans_bold", anchor="mb")
        label(draw, (390, 326), "在风险 n1 · 出事 d1", 15, color(BLUE, a2), role="sans", anchor="mt")
        label(draw, (910, 326), "在风险 nk · 出事 dk", 15, color(BLUE, a2), role="sans", anchor="mt")

    # Bottom half: 3-line zero-skip derivation
    draw.line((88, 354, 1112, 354), fill=FAINT, width=1)
    lx = 96

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 372), "第一步 · 条件概率链式法则", 18, color(BLUE, a1), role="sans_bold")
        formula(draw, (lx + 260, 384), r"S(t_k) = P(T > t_1) \cdot P(T > t_2 \mid T > t_1) \cdots P(T > t_k \mid T > t_{k-1})", 22, color(WHITE, a1))

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (lx, 444), "第二步 · 每关经验存活率", 18, color(MINT, a2), role="sans_bold")
        formula(draw, (lx + 260, 458), r"\hat{S}(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right)", 30, color(WHITE, a2))
        label(draw, (706, 458), "只在事件时刻下跌，删失仅更新下一关分母", 17, color(GOLD, a2), role="sans", anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (lx, 534), "第三步 · 非参数极大似然", 18, color(VIOLET, a3), role="sans_bold")
        formula(draw, (lx + 260, 548), r"L = \prod_{j} (1 - q_j)^{n_j - d_j}\, q_j^{d_j} \;\Rightarrow\; \hat{q}_j = \frac{d_j}{n_j}", 24, color(WHITE, a3))


# ---------------------------------------------------------------------------
# Scene 5: km_walkthrough (10-Patient Hand Calculation + Greenwood CI)
# ---------------------------------------------------------------------------


def draw_km_walkthrough(draw, step, elapsed, t):
    heading(draw, "手算演练：10 人队列画阶梯")
    subheading(draw, "逐关更新在风险人数，叠加 Greenwood 95% 置信带与删失错解对比", "第二幕 · 算例拆解")

    toy = toy_10_cohort()
    km = toy["km"]
    km_drop = toy["km_drop"]

    # Left: KM staircase plot
    px0, py0, px1, py1 = 112, 232, 624, 536
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "0"), (0.25, "6"), (0.5, "12"), (0.75, "18"), (1.0, "24月")],
        y_ticks=[(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="随访月数",
        y_label="生存概率 S(t)",
    )

    if step == 0:
        rev_t = 8.5 * progress(elapsed, 0.85)
    else:
        rev_t = 24.0

    def _paint_km(d, m, s):
        # 0.50 median line
        y50 = py1 - (py1 - py0) * 0.5
        draw_dashed_line(d, m(px0, y50), m(px1, y50), (*FAINT, 190), width=max(1, int(1.5 * s)), dash=int(8 * s), gap=int(6 * s))

        # Greenwood 95% CI band in step >= 2
        if step >= 2:
            a_ci = progress(elapsed, 0.65) if step == 2 else 1.0
            ts_b = km["t"]
            lo_b = km["ci_lo"]
            hi_b = km["ci_hi"]
            for i in range(len(ts_b)):
                t0 = float(ts_b[i])
                t1 = float(ts_b[i + 1]) if i + 1 < len(ts_b) else 24.0
                x_a = px0 + (px1 - px0) * (t0 / 24.0)
                x_b = px0 + (px1 - px0) * (t1 / 24.0)
                y_hi = py1 - (py1 - py0) * float(hi_b[i])
                y_lo = py1 - (py1 - py0) * float(lo_b[i])
                d.rectangle((*m(x_a, y_hi), *m(x_b, y_lo)), fill=(*MINT, int(46 * a_ci)))

        # Step 3: overlay naive drop-censored curve in Coral dashed
        if step >= 3:
            a_dr = progress(elapsed, 0.70)
            draw_step_curve_hi(d, km_drop["t"], km_drop["s"], (px0, py0, px1, py1), 24.0, m, s, fill=(*CORAL, int(230 * a_dr)), width=2.6, reveal_t=24.0 * a_dr, dashed=True)

        # True KM step curve
        draw_step_curve_hi(d, km["t"], km["s"], (px0, py0, px1, py1), 24.0, m, s, fill=(*MINT, 255), width=3.4, reveal_t=rev_t)

        # Gold '+' censoring ticks on KM plateaus
        for ct, cs in zip(km["censor_t"], km["censor_s"]):
            if ct <= rev_t:
                cx = px0 + (px1 - px0) * (float(ct) / 24.0)
                cy = py1 - (py1 - py0) * float(cs)
                draw_censor_cross_hi(d, cx, cy, 6.4, m, s, fill=(*GOLD, 255), width=2.2)

        # Median vertical anchor at t=18
        if step >= 1:
            mx = px0 + (px1 - px0) * (18.0 / 24.0)
            draw_dashed_line(d, m(mx, y50), m(mx, py1), (*GOLD, 210), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))

    aa_overlay(draw, (px0 - 10, py0 - 10, px1 + 12, py1 + 10), _paint_km)

    if step >= 1:
        mx = px0 + (px1 - px0) * (18.0 / 24.0)
        label(draw, (mx + 6, py1 - (py1 - py0) * 0.5 - 14), "KM 中位 18 月", 15, GOLD, role="sans_bold", anchor="lb")
    if step >= 3:
        a3 = progress(elapsed, 0.5)
        label(draw, (px0 + 18, py1 - 24), "— — 删掉失访：中位 12 月，t=18 砸到 0%", 15, color(CORAL, a3), role="sans_bold", anchor="lb")

    # Right: compact calculation table (rows revealed cleanly)
    tx = 660
    headers = [("月 t", 0), ("人数 n", 60), ("事件 d", 124), ("删失", 190), ("S(t)", 258), ("备注", 344)]
    for h_txt, dx in headers:
        label(draw, (tx + dx, 224), h_txt, 16, MUTED, role="sans_bold")
    draw.line((tx, 250, 1126, 250), fill=FAINT, width=1)

    rows = [
        ("3", "10", "1", "0", "0.900", "9/10", CORAL),
        ("5+", "9", "0", "1", "0.900", "水平 +", GOLD),
        ("7", "8", "1", "0", "0.788", "× 7/8", CORAL),
        ("9+", "7", "0", "1", "0.788", "水平 +", GOLD),
        ("12", "6", "2", "0", "0.525", "× 4/6", CORAL),
        ("15+", "4", "0", "1", "0.525", "水平 +", GOLD),
        ("18", "3", "1", "0", "0.350", "跨 0.50", MINT),
    ]
    n_vis = 3 if step == 0 else len(rows)
    for idx in range(n_vis):
        rt, rn, rd, rc, rs, rnote, rcol = rows[idx]
        ry = 262 + idx * 32
        hi_col = WHITE if (step == 0 and idx < 3) or (step >= 1 and idx == 6) else MUTED
        label(draw, (tx + 0, ry), rt, 16, rcol if rc == "1" else WHITE, role="math_bold")
        label(draw, (tx + 64, ry), rn, 16, BLUE, role="math")
        label(draw, (tx + 122, ry), rd, 16, CORAL if rd != "0" else MUTED, role="math")
        label(draw, (tx + 184, ry), rc, 16, GOLD if rc != "0" else MUTED, role="math")
        label(draw, (tx + 256, ry), rs, 16, MINT if idx == 6 else hi_col, role="math_bold")
        label(draw, (tx + 342, ry), rnote, 15, rcol, role="sans")

    # Greenwood formula below table in step >= 2 (pure supported mini-LaTeX, well clear of sigma!)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((tx, 496, 1084, 496), fill=FAINT, width=1)
        label(draw, (tx, 506), "Greenwood 方差（右侧人数越少，置信带越宽）", 15, color(MINT, a2), role="sans_bold")
        formula(draw, (tx, 560), r"Var(\hat{S}) = \hat{S}(t)^2 \sum_{t_j \le t} \frac{d_j}{n_j(n_j - d_j)}", 22, color(WHITE, a2))


# ---------------------------------------------------------------------------
# Scene 6: cox_model (Semi-Parametric Decomposition & HR Misconception)
# ---------------------------------------------------------------------------


def draw_cox_model(draw, step, elapsed, t):
    heading(draw, "Cox 比例风险模型：拆开时间与特征")
    subheading(draw, "1972 年 David Cox 半参数框架：让基准风险随时间任意波动，特征决定风险倍率", "第二幕 · 多变量回归")

    # Left: equations & HR cancellation
    lx = 92
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (lx, 218), "当协变量 x 包含年龄、分期、突变与用药方案时：", 18, color(MUTED, a0), role="sans")

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(draw, (lx, 286), r"h(t \mid x) = h_0(t) \cdot \exp(\beta^T x)", 33, color(WHITE, a1))
        label(draw, (lx + 150, 326), "基准风险（只随时间）", 15, color(BLUE, a1), role="sans")
        label(draw, (lx + 365, 326), "特征倍率（只看个体）", 15, color(GOLD, a1), role="sans")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((lx, 366, 610, 366), fill=FAINT, width=1)
        label(draw, (lx, 382), "任取两位患者 x1, x2 求比值：h0(t) 自动消去！", 18, color(MINT, a2), role="sans_bold")
        formula(draw, (lx, 444), r"HR = \frac{h(t \mid x_1)}{h(t \mid x_2)} = \exp(\beta^T(x_1 - x_2))", 26, color(WHITE, a2))
        label(draw, (lx, 496), "风险比 HR 恒定不随时间变 —— 比例风险（PH）假设", 17, color(GOLD, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((lx, 530, 610, 530), fill=FAINT, width=1)
        label(draw, (lx, 544), "高频误区提醒：HR = 0.50 ≠ 中位生存期一定翻倍", 18, color(CORAL, a3), role="sans_bold")
        label(draw, (lx, 574), "它精确表达的是“任意时刻瞬时出事风险减半”。", 16, color(MUTED, a3), role="sans")

    # Right: S(t) = S_0(t)^HR curves (compact right edge for Little sigma clearance)
    rx0, ry0, rx1, ry1 = 672, 236, 1054, 504
    draw_axis(
        draw,
        (rx0, ry0, rx1, ry1),
        x_ticks=[(0.0, "0"), (0.5, "24"), (1.0, "48月")],
        y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="时间 t",
        y_label="生存曲线 S(t) = S0(t)^HR",
    )

    ts = np.linspace(0.0, 48.0, 140)
    # Weibull baseline S0(t) with shape=1.4 so HR=0.5 does NOT double median (proving the caveat!)
    s0 = np.exp(-((ts / 24.0) ** 1.4))
    s_low = s0 ** 0.50   # HR = 0.50
    s_high = s0 ** 2.00  # HR = 2.00

    p_c = progress(elapsed, 0.80) if step in (2, 3) else 1.0
    n_show = max(2, int(len(ts) * p_c)) if step >= 2 else len(ts)

    def _paint_hr(d, m, s):
        y50 = ry1 - (ry1 - ry0) * 0.5
        draw_dashed_line(d, m(rx0, y50), m(rx1, y50), (*FAINT, 180), width=max(1, int(1.5 * s)), dash=int(8 * s), gap=int(6 * s))

        def _draw_s(arr, col, w=3.0, cnt=len(ts)):
            pts = [m(rx0 + (rx1 - rx0) * (ts[i] / 48.0), ry1 - (ry1 - ry0) * arr[i]) for i in range(cnt)]
            d.line(pts, fill=col, width=max(2, int(w * s)))

        _draw_s(s0, (*BLUE, 235), 2.8)
        if step >= 2:
            _draw_s(s_low, (*MINT, 250), 3.3, n_show)
            _draw_s(s_high, (*CORAL, 240), 3.0, n_show)

    aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_hr)

    label(draw, (rx1 - 8, ry0 + 12), "— HR = 0.50（瞬时风险减半）", 15, MINT if step >= 2 else FAINT, role="sans_bold", anchor="rt")
    label(draw, (rx1 - 8, ry0 + 36), "— HR = 1.00（基准对照组）", 15, BLUE, role="sans", anchor="rt")
    label(draw, (rx1 - 8, ry0 + 60), "— HR = 2.00（瞬时风险翻倍）", 15, CORAL if step >= 2 else FAINT, role="sans_bold", anchor="rt")


# ---------------------------------------------------------------------------
# Scene 7: cox_partial_likelihood (h0(tj) Cancellation -> Softmax & 1,000-Pt Fit)
# ---------------------------------------------------------------------------


def draw_cox_partial_likelihood(draw, step, elapsed, t):
    heading(draw, "偏似然绝杀：不知 h0(t) 怎么估 β？")
    subheading(draw, "只盯住事件发生的瞬间：分子分母消去 h0(tj)，竟与 Softmax 交叉熵同构", "第二幕 · 数学高潮")

    cox = cox_partial_likelihood_sim()

    # Left: 3-step zero-skip cancellation proof
    lx = 92
    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    label(draw, (lx, 214), "难题：h0(t) 是完全未知的任意函数，如何直接解出 β？", 18, color(GOLD, a0), role="sans_bold")

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 254), "1. 盯住事件时刻 tj：风险集 R(tj) 中恰有 1 人出事，轮到 i 的概率", 16, color(BLUE, a1), role="sans_bold")
        formula(draw, (lx + 12, 314), r"P(i \mid R(t_j)) = \frac{h(t_j \mid x_i)}{\sum_{l \in R(t_j)} h(t_j \mid x_l)}", 24, color(WHITE, a1))

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (lx, 376), "2. 代入 Cox 模型，分子分母的 h0(tj) 严丝合缝消元！", 17, color(MINT, a2), role="sans_bold")
        # Unified denominator l in R(t_j), with Mint slashes centered cleanly on h_0(t_j)
        formula(draw, (lx + 12, 438), r"= \frac{h_0(t_j)\,e^{\beta^T x_i}}{\sum_{l \in R(t_j)} h_0(t_j)\,e^{\beta^T x_l}} = \frac{e^{\beta^T x_i}}{\sum_{l \in R(t_j)} e^{\beta^T x_l}}", 22, color(WHITE, a2))

        p_slash = progress(max(0.0, elapsed - 0.25), 0.55) if step == 2 else 1.0
        if p_slash > 0.02:
            def _paint_slashes(d, m, s):
                w = max(2, int(2.8 * s))
                # Top h_0(t_j) dead-center
                d.line((*m(160, 424), *m(160 + 52 * p_slash, 424 - 22 * p_slash)), fill=(*MINT, 245), width=w)
                # Bottom h_0(t_j) dead-center
                d.line((*m(192, 464), *m(192 + 52 * p_slash, 464 - 22 * p_slash)), fill=(*MINT, 245), width=w)

            aa_overlay(draw, (144, 390, 272, 480), _paint_slashes)

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((lx, 496, 626, 496), fill=FAINT, width=1)
        label(draw, (lx, 508), "3. 连乘所有事件时刻 → Cox 偏似然 = 风险集上的 Softmax！", 17, color(VIOLET, a3), role="sans_bold")
        formula(draw, (lx + 12, 562), r"L_p(\beta) = \prod_{j=1}^k \frac{e^{\beta^T x_{(j)}}}{\sum_{l \in R(t_j)} e^{\beta^T x_l}}", 24, color(WHITE, a3))

    # Right: 1,000-patient partial log-likelihood concave curve (shifted left/up for sigma clearance)
    rx0, ry0, rx1, ry1 = 682, 276, 1052, 500
    draw_axis(
        draw,
        (rx0, ry0, rx1, ry1),
        x_ticks=[(0.0, "-1.4"), (0.44, "-0.7"), (0.85, "0.0")],
        y_ticks=[(0.0, "低"), (1.0, "峰值")],
        x_label="回归系数 β",
        y_label="偏对数似然 log Lp(β) · 1,000 人模拟",
    )

    grid = cox["grid"]
    ll = cox["ll_vals"]
    g_min, g_max = float(grid[0]), float(grid[-1])
    ll_min = float(np.min(ll))
    ll_max = float(cox["ll_max"])
    ll_span = max(1e-6, ll_max - ll_min)

    def _gx(b):
        return rx0 + (rx1 - rx0) * ((b - g_min) / (g_max - g_min))

    def _gy(v):
        return ry1 - (ry1 - ry0) * ((v - ll_min) / ll_span) * 0.90

    p_ll = progress(elapsed, 0.80) if step == 3 else (1.0 if step >= 3 else 0.0)

    def _paint_ll(d, m, s):
        tx_true = _gx(cox["true_beta"])
        draw_dashed_line(d, m(tx_true, ry0 + 8), m(tx_true, ry1), (*GOLD, 185), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))

        if step >= 2:
            cnt = len(grid) if step >= 3 else max(2, int(len(grid) * progress(elapsed, 0.85)))
            pts = [m(_gx(grid[i]), _gy(ll[i])) for i in range(cnt)]
            d.line(pts, fill=(*VIOLET, 245), width=max(2, int(3.2 * s)))

        if step >= 3 and p_ll > 0.2:
            px_hat = _gx(cox["beta_hat"])
            py_hat = _gy(cox["ll_max"])
            draw_dashed_line(d, m(px_hat, py_hat), m(px_hat, ry1), (*MINT, 220), width=max(1, int(1.8 * s)), dash=int(6 * s), gap=int(5 * s))
            r = 6.5
            d.ellipse((*m(px_hat - r, py_hat - r), *m(px_hat + r, py_hat + r)), fill=(*MINT, 255))

    aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_ll)

    label(draw, (_gx(cox["true_beta"]) + 6, ry1 - 24), "真值 β=-0.69", 14, GOLD, role="sans", anchor="lb")
    if step >= 3:
        a3 = progress(elapsed, 0.55)
        # True Cambria Math \hat{\beta} cleanly distinguishing estimate from true beta below
        label(draw, (rx0, 200), "牛顿法 MLE：", 16, color(MINT, a3), role="sans_bold", anchor="lt")
        formula(draw, (rx0 + 108, 210), rf"\hat{{\beta}} = {cox['beta_hat']:.3f} \pm {cox['se_beta']:.3f}", 19, color(MINT, a3))
        label(draw, (rx0, 228), f"估计 HR = {cox['hr_hat']:.3f} (95% CI 0.40–0.55)", 15, color(WHITE, a3), role="sans", anchor="lt")
        label(draw, (rx0, 566), "634 起事件精准还原真实 HR = 0.50", 16, color(MINT, a3), role="sans_bold")
