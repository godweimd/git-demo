"""Act 1 & Act 2 scenes for S5E02: Point Estimation & Estimator Evaluation.

Scenes:
  1. hook_two_answers     -- Same 4 numbers (2,4,5,7), 3 estimates (9, 7, 8.75) + Pearson vs Fisher
  2. method_of_moments    -- Matching E[X] = theta/2 to x_bar, plus (1,1,1,9) boundary flaw
  3. maximum_likelihood   -- Joint likelihood cliff L(theta) = theta^{-n} 1{theta >= X_(n)}
  4. unbiased_correction  -- Zero-skip derivation of E[X_(n)] = n/(n+1) theta + n+1 equal gaps
  5. sampling_dist_race   -- 3 exact densities stacked along true theta = 10 (5000 simulated rounds)
"""

import math

from cinekit.easing import clamp, ease_out_cubic, smoothstep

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
    draw_curve_fill_hi,
    draw_dashed_line,
    draw_dot_hi,
    draw_glow_polyline_hi,
    fisher_portrait,
    formula,
    heading,
    label,
    paste_portrait,
    pearson_portrait,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: Opening Hook — Same Data, Three Answers + Pearson vs Fisher
# ---------------------------------------------------------------------------


def draw_hook_two_answers(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    heading(draw, "同一批数据，为什么能估出不同的答案？", size=40)
    subheading(
        draw,
        "第 7 章 · §7.1 点估计与 §7.2 估计量评价",
        "《概率论与数理统计》第 2 版",
    )

    # Number line box (steps 0-2 full width; step 3 compresses smoothly to left side while portraits appear right)
    if step < 3:
        x0, x1 = 108, 1140
        y_line = 330
    else:
        x0, x1 = 104, 650
        y_line = 316

    def to_x(v):
        return x0 + (x1 - x0) * (v / 12.0)

    sample = (2, 4, 5, 7)

    # Subtle animated mystery glow for unknown upper bound theta (drifting gently between 7.5 and 11.2)
    theta_probe = 9.0 + 1.15 * math.sin(t * 1.15)
    p_samples = 1.0 if step >= 2 else (progress(elapsed, 0.8) if step == 1 else progress(elapsed, 0.9) * 0.45)

    def _paint_line(d, m, s):
        # Unknown uniform interval ribbon [0, theta_probe]
        x_end_unknown = to_x(theta_probe) if step < 2 else to_x(9.6 + 0.45 * math.sin(t * 1.1))
        p0_u = m(to_x(0), y_line - 36)
        p1_u = m(x_end_unknown, y_line)
        d.rectangle((*p0_u, *p1_u), fill=(*GOLD, 22))
        d.line((*m(to_x(0), y_line - 36), *m(x_end_unknown, y_line - 36)), fill=(*GOLD, 115), width=max(1, int(1.6 * s)))

        # Axis
        d.line((*m(x0, y_line), *m(x1, y_line)), fill=(*FAINT, 240), width=max(2, int(2.2 * s)))
        for tick in (0, 2, 4, 6, 8, 10, 12):
            tx = to_x(tick)
            d.line((*m(tx, y_line - 5), *m(tx, y_line + 6)), fill=(*FAINT, 230), width=max(1, int(1.8 * s)))

        # Unknown ceiling dashed vertical line
        draw_dashed_line(
            d,
            m(x_end_unknown, y_line - 68),
            m(x_end_unknown, y_line + 8),
            (*GOLD, 185),
            width=max(2, int(2.0 * s)),
            dash=7 * s,
            gap=5 * s,
        )

        # Observed 4 sample dots (2, 4, 5, 7)
        if p_samples > 0.05:
            for idx, v in enumerate(sample):
                local_p = clamp((p_samples - idx * 0.12) / 0.45, 0.0, 1.0)
                if local_p > 0.01:
                    r_pulse = (6.8 + 0.65 * math.sin(t * 2.4 + idx)) * ease_out_cubic(local_p)
                    draw_dot_hi(d, m(to_x(v), y_line), r_pulse, BLUE, s, alpha=int(248 * local_p))

        # Three competing estimate markers (step >= 2)
        if step >= 2:
            e_p = 1.0 if step > 2 else p
            markers = [
                (9.0, BLUE, -68, 0.0),
                (7.0, CORAL, -94, 0.18),
                (8.75, MINT, -42, 0.36),
            ]
            for val, col, dy_stem, delay in markers:
                mp = clamp((e_p - delay) / 0.45, 0.0, 1.0)
                if mp > 0.02:
                    vx = to_x(val)
                    stem_bot = y_line - 34 if abs(val - 7.0) < 0.1 else y_line - 4
                    draw_dashed_line(
                        d,
                        m(vx, y_line + dy_stem),
                        m(vx, stem_bot),
                        (*col, int(225 * mp)),
                        width=max(2, int(2.2 * s)),
                        dash=6 * s,
                        gap=4 * s,
                    )
                    draw_dot_hi(d, m(vx, y_line + dy_stem), 5.0, col, s, alpha=int(245 * mp))

    aa_overlay(draw, (x0 - 20, y_line - 110, x1 + 20, y_line + 30), _paint_line)

    # Axis numeric ticks
    for tick in (0, 2, 4, 6, 8, 10, 12):
        label(draw, (to_x(tick), y_line + 24), str(tick), 16, MUTED, role="sans", anchor="ms")

    # Unknown ceiling annotation
    if step < 2:
        qx = to_x(theta_probe)
        label(draw, (qx, y_line - 82), "未知上限 θ = ?", 20, GOLD, role="sans_bold", anchor="ms")
        formula(draw, (to_x(0), y_line - 54), r"X_1, X_2, X_3, X_4 \sim U(0, \theta)", 21, MUTED, anchor="lm")
    else:
        label(draw, (to_x(0), y_line - 56), "样本 (2, 4, 5, 7)", 18, BLUE, role="sans_bold", anchor="ls")

    # Sample value pills above dots
    if p_samples > 0.25:
        for v in sample:
            label(draw, (to_x(v), y_line - 18), str(v), 17, WHITE, role="sans_bold", anchor="ms")

    # Three estimator callouts in step 2 (clean 3-column layout below axis)
    if step == 2:
        cols = [
            (240, "规则一 · 矩估计", r"2\bar{x} = 2 \times 4.5 = 9", "用平均位置翻倍", BLUE, 0.0),
            (610, "规则二 · 最大似然", r"x_{(4)} = 7", "直接取样本最大值", CORAL, 0.18),
            (960, "规则三 · 无偏校正", r"\frac{5}{4}x_{(4)} = 8.75", "按空隙比例补齐", MINT, 0.36),
        ]
        for cx, title, expr, note, col, delay in cols:
            cp = clamp((p - delay) / 0.45, 0.0, 1.0)
            if cp > 0.02:
                draw.line((cx - 120, 412, cx + 120, 412), fill=color(col, 0.65 * cp), width=2)
                label(draw, (cx, 434), title, 21, color(col, cp), role="sans_bold", anchor="mm")
                formula(draw, (cx, 488), expr, 26, color(WHITE, cp), anchor="mm")
                label(draw, (cx, 536), note, 17, color(MUTED, cp), role="sans", anchor="mm")

    # Step 0 / 1 clean takeaway line below axis
    if step == 0:
        label(draw, (108, 434), "上一集（S5E01）：样本统计量随每次抽样波动", 22, MUTED, role="sans")
        label(draw, (108, 476), "这一集（S5E02）：手握同一批样本，如何构造并评判点估计？", 25, color(GOLD, p), role="sans_bold")
    elif step == 1:
        formula(draw, (108, 452), r"X_1, X_2, X_3, X_4 \sim U(0, \theta) \quad \text{(i.i.d.)}", 28, WHITE, anchor="lm")
        label(draw, (108, 512), "只看到 4 个观测值 (2, 4, 5, 7)，如何用它们猜出未知天花板 θ？", 22, color(MUTED, p), role="sans")

    # Step 3: Compact left summary + Right historical portraits (Pearson 1894 vs Fisher 1912-1922)
    if step == 3:
        # Left summary list
        rows = [
            ("矩估计（MoM）", "9.00", BLUE),
            ("最大似然（MLE）", "7.00", CORAL),
            ("无偏校正（UB）", "8.75", MINT),
        ]
        for idx, (name, val, col) in enumerate(rows):
            ry = 414 + idx * 54
            label(draw, (108, ry), name, 21, col, role="sans_bold", anchor="lm")
            label(draw, (376, ry), f"→   {val}", 24, WHITE, role="math_bold", anchor="lm")
        label(draw, (108, 566), "三种规则差超 25% —— 谁才更靠谱？", 20, GOLD, role="sans_bold", anchor="lm")

        # Vertical hairline divider
        draw.line((696, 212, 696, 560), fill=FAINT, width=1)

        # Archival portraits side-by-side on the right (kept cleanly above Little sigma!)
        p_alpha = p
        paste_portrait(draw, pearson_portrait(140, 170), 824, 316, alpha=p_alpha, ring_color=BLUE)
        label(draw, (824, 424), "Karl Pearson", 20, WHITE, role="serif_heavy", anchor="mm")
        label(draw, (824, 452), "1894 · 矩估计（MoM）", 17, BLUE, role="sans_bold", anchor="mm")
        label(draw, (824, 478), "用样本矩对齐总体矩", 16, MUTED, role="sans", anchor="mm")

        paste_portrait(draw, fisher_portrait(140, 170), 1068, 316, alpha=p_alpha, ring_color=GOLD)
        label(draw, (1068, 424), "Ronald A. Fisher", 20, WHITE, role="serif_heavy", anchor="mm")
        label(draw, (1068, 452), "1912–1922 · 最大似然", 17, GOLD, role="sans_bold", anchor="mm")
        label(draw, (1068, 478), "确立估计量评价体系", 16, MUTED, role="sans", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 2: Method of Moments — Uniform Gravity Center & Boundary Flaw
# ---------------------------------------------------------------------------


def draw_method_of_moments(draw, step, elapsed, t):
    p = progress(elapsed, 0.6)
    heading(draw, "第一招 · 矩估计：用样本矩对齐总体矩", size=40)
    subheading(draw, "§7.1 矩估计法（Method of Moments）", "1894 · Karl Pearson")

    # Top-left visual: Uniform(0, theta) density rectangle + fulcrum balance
    is_edge = step == 3
    ax = (104, 240, 610, 444)
    draw_axis(
        draw,
        ax,
        x_ticks=(),
        y_ticks=[(0.65, "1/θ")],
        x_label="x",
        y_label="f(x)",
    )

    x0, y0, x1, y1 = ax

    def vx(v):
        return x0 + (x1 - x0) * (v / 12.0)

    sample = (1, 1, 1, 9) if is_edge else (2, 4, 5, 7)
    xbar = 3.0 if is_edge else 4.5
    th_est = 6.0 if is_edge else 9.0
    rect_h = (y1 - y0) * 0.65
    y_rect = y1 - rect_h

    def _paint_mom(d, m, s):
        # Uniform rectangle [0, th_est]
        rect_col = CORAL if is_edge else BLUE
        rx_end = vx(th_est)
        d.rectangle((*m(vx(0), y_rect), *m(rx_end, y1)), fill=(*rect_col, 32))
        d.line((*m(vx(0), y_rect), *m(rx_end, y_rect)), fill=(*rect_col, 235), width=max(2, int(2.6 * s)))
        d.line((*m(rx_end, y_rect), *m(rx_end, y1)), fill=(*rect_col, 235), width=max(2, int(2.4 * s)))

        # Center-of-mass triangle fulcrum cleanly tucked right under axis (y1+2 .. y1+13)
        fx = vx(xbar)
        tri = [m(fx, y1 + 2), m(fx - 9, y1 + 13), m(fx + 9, y1 + 13)]
        d.polygon(tri, fill=(*GOLD, 235))
        draw_dashed_line(d, m(fx, y_rect - 18), m(fx, y1), (*GOLD, 210), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)

        # Doubling arrow from theta/2 to theta (step >= 2)
        if step >= 2:
            ap = 1.0 if step > 2 else p
            x_tip = fx + (rx_end - fx) * ease_out_cubic(ap)
            draw_arrow_hi(d, m(fx, y_rect - 16), m(x_tip, y_rect - 16), (*GOLD, 235), width=max(2, int(2.4 * s)), head_len=11 * s)

        # Sample points on axis (slightly stacked if repeated like 1,1,1)
        counts = {}
        for idx, v in enumerate(sample):
            c_idx = counts.get(v, 0)
            counts[v] = c_idx + 1
            py = y1 - 8 - c_idx * 15
            dot_col = CORAL if (is_edge and v > th_est) else BLUE
            r_dot = 6.2 + 0.5 * math.sin(t * 2.5 + idx)
            draw_dot_hi(d, m(vx(v), py), r_dot, dot_col, s)

        # Highlight contradiction marker in step 3
        if is_edge:
            x_bad = vx(9.0)
            draw_dashed_line(d, m(x_bad, y_rect - 14), m(x_bad, y1 - 12), (*CORAL, 225), width=max(2, int(2.2 * s)), dash=5 * s, gap=4 * s)

    aa_overlay(draw, (x0 - 20, y0 - 30, x1 + 20, y1 + 30), _paint_mom)

    # Custom dynamic x-ticks positioned cleanly below fulcrum triangle (y1 + 33)
    mom_ticks = (0, 3, 6, 9, 12) if is_edge else (0, 4.5, 9, 12)
    for tv in mom_ticks:
        tx = vx(tv)
        draw.line((tx, y1, tx, y1 + 5), fill=FAINT, width=2)
        t_txt = "4.5" if tv == 4.5 else str(int(tv))
        tcol = GOLD if abs(tv - xbar) < 1e-6 else (CORAL if (is_edge and tv in (6, 9)) else MUTED)
        label(draw, (tx, y1 + 34), t_txt, 16, tcol, role="sans_bold" if tcol != MUTED else "sans", anchor="ms")

    if not is_edge:
        label(draw, (vx(xbar), y_rect - 34), "重心 θ/2 = 4.5" if step >= 2 else "重心 = θ/2", 18, GOLD, role="sans_bold", anchor="ms")
        if step >= 2:
            label(draw, (vx(9.0) + 12, y_rect - 15), "×2 → 9", 18, BLUE, role="sans_bold", anchor="lm")
    else:
        label(draw, (vx(3.0), y_rect - 34), "均值 3 → 上限 6", 18, GOLD, role="sans_bold", anchor="ms")
        label(draw, (vx(9.0), y_rect - 24), "已观测到 9 !", 19, CORAL, role="sans_bold", anchor="ms")
        label(draw, (vx(7.5), y_rect + 32), "估出的上限 6", 16, CORAL, role="sans_bold", anchor="mm")
        label(draw, (vx(7.5), y_rect + 56), "竟小于样本 9", 16, CORAL, role="sans_bold", anchor="mm")

    # Right column: clean step-by-step algebra (x = 672..1180)
    draw.line((650, 212, 650, 560), fill=FAINT, width=1)
    rx = 682

    label(draw, (rx, 224), "矩估计三步构造", 24, WHITE, role="serif_heavy")
    formula(draw, (rx, 286), r"A_1 = \bar{X} = \frac{1}{n}\sum_{i=1}^n X_i \;\Leftrightarrow\; \mathbb{E}[X]", 23, WHITE, anchor="lm")

    if step >= 1:
        p1 = 1.0 if step > 1 else p
        formula(
            draw,
            (rx, 354),
            r"\mathbb{E}[X] = \int_0^\theta x \cdot \frac{1}{\theta}\,dx = \frac{\theta}{2}",
            25,
            color(GOLD, p1),
            anchor="lm",
        )

    if step >= 2:
        p2 = 1.0 if step > 2 else p
        formula(
            draw,
            (rx, 424),
            r"\frac{\hat{\theta}_{\text{MM}}}{2} = \bar{X} \;\Rightarrow\; \hat{\theta}_{\text{MM}} = 2\bar{X}",
            26,
            color(BLUE, p2),
            anchor="lm",
        )
        label(draw, (rx, 474), "代入 (2, 4, 5, 7)：均值 = 4.5  ⇒  矩估计 = 9", 20, color(MINT, p2), role="sans_bold")

    if step == 3:
        draw.line((rx, 506, 1140, 506), fill=color(CORAL, 0.55 * p), width=1)
        label(draw, (rx, 524), "致命短板：忽略样本边界，可能违背现实！", 20, color(CORAL, p), role="sans_bold")
        label(draw, (rx, 554), "样本 (1, 1, 1, 9) → 矩估计 = 6 < 最大值 9", 18, color(MUTED, p), role="sans")

    # Bottom-left caption
    if step < 3:
        label(draw, (104, 524), "直觉简单、计算省力，只依赖样本平均值", 20, MUTED, role="sans")
    else:
        label(draw, (104, 524), "只看平均位置，浪费了最大值的硬边界信息", 20, CORAL, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: Maximum Likelihood — Boundary Cliff & Why Derivative Fails
# ---------------------------------------------------------------------------


def draw_maximum_likelihood(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    heading(draw, "第二招 · 最大似然：为什么不能直接求导？", size=40)
    subheading(draw, "§7.1 最大似然估计（MLE）· 承接 S2E01", "边界依赖参数时的经典陷阱")

    # Left plot: Likelihood L(theta) vs theta for sample (2,4,5,7)
    ax = (108, 250, 646, 512)
    draw_axis(
        draw,
        ax,
        x_ticks=[(0.0, "0"), (7.0 / 13.0, "7"), (9.0 / 13.0, "9"), (11.0 / 13.0, "11"), (1.0, "13")],
        y_ticks=[(0.0, "0"), (0.82, "1/7⁴")],
        x_label="候选参数 θ",
        y_label="似然 L(θ)",
    )
    x0, y0, x1, y1 = ax

    def vx(th):
        return x0 + (x1 - x0) * (th / 13.0)

    peak_h = (y1 - y0) * 0.82

    def vy(th):
        if th < 7.0:
            return y1
        return y1 - peak_h * ((7.0 / th) ** 4)

    # Animated probing cursor along theta >= 7 in step 2/3
    probe_th = 7.0 if step == 3 else (7.0 + 3.2 * (0.5 + 0.5 * math.sin(t * 1.4)))

    def _paint_mle(d, m, s):
        # Forbidden zone [0, 7) subtle coral tint
        d.rectangle((*m(vx(0), y0 + 10), *m(vx(7.0), y1)), fill=(*CORAL, 16))

        # Flat zero line on [0, 7)
        d.line((*m(vx(0), y1 - 2), *m(vx(7.0), y1 - 2)), fill=(*CORAL, 210), width=max(2, int(2.6 * s)))

        # Open circle at (7, 0)
        p_open = m(vx(7.0), y1 - 2)
        ro = 4.6 * s
        d.ellipse((p_open[0] - ro, p_open[1] - ro, p_open[0] + ro, p_open[1] + ro), fill=(4, 7, 13, 255), outline=(*CORAL, 230), width=max(2, int(2.0 * s)))

        # Vertical jump dashed line at theta = 7
        draw_dashed_line(d, m(vx(7.0), vy(7.0)), m(vx(7.0), y1 - 6), (*GOLD, 215), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)

        # Strictly decreasing curve theta^{-4} for theta in [7, 13]
        sweep = 1.0 if step >= 2 else p
        max_th = 7.0 + (13.0 - 7.0) * ease_out_cubic(sweep)
        pts = []
        n_pts = 80
        for i in range(n_pts + 1):
            th = 7.0 + (max_th - 7.0) * (i / n_pts)
            pts.append(m(vx(th), vy(th)))
        if len(pts) >= 2:
            draw_curve_fill_hi(d, pts, m(0, y1)[1], GOLD, 30)
            draw_glow_polyline_hi(d, pts, GOLD, s, width=3.0)

        # Peak solid dot at (7, 7^{-4})
        r_peak = 6.8 + (1.1 * math.sin(t * 3.0) if step == 3 else 0.0)
        draw_dot_hi(d, m(vx(7.0), vy(7.0)), r_peak, MINT if step == 3 else GOLD, s)

        # Moving slope tangent indicator in step 2
        if step == 2:
            draw_dot_hi(d, m(vx(probe_th), vy(probe_th)), 5.0, BLUE, s)

        # Sample markers along bottom x-axis
        for sv in (2, 4, 5, 7):
            draw_dot_hi(d, m(vx(sv), y1), 4.2, BLUE, s, glow=False)

    aa_overlay(draw, (x0 - 15, y0 - 15, x1 + 15, y1 + 18), _paint_mle)

    label(draw, (vx(3.5), (y0 + y1) * 0.50), "不可行区：θ < 7", 19, CORAL, role="sans_bold", anchor="mm")
    label(draw, (vx(3.5), (y0 + y1) * 0.50 + 28), "至少一个点落在区间外", 16, MUTED, role="sans", anchor="mm")
    label(draw, (vx(3.5), (y0 + y1) * 0.50 + 52), "L(θ) = 0", 18, CORAL, role="math_bold", anchor="mm")
    label(draw, (vx(10.65), vy(7.65)), "L(θ) = 1/θ⁴ 严格递减", 18, GOLD, role="sans_bold", anchor="mm")

    if step == 3:
        label(draw, (vx(7.0) + 12, vy(7.0) - 6), "全局峰值：MLE = 7", 19, MINT, role="sans_bold", anchor="lm")

    # Right panel: step-by-step likelihood construction & derivative warning
    draw.line((676, 212, 676, 560), fill=FAINT, width=1)
    rx = 706

    label(draw, (rx, 224), "联合似然函数", 24, WHITE, role="serif_heavy")
    formula(
        draw,
        (rx, 286),
        r"L(\theta) = \prod_{i=1}^n \frac{1}{\theta}\,\text{I}_{[0,\theta]}(x_i)",
        24,
        WHITE,
        anchor="lm",
    )

    if step >= 1:
        p1 = 1.0 if step > 1 else p
        formula(
            draw,
            (rx, 356),
            r"L(\theta) = \frac{1}{\theta^n}, \quad \theta \ge x_{(n)}",
            25,
            color(GOLD, p1),
            anchor="lm",
        )
        label(draw, (rx, 400), "只要 θ < max(x)，似然立刻归零", 18, color(CORAL, p1), role="sans")

    if step >= 2:
        p2 = 1.0 if step > 2 else p
        formula(
            draw,
            (rx, 454),
            r"\frac{d}{d\theta}\theta^{-n} = -n\,\theta^{-n-1} < 0",
            24,
            color(CORAL, p2),
            anchor="lm",
        )
        label(draw, (rx, 496), "导数恒负、没有驻点！不能硬套 L'(θ)=0", 18, color(CORAL, p2), role="sans_bold")

    if step == 3:
        formula(
            draw,
            (rx, 554),
            r"\hat{\theta}_{\text{MLE}} = X_{(n)} = \max(X_1,\dots,X_n) = 7",
            24,
            color(MINT, p),
            anchor="lm",
        )


# ---------------------------------------------------------------------------
# Scene 4: Unbiased Correction — Exact Max Distribution + n+1 Equal Gaps
# ---------------------------------------------------------------------------


def draw_unbiased_correction(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    heading(draw, "第三招 · 无偏校正：从最大值推出 8.75", size=40)
    subheading(draw, "零跳步求最大值期望与等分空隙直觉", "修正最大似然的系统低估")

    # Left half: zero-skip derivation (x = 92..670)
    lx = 92
    label(draw, (lx, 222), "最大值", 23, WHITE, role="serif_heavy", anchor="lt")
    formula(draw, (lx + 78, 234), r"M = X_{(n)}", 23, GOLD, anchor="lm")
    label(draw, (lx + 178, 222), "的精确分布", 23, WHITE, role="serif_heavy", anchor="lt")

    if step == 0:
        label(draw, (lx, 286), "连续分布下，样本刚好等于 θ 的概率是 0：", 21, MUTED, role="sans")
        formula(draw, (lx, 344), r"\mathbb{P}(X_{(n)} < \theta) = 1", 29, CORAL, anchor="lm")
        label(draw, (lx, 412), "样本最大值几乎必然停在真上限的左侧！", 22, color(GOLD, p), role="sans_bold")
        label(draw, (lx, 452), "问题：平均下来，它到底偏低了多少？", 20, MUTED, role="sans")

    if step >= 1:
        p1 = 1.0 if step > 1 else p
        formula(
            draw,
            (lx, 284),
            r"F_M(x) = \mathbb{P}(X_{(n)} \le x) = \prod_{i=1}^n \mathbb{P}(X_i \le x) = \left(\frac{x}{\theta}\right)^n",
            22,
            color(BLUE, p1),
            anchor="lm",
        )
        label(draw, (lx, 326), "0 ≤ x ≤ θ：最大值 ≤ x  ⇔  全部 n 个点同时 ≤ x", 17, color(MUTED, p1), role="sans")

    if step >= 2:
        p2 = 1.0 if step > 2 else p
        formula(
            draw,
            (lx, 384),
            r"f_M(x) = F_M'(x) = \frac{n\,x^{n-1}}{\theta^n}",
            24,
            color(VIOLET, p2),
            anchor="lm",
        )
        formula(
            draw,
            (lx, 456),
            r"\mathbb{E}[X_{(n)}] = \int_0^\theta x \cdot \frac{n\,x^{n-1}}{\theta^n}\,dx = \frac{n}{n+1}\,\theta",
            24,
            color(GOLD, p2),
            anchor="lm",
        )

    if step == 3:
        formula(
            draw,
            (lx, 536),
            r"\hat{\theta}_{\text{UB}} = \frac{n+1}{n}\,X_{(n)} = \frac{5}{4}\times 7 = 8.75",
            25,
            color(MINT, p),
            anchor="lm",
        )

    # Right half: visual density curve (steps 0-2) + 5 equal-gaps geometric intuition (all steps, spotlighted in step 3)
    draw.line((714, 212, 714, 560), fill=FAINT, width=1)

    # Top-right: PDF f_M(x) = 4 x^3 / theta^4 with expectation line at 4/5 theta (compact upper band)
    ax = (754, 218, 1166, 344)
    draw_axis(
        draw,
        ax,
        x_ticks=[(0.0, "0"), (0.8, "4θ/5"), (1.0, "θ")],
        y_ticks=[],
        x_label="",
        y_label="",
    )
    ax0, ay0, ax1, ay1 = ax
    formula(draw, (ax0, ay0 - 14), r"f_M(x)", 19, MUTED, anchor="lm")
    label(draw, (ax1 + 10, ay1 + 4), "x", 16, MUTED, role="math_it", anchor="lm")

    def _paint_pdf(d, m, s):
        pts = []
        for i in range(65):
            u = i / 64.0
            px = ax0 + (ax1 - ax0) * u
            py = ay1 - (ay1 - ay0) * 0.84 * (u ** 3)
            pts.append(m(px, py))
        draw_curve_fill_hi(d, pts, m(0, ay1)[1], VIOLET, 38)
        draw_glow_polyline_hi(d, pts, VIOLET, s, width=2.8)

        # Expectation vertical line at u = 0.8 (4/5 theta)
        ex = ax0 + (ax1 - ax0) * 0.80
        draw_dashed_line(d, m(ex, ay0 + 8), m(ex, ay1), (*GOLD, 225), width=max(2, int(2.2 * s)), dash=6 * s, gap=4 * s)
        draw_dot_hi(d, m(ex, ay1), 4.8, GOLD, s)

        # Missing gap bracket from 0.8 to 1.0
        tx = ax1
        d.line((*m(ex, ay0 + 12), *m(tx, ay0 + 12)), fill=(*CORAL, 220), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (ax0 - 10, ay0 - 10, ax1 + 12, ay1 + 14), _paint_pdf)
    label(draw, (ax0 + (ax1 - ax0) * 0.90, ay0), "少 1/(n+1)", 15, CORAL, role="sans_bold", anchor="ms")

    # Bottom-right: Geometric n+1 equal gaps diagram on [0, theta] (generous clearance from both ax and Little sigma)
    gx0, gx1 = 746, 1118
    gy = 460
    gap_w = (gx1 - gx0) / 5.0

    def _paint_gaps(d, m, s):
        # Full segment [0, theta]
        d.line((*m(gx0, gy), *m(gx1, gy)), fill=(*FAINT, 240), width=max(2, int(3.0 * s)))
        # Highlight first 4 gaps (covered by X_(4)) in blue
        d.line((*m(gx0, gy), *m(gx0 + 4 * gap_w, gy)), fill=(*BLUE, 210), width=max(2, int(3.2 * s)))
        # Highlight 5th missing gap in glowing mint (animated stretch in step 3)
        ext_p = p if step == 3 else (0.35 + 0.25 * math.sin(t * 2.0))
        d.line(
            (*m(gx0 + 4 * gap_w, gy), *m(gx0 + (4.0 + clamp(ext_p, 0.0, 1.0)) * gap_w, gy)),
            fill=(*MINT, 245),
            width=max(3, int(3.8 * s)),
        )
        # 4 order statistic dots dividing [0, theta] into 5 equal average gaps
        for k in range(1, 5):
            px = gx0 + k * gap_w
            draw_dot_hi(d, m(px, gy), 5.8 if k == 4 else 4.8, GOLD if k == 4 else BLUE, s)
        # Endpoint markers 0 and theta
        d.line((*m(gx0, gy - 10), *m(gx0, gy + 10)), fill=(*WHITE, 210), width=max(2, int(2.0 * s)))
        d.line((*m(gx1, gy - 12), *m(gx1, gy + 12)), fill=(*MINT, 245), width=max(2, int(2.4 * s)))

    aa_overlay(draw, (gx0 - 14, gy - 26, gx1 + 14, gy + 26), _paint_gaps)

    label(draw, (gx0, gy + 26), "0", 16, MUTED, anchor="ms")
    for k, expr in ((1, r"X_{(1)}"), (2, r"X_{(2)}"), (3, r"X_{(3)}"), (4, r"X_{(4)}")):
        formula(draw, (gx0 + k * gap_w, gy - 24), expr, 17, GOLD if k == 4 else BLUE, anchor="mm")
    label(draw, (gx0 + 4 * gap_w, gy + 26), "7", 16, GOLD, role="sans_bold", anchor="ms")
    label(draw, (gx1, gy + 26), "8.75" if step == 3 else "θ", 17, MINT, role="sans_bold", anchor="ms")
    label(draw, ((gx0 + gx1) * 0.5, gy - 58), "几何直觉：4 个点平均切出 5 段等长空隙", 17, WHITE, role="sans_bold", anchor="ms")
    if step == 3:
        label(draw, (gx0 + 4.52 * gap_w, gy - 24), "+1 段", 16, MINT, role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: Sampling Distribution Race — 3 Exact Densities Aligned on theta = 10
# ---------------------------------------------------------------------------


def draw_sampling_dist_race(draw, step, elapsed, t):
    p = progress(elapsed, 0.7)
    data = sim_data()["uniform_race"]
    xs = data["x_grid"]
    pdfs = [data["pdf_mom"], data["pdf_mle"], data["pdf_ub"]]
    theo = data["theo"]

    heading(draw, "三条抽样分布同台对决", size=40)
    subheading(
        draw,
        "模拟重复试验：4 个独立均匀样本 ~ U(0, 10)，真值 θ = 10，M = 5000 轮",
        "对齐同一条真值虚线，直观读出偏差与方差",
    )

    x0, x1 = 290, 926
    x_min, x_max = 0.0, 18.0

    def vx(val):
        return x0 + (x1 - x0) * ((val - x_min) / (x_max - x_min))

    tracks = [
        {
            "key": "mom",
            "name": "矩估计",
            "expr": r"2\bar{X}",
            "col": BLUE,
            "y_top": 236,
            "y_bot": 326,
            "pdf": pdfs[0],
            "pdf_max": 0.145,
            "mean": theo["mom"]["mean"],
            "bias_txt": "偏差 = 0",
            "sd_txt": f"SD = {theo['mom']['sd']:.2f}",
            "note": "居中但山坡很宽",
        },
        {
            "key": "mle",
            "name": "最大似然",
            "expr": r"X_{(4)}",
            "col": CORAL,
            "y_top": 356,
            "y_bot": 446,
            "pdf": pdfs[1],
            "pdf_max": 0.42,
            "mean": theo["mle"]["mean"],
            "bias_txt": "偏差 = −2.00",
            "sd_txt": f"SD = {theo['mle']['sd']:.2f}",
            "note": "紧窄却 100% 偏低",
        },
        {
            "key": "ub",
            "name": "无偏校正",
            "expr": r"\frac{5}{4}X_{(4)}",
            "col": MINT,
            "y_top": 476,
            "y_bot": 566,
            "pdf": pdfs[2],
            "pdf_max": 0.34,
            "mean": theo["ub"]["mean"],
            "bias_txt": "偏差 = 0",
            "sd_txt": f"SD = {theo['ub']['sd']:.2f}",
            "note": "既准又稳，两全其美",
        },
    ]

    x_true = vx(10.0)

    def _paint_race(d, m, s):
        for idx, tr in enumerate(tracks):
            yb = tr["y_bot"]
            yt = tr["y_top"]
            col = tr["col"]
            # Visibility & emphasis (keep non-focus clearly readable at ~0.62)
            if step == 0:
                vis = 0.42 + 0.08 * math.sin(t * 2.0 + idx)
            elif step == 1:
                vis = clamp((p - idx * 0.16) / 0.50, 0.0, 1.0)
            elif step == 2:
                vis = 1.0 if idx == 0 else 0.60
            else:
                vis = 1.0 if idx >= 1 else 0.62

            # Track baseline
            d.line((*m(x0, yb), *m(x1, yb)), fill=(*FAINT, 210), width=max(1, int(1.8 * s)))

            if vis > 0.03:
                pts = []
                for xv, yv in zip(xs, tr["pdf"]):
                    px = vx(xv)
                    py = yb - (yb - yt - 8) * min(1.0, yv / tr["pdf_max"]) * (0.97 + 0.02 * math.sin(t * 1.8 + idx))
                    pts.append(m(px, py))
                draw_curve_fill_hi(d, pts, m(0, yb)[1], col, int(42 * vis))
                draw_glow_polyline_hi(d, pts, col, s, width=2.8 if vis > 0.8 else 2.2, alpha=int(245 * vis))

                # Mean marker dot & stem on each track
                mx = vx(tr["mean"])
                draw_dashed_line(d, m(mx, yt + 12), m(mx, yb), (*col, int(215 * vis)), width=max(2, int(1.8 * s)), dash=5 * s, gap=4 * s)
                draw_dot_hi(d, m(mx, yb), 5.0, col, s, alpha=int(245 * vis))

                # Bias horizontal gap arrow for MLE (from mean=8 to true=10)
                if tr["key"] == "mle" and step >= 3:
                    draw_arrow_hi(
                        d,
                        m(x_true, yt + 24),
                        m(mx, yt + 24),
                        (*CORAL, 240),
                        width=max(2, int(2.2 * s)),
                        head_len=10 * s,
                    )

        # Shared golden vertical truth line theta = 10 stopping cleanly at bottom track y=566
        draw_dashed_line(
            d,
            m(x_true, 224),
            m(x_true, 566),
            (*GOLD, 235),
            width=max(2, int(2.4 * s)),
            dash=8 * s,
            gap=5 * s,
        )

    aa_overlay(draw, (x0 - 14, 216, x1 + 14, 574), _paint_race)

    # Golden truth top tag with clean breathing room below subheading
    label(draw, (x_true, 218), "真值 θ = 10", 18, GOLD, role="sans_bold", anchor="ms")

    # Shared x-axis ticks cleanly below bottom track (no line collision!)
    for tick in (0, 4, 8, 10, 12, 16):
        tx = vx(tick)
        draw.line((tx, 566, tx, 572), fill=GOLD if tick == 10 else FAINT, width=2)
        tcol = GOLD if tick == 10 else MUTED
        label(draw, (tx, 594), str(tick), 16, tcol, role="sans_bold" if tick == 10 else "sans", anchor="ms")

    # Left labels (with true Cambria Math expressions) & right stat readouts
    for idx, tr in enumerate(tracks):
        ym = (tr["y_top"] + tr["y_bot"]) * 0.5
        col = tr["col"]
        dim = 1.0 if (step == 0 or step == 1 or (step == 2 and idx == 0) or (step == 3 and idx >= 1)) else 0.65

        label(draw, (84, ym - 14), tr["name"], 20, color(col, dim), role="sans_bold", anchor="lm")
        formula(draw, (176, ym - 14), tr["expr"], 20, color(col, dim), anchor="lm", color_map={})
        label(draw, (84, ym + 18), tr["note"], 16, color(MUTED, dim), role="sans", anchor="lm")

        # Right metrics (keeping bottom-right clear of Little sigma!)
        ry = tr["y_top"] + 16 if idx == 2 else ym - 14
        label(draw, (954, ry), tr["bias_txt"], 19, color(GOLD if "0" in tr["bias_txt"] else CORAL, dim), role="sans_bold", anchor="lm")
        label(draw, (954, ry + 26), tr["sd_txt"], 18, color(WHITE, dim), role="sans", anchor="lm")
