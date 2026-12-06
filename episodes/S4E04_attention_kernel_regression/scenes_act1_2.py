"""Act I & Act II scene drawers for S4E04:
Attention's Statistical Truth — 1964 Nadaraya-Watson Kernel Regression Reborn.

Scenes:
  1. nw_1964_hook           — 1964 Tbilisi/Baltimore dual birth + OLS vs NW local smoothing + 53-year timeline
  2. kde_to_nw_proof        — Zero-skip 4-line calculus proof from conditional expectation & KDE to NW
  3. bandwidth_bias_var     — 3-bandwidth smoothing comparison + U-shaped MSE bias-variance curve
  4. nw_is_attention        — 1-line Gaussian kernel expansion -> Softmax Attention + 1e-17 numerical match
  5. sqrt_d_variance_proof  — Zero-skip Var(q^T k)=d proof + 20,000-sample explosion vs 1/sqrt(d) collapse
  6. softmax_gradient_death — d=512 one-hot spike (99.97%) + entropy crash (0.048) + p(1-p)->0 vanishing gradient
"""

import math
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
    draw_dashed_line,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: 1964 Dual Birth & 53-Year Leap to Transformer Attention
# ---------------------------------------------------------------------------
def draw_nw_1964_hook(draw, step, elapsed, t):
    heading(draw, "1964 · 地球两端的核回归", size=44)
    if step < 3:
        subheading(draw, "不用硬套直线，如何按距离远近为任意曲线做局部平滑？", "Nadaraya (1964) & Watson (1964)")
    else:
        subheading(draw, "跨越半个世纪：从非参数核平滑到千亿大模型的核心引擎", "1964 → 2015 → 2017 → 2019")

    p = progress(elapsed, 0.55)
    nw = sim_data()["nw_bandwidth"]

    if step <= 2:
        # Left plot: Nonlinear scatter + OLS failure (coral) + NW local smoothing (mint) + Gaussian kernel window (violet)
        box = (96, 236, 650, 546)
        x0, y0, x1, y1 = box
        draw_axis(
            draw,
            box,
            x_ticks=[(0.08, "-2"), (0.50, "0"), (0.92, "+2")],
            y_ticks=[(0.12, "-1.5"), (0.50, "0"), (0.88, "+1.5")],
            x_label="输入特征 x",
            y_label="观测响应 y",
        )

        def to_px(xv, yv):
            px = x0 + ((xv + 2.75) / 5.50) * (x1 - x0)
            py = y1 - ((yv + 1.85) / 3.70) * (y1 - y0)
            return px, py

        xs = nw["x_train"]
        ys = nw["y_train"]
        xg = nw["x_grid"]
        y_ols = nw["y_ols_grid"]
        y_opt = nw["y_opt"]
        x_q = nw["x0"]
        y_q = nw["y0_hat"]
        w0 = nw["w0"]
        h_opt = nw["h_opt"]

        def _paint_left(d, m, s):
            # Subtle horizontal zero line
            zy = to_px(0, 0)[1]
            draw_dashed_line(d, m(x0, zy), m(x1, zy), (*FAINT, 130), width=max(1, int(1.2 * s)), dash=8 * s, gap=6 * s)

            # OLS straight line (shown from step >= 1, slightly faded at step 2)
            if step >= 1:
                ols_a = 155 if step == 2 else int(235 * (p if step == 1 else 1.0))
                p_l0 = to_px(xg[0], y_ols[0])
                p_l1 = to_px(xg[-1], y_ols[-1])
                draw_dashed_line(d, m(*p_l0), m(*p_l1), (*CORAL, ols_a), width=max(2, int(2.4 * s)), dash=10 * s, gap=6 * s)

            # NW smooth curve (step >= 2)
            if step >= 2:
                n_show = max(2, int(len(xg) * p))
                pts_nw = [m(*to_px(xg[i], y_opt[i])) for i in range(n_show)]
                draw_glow_polyline_hi(d, pts_nw, MINT, s, width=3.0, alpha=245, glow=True)

                # Local Gaussian kernel bell centered at x_q drawn cleanly along bottom axis
                bell_pts = []
                for i in range(len(xg)):
                    g = math.exp(-0.5 * ((xg[i] - x_q) / (h_opt * 1.45)) ** 2)
                    px, _ = to_px(xg[i], 0)
                    py = y1 - g * 82.0 * p
                    bell_pts.append(m(px, py))
                draw_glow_polyline_hi(d, bell_pts, VIOLET, s, width=2.2, alpha=215, glow=True)

                # Weighted golden rays from query point (x_q, y_q) to nearest high-weight neighbors
                q_px = to_px(x_q, y_q)
                for xi, yi, wi in zip(xs, ys, w0):
                    if wi > 0.045:
                        pt = to_px(xi, yi)
                        d.line((*m(*q_px), *m(*pt)), fill=(*GOLD, int(min(235, 90 + wi * 950) * p)), width=max(1, int((1.5 + wi * 6.0) * s)))

            # Scatter points
            for idx, (xi, yi) in enumerate(zip(xs, ys)):
                px, py = to_px(xi, yi)
                wi = w0[idx] if step >= 2 else 0.0
                r = 3.8 + (2.6 * min(1.0, wi * 5.0) if step >= 2 else 0.0)
                col_pt = GOLD if (step >= 2 and wi > 0.06) else BLUE
                d.ellipse((*m(px - r, py - r), *m(px + r, py + r)), fill=(*col_pt, 225))

            # Query highlight dot
            if step >= 2:
                q_px = to_px(x_q, y_q)
                d.ellipse((*m(q_px[0] - 9, q_px[1] - 9), *m(q_px[0] + 9, q_px[1] + 9)), fill=(*MINT, int(65 * p)))
                d.ellipse((*m(q_px[0] - 5, q_px[1] - 5), *m(q_px[0] + 5, q_px[1] + 5)), fill=(*WHITE, int(250 * p)), outline=(*MINT, 255), width=max(1, int(2 * s)))

        aa_overlay(draw, (86, 226, 662, 560), _paint_left)

        if step >= 1:
            label(draw, (112, 248), f"线性回归 OLS 失灵（MSE = {nw['ols_mse']:.3f}）", 17, CORAL, "sans_bold")
        if step >= 2:
            label(draw, (112, 274), f"1964 核平滑拟合（MSE = {nw['mse_opt']:.3f}，↓88.9%）", 17, MINT, "sans_bold")
            label(draw, (424, 522), "局部核窗口 K_h", 16, VIOLET, "sans_bold")

        # Right panel: 1964 dual discovery schematic (Tbilisi <-> Baltimore) + intuition formula
        rx0 = 708
        if step == 0:
            label(draw, (rx0, 242), "同一个灵魂方程，相隔五十三年", 23, GOLD, "serif_heavy")
            formula(draw, (rx0, 326), r"\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V", 21, WHITE)
            label(draw, (rx0, 392), "2017 · Transformer 驱动现代大语言模型", 18, BLUE, "sans_bold")
            label(draw, (rx0, 434), "可它的数学原型，并非凭空诞生于深度学习时代，", 18, MUTED, "sans")
            label(draw, (rx0, 464), "而是早在 1964 年就被两位统计学家独立写下。", 18, MUTED, "sans")
        else:
            label(draw, (rx0, 236), "1964 · 地球两端的独立发现", 23, GOLD, "serif_heavy")

            def _paint_arc(d, m, s):
                p_tb = (756, 336)  # Tbilisi
                p_ba = (1116, 336)  # Baltimore
                # Connecting globe arc
                arc = []
                n_seg = max(2, int(36 * (p if step == 1 else 1.0)))
                for i in range(n_seg + 1):
                    u = i / 36.0
                    ax = p_tb[0] + (p_ba[0] - p_tb[0]) * u
                    ay = p_tb[1] - math.sin(math.pi * u) * 46.0
                    arc.append(m(ax, ay))
                draw_glow_polyline_hi(d, arc, GOLD, s, width=2.4, alpha=215, glow=True)
                for pt, col_c in ((p_tb, BLUE), (p_ba, MINT)):
                    d.ellipse((*m(pt[0] - 8, pt[1] - 8), *m(pt[0] + 8, pt[1] + 8)), fill=(*col_c, 240))
                    d.ellipse((*m(pt[0] - 14, pt[1] - 14), *m(pt[0] + 14, pt[1] + 14)), outline=(*col_c, 130), width=max(1, int(1.6 * s)))

            aa_overlay(draw, (720, 270, 1152, 370), _paint_arc)
            label(draw, (756, 362), "E. A. Nadaraya", 19, BLUE, "sans_bold", anchor="mt")
            label(draw, (756, 388), "苏联 · 第比利斯", 16, MUTED, "sans", anchor="mt")
            label(draw, (1116, 362), "G. S. Watson", 19, MINT, "sans_bold", anchor="mt")
            label(draw, (1116, 388), "美国 · 巴尔的摩", 16, MUTED, "sans", anchor="mt")
            label(draw, (936, 276), "1964 同年独立发表", 16, GOLD, "sans_bold", anchor="mt")

            if step >= 2:
                draw.line((rx0, 424, 1156, 424), fill=FAINT, width=1)
                label(draw, (rx0, 438), "非参数核平滑（按距离局部加权平均）：", 18, WHITE, "sans_bold")
                formula(draw, (rx0, 492), r"\hat{m}(x) = \frac{\sum_{i=1}^n K_h(x - x_i)\,y_i}{\sum_{j=1}^n K_h(x - x_j)}", 24, MINT)
    else:
        # Step 3: Clean 4-milestone half-century timeline + grand unification preview
        milestones = [
            ("1964", "Nadaraya & Watson", "非参数核平滑回归", "按局部距离加权平均", GOLD),
            ("2015", "Bahdanau 等", "神经序列软对齐", "可微权重动态检索", BLUE),
            ("2017", "Vaswani 等", "Transformer 自注意力", "缩放点积 QK^T / √d", MINT),
            ("2019", "Tsai 等 (EMNLP)", "核视角统一解剖", "Attention ≡ 核回归", VIOLET),
        ]
        xs_m = [180, 456, 732, 1008]
        y_line = 318

        def _paint_tl(d, m, s):
            end_x = xs_m[0] + (xs_m[-1] - xs_m[0]) * p
            d.line((*m(xs_m[0], y_line), *m(end_x, y_line)), fill=(*GOLD, 200), width=max(2, int(2.6 * s)))
            for i, (xm, (_, _, _, _, col_m)) in enumerate(zip(xs_m, milestones)):
                if end_x + 4 >= xm:
                    d.ellipse((*m(xm - 10, y_line - 10), *m(xm + 10, y_line + 10)), fill=(*col_m, 245))
                    d.ellipse((*m(xm - 17, y_line - 17), *m(xm + 17, y_line + 17)), outline=(*col_m, 120), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (140, 286, 1050, 350), _paint_tl)
        for xm, (yr, who, title_m, sub_m, col_m) in zip(xs_m, milestones):
            label(draw, (xm, y_line - 36), yr, 28, col_m, "math_bold", anchor="ms")
            label(draw, (xm, y_line + 34), who, 18, WHITE, "sans_bold", anchor="mt")
            label(draw, (xm, y_line + 62), title_m, 17, col_m, "sans_bold", anchor="mt")
            label(draw, (xm, y_line + 88), sub_m, 15, MUTED, "sans", anchor="mt")

        # Bottom unification teaser (safe from sigma mascot on bottom right)
        draw.line((96, 452, 1068, 452), fill=FAINT, width=1)
        formula(draw, (112, 514), r"\hat{m}(x) = \sum_{i=1}^n \frac{K_h(x - x_i)}{\sum_j K_h(x - x_j)}\,y_i", 24, GOLD)
        label(draw, (538, 514), "≡", 36, WHITE, "math_bold", anchor="mm")
        formula(draw, (578, 514), r"\sum_{i=1}^n \text{softmax}\left(\frac{q^T k_i}{\sqrt{d_k}}\right) v_i", 24, MINT)


# ---------------------------------------------------------------------------
# Scene 2: Zero-Skip Proof from Conditional Expectation & KDE to Nadaraya-Watson
# ---------------------------------------------------------------------------
def draw_kde_to_nw_proof(draw, step, elapsed, t):
    heading(draw, "零跳步：从核密度到核回归", size=44)
    subheading(draw, "如何仅靠概率论定义，一步不跳推出 Nadaraya–Watson 公式？", "Parzen–Rosenblatt KDE → Nadaraya–Watson")
    p = progress(elapsed, 0.55)

    # Left column: 4-step clean vertical derivation (generous vertical clearance for tall fractions)
    steps_math = [
        (0, "① 回归即条件期望", r"m(x) \;=\; \mathbb{E}[Y \mid X=x] \;=\; \int y\,p(y\mid x)\,dy", BLUE),
        (1, "② 拆成联合密度 ÷ 边缘密度", r"m(x) \;=\; \frac{\int y\,p(x,y)\,dy}{p(x)}", GOLD),
        (2, "③ 代入 Parzen–Rosenblatt 核密度估计", r"\hat{p}(x,y) = \frac{1}{n}\sum_{i=1}^n K_h(x-x_i)\,K_h(y-y_i)", VIOLET),
        (3, "④ 对 y 积分质心恰为 y_i，积分号消去！", r"\hat{m}(x) \;=\; \frac{\sum_{i=1}^n K_h(x-x_i)\,y_i}{\sum_{j=1}^n K_h(x-x_j)} \;=\; \sum_{i=1}^n w_i(x)\,y_i", MINT),
    ]
    ys_line = [212, 304, 404, 504]

    for idx, (req, tag, expr, accent) in enumerate(steps_math):
        if step < req:
            continue
        is_cur = (step == req)
        a_f = p if is_cur else 0.88
        y_top = ys_line[idx]
        if is_cur:
            draw.line((88, y_top - 4, 88, y_top + 68), fill=accent, width=4)
        else:
            draw.line((88, y_top - 2, 88, y_top + 62), fill=color(accent, 0.45), width=2)
        label(draw, (104, y_top - 6), tag, 16, color(accent, a_f), "sans_bold")
        f_sz = 19 if idx in (1, 2) else 20
        formula(draw, (104, y_top + 44), expr, f_sz, color(WHITE, a_f))

    # Right column: 2D KDE contour + vertical slice at x = x0 showing centroid collapse
    box = (722, 232, 1110, 480)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.52, "x")],
        y_ticks=[(0.25, "y1"), (0.62, "y2"), (0.82, "y3")],
        x_label="X",
        y_label="Y",
    )

    sample_pts = [(0.24, 0.30, BLUE), (0.44, 0.56, GOLD), (0.58, 0.68, GOLD), (0.76, 0.42, BLUE), (0.50, 0.80, GOLD)]
    slice_x = x0 + 0.52 * (x1 - x0)

    def _paint_kde(d, m, s):
        # Soft translucent kernel rings around each data point (step >= 2)
        ring_a = p if step == 2 else (1.0 if step >= 2 else 0.0)
        if ring_a > 0.01:
            for rx_u, ry_u, col_p in sample_pts:
                cx = x0 + rx_u * (x1 - x0)
                cy = y1 - ry_u * (y1 - y0)
                for mult, a_ring in ((48, 34), (32, 62), (18, 95)):
                    d.ellipse(
                        (*m(cx - mult, cy - mult * 0.85), *m(cx + mult, cy + mult * 0.85)),
                        outline=(*VIOLET, int(a_ring * ring_a)),
                        width=max(1, int(1.6 * s)),
                    )

        # Vertical slice line at x
        draw_dashed_line(d, m(slice_x, y0 + 6), m(slice_x, y1), (*BLUE, 210), width=max(2, int(2.0 * s)), dash=8 * s, gap=5 * s)

        # Conditional slice density p(y|x) drawn sideways to the right of slice_x (step >= 1)
        if step >= 1:
            sl_a = p if step == 1 else 1.0
            curve_pts = []
            for k in range(65):
                yu = k / 64.0
                dens = 0.0
                for rx_u, ry_u, _ in sample_pts:
                    wx = math.exp(-0.5 * ((0.52 - rx_u) / 0.14) ** 2)
                    wy = math.exp(-0.5 * ((yu - ry_u) / 0.11) ** 2)
                    dens += wx * wy
                px = slice_x + dens * 62.0 * sl_a
                py = y1 - yu * (y1 - y0)
                curve_pts.append(m(px, py))
            draw_glow_polyline_hi(d, curve_pts, GOLD, s, width=2.6, alpha=int(235 * sl_a), glow=True)

        # Data points
        for rx_u, ry_u, col_p in sample_pts:
            cx = x0 + rx_u * (x1 - x0)
            cy = y1 - ry_u * (y1 - y0)
            d.ellipse((*m(cx - 5, cy - 5), *m(cx + 5, cy + 5)), fill=(*col_p, 240))

        # Final centroid marker m_hat(x) on slice (step == 3)
        if step >= 3:
            num = 0.0
            den = 0.0
            for rx_u, ry_u, _ in sample_pts:
                wx = math.exp(-0.5 * ((0.52 - rx_u) / 0.14) ** 2)
                num += wx * ry_u
                den += wx
            y_hat = y1 - (num / den) * (y1 - y0)
            d.ellipse((*m(slice_x - 10, y_hat - 10), *m(slice_x + 10, y_hat + 10)), fill=(*MINT, int(70 * p)))
            d.ellipse((*m(slice_x - 5.5, y_hat - 5.5), *m(slice_x + 5.5, y_hat + 5.5)), fill=(*WHITE, int(250 * p)), outline=(*MINT, 255), width=max(1, int(2 * s)))

    aa_overlay(draw, (710, 224, 1130, 492), _paint_kde)
    if step >= 2:
        label(draw, (722, 534), "对称核质心：", 16, MUTED, "sans")
        formula(draw, (828, 542), r"\int y\,K_h(y-y_i)\,dy = y_i", 18, MINT)
    if step >= 3:
        label(draw, (996, 250), "切片加权质心", 16, MINT, "sans_bold")
        formula(draw, (996, 282), r"\hat{m}(x) = \sum w_i y_i", 17, WHITE)


# ---------------------------------------------------------------------------
# Scene 3: Bandwidth h & Temperature — Bias-Variance Tug-of-War
# ---------------------------------------------------------------------------
def draw_bandwidth_bias_var(draw, step, elapsed, t):
    heading(draw, "带宽与温度：偏方差拉锯战", size=44)
    subheading(draw, "44 组带噪样本实测：核带宽 h 太窄过拟合，太宽欠拟合", "呼应 S1E06 偏差-方差权衡")
    p = progress(elapsed, 0.55)
    nw = sim_data()["nw_bandwidth"]

    # Left plot: Three NW fits on nonlinear ground truth
    box_l = (96, 238, 636, 548)
    x0, y0, x1, y1 = box_l
    draw_axis(
        draw,
        box_l,
        x_ticks=[(0.08, "-2"), (0.50, "0"), (0.92, "+2")],
        y_ticks=[(0.12, "-1.5"), (0.50, "0"), (0.88, "+1.5")],
        x_label="x",
        y_label="y",
    )

    def to_px_l(xv, yv):
        px = x0 + ((xv + 2.75) / 5.50) * (x1 - x0)
        py = y1 - ((yv + 1.85) / 3.70) * (y1 - y0)
        return px, py

    xg = nw["x_grid"]
    y_true = nw["y_true_grid"]
    y_sm = nw["y_small"]
    y_opt = nw["y_opt"]
    y_lg = nw["y_large"]

    def _paint_fits(d, m, s):
        # True function as crisp faint dashed white
        for i in range(0, len(xg) - 1, 2):
            p0 = to_px_l(xg[i], y_true[i])
            p1 = to_px_l(xg[i + 1], y_true[i + 1])
            d.line((*m(*p0), *m(*p1)), fill=(*WHITE, 125), width=max(1, int(1.6 * s)))

        # Scatter points
        for xi, yi in zip(nw["x_train"], nw["y_train"]):
            px, py = to_px_l(xi, yi)
            d.ellipse((*m(px - 3.2, py - 3.2), *m(px + 3.2, py + 3.2)), fill=(*BLUE, 155))

        if step == 0:
            pts = [m(*to_px_l(xg[i], y_opt[i])) for i in range(max(2, int(len(xg) * p)))]
            draw_glow_polyline_hi(d, pts, MINT, s, width=3.0, alpha=235, glow=True)
        elif step == 1:
            # Show small (coral jagged) + large (violet oversmoothed)
            n_sh = max(2, int(len(xg) * p))
            pts_sm = [m(*to_px_l(xg[i], y_sm[i])) for i in range(n_sh)]
            pts_lg = [m(*to_px_l(xg[i], y_lg[i])) for i in range(n_sh)]
            draw_glow_polyline_hi(d, pts_sm, CORAL, s, width=2.2, alpha=230, glow=False)
            draw_glow_polyline_hi(d, pts_lg, VIOLET, s, width=2.8, alpha=235, glow=True)
        else:
            # Step 2: fade extreme curves, spotlight optimal mint curve
            pts_sm = [m(*to_px_l(xg[i], y_sm[i])) for i in range(len(xg))]
            pts_lg = [m(*to_px_l(xg[i], y_lg[i])) for i in range(len(xg))]
            pts_op = [m(*to_px_l(xg[i], y_opt[i])) for i in range(len(xg))]
            d.line(pts_sm, fill=(*CORAL, 72), width=max(1, int(1.5 * s)))
            d.line(pts_lg, fill=(*VIOLET, 82), width=max(1, int(1.8 * s)))
            draw_glow_polyline_hi(d, pts_op, MINT, s, width=3.2, alpha=250, glow=True)

    aa_overlay(draw, (86, 228, 648, 558), _paint_fits)

    # Clean legend inside top-left of left plot
    label(draw, (116, 244), "虚线：真实曲线 m(x)", 15, MUTED, "sans")
    if step >= 1:
        label(draw, (116, 268), f"h = {nw['h_small']} 过窄锯齿（MSE {nw['mse_small']:.4f}）", 15, CORAL, "sans_bold")
        label(draw, (116, 290), f"h = {nw['h_large']} 过宽抹平（MSE {nw['mse_large']:.4f}）", 15, VIOLET, "sans_bold")
    if step != 1:
        label(draw, (116, 314 if step >= 2 else 268), f"h* = {nw['h_opt']} 最优平滑（MSE {nw['mse_opt']:.4f}）", 16, MINT, "sans_bold")

    # Right plot: U-shaped MSE curve vs log bandwidth h (kept strictly left of sigma mascot)
    box_r = (712, 238, 1078, 486)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.08, "0.05"), (0.46, "0.19"), (0.92, "1.05")],
        y_ticks=[(0.08, "0.05"), (0.50, "0.25"), (0.92, "0.45")],
        x_label="核带宽 h（对数）",
        y_label="真实曲线 MSE",
    )

    hs = nw["h_curve"]
    mses = nw["true_mse_curve"]
    log_min, log_max = math.log(hs[0]), math.log(hs[-1])

    def to_px_r(hv, mv):
        u = (math.log(hv) - log_min) / (log_max - log_min)
        v = (mv - 0.02) / 0.44
        v = max(0.0, min(1.0, v))
        return rx0 + u * (rx1 - rx0), ry1 - v * (ry1 - ry0)

    def _paint_u(d, m, s):
        n_u = len(hs) if step >= 1 else max(2, int(len(hs) * p))
        pts_u = [m(*to_px_r(hs[i], mses[i])) for i in range(n_u)]
        draw_glow_polyline_hi(d, pts_u, GOLD, s, width=2.8, alpha=235, glow=True)

        # Highlight 3 benchmark points
        marks = []
        if step >= 1:
            marks.append((nw["h_small"], nw["mse_small"], CORAL))
            marks.append((nw["h_large"], nw["mse_large"], VIOLET))
        if step >= 2 or step == 0:
            marks.append((nw["h_opt"], nw["mse_opt"], MINT))

        for hv, mv, col_mk in marks:
            px, py = to_px_r(hv, mv)
            if col_mk == MINT:
                draw_dashed_line(d, m(px, py), m(px, ry1), (*MINT, 190), width=max(1, int(1.8 * s)), dash=6 * s, gap=5 * s)
            d.ellipse((*m(px - 6, py - 6), *m(px + 6, py + 6)), fill=(*col_mk, 245))

    aa_overlay(draw, (702, 228, 1094, 498), _paint_u)
    if step >= 1:
        label(draw, (734, 338), "高方差过拟合", 15, CORAL, "sans_bold")
        label(draw, (944, 266), "高偏差欠拟合", 15, VIOLET, "sans_bold")
    if step >= 2:
        label(draw, (852, 418), f"谷底 h* = {nw['h_opt']}", 17, MINT, "sans_bold", anchor="mm")
        label(draw, (712, 558), "大模型里：核带宽 h² 即温度系数 τ", 18, GOLD, "sans_bold")


# ---------------------------------------------------------------------------
# Scene 4: One-Line Algebraic Magic — Nadaraya-Watson IS Scaled Dot-Product Attention
# ---------------------------------------------------------------------------
def draw_nw_is_attention(draw, step, elapsed, t):
    heading(draw, "一行变形：核回归就是 Attention", size=44)
    subheading(draw, "把高斯核的欧氏距离平方展开，分子分母约消即刻现身", "Nadaraya–Watson (1964) ≡ Attention (2017)")
    p = progress(elapsed, 0.55)
    eq = sim_data()["kernel_equiv"]

    # Left side: 4-line crisp algebraic transformation (generous clearance for tall fractions & parens)
    lines = [
        (0, "① 选用经典高斯核（带宽 h）", r"K_h(q, k_i) \;=\; \exp\left(-\frac{||q - k_i||^2}{2h^2}\right)", VIOLET),
        (1, "② 展开欧氏距离平方", r"-\frac{||q - k_i||^2}{2h^2} \;=\; \frac{q^T k_i}{h^2} - \frac{||q||^2 + ||k_i||^2}{2h^2}", GOLD),
        (2, "③ 模长公因子在分子分母约消（归一化下）", r"w_i \;=\; \frac{\exp(q^T k_i / h^2)}{\sum_j \exp(q^T k_j / h^2)} \;=\; \text{softmax}\left(\frac{q^T k_i}{\tau}\right)", BLUE),
        (3, "④ 写成矩阵形式，正是 Transformer！", r"\text{Attention}(Q,K,V) \;=\; \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V", MINT),
    ]
    ys = [212, 314, 412, 512]
    for idx, (req, tag, expr, col_l) in enumerate(lines):
        if step < req:
            continue
        is_cur = (step == req)
        af = p if is_cur else 0.90
        yt = ys[idx]
        draw.line((88, yt - 2, 88, yt + 68), fill=col_l if is_cur else color(col_l, 0.45), width=4 if is_cur else 2)
        label(draw, (104, yt - 6), tag, 16, color(col_l, af), "sans_bold")
        formula(draw, (104, yt + 46), expr, 19 if idx != 3 else 20, color(WHITE, af))

    # Right side: Symbol dictionary + machine-precision weight bar comparison
    rx = 742
    label(draw, (rx, 224), "1964 核回归  ↔  2017 Attention", 20, GOLD, "serif_heavy")
    draw.line((rx, 256, 1146, 256), fill=FAINT, width=1)

    mappings = [
        ("查询点 x", "Query  Q", BLUE, 0),
        ("历史样本 x_i", "Key    K", GOLD, 1),
        ("历史标签 y_i", "Value  V", MINT, 2),
        ("带宽平方 h²", "缩放温度 √d", VIOLET, 2),
    ]
    for i, (left_t, right_t, col_m, req_m) in enumerate(mappings):
        if step < req_m:
            continue
        ym = 286 + i * 36
        label(draw, (rx, ym), left_t, 18, MUTED, "sans")
        label(draw, (rx + 148, ym), "→", 18, col_m, "sans_bold")
        label(draw, (rx + 188, ym), right_t, 18, col_m, "sans_bold")

    # Machine-precision weight verification chart (step >= 3)
    if step >= 3:
        draw.line((rx, 434, 1146, 434), fill=FAINT, width=1)
        label(draw, (rx, 444), "实测验证（d = 16，8 个单位键向量）", 17, WHITE, "sans_bold")
        label(draw, (rx, 468), f"最大权重差：{eq['max_weight_diff']:.2e}（机器精度完全一致）", 15, MINT, "sans_bold")

        nw_w = eq["nw_weights"]
        at_w = eq["attn_weights"]
        max_w = max(nw_w) * 1.15
        bx0, by1 = rx + 6, 566
        bar_h_max = 66.0

        def _paint_bars(d, m, s):
            d.line((*m(bx0 - 6, by1), *m(bx0 + 8 * 42, by1)), fill=(*FAINT, 200), width=max(1, int(1.6 * s)))
            for i, (w1, w2) in enumerate(zip(nw_w, at_w)):
                x = bx0 + i * 42
                h1 = (w1 / max_w) * bar_h_max * p
                h2 = (w2 / max_w) * bar_h_max * p
                d.rectangle((*m(x, by1 - h1), *m(x + 13, by1)), fill=(*VIOLET, 225))
                d.rectangle((*m(x + 15, by1 - h2), *m(x + 28, by1)), fill=(*MINT, 225))

        aa_overlay(draw, (rx - 10, 492, 1110, 578), _paint_bars)
        label(draw, (rx + 6, 574), "紫：1964 高斯核权重    绿：2017 Softmax 权重", 15, MUTED, "sans")


# ---------------------------------------------------------------------------
# Scene 5: Why Divide by sqrt(d)? Zero-Skip Variance Proof + 20,000-Sample Test
# ---------------------------------------------------------------------------
def draw_sqrt_d_variance_proof(draw, step, elapsed, t):
    heading(draw, "为什么要除以 √d？方差推导", size=44)
    subheading(draw, "直接呼应第一季大数定律与中心极限定理：独立项方差线性相加", "Vaswani et al. (2017) Footnote 4")
    p = progress(elapsed, 0.55)
    dv = sim_data()["dot_variance"]

    # Left: 4-step proof
    proof = [
        (0, "① 谜题：点积为何不除以 d，也不除以 1？", r"\text{score}(q,k) \;=\; \frac{q^T k}{\sqrt{d_k}}", GOLD),
        (1, "② 假设各分量独立，均值 0、方差 1", r"q_j, k_j \;\sim\; \text{i.i.d.}\;(0, 1), \quad j = 1,\dots,d", BLUE),
        (2, "③ d 个独立乘积项的方差直接相加", r"\mathbb{E}[q^T k] = 0,\quad \text{Var}(q^T k) = \sum_{j=1}^d \text{Var}(q_j k_j) = d", CORAL),
        (3, "④ 除以标准差 √d，方差瞬间回到 1！", r"\text{Var}\left(\frac{q^T k}{\sqrt{d}}\right) \;=\; \frac{\text{Var}(q^T k)}{(\sqrt{d})^2} \;=\; \frac{d}{d} \;=\; 1", MINT),
    ]
    ys = [214, 312, 404, 504]
    for idx, (req, tag, expr, col_l) in enumerate(proof):
        if step < req:
            continue
        is_cur = (step == req)
        af = p if is_cur else 0.90
        yt = ys[idx]
        draw.line((88, yt - 2, 88, yt + 68), fill=col_l if is_cur else color(col_l, 0.45), width=4 if is_cur else 2)
        label(draw, (104, yt - 6), tag, 16, color(col_l, af), "sans_bold")
        formula(draw, (104, yt + 46), expr, 20 if idx != 2 else 19, color(WHITE, af))

    # Right: Empirical distributions (20,000 samples) for d=4, 64, 512 vs scaled N(0,1)
    box = (698, 240, 1118, 468)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.10, "-48"), (0.30, "-24"), (0.50, "0"), (0.70, "+24"), (0.90, "+48")],
        y_ticks=[(0.0, "0"), (0.50, "0.20"), (1.0, "0.40")],
        x_label="点积数值",
        y_label="概率密度",
    )

    hx = dv["hist_x"]
    hcurves = dv["hist_curves"]

    def to_px(xv, yv):
        px = x0 + ((xv + 60.0) / 120.0) * (x1 - x0)
        py = y1 - (min(0.44, yv) / 0.44) * (y1 - y0)
        return px, py

    def _paint_dens(d, m, s):
        cx = to_px(0.0, 0.0)[0]
        draw_dashed_line(d, m(cx, y0), m(cx, y1), (*FAINT, 150), width=max(1, int(1.3 * s)), dash=6 * s, gap=5 * s)

        # Unscaled curves explode outward as d grows
        show_raw = [
            ("4", BLUE, 0.9 if step >= 2 else 0.55),
            ("64", GOLD, 1.0 if step >= 2 else 0.45),
            ("512", CORAL, 1.0 if step >= 2 else 0.35),
        ]
        for key, col_c, amp in show_raw:
            if step == 0 and key != "4":
                continue
            ys_raw = hcurves[key]["raw"]
            pts = [m(*to_px(hx[i], ys_raw[i])) for i in range(len(hx))]
            draw_glow_polyline_hi(d, pts, col_c, s, width=2.4 if key == "512" else 2.0, alpha=int(235 * amp), glow=(key == "512"))

        # Scaled curve collapses back to crisp N(0,1) at step >= 3
        if step >= 3:
            ys_sc = hcurves["512"]["scaled"]
            pts_sc = [m(*to_px(hx[i], ys_sc[i] * p)) for i in range(len(hx))]
            draw_glow_polyline_hi(d, pts_sc, MINT, s, width=3.0, alpha=250, glow=True)

    aa_overlay(draw, (688, 232, 1152, 486), _paint_dens)

    # Compact empirical readout strip below right chart (safe from sigma mascot: x <= 1070)
    stats_by_d = {s["d"]: s for s in dv["stats"]}
    label(draw, (710, 250), "未缩放点积 q·k：维度越大分布越爆炸", 15, CORAL, "sans_bold")
    if step >= 3:
        label(draw, (710, 274), "除以 √d 后：全部缩回标准正态 N(0, 1)", 15, MINT, "sans_bold")

    cols_t = [700, 822, 956]
    y_tb = 532
    label(draw, (cols_t[0], y_tb), "维度 d", 15, MUTED, "sans_bold")
    label(draw, (cols_t[1], y_tb), "未缩放方差", 15, CORAL, "sans_bold")
    label(draw, (cols_t[2], y_tb), "除以 √d 方差", 15, MINT, "sans_bold")
    draw.line((700, y_tb + 22, 1068, y_tb + 22), fill=FAINT, width=1)
    for row_i, dval in enumerate((4, 64, 512)):
        st = stats_by_d[dval]
        yr = y_tb + 30 + row_i * 22
        label(draw, (cols_t[0], yr), f"d = {dval}", 15, WHITE, "math_bold")
        label(draw, (cols_t[1], yr), f"{st['raw_var']:.2f} (SD {st['raw_sd']:.1f})", 15, CORAL, "sans_bold")
        sc_txt = f"{st['scaled_var']:.3f}" if step >= 3 else "—"
        label(draw, (cols_t[2], yr), sc_txt, 15, MINT if step >= 3 else MUTED, "sans_bold")


# ---------------------------------------------------------------------------
# Scene 6: Softmax Saturation, Entropy Crash & Vanishing Gradients (d=512)
# ---------------------------------------------------------------------------
def draw_softmax_gradient_death(draw, step, elapsed, t):
    heading(draw, "Softmax 饱和与梯度死亡实测", size=44)
    subheading(draw, "序列长 L = 32、两千轮蒙特卡洛实测：方差爆炸如何杀死反向传播？", "d = 4 → 512 实测验证")
    p = progress(elapsed, 0.55)
    sf = sim_data()["softmax_saturation"]
    ex = sf["example_d512"]
    recs = sf["records"]

    # Left panel: Top & bottom bar charts for 16 tokens at d=512
    # Top chart: Unscaled Softmax (99.97% one-hot spike!)
    bx0, bx1 = 104, 608
    y_top0, y_top1 = 248, 368
    y_bot0, y_bot1 = 436, 556

    label(draw, (bx0, 222), f"未缩放点积 q·k（d = 512）：单点赢家通吃 {ex['raw_max_w']*100:.2f}%！", 17, CORAL, "sans_bold")
    label(draw, (bx0, 408), f"除以 √d 后（d = 512）：最高 {ex['scaled_max_w']*100:.2f}%，多词元温和协作", 17, MINT, "sans_bold")

    w_raw = ex["raw_weights"]
    w_sc = ex["scaled_weights"]

    def _paint_tok_bars(d, m, s):
        # Top axes
        d.line((*m(bx0, y_top1), *m(bx1, y_top1)), fill=(*FAINT, 210), width=max(1, int(1.6 * s)))
        d.line((*m(bx0, y_bot1), *m(bx1, y_bot1)), fill=(*FAINT, 210), width=max(1, int(1.6 * s)))
        step_x = (bx1 - bx0) / 16.0
        top_prog = p if step == 1 else (1.0 if step >= 1 else 0.45)
        bot_prog = p if step == 3 else (1.0 if step >= 3 else 0.15)
        for i in range(16):
            x = bx0 + i * step_x + 4
            bw = step_x - 8
            # Unscaled bar
            hr = max(2.0, w_raw[i] * (y_top1 - y_top0 - 6) * top_prog)
            col_r = CORAL if w_raw[i] > 0.5 else (110, 62, 70)
            d.rectangle((*m(x, y_top1 - hr), *m(x + bw, y_top1)), fill=(*col_r, 235))
            # Scaled bar (scaled vertically to 0.30 max so details pop clearly)
            hs = max(2.0, min(1.0, w_sc[i] / 0.25) * (y_bot1 - y_bot0 - 8) * bot_prog)
            d.rectangle((*m(x, y_bot1 - hs), *m(x + bw, y_bot1)), fill=(*MINT, 230 if step >= 3 else 75))

    aa_overlay(draw, (96, 240, 618, 566), _paint_tok_bars)
    label(draw, (bx0, 374), "其余 15 个词元权重几乎清零（梯度消失区）", 15, MUTED, "sans")
    label(draw, (bx0, 562), "16 个词元位置 · 缩放后保留完整上下文信息流", 15, MUTED, "sans")

    # Right top plot: Normalized attention entropy H(p)/ln(L) vs dimension d (log2 scale)
    box_e = (684, 246, 1104, 434)
    ex0, ey0, ex1, ey1 = box_e
    draw_axis(
        draw,
        box_e,
        x_ticks=[(0.0, "4"), (0.285, "16"), (0.57, "64"), (0.857, "256"), (1.0, "512")],
        y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="维度 d",
        y_label="归一化注意力熵",
    )

    def to_px_e(dv_val, ev):
        u = (math.log2(dv_val) - 2.0) / 7.0  # log2(4)=2 to log2(512)=9
        return ex0 + u * (ex1 - ex0), ey1 - ev * (ey1 - ey0)

    def _paint_ent(d, m, s):
        n_r = len(recs) if step >= 2 else max(2, int(len(recs) * p))
        pts_raw = [m(*to_px_e(recs[i]["d"], recs[i]["raw_norm_ent"])) for i in range(n_r)]
        draw_glow_polyline_hi(d, pts_raw, CORAL, s, width=2.8, alpha=240, glow=True)
        for i in range(n_r):
            px, py = to_px_e(recs[i]["d"], recs[i]["raw_norm_ent"])
            d.ellipse((*m(px - 4.2, py - 4.2), *m(px + 4.2, py + 4.2)), fill=(*CORAL, 245))

        if step >= 3:
            pts_sc = [m(*to_px_e(recs[i]["d"], recs[i]["sc_norm_ent"])) for i in range(len(recs))]
            draw_glow_polyline_hi(d, pts_sc, MINT, s, width=2.8, alpha=245, glow=True)
            for i in range(len(recs)):
                px, py = to_px_e(recs[i]["d"], recs[i]["sc_norm_ent"])
                d.ellipse((*m(px - 4.0, py - 4.0), *m(px + 4.0, py + 4.0)), fill=(*MINT, 245))

    aa_overlay(draw, (674, 236, 1118, 444), _paint_ent)
    label(draw, (918, 242), "缩放后稳守 0.870", 15, MINT if step >= 3 else MUTED, "sans_bold")
    label(draw, (914, 376), "未缩放暴跌至 0.048", 15, CORAL, "sans_bold")

    # Right bottom: Jacobian vanishing gradient equation (safe left of sigma mascot)
    if step >= 2:
        draw.line((684, 488, 1086, 488), fill=FAINT, width=1)
        label(draw, (684, 498), "Softmax 反向传播梯度：", 16, GOLD, "sans_bold")
        formula(draw, (684, 542), r"\frac{\partial p_i}{\partial z_i} \;=\; p_i(1 - p_i) \;\to\; 0 \quad (p_i \to 0, 1)", 20, WHITE)
        if step >= 3:
            label(draw, (684, 582), "d=512 梯度范数：未缩放 0.088 → 缩放恢复 0.241", 15, MINT, "sans_bold")
