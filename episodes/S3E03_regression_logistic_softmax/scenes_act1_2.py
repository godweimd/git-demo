"""Act 1 & Act 2 animated scenes for S3E03 (Galton's Heights through OLS, Logit, IRLS & GLM)."""

import math

import numpy as np

import cinekit as ck

from .sim_check import (
    galton_height_sim,
    logistic_1d_demo,
    ols_projection_demo,
    sigmoid,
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
    draw_dashed_line,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: galton_hook (1809 Gauss -> 1886 Galton -> 1958 Cox / 1972 GLM)
# ---------------------------------------------------------------------------


def draw_galton_hook(draw, step, elapsed, t):
    heading(draw, "高尔顿的“向平庸回归”")
    subheading(draw, "跨越两百年的主线：从维多利亚时代身高记录，到现代大模型 softmax", "第一幕 · 历史谜题")

    line_y = 468
    xs = [258, 610, 960]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    # Animated glowing timeline spine
    if step >= 2:
        p1 = progress(elapsed, 0.65) if step == 2 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=GOLD, width=3)
        p2 = progress(max(0.0, elapsed - 0.28), 0.65) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=MINT, width=3)

    if step <= 1:
        # Focus on Galton on the left + clear historical summary on the right
        a0 = progress(elapsed, 0.65) if step == 0 else 1.0
        paste_portrait(draw, "galton", xs[0], 314, width=178, height=210, alpha=a0, ring_color=GOLD, ring_alpha=185)

        def _dot_g(d, m, s):
            pulse = 1.0 + 0.14 * math.sin(t * 3.0)
            r = 7.0 * pulse
            d.ellipse((*m(xs[0] - r, line_y - r), *m(xs[0] + r, line_y + r)), fill=(*GOLD, int(255 * a0)))

        aa_overlay(draw, (xs[0] - 20, line_y - 20, xs[0] + 20, line_y + 20), _dot_g)
        label(draw, (xs[0], 492), "1886", 22, color(GOLD, a0), role="math_bold", anchor="mt")
        label(draw, (xs[0], 520), "弗朗西斯·高尔顿", 21, color(WHITE, a0), role="sans_bold", anchor="mt")
        label(draw, (xs[0], 548), "Francis Galton · 伦敦", 15, color(MUTED, a0), role="sans", anchor="mt")

        rx = 480
        label(draw, (rx, 232), "Galton (1886) · Journal of the Anthropological Institute", 17, MUTED, role="sans")
        draw.line((rx, 262, 1140, 262), fill=FAINT, width=1)

        label(draw, (rx, 286), "调查家族规模", 18, color(MUTED, a0), role="sans")
        label(draw, (rx + 215, 282), "205 对中亲父母 · 928 名成年子女", 23, color(BLUE, a0), role="sans_bold")

        label(draw, (rx, 336), "反直觉发现", 18, color(MUTED, a0), role="sans")
        label(draw, (rx + 215, 332), "极高父母的孩子，平均更靠近人群均值", 22, color(WHITE, a0), role="sans_bold")

        if step == 1:
            a1 = progress(elapsed, 0.55)
            label(draw, (rx, 388), "高尔顿命名", 18, color(GOLD, a1), role="sans_bold")
            label(draw, (rx + 215, 384), "“向平庸回归”（Regression）", 25, color(GOLD, a1), role="sans_bold")
            label(
                draw,
                (rx, 438),
                "子女偏离人群均值的幅度，平均只有父母偏离幅度的 2/3。",
                18,
                color(MINT, a1),
                role="sans",
            )
    else:
        # Three-portrait grand century timeline: 1809 Gauss -> 1886 Galton -> 1958 Cox / 1972 GLM
        a_all = progress(elapsed, 0.60) if step == 2 else 1.0
        nodes = [
            ("gauss", xs[0], "1805 / 1809", "高斯 · 最小二乘法", "Legendre & Gauss · 误差平方最小", BLUE),
            ("galton", xs[1], "1886", "高尔顿 · 回归直线", "205 对父母 · 928 名子女 · 斜率 2/3", GOLD),
            ("cox", xs[2], "1958 / 1972", "考克斯 & GLM 统一", "逻辑回归 → Nelder-Wedderburn GLM", MINT),
        ]
        for idx, (pkey, cx, yr, title_s, sub_s, col) in enumerate(nodes):
            a_i = progress(max(0.0, elapsed - idx * 0.14), 0.55) if step == 2 else 1.0
            paste_portrait(draw, pkey, cx, 314, width=174, height=204, alpha=a_i, ring_color=col, ring_alpha=175)

            def _dot(d, m, s, _cx=cx, _col=col, _a=a_i):
                r = 7.0
                d.ellipse((*m(_cx - r, line_y - r), *m(_cx + r, line_y + r)), fill=(*_col, int(255 * _a)))

            aa_overlay(draw, (cx - 18, line_y - 18, cx + 18, line_y + 18), _dot)
            label(draw, (cx, 490), yr, 21, color(col, a_i), role="math_bold", anchor="mt")
            label(draw, (cx, 518), title_s, 20, color(WHITE, a_i), role="sans_bold", anchor="mt")
            label(draw, (cx, 546), sub_s, 14, color(MUTED, a_i), role="sans", anchor="mt")

        if step == 3:
            a3 = progress(elapsed, 0.55)
            # Subtle glowing bridge caption below timeline (clear of mascot on right)
            label(
                draw,
                (570, 586),
                "今天的大语言模型输出层 Softmax，本质正是多分类逻辑回归",
                20,
                color(VIOLET, a3),
                role="sans_bold",
                anchor="mt",
            )


# ---------------------------------------------------------------------------
# Scene 2: galton_paradox (928 Heights Scatter + Slope ~ 2/3 + Variance Conservation)
# ---------------------------------------------------------------------------


def draw_galton_paradox(draw, step, elapsed, t):
    heading(draw, "身高回归与方差守恒")
    subheading(draw, "为什么高父母的孩子平均偏矮一点，人类却没有越长越矮？", "第一幕 · 直觉悖论")

    g = galton_height_sim()
    box = (116, 224, 646, 546)
    x0, y0, x1, y1 = box
    xmin, xmax = 62.0, 74.5
    ymin, ymax = 60.5, 76.0

    def to_px(xv, yv):
        px = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (yv - ymin) / (ymax - ymin) * (y1 - y0)
        return px, py

    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "62"), (0.24, "65"), (0.50, "68.3"), (0.76, "71.5"), (1.0, "74.5")],
        y_ticks=[(0.0, "60.5"), (0.50, "68.1"), (1.0, "76.0")],
        x_label="中亲身高 X（英寸）",
        y_label="子女成年身高 Y（英寸）",
    )

    xs, ys = g["x"], g["y"]
    n_show = int(len(xs) * progress(elapsed, 0.85)) if step == 0 else len(xs)
    slope, intercept = g["slope"], g["intercept"]
    x_bar, y_bar = g["x_bar"], g["y_bar"]

    def _paint_galton(d, m, s):
        # Mean crosshairs
        mx, my = to_px(x_bar, y_bar)
        draw_dashed_line(d, m(mx, y0), m(mx, y1), (*FAINT, 150), width=max(1, int(1.2 * s)), dash=6 * s, gap=6 * s)
        draw_dashed_line(d, m(x0, my), m(x1, my), (*FAINT, 150), width=max(1, int(1.2 * s)), dash=6 * s, gap=6 * s)

        # Scatter cloud (928 adult children)
        rad = 2.5 * s
        for i in range(n_show):
            xv, yv = float(xs[i]), float(ys[i])
            if xmin <= xv <= xmax and ymin <= yv <= ymax:
                px, py = m(*to_px(xv, yv))
                d.ellipse((px - rad, py - rad, px + rad, py + rad), fill=(*BLUE, 125))

        # 45-degree full-heredity reference line y - y_bar = x - x_bar
        a_45 = progress(max(0.0, elapsed - 0.25), 0.55) if step == 0 else 1.0
        if a_45 > 0.02:
            p45_0 = m(*to_px(63.0, y_bar + (63.0 - x_bar)))
            p45_1 = m(*to_px(73.8, y_bar + (73.8 - x_bar)))
            draw_dashed_line(
                d, p45_0, p45_1, (*MUTED, int(210 * a_45)), width=max(2, int(2.0 * s)), dash=9 * s, gap=6 * s
            )

        # Regression line (slope ~ 0.676 ≈ 2/3)
        if step >= 1:
            a_reg = progress(elapsed, 0.70) if step == 1 else 1.0
            rx_end = 62.6 + (74.0 - 62.6) * a_reg
            p_r0 = m(*to_px(62.6, intercept + slope * 62.6))
            p_r1 = m(*to_px(rx_end, intercept + slope * rx_end))
            d.line((*p_r0, *p_r1), fill=(*GOLD, 245), width=max(3, int(3.2 * s)))

            # Highlight parents +4 in -> child +2.71 in drop arrow
            if a_reg > 0.75:
                tx = x_bar + 4.0
                ty_45 = y_bar + 4.0
                ty_reg = intercept + slope * tx
                pt_top = m(*to_px(tx, ty_45))
                pt_bot = m(*to_px(tx, ty_reg))
                draw_arrow_hi(d, pt_top, pt_bot, (*CORAL, 240), width=max(2, int(2.4 * s)), head_len=11 * s)
                pulse = 5.2 + 1.1 * math.sin(t * 3.2)
                d.ellipse((pt_bot[0] - pulse * s, pt_bot[1] - pulse * s, pt_bot[0] + pulse * s, pt_bot[1] + pulse * s), fill=(*GOLD, 255))

    aa_overlay(draw, (x0 - 4, y0 - 4, x1 + 4, y1 + 4), _paint_galton)

    # In-plot crisp legends placed in clean dark-field pockets with thin callout leaders
    def _paint_galton_leaders(d, m, s):
        # Leader to 45-degree dashed line from clean upper-left pocket
        p_t45 = to_px(67.2, y_bar + (67.2 - x_bar))
        d.line((*m(x0 + 148, y0 + 30), *m(p_t45[0] - 4, p_t45[1] - 4)), fill=(*MUTED, 165), width=max(1, int(1.3 * s)))
        if step >= 1:
            # Leader to golden regression line from clean lower-right pocket
            p_treg = to_px(71.6, intercept + slope * 71.6)
            d.line((*m(x1 - 115, y1 - 46), *m(p_treg[0] + 4, p_treg[1] + 4)), fill=(*GOLD, 185), width=max(1, int(1.4 * s)))

    aa_overlay(draw, (x0, y0, x1, y1), _paint_galton_leaders)
    label(draw, (x0 + 18, y0 + 22), "45° 完全遗传线", 14, MUTED, role="sans", anchor="lt")
    if step >= 1:
        label(draw, (x1 - 10, y1 - 28), f"回归线 斜率 = {slope:.2f} ≈ 2/3", 15, GOLD, role="sans_bold", anchor="rb")

    # Right explanation panel (clear of mascot at bottom-right)
    rx = 696
    label(draw, (rx, 224), "高尔顿 1886 身高数据集复现", 20, WHITE, role="sans_bold")
    draw.line((rx, 254, 1140, 254), fill=FAINT, width=1)

    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)
    formula(draw, (rx, 294), "β_1 = r · (s_y / s_x) ≈ 0.68 < 1", 26, color(GOLD, a1), anchor="lm")
    label(draw, (rx, 336), "父母高于均值 +4.0 英寸", 17, color(MUTED, a1), role="sans")
    label(draw, (rx + 235, 336), "子女预期仅 +2.71 英寸", 18, color(CORAL, a1), role="sans_bold")

    if step >= 2:
        a2 = progress(elapsed, 0.60)
        draw.line((rx, 374, 1135, 374), fill=FAINT, width=1)
        label(draw, (rx, 392), "为何人类没有越来越矮？方差精准守恒！", 19, color(MINT, a2), role="sans_bold")
        formula(draw, (rx, 434), "Var(Y) = r^2 σ_y^2 + (1 - r^2) σ_y^2", 22, color(WHITE, a2), anchor="lm")

        # Visual variance conservation stacked bar (y=464..492, right edge <= 1085 clear of mascot)
        bx0, bx1, by0, by1 = rx, 1080, 466, 496
        w_tot = bx1 - bx0
        w_exp = w_tot * g["var_explained_frac"] * a2
        w_res = w_tot * g["var_residual_frac"] * a2
        if w_exp > 1:
            draw.rectangle((bx0, by0, bx0 + w_exp, by1), fill=(*GOLD, 215))
        if w_res > 3:
            draw.rectangle((bx0 + w_exp + 2, by0, bx0 + w_exp + w_res, by1), fill=(*MINT, 200))
        label(draw, (bx0 + w_exp * 0.5, (by0 + by1) * 0.5), "24.8%", 15, INK, role="math_bold", anchor="mm")
        label(draw, (bx0 + w_exp + w_res * 0.5, (by0 + by1) * 0.5), "残差补回 75.2%", 15, INK, role="sans_bold", anchor="mm")
        label(draw, (rx, 514), "回归把极端值拉回中心，个体随机波动把总方差补满。", 16, color(MUTED, a2), role="sans")


# ---------------------------------------------------------------------------
# Scene 3: ols_projection (3B1B Orthogonal Projection in R^n + Normal Equations)
# ---------------------------------------------------------------------------


def draw_ols_projection(draw, step, elapsed, t):
    heading(draw, "最小二乘的几何灵魂：正交投影")
    subheading(draw, "在 n 维样本空间里，误差平方最小就是垂线段最短", "第二幕 · 线性回归几何")

    # Left 3B1B oblique 3D column-space diagram
    # Origin O inside plane Col(X)
    ox, oy = 250.0, 466.0
    # Spanning basis visual edges of Col(X)
    u_vec = (290.0, -34.0)
    v_vec = (118.0, -110.0)
    # Projection point y_hat inside plane
    yh_x, yh_y = ox + 205.0, oy - 74.0
    # Floating observation y above plane
    bob = 3.0 * math.sin(t * 2.1)
    y_x, y_y = yh_x, yh_y - 178.0 + bob

    def _paint_proj(d, m, s):
        # Plane Col(X) parallelogram
        p00 = m(ox - 105, oy + 58)
        p10 = m(ox + u_vec[0] + 40, oy + u_vec[1] + 30)
        p11 = m(ox + u_vec[0] + v_vec[0] + 20, oy + u_vec[1] + v_vec[1] - 12)
        p01 = m(ox + v_vec[0] - 90, oy + v_vec[1] + 12)
        d.polygon([p00, p10, p11, p01], fill=(*BLUE, 30), outline=(*BLUE, 150))

        # Subtle grid lines on Col(X)
        for frac in (0.25, 0.50, 0.75):
            a_l = (p00[0] + (p01[0] - p00[0]) * frac, p00[1] + (p01[1] - p00[1]) * frac)
            a_r = (p10[0] + (p11[0] - p10[0]) * frac, p10[1] + (p11[1] - p10[1]) * frac)
            d.line((*a_l, *a_r), fill=(*BLUE, 42), width=max(1, int(1.0 * s)))
            b_b = (p00[0] + (p10[0] - p00[0]) * frac, p00[1] + (p10[1] - p00[1]) * frac)
            b_t = (p01[0] + (p11[0] - p01[0]) * frac, p01[1] + (p11[1] - p01[1]) * frac)
            d.line((*b_b, *b_t), fill=(*BLUE, 42), width=max(1, int(1.0 * s)))

        # Basis column arrows X_1, X_2
        draw_arrow_hi(d, m(ox, oy), m(ox + 150, oy - 18), (*BLUE, 185), width=max(2, int(2.2 * s)), head_len=11 * s)
        draw_arrow_hi(d, m(ox, oy), m(ox + 82, oy - 78), (*BLUE, 185), width=max(2, int(2.2 * s)), head_len=11 * s)

        # Observation vector y (step >= 1)
        a_y = progress(elapsed, 0.65) if step == 1 else (1.0 if step >= 1 else 0.45)
        yx_cur = ox + (y_x - ox) * a_y
        yy_cur = oy + (y_y - oy) * a_y
        draw_arrow_hi(d, m(ox, oy), m(yx_cur, yy_cur), (*WHITE, int(245 * a_y)), width=max(3, int(3.2 * s)), head_len=14 * s)

        # Projection vector y_hat = X beta_hat (step >= 1)
        yh_cur_x = ox + (yh_x - ox) * a_y
        yh_cur_y = oy + (yh_y - oy) * a_y
        draw_arrow_hi(d, m(ox, oy), m(yh_cur_x, yh_cur_y), (*MINT, int(245 * a_y)), width=max(3, int(3.2 * s)), head_len=14 * s)

        # Orthogonal residual e = y - y_hat (step >= 2)
        if step >= 2:
            a_e = progress(elapsed, 0.60) if step == 2 else 1.0
            ey_cur = yh_y + (y_y - yh_y) * a_e
            draw_arrow_hi(d, m(yh_x, yh_y), m(y_x, ey_cur), (*CORAL, 250), width=max(3, int(3.2 * s)), head_len=13 * s)

            # Crisp right-angle symbol at (yh_x, yh_y)
            if a_e > 0.6:
                sq = 16.0
                # Along -y_hat direction slightly left-down + straight up
                dx, dy = ox - yh_x, oy - yh_y
                ln = math.hypot(dx, dy)
                ux, uy = dx / ln * sq, dy / ln * sq
                p_r1 = m(yh_x + ux, yh_y + uy)
                p_r2 = m(yh_x + ux, yh_y + uy - sq)
                p_r3 = m(yh_x, yh_y - sq)
                d.line([p_r1, p_r2, p_r3], fill=(*GOLD, 240), width=max(2, int(2.2 * s)))

            # Subtle animated light bead travelling down the perpendicular
            bead_u = (t * 0.55) % 1.0
            by_pos = y_y + (yh_y - y_y) * bead_u
            bp = m(yh_x, by_pos)
            d.ellipse((bp[0] - 4.5 * s, bp[1] - 4.5 * s, bp[0] + 4.5 * s, bp[1] + 4.5 * s), fill=(*GOLD, 230))

    aa_overlay(draw, (80, 196, 650, 580), _paint_proj)

    # Crisp vector annotations with proper math subscripts & clean placement clear of white vector y
    label(draw, (146, 514), "列空间 Col(X)", 18, BLUE, role="sans_bold")
    formula(draw, (408, 464), "x_1", 18, BLUE, anchor="lm")
    formula(draw, (284, 386), "x_2", 18, BLUE, anchor="rm")
    if step >= 1:
        label(draw, (y_x + 12, y_y - 12), "观测向量 y", 19, WHITE, role="sans_bold")
        label(draw, (yh_x + 14, yh_y + 12), "投影", 18, MINT, role="sans_bold")
        # Vector hat over y: draw "y = Xβ" via formula and crisp geometric circumflex over y
        formula(draw, (yh_x + 56, yh_y + 22), "y = Xβ", 21, MINT, anchor="lm")

        def _paint_yhat_caret(d, m, s):
            cx_h, cy_h = yh_x + 62, yh_y + 9
            d.line([m(cx_h - 4.5, cy_h + 3), m(cx_h, cy_h - 2), m(cx_h + 4.5, cy_h + 3)], fill=(*MINT, 250), width=max(2, int(1.8 * s)))

        aa_overlay(draw, (yh_x + 50, yh_y, yh_x + 76, yh_y + 20), _paint_yhat_caret)
    if step >= 2:
        label(draw, (yh_x + 16, 0.5 * (y_y + yh_y)), "残差 e = y - Xβ", 18, CORAL, role="sans_bold", anchor="lm")
        label(draw, (yh_x - 36, yh_y - 24), "90°", 14, GOLD, role="math_bold", anchor="rm")

    # Right zero-skip derivation steps
    rx = 668
    label(draw, (rx, 214), "三行零跳步推出正规方程", 20, WHITE, role="sans_bold")
    draw.line((rx, 244, 1146, 244), fill=FAINT, width=1)

    a0 = progress(elapsed, 0.5) if step == 0 else 1.0
    label(draw, (rx, 266), "1. 最小二乘目标", 16, color(MUTED, a0), role="sans")
    formula(draw, (rx + 18, 304), "min_β  || y - Xβ ||_2^2", 26, color(WHITE, a0), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (rx, 344), "2. 残差垂直于列空间每一列", 16, color(CORAL, a2), role="sans_bold")
        formula(draw, (rx + 18, 384), "X^T ( y - Xβ ) = 0", 28, color(WHITE, a2), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.60)
        label(draw, (rx, 426), "3. 移项即得正规方程与闭式解", 16, color(MINT, a3), role="sans_bold")
        formula(draw, (rx + 18, 468), "β = ( X^T X )^{-1} X^T y", 28, color(GOLD, a3), anchor="lm")
        formula(draw, (rx + 18, 514), "H = X ( X^T X )^{-1} X^T   (投影矩阵)", 19, color(MUTED, a3), anchor="lm")
        ols = ols_projection_demo()
        label(
            draw,
            (rx, 552),
            f"代码验算：max|X^T e| = {ols['ortho_max_abs']:.2e}，勾股误差 {ols['pythag_err']:.2e}",
            15,
            color(MINT, a3),
            role="sans",
        )


# ---------------------------------------------------------------------------
# Scene 4: logit_sigmoid_or (OLS failure on binary Y -> Logit -> Sigmoid -> OR = e^beta)
# ---------------------------------------------------------------------------


def draw_logit_sigmoid_or(draw, step, elapsed, t):
    heading(draw, "Logit、Sigmoid 与比值比")
    subheading(draw, "二分类不能直接套直线：三步映射把概率平滑锁进 (0, 1)", "第二幕 · 逻辑回归诞生")

    lg = logistic_1d_demo()
    box = (112, 240, 622, 536)
    x0, y0, x1, y1 = box
    xmin, xmax = -3.1, 3.1
    ymin, ymax = -0.32, 1.24

    def to_px(xv, yv):
        px = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (yv - ymin) / (ymax - ymin) * (y1 - y0)
        return px, py

    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "-3"), (0.25, "-1.5"), (0.50, "0"), (0.75, "+1.5"), (1.0, "+3")],
        y_ticks=[
            ((0.0 - ymin) / (ymax - ymin), "0.0"),
            ((0.5 - ymin) / (ymax - ymin), "0.5"),
            ((1.0 - ymin) / (ymax - ymin), "1.0"),
        ],
        x_label="风险特征 x",
        y_label="发病概率 P(Y=1 | x)",
    )

    xs_dat, ys_dat = lg["x"], lg["y"]
    b0_ols, b1_ols = float(lg["beta_ols"][0]), float(lg["beta_ols"][1])
    b0_hat, b1_hat = lg["b0_hat"], lg["b1_hat"]

    def _paint_bin(d, m, s):
        # Illegal probability shaded strips (y < 0 and y > 1)
        py_1 = to_px(0.0, 1.0)[1]
        py_0 = to_px(0.0, 0.0)[1]
        if step <= 1:
            d.rectangle((*m(x0, y0), *m(x1, py_1)), fill=(*CORAL, 26))
            d.rectangle((*m(x0, py_0), *m(x1, y1)), fill=(*CORAL, 26))
        draw_dashed_line(d, m(x0, py_1), m(x1, py_1), (*FAINT, 210), width=max(1, int(1.4 * s)), dash=7 * s, gap=5 * s)
        draw_dashed_line(d, m(x0, py_0), m(x1, py_0), (*FAINT, 210), width=max(1, int(1.4 * s)), dash=7 * s, gap=5 * s)

        # Binary scatter points at y=0 and y=1
        r_pt = 3.2 * s
        for xv, yv in zip(xs_dat, ys_dat):
            px, py = m(*to_px(float(xv), float(yv)))
            col = GOLD if yv > 0.5 else BLUE
            d.ellipse((px - r_pt, py - r_pt, px + r_pt, py + r_pt), fill=(*col, 175))

        # OLS line (prominent on step 0-1, faded ghost on step >= 2)
        ols_alpha = 240 if step <= 1 else 80
        p_ols0 = m(*to_px(-3.0, b0_ols + b1_ols * (-3.0)))
        p_ols1 = m(*to_px(3.0, b0_ols + b1_ols * (3.0)))
        draw_dashed_line(d, p_ols0, p_ols1, (*CORAL, ols_alpha), width=max(2, int(2.6 * s)), dash=10 * s, gap=5 * s)
        if step <= 1:
            # Red warning dots at illegal predictions
            for pt in (p_ols0, p_ols1):
                d.ellipse((pt[0] - 6 * s, pt[1] - 6 * s, pt[0] + 6 * s, pt[1] + 6 * s), fill=(*CORAL, 255))

        # Sigmoid curve (step >= 2)
        if step >= 2:
            a_sig = progress(elapsed, 0.80) if step == 2 else 1.0
            n_pts = 110
            xs_curve = np.linspace(-3.05, -3.05 + 6.10 * a_sig, n_pts)
            pts = [m(*to_px(float(xv), float(sigmoid(b0_hat + b1_hat * xv)))) for xv in xs_curve]
            d.line(pts, fill=(*MINT, 250), width=max(3, int(3.4 * s)), joint="curve")

            # Step 4: highlight Δx = +1 unit -> Odds multiplied by OR = 4.90x
            if step == 4:
                a4 = progress(elapsed, 0.55)
                x_a, x_b = 0.0, 1.0
                p_a = float(sigmoid(b0_hat + b1_hat * x_a))
                p_b = float(sigmoid(b0_hat + b1_hat * x_b))
                pa_px, pb_px = m(*to_px(x_a, p_a)), m(*to_px(x_b, p_b))
                p_corner = m(*to_px(x_b, p_a))
                d.line((*pa_px, *p_corner), fill=(*GOLD, int(230 * a4)), width=max(2, int(2.2 * s)))
                draw_arrow_hi(d, p_corner, pb_px, (*GOLD, int(245 * a4)), width=max(2, int(2.4 * s)), head_len=11 * s)
                for pt in (pa_px, pb_px):
                    d.ellipse((pt[0] - 5.5 * s, pt[1] - 5.5 * s, pt[0] + 5.5 * s, pt[1] + 5.5 * s), fill=(*GOLD, 255))
            else:
                # Subtle sliding dot along Sigmoid to keep frame alive
                u_dot = -2.2 + 4.4 * (0.5 + 0.5 * math.sin(t * 0.9))
                pd = m(*to_px(u_dot, float(sigmoid(b0_hat + b1_hat * u_dot))))
                d.ellipse((pd[0] - 5 * s, pd[1] - 5 * s, pd[0] + 5 * s, pd[1] + 5 * s), fill=(*MINT, 255))

    aa_overlay(draw, (x0 - 4, y0 - 4, x1 + 4, y1 + 4), _paint_bin)

    if step <= 1:
        label(draw, (x0 + 18, y1 - 24), f"OLS 越界：{lg['y_ols_min']:.2f} < 0", 15, CORAL, role="sans_bold")
        label(draw, (x1 - 12, y0 + 14), f"OLS 越界：+{lg['y_ols_max']:.2f} > 1", 15, CORAL, role="sans_bold", anchor="rt")
    else:
        label(draw, (x1 - 12, y0 + 20), "Sigmoid 严格锁死在 (0, 1)", 15, MINT, role="sans_bold", anchor="rt")
        if step == 4:
            pc = to_px(1.05, float(sigmoid(b0_hat)))
            label(draw, (pc[0] + 4, pc[1] + 10), "Δx = +1 → 赔率 × 4.90", 15, GOLD, role="sans_bold")

    # Right derivation steps: step 0 shows OLS failure diagnosis; step >= 1 reveals Berkson Logit -> Sigmoid -> OR
    rx = 662
    if step == 0:
        a0 = progress(elapsed, 0.55)
        label(draw, (rx, 214), "为什么二分类不能直接套线性回归？", 20, color(CORAL, a0), role="sans_bold")
        draw.line((rx, 244, 1148, 244), fill=FAINT, width=1)

        label(draw, (rx, 274), "缺陷 1 · 突破概率定义域 [0, 1]", 18, color(WHITE, a0), role="sans_bold")
        formula(draw, (rx + 12, 314), "β^T x ∈ (-∞, +∞)   ≠   [0, 1]", 22, color(CORAL, a0), anchor="lm")
        label(draw, (rx + 12, 348), "本例两端预测出 -0.23 与 +1.05，毫无概率意义。", 16, color(MUTED, a0), role="sans")

        draw.line((rx, 392, 1126, 392), fill=FAINT, width=1)
        label(draw, (rx, 416), "缺陷 2 · 二值残差严重异方差", 18, color(WHITE, a0), role="sans_bold")
        formula(draw, (rx + 12, 456), "Var(Y | x) = p(x) (1 - p(x))", 22, color(GOLD, a0), anchor="lm")
        label(draw, (rx + 12, 492), "方差随均值剧烈变化，最小二乘不再是最优估计。", 16, color(MUTED, a0), role="sans")
    else:
        label(draw, (rx, 214), "1944 Berkson Logit → Sigmoid → 比值比", 19, WHITE, role="sans_bold")
        draw.line((rx, 244, 1148, 244), fill=FAINT, width=1)

        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (rx, 260), "1. 三步空间映射桥", 16, color(BLUE, a1), role="sans_bold")
        formula(draw, (rx + 8, 296), "p ∈ (0,1)  →  p / (1-p) ∈ (0,∞)  →  ln(p/(1-p)) ∈ R", 19, color(WHITE, a1), anchor="lm")

        if step >= 2:
            a2 = progress(elapsed, 0.55) if step == 2 else 1.0
            label(draw, (rx, 332), "2. 线性化对数赔率，反解即得 Sigmoid", 16, color(MINT, a2), role="sans_bold")
            formula(draw, (rx + 8, 370), "logit(p) = ln( p / (1-p) ) = β^T x", 23, color(GOLD, a2), anchor="lm")
            formula(draw, (rx + 8, 412), "p(x) = σ(β^T x) = 1 / ( 1 + e^{-β^T x} )", 24, color(MINT, a2), anchor="lm")

        if step >= 4:
            a4 = progress(elapsed, 0.55)
            draw.line((rx, 448, 1126, 448), fill=FAINT, width=1)
            label(draw, (rx, 464), "3. 比值比（Odds Ratio, OR）精确解释", 16, color(GOLD, a4), role="sans_bold")
            formula(draw, (rx + 8, 502), "Δx_j = +1  ⇒  OR_j = e^{β_j}", 26, color(GOLD, a4), anchor="lm")
            label(draw, (rx + 8, 536), "本例", 17, color(MINT, a4), role="sans_bold")
            formula(draw, (rx + 50, 545), f"β_1 = {b1_hat:.2f}  ⇒  OR = e^{{{b1_hat:.2f}}} = {lg['or_hat']:.2f}", 19, color(MINT, a4), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 5: mle_irls_proof (Zero-Skip Score, Concave Hessian & IRLS Quadratic Convergence)
# ---------------------------------------------------------------------------


def draw_mle_irls_proof(draw, step, elapsed, t):
    heading(draw, "得分方程、凹海森与 IRLS")
    subheading(draw, "零跳步微积分推导：对数似然是严格凹峰，牛顿法 6 步砸到 10^-11", "第二幕 · 数学高潮")

    lg = logistic_1d_demo()
    hist = lg["fit"]["history"]

    # Left: Four-line zero-skip derivation
    lx = 86
    label(draw, (lx, 206), "逻辑回归 MLE 四步零跳步证明", 19, WHITE, role="sans_bold")
    draw.line((lx, 234, 650, 234), fill=FAINT, width=1)

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    label(draw, (lx, 248), "① 伯努利对数似然（负值即二元交叉熵）", 15, color(BLUE, a0), role="sans_bold")
    formula(draw, (lx + 10, 282), "ℓ(β) = Σ [ y_i ln p_i + (1 - y_i) ln(1 - p_i) ]", 21, color(WHITE, a0), anchor="lm")

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 316), "② 借助 σ'(z) = p(1-p) 消去分母，得分方程同构正交！", 15, color(MINT, a1), role="sans_bold")
        formula(draw, (lx + 10, 352), "∇_β ℓ(β) = X^T ( y - p ) = 0", 26, color(MINT, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (lx, 388), "③ 二阶海森矩阵严格负定 ⇒ 全局唯一极大值", 15, color(GOLD, a2), role="sans_bold")
        formula(draw, (lx + 10, 424), "H(β) = - X^T W X ,   W = diag( p_i (1 - p_i) )", 22, color(GOLD, a2), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (lx, 460), "④ 牛顿-拉夫逊法一步化为 IRLS（迭代重加权最小二乘）", 15, color(VIOLET, a3), role="sans_bold")
        formula(draw, (lx + 10, 498), "β^{(t+1)} = ( X^T W X )^{-1} X^T W z", 25, color(WHITE, a3), anchor="lm")
        formula(draw, (lx + 10, 538), "z = Xβ^{(t)} + W^{-1}( y - p )   （工作响应）", 18, color(MUTED, a3), anchor="lm")

    # Right: Concave Log-Likelihood Contour Plot (compact height so β0 clears IRLS title by >=26px!)
    cbox = (712, 226, 1136, 396)
    cx0, cy0, cx1, cy1 = cbox
    b0_g, b1_g, LL = lg["b0_grid"], lg["b1_grid"], lg["LL"]
    b0_min, b0_max = float(b0_g[0]), float(b0_g[-1])
    b1_min, b1_max = float(b1_g[0]), float(b1_g[-1])
    ll_max = float(np.max(LL))

    def c_px(v0, v1):
        px = cx0 + (v0 - b0_min) / (b0_max - b0_min) * (cx1 - cx0)
        py = cy1 - (v1 - b1_min) / (b1_max - b1_min) * (cy1 - cy0)
        return px, py

    label(draw, (cx0, 200), "凹对数似然等高线 ℓ(β0, β1) 与 IRLS 轨迹", 17, WHITE, role="sans_bold")

    def _paint_contour(d, m, s):
        ny, nx = LL.shape
        cw = (cx1 - cx0) / nx
        ch = (cy1 - cy0) / ny
        for iy in range(0, ny, 2):
            for ix in range(0, nx, 2):
                val = float(LL[iy, ix])
                depth = max(0.0, ll_max - val)
                norm = math.exp(-depth / 36.0)
                if norm > 0.05:
                    px0, py0_c = m(cx0 + ix * cw, cy1 - (iy + 2) * ch)
                    px1, py1_c = m(cx0 + (ix + 2) * cw + 1, cy1 - iy * ch + 1)
                    col = BLUE if norm < 0.65 else MINT
                    d.rectangle((px0, py0_c, px1, py1_c), fill=(*col, int(norm * 88)))

        # Crisp concentric contour ellipses clipped cleanly segment-by-segment (zero diagonal wrap-around!)
        eigvals, eigvecs = np.linalg.eigh(np.linalg.inv(lg["fit"]["cov"]))
        b0_opt, b1_opt = lg["b0_hat"], lg["b1_hat"]
        th = np.linspace(0, 2 * math.pi, 120)
        for level in (3.0, 11.0, 24.0, 42.0):
            seg = []
            for ang in th:
                r0 = math.sqrt(2.0 * level / max(eigvals[0], 1e-6)) * math.cos(ang)
                r1 = math.sqrt(2.0 * level / max(eigvals[1], 1e-6)) * math.sin(ang)
                dv = eigvecs @ np.array([r0, r1])
                v0, v1 = b0_opt + dv[0], b1_opt + dv[1]
                if b0_min <= v0 <= b0_max and b1_min <= v1 <= b1_max:
                    seg.append(m(*c_px(v0, v1)))
                else:
                    if len(seg) >= 2:
                        d.line(seg, fill=(*BLUE, 130), width=max(1, int(1.3 * s)))
                    seg = []
            if len(seg) >= 2:
                d.line(seg, fill=(*BLUE, 130), width=max(1, int(1.3 * s)))

        # Open clean L-axis frame (no stiff closed box!)
        d.line((*m(cx0, cy0), *m(cx0, cy1), *m(cx1, cy1)), fill=(*FAINT, 215), width=max(1, int(1.6 * s)))

        opt_px = m(*c_px(b0_opt, b1_opt))
        pulse = 5.2 + 1.1 * math.sin(t * 3.2)
        d.ellipse((opt_px[0] - pulse * s, opt_px[1] - pulse * s, opt_px[0] + pulse * s, opt_px[1] + pulse * s), fill=(*MINT, 255))

        if step >= 3:
            max_it = min(6, len(hist) - 1)
            prog_it = max_it * progress(elapsed, 1.3) if step == 3 else max_it
            pts_tr = [m(*c_px(float(hist[k]["beta"][0]), float(hist[k]["beta"][1]))) for k in range(max_it + 1)]
            n_full = int(prog_it)
            for k in range(min(n_full, max_it)):
                draw_arrow_hi(d, pts_tr[k], pts_tr[k + 1], (*GOLD, 245), width=max(2, int(2.4 * s)), head_len=9 * s)
            for k in range(min(n_full + 1, max_it + 1)):
                pt = pts_tr[k]
                d.ellipse((pt[0] - 4.0 * s, pt[1] - 4.0 * s, pt[0] + 4.0 * s, pt[1] + 4.0 * s), fill=(*GOLD, 255))

    aa_overlay(draw, (cx0 - 4, cy0 - 4, cx1 + 4, cy1 + 4), _paint_contour)
    formula(draw, (0.5 * (cx0 + cx1), cy1 + 14), "β_0", 16, MUTED, anchor="mm")
    formula(draw, (cx0 - 12, cy0 + 12), "β_1", 16, MUTED, anchor="rm")
    eigs = lg["fit"]["hessian_eigvals"]
    label(draw, (cx1 - 8, cy0 + 10), f"海森特征值 {eigs[0]:.1f}, {eigs[1]:.1f} < 0", 13, GOLD, role="sans_bold", anchor="rt")

    # Bottom-right (strictly x <= 1076 & plenty of gap below β0!)
    if step >= 4:
        a4 = progress(elapsed, 0.65)
        label(draw, (712, 444), "IRLS 实测二次收敛（对数尺度 ||β - β*||）", 16, color(MINT, a4), role="sans_bold")
        errs = [hist[k]["param_err"] for k in range(7)]
        bx_s = 712
        bar_max_w = 232
        for idx, it_k in enumerate((0, 2, 4, 5, 6)):
            yy = 478 + idx * 23
            err = max(errs[it_k], 1e-12)
            frac = ck.clamp((math.log10(err) + 12.0) / 12.5, 0.04, 1.0)
            col = MINT if it_k >= 5 else (GOLD if it_k >= 2 else CORAL)
            label(draw, (bx_s, yy), f"第 {it_k} 轮", 14, color(MUTED, a4), role="sans", anchor="lm")
            draw.rectangle((bx_s + 54, yy - 6, bx_s + 54 + bar_max_w * frac * a4, yy + 6), fill=(*col, 220))
            label(draw, (bx_s + 296, yy), f"{errs[it_k]:.2e}", 14, color(col, a4), role="math_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 6: glm_unification (1972 Nelder & Wedderburn Generalized Linear Models)
# ---------------------------------------------------------------------------


def draw_glm_unification(draw, step, elapsed, t):
    heading(draw, "1972 广义线性模型（GLM）大统一")
    subheading(draw, "Nelder & Wedderburn (1972, JRSSA)：三块积木，统一所有经典回归", "第二幕 · 大统一视角")

    # Top unified equation flow (frameless glowing nodes connected by arrows)
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)

    y_flow = 258
    label(draw, (226, y_flow - 24), "线性预测子", 16, color(GOLD, a1), role="sans_bold", anchor="mm")
    formula(draw, (226, y_flow + 10), "η = Xβ", 30, color(GOLD, a1), anchor="mm")

    label(draw, (578, y_flow - 24), "规范联结函数", 16, color(VIOLET, a1), role="sans_bold", anchor="mm")
    formula(draw, (578, y_flow + 10), "g(μ) = η", 30, color(VIOLET, a1), anchor="mm")

    label(draw, (944, y_flow - 24), "指数族分布 + 统一求解", 16, color(MINT, a1), role="sans_bold", anchor="mm")
    formula(draw, (944, y_flow + 10), "Y ~ ExpFam(μ)  ⇒  IRLS", 25, color(MINT, a1), anchor="mm")

    def _paint_arrows(d, m, s):
        pulse = 0.78 + 0.22 * math.sin(t * 2.8)
        draw_arrow_hi(d, m(322, y_flow + 8), m(468, y_flow + 8), (*GOLD, int(215 * a1 * pulse)), width=max(2, int(2.6 * s)), head_len=12 * s)
        draw_arrow_hi(d, m(688, y_flow + 8), m(778, y_flow + 8), (*VIOLET, int(215 * a1 * pulse)), width=max(2, int(2.6 * s)), head_len=12 * s)

    aa_overlay(draw, (300, 236, 800, 290), _paint_arrows)
    draw.line((88, 314, 1140, 314), fill=FAINT, width=1)

    # Bottom three-column clean architectural table (frameless, hairline separators)
    cols = [
        {
            "x": 244,
            "title": "线性回归",
            "color": BLUE,
            "dist": "高斯分布  N(μ, σ^2)",
            "link": "恒等联结  g(μ) = μ",
            "inv": "μ = Xβ",
            "scene": "连续变量：身高、血压、基因表达",
        },
        {
            "x": 584,
            "title": "逻辑回归",
            "color": MINT,
            "dist": "伯努利分布  Bern(p)",
            "link": "Logit  g(p) = ln(p/(1-p))",
            "inv": "p = σ(Xβ)",
            "scene": "二分类：疾病诊断、AI 分类与 Softmax",
        },
        {
            "x": 924,
            "title": "泊松回归",
            "color": VIOLET,
            "dist": "泊松分布  Pois(λ)",
            "link": "对数联结  g(λ) = ln(λ)",
            "inv": "λ = e^{Xβ}",
            "scene": "非负计数：突变数、发病率与单细胞 UMI",
        },
    ]

    for idx, c in enumerate(cols):
        ai = progress(max(0.0, elapsed - idx * 0.16), 0.55) if step == 2 else (1.0 if step >= 2 else 0.30)
        cx = c["x"]
        col = c["color"]
        if idx > 0:
            vx = cx - 170
            draw.line((vx, 336, vx, 558), fill=FAINT, width=1)
        label(draw, (cx, 344), c["title"], 25, color(col, ai), role="sans_bold", anchor="mt")
        draw.line((cx - 72, 380, cx + 72, 380), fill=color(col, ai * 0.7), width=2)
        formula(draw, (cx, 412), c["dist"], 19, color(WHITE, ai), anchor="mm")
        formula(draw, (cx, 454), c["link"], 18, color(GOLD, ai), anchor="mm")
        formula(draw, (cx, 496), c["inv"], 22, color(col, ai), anchor="mm")
        label(draw, (cx, 534), c["scene"], 14, color(MUTED, ai), role="sans", anchor="mt")

    if step >= 2:
        a2 = progress(max(0.0, elapsed - 0.3), 0.55)
        label(
            draw,
            (584, 582),
            "三大模型共享正交得分方程与 IRLS 引擎——经典统计的世纪统一",
            18,
            color(WHITE, a2),
            role="sans_bold",
            anchor="mt",
        )
