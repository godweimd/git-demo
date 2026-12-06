"""Act 1 & Act 2 animated scenes for S2E03 (history through L1/Lasso sparsity)."""

import math
from functools import lru_cache

import numpy as np

import cinekit as ck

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
    draw_manuscript_emblem,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached real numerical simulations (100% reproducible, matches sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _sparse_reg_sim():
    """Real p=20 (3 true + 17 noise), n=25 regression comparing OLS, Ridge, Lasso."""
    rng = np.random.default_rng(20260303)
    n, p = 25, 20
    X = rng.normal(0.0, 1.0, size=(n, p))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    w_true = np.zeros(p)
    w_true[0], w_true[1], w_true[2] = 2.4, -1.8, 1.5
    y = X @ w_true + rng.normal(0.0, 1.0, size=n)
    y = y - y.mean()

    w_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    w_ridge = np.linalg.solve(X.T @ X + 4.0 * np.eye(p), X.T @ y)

    alpha = 7.5
    w_lasso = np.zeros(p)
    col_norm2 = np.sum(X * X, axis=0)
    r = y.copy()
    for _ in range(400):
        for j in range(p):
            r += X[:, j] * w_lasso[j]
            rho = float(X[:, j] @ r)
            if rho > alpha:
                w_lasso[j] = (rho - alpha) / col_norm2[j]
            elif rho < -alpha:
                w_lasso[j] = (rho + alpha) / col_norm2[j]
            else:
                w_lasso[j] = 0.0
            r -= X[:, j] * w_lasso[j]

    return w_true, w_ols, w_ridge, w_lasso


def _beta_pdf(x, a, b):
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    x_safe = np.clip(x, 1e-6, 1.0 - 1e-6)
    return np.exp(log_norm + (a - 1.0) * np.log(x_safe) + (b - 1.0) * np.log(1.0 - x_safe))


def _ellipse_mahalanobis(w1, w2, ox, oy, a0, b0, alpha_rad):
    """Scale factor k of tilted ellipse centered at (ox, oy) passing through (w1, w2)."""
    dx, dy = w1 - ox, w2 - oy
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    u = dx * ca + dy * sa
    v = -dx * sa + dy * ca
    return np.sqrt((u / a0) ** 2 + (v / b0) ** 2)


@lru_cache(maxsize=16)
def _exact_tangent_on_constraint(ox, oy, a0, b0, alpha_rad, rad, is_l1):
    """Compute exact first-contact tangent point (w1*, w2*) and critical scale k_tan."""
    if is_l1:
        t_seg = np.linspace(0.0, 1.0, 400)
        # 4 edges of |w1| + |w2| = rad (including corners)
        w1 = np.concatenate([t_seg * rad, (1.0 - t_seg) * rad, -t_seg * rad, -(1.0 - t_seg) * rad])
        w2 = np.concatenate([(1.0 - t_seg) * rad, -t_seg * rad, -(1.0 - t_seg) * rad, t_seg * rad])
    else:
        phi = np.linspace(0.0, 2.0 * math.pi, 1440, endpoint=False)
        w1 = rad * np.cos(phi)
        w2 = rad * np.sin(phi)
    ks = _ellipse_mahalanobis(w1, w2, ox, oy, a0, b0, alpha_rad)
    idx = int(np.argmin(ks))
    return float(w1[idx]), float(w2[idx]), float(ks[idx])


# ---------------------------------------------------------------------------
# Scene 1: history (1761 Bayes manuscript -> 1763 Price -> 1774/1814 Laplace)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "遗稿、牧师与明天的太阳")
    subheading(draw, "从一份未发表的手稿到“明天太阳升起的概率”", "第一幕 · 历史谜题")

    line_y = 448
    xs = [258, 606, 954]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 1:
        p1 = progress(elapsed, 0.72) if step == 1 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=MINT, width=3)
    if step >= 2:
        p2 = progress(elapsed, 0.72) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=MINT, width=3)

    people = [
        ("bayes", "1761", "托马斯·贝叶斯", "留下一篇未发表遗稿", "逆概率思想的雏形", GOLD),
        ("richard_price", "1763", "理查德·普莱斯", "整理遗稿 · 代读皇家学会", "让贝叶斯手稿重见天日", BLUE),
        ("laplace", "1774 / 1814", "拉普拉斯", "独立写出通用贝叶斯定理", "算出“明天太阳升起”的赔率", MINT),
    ]

    for idx, (key, year, name, work, desc, accent) in enumerate(people):
        if idx > step:
            continue
        a = progress(elapsed, 0.65) if idx == step else 1.0
        cx = xs[idx]
        is_active = (idx == step) or (step == 3)

        if key == "bayes":
            draw_manuscript_emblem(
                draw, cx, 306, width=164, height=192, alpha=a * (1.0 if is_active else 0.80), accent=accent
            )
        else:
            paste_portrait(
                draw,
                key,
                cx,
                306,
                width=164,
                height=192,
                alpha=a * (1.0 if is_active else 0.78),
                ring_color=accent if is_active else FAINT,
                ring_alpha=215 if is_active else 155,
            )

        def _paint_dot(d, m, s, _cx=cx, _col=accent, _act=is_active):
            px, py = m(_cx, line_y)
            r = (8 if _act else 6) * s
            d.ellipse((px - r, py - r, px + r, py + r), fill=(*_col, 255))
            if _act:
                ro = (13 + 1.5 * math.sin(t * 2.8)) * s
                d.ellipse((px - ro, py - ro, px + ro, py + ro), outline=(*_col, 150), width=2 * s)

        aa_overlay(draw, (cx - 22, line_y - 22, cx + 22, line_y + 22), _paint_dot)

        label(draw, (cx, 419), year, 22, color(accent, a), "math_bold", anchor="mm")
        label(draw, (cx, 480), name, 24, color(WHITE, a), "serif_heavy", anchor="mm")
        label(draw, (cx, 511), work, 17, color(MUTED, a), "sans", anchor="mm")
        label(draw, (cx, 536), desc, 17, color(accent if is_active else MUTED, a), "sans", anchor="mm")

    if step == 2:
        a2 = progress(elapsed, 0.65)
        label(
            draw,
            (580, 586),
            "5,000 年记录 = 1,826,213 天连升  →  明天太阳还会升起吗？",
            20,
            color(GOLD, a2),
            "sans_bold",
            anchor="mm",
        )
    elif step >= 3:
        a3 = progress(elapsed, 0.55)
        formula(
            draw,
            (132, 584),
            r"P(\text{明天升起}) = \frac{n+1}{n+2} = \frac{1,826,214}{1,826,215}",
            24,
            color(MINT, a3),
            anchor="lm",
        )
        label(
            draw,
            (618, 584),
            "注：拉普拉斯补充，懂物理规律时概率远高于此",
            16,
            color(MUTED, a3),
            anchor="lm",
        )


# ---------------------------------------------------------------------------
# Scene 2: puzzle (3 heads in 3 flips: MLE=1.00 vs Human Prior)
# ---------------------------------------------------------------------------


def draw_puzzle(draw, step, elapsed, t):
    heading(draw, "连抛三次正面，硬币真的全正面吗？")
    subheading(draw, "小样本下的最大似然陷阱，与你脑中自带的先验", "第一幕 · 直觉冲突")

    # Top-left: 3 animated gold coins showing Heads (正)
    coin_xs = [165, 290, 415]
    coin_y = 252
    for idx, cx in enumerate(coin_xs):
        drop = progress(max(0.0, elapsed - idx * 0.16), 0.45) if step == 0 else 1.0
        cy = coin_y - (1.0 - drop) * 28.0
        a = drop

        def _paint_coin(d, m, s, _cx=cx, _cy=cy, _a=a):
            r = 38 * s
            px, py = m(_cx, _cy)
            d.ellipse((px - r, py - r, px + r, py + r), fill=(42, 33, 16, int(235 * _a)), outline=(*GOLD, int(245 * _a)), width=3 * s)
            ri = 30 * s
            d.ellipse((px - ri, py - ri, px + ri, py + ri), outline=(*GOLD, int(125 * _a)), width=1 * s)

        aa_overlay(draw, (cx - 46, cy - 46, cx + 46, cy + 46), _paint_coin)
        label(draw, (cx, cy), "正", 30, color(GOLD, a), "serif_heavy", anchor="mm")
        label(draw, (cx, cy + 54), f"第 {idx + 1} 次", 16, color(MUTED, a), "sans", anchor="mm")

    label(draw, (515, 250), "观测：n = 3,  k = 3", 22, BLUE, "sans_bold", anchor="lm")

    # Left plot: Likelihood L(theta) = theta^3 peaking at theta = 1.0
    lbox = (96, 368, 520, 540)
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        draw_axis(
            draw,
            lbox,
            x_ticks=((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")),
            y_label="似然函数 L(θ) = θ³",
            show_y=True,
        )
        xs = np.linspace(0.0, 1.0, 120)
        ys = xs ** 3

        def _paint_lik(d, m, s):
            bx0, by0, bx1, by1 = lbox
            pts = [m(bx0 + xv * (bx1 - bx0), by1 - yv * (by1 - by0) * 0.90) for xv, yv in zip(xs, ys)]
            poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
            d.polygon(poly, fill=(*BLUE, int(45 * a1)))
            d.line(pts, fill=(*BLUE, int(245 * a1)), width=3 * s, joint="curve")
            # Peak dot at theta = 1.0
            px, py = m(bx1, by1 - 0.90 * (by1 - by0))
            r = 6.5 * s
            d.ellipse((px - r, py - r, px + r, py + r), fill=(*CORAL, int(255 * a1)))
            draw_dashed_line(d, (px, py), m(bx1, by1), (*CORAL, int(190 * a1)), width=2 * s, dash=6 * s, gap=5 * s)

        aa_overlay(draw, (lbox[0] - 12, lbox[1] - 12, lbox[2] + 12, lbox[3] + 12), _paint_lik)
        formula(draw, (290, 412), r"\hat{\theta}_{MLE} = \frac{3}{3} = 1.00", 24, color(CORAL, a1), anchor="mm")
        label(draw, (290, 444), "断言：反面概率 = 0%", 17, color(CORAL, a1), "sans_bold", anchor="mm")

    # Right plot: Human Prior intuition centered around 0.5
    rbox = (608, 368, 1032, 540)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((564, 344, 564, 558), fill=FAINT, width=1)
        draw_axis(
            draw,
            rbox,
            x_ticks=((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")),
            y_label="脑中的先验 p(θ)",
            show_y=True,
        )
        xs = np.linspace(0.0, 1.0, 120)
        ys_pr = _beta_pdf(xs, 6.0, 6.0)
        ys_pr = ys_pr / ys_pr.max()

        def _paint_prior(d, m, s):
            bx0, by0, bx1, by1 = rbox
            pts = [m(bx0 + xv * (bx1 - bx0), by1 - yv * (by1 - by0) * 0.72) for xv, yv in zip(xs, ys_pr)]
            poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
            d.polygon(poly, fill=(*GOLD, int(48 * a2)))
            d.line(pts, fill=(*GOLD, int(245 * a2)), width=3 * s, joint="curve")
            mid_x = bx0 + 0.5 * (bx1 - bx0)
            draw_dashed_line(d, m(mid_x, by0 + 44), m(mid_x, by1), (*GOLD, int(150 * a2)), width=2 * s, dash=6 * s, gap=5 * s)

        aa_overlay(draw, (rbox[0] - 12, rbox[1] - 12, rbox[2] + 12, rbox[3] + 12), _paint_prior)
        label(draw, (820, 386), "普通硬币大概率接近均匀", 18, color(GOLD, a2), "sans_bold", anchor="mm")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(
            draw,
            (564, 590),
            "百万参数神经网络 × 有限样本：如何把“克制的先验”写进公式？",
            22,
            color(MINT, a3),
            "serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 3: bayes_rule (Joint probability -> Bayes -> Beta-Binomial evolution)
# ---------------------------------------------------------------------------


def draw_bayes_rule(draw, step, elapsed, t):
    heading(draw, "一行条件概率，变成更新信念的引擎")
    subheading(draw, "后验 = 似然 × 先验 / 边际证据", "第二幕 · 贝叶斯定理")

    # Left column: Zero-skip derivation
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (90, 224), "联合概率的两种拆法", 18, color(MUTED, a0))
    formula(draw, (90, 266), r"p(\theta, D) = p(\theta)\,p(D | \theta) = p(D)\,p(\theta | D)", 24, color(WHITE, a0))
    formula(
        draw,
        (90, 344),
        r"p(\theta | D) = \frac{p(D | \theta)\,p(\theta)}{p(D)}",
        32,
        color(MINT if step == 0 else WHITE, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        draw.line((90, 404, 520, 404), fill=FAINT, width=1)
        label(draw, (90, 422), "去掉与参数 θ 无关的分母 p(D)：", 18, color(MUTED, a1))
        formula(
            draw,
            (90, 474),
            r"p(\theta | D) \propto p(D | \theta) \cdot p(\theta)",
            33,
            color(WHITE, a1),
        )
        label(draw, (112, 520), "后验", 18, color(MINT, a1), "sans_bold")
        label(draw, (268, 520), "似然（数据）", 18, color(BLUE, a1), "sans_bold")
        label(draw, (428, 520), "先验（信念）", 18, color(GOLD, a1), "sans_bold")

    # Right column: Beta-Binomial live updating curves (right edge <= 1072)
    pbox = (596, 260, 1068, 514)
    draw.line((558, 214, 558, 548), fill=FAINT, width=1)
    if step < 2:
        x_ticks_b = ((0.0, "0"), (0.5, "0.5"), (1.0, "1.0"))
    elif step == 2:
        x_ticks_b = ((0.0, "0"), (0.5, "0.5"), (0.8, "0.8"), (1.0, "1.0"))
    else:
        x_ticks_b = ((0.0, "0"), (0.5, "0.5"), (0.7, "0.7"), (1.0, "1.0"))
    draw_axis(
        draw,
        pbox,
        x_ticks=x_ticks_b,
        y_label="概率密度",
        x_label="正面概率 θ",
        show_y=True,
    )

    xs = np.linspace(0.002, 0.998, 220)
    bx0, by0, bx1, by1 = pbox

    if step < 2:
        # Show uniform prior Beta(1,1) cleanly
        def _paint_u(d, m, s):
            y_u = by1 - 0.28 * (by1 - by0)
            d.line((*m(bx0, y_u), *m(bx1, y_u)), fill=(*GOLD, 235), width=3 * s)

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_u)
        label(draw, (bx0 + 18, by1 - 88), "均匀先验 Beta(1, 1)", 18, GOLD, "sans_bold")

    elif step == 2:
        # Uniform prior Beta(1,1) -> 3 heads -> Beta(4,1), mean = 4/5 = 0.80
        a2 = progress(elapsed, 0.70)
        ys_post = _beta_pdf(xs, 4.0, 1.0)
        y_scale = 4.4
        y_u = by1 - (1.0 / y_scale) * (by1 - by0)

        def _paint_b41(d, m, s):
            # Interpolated posterior from flat 1.0 to 4*x^3 (draw fill & curve first)
            ys_curr = 1.0 + a2 * (ys_post - 1.0)
            pts = [m(bx0 + xv * (bx1 - bx0), by1 - (yv / y_scale) * (by1 - by0)) for xv, yv in zip(xs, ys_curr)]
            poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
            d.polygon(poly, fill=(*MINT, int(52 * a2)))
            d.line(pts, fill=(*MINT, 245), width=3 * s, joint="curve")
            # Prior y = 1.0 drawn ON TOP so it spans cleanly across [0, 1]
            draw_dashed_line(d, m(bx0, y_u), m(bx1, y_u), (*GOLD, 215), width=2 * s, dash=8 * s, gap=6 * s)
            # Mean line at 0.80 drawn ON TOP
            mx = bx0 + 0.80 * (bx1 - bx0)
            draw_dashed_line(d, m(mx, by0 + 26), m(mx, by1), (*MINT, int(230 * a2)), width=2 * s, dash=6 * s, gap=5 * s)

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_b41)
        label(draw, (bx0 + 14, by0 + 8), "n=3, k=3  →  Beta(4, 1)", 19, MINT, "sans_bold")
        formula(draw, (bx0 + 14, by0 + 62), r"E[\theta | D] = \frac{3+1}{3+2} = 0.80", 23, MINT)
        label(draw, (bx0 + 14, by0 + 108), "拉普拉斯相继律，拒绝盲目 1.00", 16, MUTED)
        label(draw, (bx0 + 14, y_u - 12), "均匀先验 Beta(1,1)", 15, GOLD, "sans_bold", anchor="lb")

    else:
        # Step 3: Progressive convergence as n = 3 -> 10 -> 50 -> 200 around true theta = 0.70
        p_anim = progress(elapsed, 3.2)
        n3_col = (146, 166, 194)
        stages = [
            (3, 3, "n=3", n3_col),
            (10, 7, "n=10", BLUE),
            (50, 35, "n=50", VIOLET),
            (200, 140, "n=200", MINT),
        ]
        # Smoothly reveal stages over time
        curves = []
        for n_v, k_v, tag, col in stages:
            curves.append((n_v, k_v, tag, col, _beta_pdf(xs, k_v + 1.0, n_v - k_v + 1.0)))
        y_max = float(curves[-1][4].max()) * 1.12

        def _paint_conv(d, m, s):
            for idx, (n_v, k_v, tag, col, ys_c) in enumerate(curves):
                reveal = ck.clamp((p_anim - idx * 0.22) / 0.26, 0.0, 1.0)
                if reveal <= 0.01:
                    continue
                pts = [m(bx0 + xv * (bx1 - bx0), by1 - (yv / y_max) * (by1 - by0) * reveal) for xv, yv in zip(xs, ys_c)]
                if idx == len(curves) - 1:
                    poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
                    d.polygon(poly, fill=(*col, int(48 * reveal)))
                d.line(pts, fill=(*col, int((245 if idx == 3 else 205) * reveal)), width=(3 if idx == 3 else 2) * s, joint="curve")
            # True theta = 0.70 vertical reference line drawn ON TOP across full height
            tx = bx0 + 0.70 * (bx1 - bx0)
            draw_dashed_line(d, m(tx, by0 + 18), m(tx, by1), (*GOLD, 230), width=2 * s, dash=6 * s, gap=5 * s)

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_conv)
        label(draw, (bx0 + 14, by0 + 10), "真值 θ = 0.70 · 样本越多后验越窄", 17, GOLD, "sans_bold")
        legend_y = by0 + 44
        for idx, (_, _, tag, col) in enumerate(stages):
            lx = bx0 + 14 + idx * 70
            draw.line((lx, legend_y, lx + 14, legend_y), fill=col, width=3)
            label(draw, (lx + 19, legend_y), tag, 14, col if idx == 3 else WHITE if idx == 0 else MUTED, anchor="lm")


# ---------------------------------------------------------------------------
# Scene 4: map_bridge (Posterior mode -> -log -> Loss + Regularization)
# ---------------------------------------------------------------------------


def draw_map_bridge(draw, step, elapsed, t):
    heading(draw, "取负对数：后验峰值长成损失函数")
    subheading(draw, "最大后验估计（MAP）打通贝叶斯推断与机器学习正则化", "第二幕 · 核心桥梁")

    # Left-top: Smooth posterior curve with glowing peak w_MAP
    cbox = (96, 214, 520, 344)
    xs = np.linspace(-3.0, 3.0, 160)
    ys = np.exp(-0.5 * ((xs - 0.55) / 0.88) ** 2)
    bx0, by0, bx1, by1 = cbox

    def _paint_post(d, m, s):
        d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 255), width=2 * s)
        pts = [m(bx0 + (xv + 3.0) / 6.0 * (bx1 - bx0), by1 - yv * (by1 - by0) * 0.86) for xv, yv in zip(xs, ys)]
        poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
        d.polygon(poly, fill=(*MINT, 48))
        d.line(pts, fill=(*MINT, 245), width=3 * s, joint="curve")
        px = bx0 + (0.55 + 3.0) / 6.0 * (bx1 - bx0)
        py = by1 - 0.86 * (by1 - by0)
        draw_dashed_line(d, m(px, py), m(px, by1), (*GOLD, 210), width=2 * s, dash=5 * s, gap=5 * s)
        r = (6.5 + 1.2 * math.sin(t * 3.0)) * s
        d.ellipse((m(px, py)[0] - r, m(px, py)[1] - r, m(px, py)[0] + r, m(px, py)[1] + r), fill=(*GOLD, 255))

    aa_overlay(draw, (bx0 - 10, by0 - 10, bx1 + 10, by1 + 10), _paint_post)
    label(draw, (bx0 + 8, by0 + 6), "后验分布 p(w | D)", 18, MINT, "sans_bold")
    formula(draw, (bx0 + (0.55 + 3.0) / 6.0 * (bx1 - bx0), by1 + 20), r"\hat{w}_{MAP}", 22, GOLD, anchor="mm")

    # Bottom-left & center: Zero-skip MAP derivation
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    formula(
        draw,
        (96, 404),
        r"\hat{w}_{MAP} = \argmax_w \, p(w | D) = \argmax_w \, p(D | w)\,p(w)",
        26,
        color(WHITE if step == 0 else MUTED, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (96, 452), "两边取负对数（严格递减：求最大 → 求最小，乘法 → 加法）：", 18, color(GOLD, a1))
        formula(
            draw,
            (96, 512),
            r"\hat{w}_{MAP} = \argmin_w \left[ -\log p(D | w) \;-\; \log p(w) \right]",
            30,
            color(WHITE, a1),
        )

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        # Clean underlines aligned exactly below -log p(D | w) and -log p(w)
        draw.line((300, 544, 492, 544), fill=color(BLUE, a2), width=3)
        label(draw, (396, 566), "数据拟合损失", 18, color(BLUE, a2), "sans_bold", anchor="mm")
        draw.line((522, 544, 650, 544), fill=color(CORAL, a2), width=3)
        label(draw, (586, 566), "正则化惩罚项", 18, color(CORAL, a2), "sans_bold", anchor="mm")

        # Right side clean correspondence bridge
        draw.line((748, 224, 748, 536), fill=FAINT, width=1)
        label(draw, (780, 232), "统计视角  ↔  深度学习", 20, color(WHITE, a2), "serif_heavy")

        formula(draw, (780, 294), r"-\log p(D | w)", 24, color(BLUE, a2))
        label(draw, (780, 326), "→ 均方误差 / 交叉熵损失", 18, color(MUTED, a2))

        formula(draw, (780, 402), r"-\log p(w)", 24, color(CORAL, a2))
        label(draw, (780, 434), "→ L2 权重衰减 / L1 稀疏惩罚", 18, color(MUTED, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(
            draw,
            (780, 496),
            "加正则项 = 设先验分布",
            22,
            color(GOLD, a3),
            "serif_heavy",
        )


# ---------------------------------------------------------------------------
# Scene 5: l2_gaussian (Gaussian prior -> Ridge / L2 + Circle geometry)
# ---------------------------------------------------------------------------


def draw_l2_gaussian(draw, step, elapsed, t):
    heading(draw, "高斯先验 ⇒ L2 正则化（岭回归）")
    subheading(draw, "相信权重集中在零附近，负对数立刻长出平方惩罚", "第二幕 · 推导出 L2")

    # Left column: zero-skip derivation
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (90, 214), "线性高斯似然 + 零均值高斯先验：", 18, color(MUTED, a0))
    formula(draw, (90, 250), r"y_i = w^T x_i + \varepsilon_i, \quad \varepsilon_i \sim N(0, \sigma^2)", 22, color(BLUE, a0))
    formula(
        draw,
        (90, 316),
        r"p(w_j) = \frac{1}{\sqrt{2\pi}\,\tau}\,\exp\left(-\frac{w_j^2}{2\tau^2}\right)",
        23,
        color(GOLD, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(
            draw,
            (90, 392),
            r"-\log p(w | D) = \frac{1}{2\sigma^2}\,\sum_{i=1}^n (y_i - w^T x_i)^2 + \frac{1}{2\tau^2}\,||w||_2^2 + C",
            22,
            color(WHITE if step == 1 else MUTED, a1),
        )

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (90, 444), "两边同乘 2σ²，等价于岭回归 / Weight Decay：", 18, color(MINT, a2))
        formula(
            draw,
            (90, 498),
            r"\min_w \sum_{i=1}^n (y_i - w^T x_i)^2 + \lambda ||w||_2^2",
            26,
            color(WHITE, a2),
        )
        formula(
            draw,
            (90, 558),
            r"\lambda = \frac{\sigma^2}{\tau^2} \quad (\text{噪声越大或先验越窄，}\lambda\text{ 越大})",
            22,
            color(CORAL, a2),
        )

    # Right column: Top shows Gaussian prior curves (wide vs narrow tau); Bottom shows 2D L2 circle tangency
    draw.line((696, 206, 696, 566), fill=FAINT, width=1)
    if step < 3:
        gbox = (734, 248, 1086, 488)
        draw_axis(draw, gbox, x_ticks=((0.0, "-3"), (0.5, "0"), (1.0, "+3")), y_label="高斯先验 p(w)", show_y=True)
        xs = np.linspace(-3.0, 3.0, 160)
        bx0, by0, bx1, by1 = gbox

        def _paint_g(d, m, s):
            for tau_v, col, lbl_w in ((1.3, MUTED, 2), (0.62, GOLD, 3)):
                ys_g = np.exp(-0.5 * (xs / tau_v) ** 2) / (tau_v * math.sqrt(2 * math.pi))
                y_max = 1.0 / (0.62 * math.sqrt(2 * math.pi)) * 1.38
                pts = [m(bx0 + (xv + 3.0) / 6.0 * (bx1 - bx0), by1 - (yv / y_max) * (by1 - by0)) for xv, yv in zip(xs, ys_g)]
                if tau_v < 1.0:
                    poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
                    d.polygon(poly, fill=(*GOLD, 42))
                d.line(pts, fill=(*col, 240), width=lbl_w * s, joint="curve")

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_g)
        label(draw, (bx1 - 6, by0 + 8), "τ 小 → 先验更窄 → λ 更大", 16, GOLD, "sans_bold", anchor="rt")
        label(draw, (bx1 - 6, by0 + 34), "τ 大 → 先验更宽 → 约束更松", 15, MUTED, anchor="rt")
    else:
        # Step 3: 2D (w1, w2) contour ellipses tangent to smooth L2 circle (exact tangency)
        a3 = progress(elapsed, 0.65)
        cx, cy = 890, 392
        scale_px = 58.0
        rad_m = 1.18
        ox_m, oy_m = 1.65, 1.38
        a0_m, b0_m = 1.12, 0.60
        alpha_m = math.radians(32)
        tw1, tw2, k_tan = _exact_tangent_on_constraint(ox_m, oy_m, a0_m, b0_m, alpha_m, rad_m, is_l1=False)

        def _paint_l2_geom(d, m, s):
            # Axes
            d.line((*m(cx - 148, cy), *m(cx + 158, cy)), fill=(*FAINT, 240), width=2 * s)
            d.line((*m(cx, cy - 150), *m(cx, cy + 132)), fill=(*FAINT, 240), width=2 * s)
            # L2 circle ||w||_2 <= r
            rad = rad_m * scale_px
            p0 = m(cx - rad, cy - rad)
            p1 = m(cx + rad, cy + rad)
            d.ellipse((*p0, *p1), fill=(*GOLD, int(44 * a3)), outline=(*GOLD, int(245 * a3)), width=3 * s)

            # Elliptical contours: inner 2 strictly outside circle, outermost EXACTLY tangent!
            ca, sa = math.cos(alpha_m), math.sin(alpha_m)
            thetas = np.linspace(0, 2 * math.pi, 120)
            for frac_k in (0.38, 0.70, 1.00):
                k_r = frac_k * k_tan
                pts = []
                for th in thetas:
                    ex, ey = k_r * a0_m * math.cos(th), k_r * b0_m * math.sin(th)
                    w1_p = ox_m + ex * ca - ey * sa
                    w2_p = oy_m + ex * sa + ey * ca
                    pts.append(m(cx + w1_p * scale_px, cy - w2_p * scale_px))
                d.line(pts, fill=(*BLUE, int((235 if frac_k >= 0.99 else 135) * a3)), width=2 * s, joint="curve")

            # OLS dot
            r_dot = 5.5 * s
            mo = m(cx + ox_m * scale_px, cy - oy_m * scale_px)
            d.ellipse((mo[0] - r_dot, mo[1] - r_dot, mo[0] + r_dot, mo[1] + r_dot), fill=(*BLUE, 255))
            # Exact tangent point inside quadrant (both w1, w2 > 0)
            mt = m(cx + tw1 * scale_px, cy - tw2 * scale_px)
            d.ellipse((mt[0] - 7 * s, mt[1] - 7 * s, mt[0] + 7 * s, mt[1] + 7 * s), fill=(*CORAL, 255))

        aa_overlay(draw, (cx - 170, cy - 170, cx + 190, cy + 150), _paint_l2_geom)
        formula(draw, (cx + 152, cy + 18), r"w_1", 17, MUTED, anchor="rt")
        formula(draw, (cx - 12, cy - 144), r"w_2", 17, MUTED, anchor="rt")
        label(draw, (cx + ox_m * scale_px + 34, cy - oy_m * scale_px - 44), "OLS", 15, BLUE, "math_bold", anchor="lb")
        label(draw, (cx, 218), "L2 圆形边界：光滑无尖角", 18, GOLD, "sans_bold", anchor="mm")
        label(draw, (cx, 558), "切点落在象限内 → w1, w2 均非零", 17, CORAL, "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 6: l1_laplace (Laplace prior -> Lasso + Diamond vs Circle + 20-weight sim)
# ---------------------------------------------------------------------------


def draw_l1_laplace(draw, step, elapsed, t):
    heading(draw, "拉普拉斯先验 ⇒ L1 稀疏性与 Lasso")
    subheading(draw, "零点尖峰把冗余权重压成精确的 0", "第二幕 · 推导出 L1")

    if step <= 1:
        # Left: Laplace prior formula -> L1 objective
        a0 = progress(elapsed, 0.55) if step == 0 else 1.0
        label(draw, (90, 214), "把高斯先验换成拉普拉斯（双指数）先验：", 18, color(MUTED, a0))
        formula(
            draw,
            (90, 268),
            r"p(w_j) = \frac{1}{2b}\exp\left(-\frac{|w_j|}{b}\right)",
            27,
            color(CORAL, a0),
        )
        if step >= 1:
            a1 = progress(elapsed, 0.55)
            label(draw, (90, 344), "代入负对数后验并同乘 2σ²，平方变为绝对值：", 18, color(MINT, a1))
            formula(
                draw,
                (90, 404),
                r"\min_w \sum_{i=1}^n (y_i - w^T x_i)^2 + \lambda ||w||_1",
                28,
                color(WHITE, a1),
            )
            formula(
                draw,
                (90, 472),
                r"\lambda = \frac{2\sigma^2}{b} \quad \text{（Tibshirani 1996 · Lasso）}",
                23,
                color(GOLD, a1),
            )

        # Right: Overlay Gaussian (dashed muted) vs Laplace (sharp peak at 0, coral)
        gbox = (706, 240, 1086, 502)
        draw.line((666, 206, 666, 540), fill=FAINT, width=1)
        draw_axis(draw, gbox, x_ticks=((0.0, "-3"), (0.5, "0"), (1.0, "+3")), y_label="先验密度对比", show_y=True)
        xs = np.linspace(-3.0, 3.0, 200)
        bx0, by0, bx1, by1 = gbox
        # Match variance = 1: Gaussian sigma=1, Laplace b=1/sqrt(2)
        ys_g = np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi)
        b_lap = 1.0 / math.sqrt(2.0)
        ys_l = np.exp(-np.abs(xs) / b_lap) / (2.0 * b_lap)
        y_max = float(ys_l.max()) * 1.38

        def _paint_cmp(d, m, s):
            pts_g = [m(bx0 + (xv + 3.0) / 6.0 * (bx1 - bx0), by1 - (yv / y_max) * (by1 - by0)) for xv, yv in zip(xs, ys_g)]
            pts_l = [m(bx0 + (xv + 3.0) / 6.0 * (bx1 - bx0), by1 - (yv / y_max) * (by1 - by0)) for xv, yv in zip(xs, ys_l)]
            poly_l = [m(bx0, by1)] + pts_l + [m(bx1, by1)]
            d.polygon(poly_l, fill=(*CORAL, 46))
            d.line(pts_g, fill=(*GOLD, 185), width=2 * s, joint="curve")
            d.line(pts_l, fill=(*CORAL, 248), width=3 * s, joint="curve")

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_cmp)
        label(draw, (bx1 - 6, by0 + 6), "拉普拉斯先验：零点尖峰、双尾更厚", 16, CORAL, "sans_bold", anchor="rt")
        label(draw, (bx1 - 6, by0 + 32), "同方差高斯先验：零点圆滑", 15, GOLD, anchor="rt")

    elif step == 2:
        # Step 2: Side-by-side 2D Geometry Duel: L2 Circle vs L1 Diamond (exact tangency!)
        a2 = progress(elapsed, 0.65)
        draw.line((578, 214, 578, 560), fill=FAINT, width=1)
        centers = [(330, 396, "L2 圆形约束", GOLD, False), (836, 396, "L1 菱形约束", CORAL, True)]
        sc = 60.0
        rad_m = 1.22
        # Same OLS center (0.76, 1.76) with tilt +26 deg: hits exact top corner (0, rad_m) on L1,
        # and hits smooth interior quadrant arc (w1>0, w2>0) on L2!
        ox_m, oy_m = 0.76, 1.76
        a0_m, b0_m = 1.05, 0.54
        alpha_m = math.radians(26)

        for cx, cy, title, col, is_l1 in centers:
            label(draw, (cx, 218), title, 23, col, "serif_heavy", anchor="mm")
            tw1, tw2, k_tan = _exact_tangent_on_constraint(ox_m, oy_m, a0_m, b0_m, alpha_m, rad_m, is_l1=is_l1)

            def _paint_duel(d, m, s, _cx=cx, _cy=cy, _col=col, _l1=is_l1, _tw1=tw1, _tw2=tw2, _kt=k_tan):
                d.line((*m(_cx - 152, _cy), *m(_cx + 168, _cy)), fill=(*FAINT, 240), width=2 * s)
                d.line((*m(_cx, _cy - 148), *m(_cx, _cy + 130)), fill=(*FAINT, 240), width=2 * s)
                rad = rad_m * sc
                if _l1:
                    dia = [m(_cx, _cy - rad), m(_cx + rad, _cy), m(_cx, _cy + rad), m(_cx - rad, _cy)]
                    d.polygon(dia, fill=(*_col, int(52 * a2)), outline=(*_col, int(248 * a2)), width=3 * s)
                else:
                    d.ellipse(
                        (*m(_cx - rad, _cy - rad), *m(_cx + rad, _cy + rad)),
                        fill=(*_col, int(44 * a2)),
                        outline=(*_col, int(245 * a2)),
                        width=3 * s,
                    )
                ca, sa = math.cos(alpha_m), math.sin(alpha_m)
                thetas = np.linspace(0, 2 * math.pi, 120)
                for frac_k in (0.38, 0.70, 1.00):
                    k_r = frac_k * _kt
                    pts = []
                    for th in thetas:
                        ex, ey = k_r * a0_m * math.cos(th), k_r * b0_m * math.sin(th)
                        w1_p = ox_m + ex * ca - ey * sa
                        w2_p = oy_m + ex * sa + ey * ca
                        pts.append(m(_cx + w1_p * sc, _cy - w2_p * sc))
                    d.line(pts, fill=(*BLUE, int((235 if frac_k >= 0.99 else 135) * a2)), width=2 * s, joint="curve")
                mo = m(_cx + ox_m * sc, _cy - oy_m * sc)
                d.ellipse((mo[0] - 5 * s, mo[1] - 5 * s, mo[0] + 5 * s, mo[1] + 5 * s), fill=(*BLUE, 255))
                mt = m(_cx + _tw1 * sc, _cy - _tw2 * sc)
                d.ellipse((mt[0] - 7.5 * s, mt[1] - 7.5 * s, mt[0] + 7.5 * s, mt[1] + 7.5 * s), fill=(*MINT, 255))

            aa_overlay(draw, (cx - 175, cy - 165, cx + 190, cy + 148), _paint_duel)
            formula(draw, (cx + 162, cy + 18), r"w_1", 16, MUTED, anchor="rt")
            formula(draw, (cx - 14, cy - 142), r"w_2", 16, MUTED, anchor="rt")
            note = "撞在坐标轴尖角 → w1 = 0（精确稀疏）" if is_l1 else "切点在象限内部 → w1, w2 均非零"
            label(draw, (cx, 560), note, 18, MINT if is_l1 else MUTED, "sans_bold", anchor="mm")

    else:
        # Step 3: Real 20-weight numerical simulation from sim_check.py (OLS vs Ridge vs Lasso)
        a3 = progress(elapsed, 0.70)
        w_true, w_ols, w_ridge, w_lasso = _sparse_reg_sim()
        err_ols = float(np.linalg.norm(w_ols - w_true))
        err_ridge = float(np.linalg.norm(w_ridge - w_true))
        err_lasso = float(np.linalg.norm(w_lasso - w_true))
        nz_lasso = int(np.sum(np.abs(w_lasso) > 1e-6))
        noise_zero = int(np.sum(np.abs(w_lasso[3:]) <= 1e-6))

        label(draw, (90, 206), "真实模拟（n = 25, p = 20）：前 3 个为真信号，后 17 个为纯噪声", 18, GOLD, "sans_bold")

        panels = [
            ("OLS 最小二乘", w_ols, BLUE, f"非零 20/20 · 误差 {err_ols:.3f}", 284),
            ("Ridge（L2 高斯先验）", w_ridge, GOLD, f"非零 20/20 · 误差 {err_ridge:.3f}", 388),
            ("Lasso（L1 拉普拉斯先验）", w_lasso, MINT, f"非零 {nz_lasso}/20（{noise_zero}/17 噪声归零）· 误差 {err_lasso:.3f}", 492),
        ]

        x0, x1 = 96, 1052
        bar_step = (x1 - x0) / 20.0
        for pname, ws, col, stat, base_y in panels:
            label(draw, (x0, base_y - 44), pname, 18, col, "sans_bold")
            label(draw, (x1, base_y - 44), stat, 17, col if pname.startswith("Lasso") else MUTED, "sans_bold", anchor="rt")
            mid_y = base_y + 8

            def _paint_bars(d, m, s, _ws=ws, _col=col, _my=mid_y):
                d.line((*m(x0, _my), *m(x1, _my)), fill=(*FAINT, 240), width=1 * s)
                # Subtle divider separating 3 true signals from 17 noise features
                sep_x = x0 + 3.0 * bar_step - 3
                draw_dashed_line(d, m(sep_x, _my - 34), m(sep_x, _my + 30), (*MUTED, 140), width=1 * s, dash=4 * s, gap=4 * s)
                for j, val in enumerate(_ws):
                    bx_l = x0 + j * bar_step + 7
                    bx_r = x0 + (j + 1) * bar_step - 9
                    h_px = ck.clamp(val / 2.6, -1.0, 1.0) * 34.0 * a3
                    is_sig = j < 3
                    if abs(val) <= 1e-6:
                        # Crisp zero dot on baseline
                        cx_b = 0.5 * (bx_l + bx_r)
                        pm = m(cx_b, _my)
                        r = 2.6 * s
                        d.ellipse((pm[0] - r, pm[1] - r, pm[0] + r, pm[1] + r), fill=(*MINT, 220))
                    else:
                        bcol = _col if is_sig else (CORAL if abs(val) > 0.25 else MUTED)
                        y_top = min(_my, _my - h_px)
                        y_bot = max(_my, _my - h_px)
                        d.rectangle((*m(bx_l, y_top), *m(bx_r, y_bot)), fill=(*bcol, 235))

            aa_overlay(draw, (x0 - 4, mid_y - 40, x1 + 4, mid_y + 38), _paint_bars)

        label(draw, (x0 + 1.5 * bar_step, 548), "3 个真信号", 16, WHITE, "sans_bold", anchor="mm")
        label(draw, (x0 + 11.5 * bar_step, 548), "17 个纯噪声特征（Lasso 把其中 15 个压成精确的 0）", 16, MINT, "sans_bold", anchor="mm")
