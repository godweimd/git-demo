"""Act 1 & Act 2 animated scenes for S1E06 (history through smooth interpolation)."""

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
    equations,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached real numerical simulations (100% reproducible, fast per-frame render)
# ---------------------------------------------------------------------------


def _true_fn(x):
    return np.sin(2.4 * x) + 0.30 * np.cos(4.2 * x)


@lru_cache(maxsize=1)
def _poly_dartboard_sim():
    """16 independent noisy training sets fit with degree 1, 3, and 10 polynomials."""
    rng = np.random.default_rng(1992)
    xs_grid = np.linspace(-0.94, 0.94, 220)
    y_true = _true_fn(xs_grid)
    x0 = -0.68
    y0_true = float(_true_fn(x0))

    n_draws = 16
    n_pts = 13
    x_sample = np.linspace(-0.96, 0.96, n_pts)
    results = {}
    for deg in (1, 3, 10):
        curves = []
        preds_x0 = []
        for _ in range(n_draws):
            y_obs = _true_fn(x_sample) + rng.normal(0.0, 0.24, size=n_pts)
            coef = np.polyfit(x_sample, y_obs, deg)
            val = np.polyval(coef, xs_grid)
            curves.append(np.clip(val, -2.75, 2.75))
            preds_x0.append(float(np.polyval(coef, x0)))
        results[deg] = (np.asarray(curves), np.asarray(preds_x0))
    return xs_grid, y_true, x0, y0_true, results


@lru_cache(maxsize=1)
def _svd_spectrum_sim():
    """Real SVD singular values of n=40 isotropic Gaussian design matrices across p."""
    rng = np.random.default_rng(2022)
    n = 40
    out = {}
    for p in (12, 36, 40, 120):
        X = rng.normal(0.0, 1.0, size=(n, p))
        s = np.linalg.svd(X, compute_uv=False)
        inv_sq_sum = float(np.sum(1.0 / (s * s)))
        out[p] = (s, inv_sq_sum)
    return n, out


@lru_cache(maxsize=1)
def _wishart_double_descent_sim():
    """Real Monte Carlo variance of min-norm Gaussian least squares (n=40, sigma=1, 400 runs)."""
    rng = np.random.default_rng(2020)
    n = 40
    ps_sim = [4, 8, 12, 16, 20, 24, 28, 32, 35, 45, 48, 52, 60, 70, 80, 95, 110, 130, 150]
    sim_pts = []
    for p in ps_sim:
        vals = []
        for _ in range(400):
            X = rng.normal(0.0, 1.0, size=(n, p))
            eps = rng.normal(0.0, 1.0, size=n)
            Xpinv = np.linalg.pinv(X)
            vals.append(float(np.sum((Xpinv @ eps) ** 2)))
        sim_pts.append((p, float(np.mean(vals))))
    return n, sim_pts


@lru_cache(maxsize=1)
def _relu_double_descent_sim():
    """Real 1-hidden-layer Random ReLU network (n=15) showing genuine double descent."""
    rng = np.random.default_rng(7)
    n = 15
    x_tr = np.linspace(-1.0, 1.0, n)
    y_tr = _true_fn(x_tr) + rng.normal(0.0, 0.16, size=n)
    x_te = np.linspace(-1.0, 1.0, 320)
    y_te = _true_fn(x_te)

    rng_f = np.random.default_rng(1403)
    p_max = 300
    w = rng_f.choice([-1.0, 1.0], size=p_max)
    b = rng_f.uniform(-1.1, 1.1, size=p_max)

    def design(x, p):
        return np.maximum(0.0, x[:, None] * w[:p][None, :] + b[:p][None, :]) / math.sqrt(p)

    featured = {}
    for p in (4, 8, 18, 250):
        Phi_tr = design(x_tr, p)
        Phi_te = design(x_te, p)
        beta = np.linalg.pinv(Phi_tr, rcond=1e-10) @ y_tr
        pred = Phi_te @ beta
        tr_mse = float(np.mean((Phi_tr @ beta - y_tr) ** 2))
        te_mse = float(np.mean((pred - y_te) ** 2))
        featured[p] = (pred, tr_mse, te_mse)

    # Full MSE curve across p from 2 to 250
    p_curve = [2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 20, 23, 27, 32, 40, 55, 80, 120, 170, 210, 250]
    mse_curve = []
    for p in p_curve:
        Phi_tr = design(x_tr, p)
        Phi_te = design(x_te, p)
        beta = np.linalg.pinv(Phi_tr, rcond=1e-10) @ y_tr
        mse_curve.append((p, float(np.mean((Phi_te @ beta - y_te) ** 2))))

    return x_tr, y_tr, x_te, y_te, featured, mse_curve


# ---------------------------------------------------------------------------
# Scene 1: history (1992 vs 2019)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "两条互相打架的误差曲线")
    subheading(draw, "经典统计学习信条  vs  现代过参数化发现")

    left_box = (96, 294, 560, 502)
    right_box = (668, 294, 1140, 502)

    # Left panel: 1992 Classical U-shaped curve
    a_left = progress(elapsed, 0.7) if step == 0 else 1.0
    label(draw, (96, 206), "1992 · Neural Computation", 23, color(GOLD, a_left), "math_bold")
    label(draw, (96, 234), "Geman, Bienenstock & Doursat（58 页）", 17, color(MUTED, a_left))

    draw_axis(
        draw,
        left_box,
        x_ticks=((0.12, "欠拟合"), (0.50, "甜点"), (0.88, "过拟合")),
        y_label="测试误差",
        show_y=True,
    )

    # Smooth U-curve + subtle Bias² and Var dashed components
    x0, y0, x1, y1 = left_box
    u_frac = progress(elapsed, 1.35) if step == 1 else (0.35 * progress(elapsed, 0.9) if step == 0 else 1.0)
    us = np.linspace(0.06, 0.94, 120)
    bias_pts = [(x0 + u * (x1 - x0), y1 - (y1 - y0) * (0.74 * math.exp(-4.2 * u) + 0.06)) for u in us]
    var_pts = [(x0 + u * (x1 - x0), y1 - (y1 - y0) * (0.04 + 0.70 * (u ** 3.1))) for u in us]
    tot_pts = [
        (x0 + u * (x1 - x0), y1 - (y1 - y0) * min(0.90, 0.74 * math.exp(-4.2 * u) + 0.04 + 0.70 * (u ** 3.1) + 0.08))
        for u in us
    ]
    n_show = max(2, int(len(tot_pts) * u_frac))

    def _paint_left(d, m, s):
        if step >= 1:
            for k in range(0, n_show - 3, 5):
                d.line((*m(*bias_pts[k]), *m(*bias_pts[k + 2])), fill=(*GOLD, 130), width=2 * s)
                d.line((*m(*var_pts[k]), *m(*var_pts[k + 2])), fill=(*CORAL, 130), width=2 * s)
        d.line([m(*pt) for pt in tot_pts[:n_show]], fill=(*BLUE, 255), width=3 * s, joint="curve")
        if step >= 2:
            best_i = int(np.argmax([py for _, py in tot_pts]))
            bx, by = m(*tot_pts[best_i])
            r = (6 + 1.5 * math.sin(t * 3.0)) * s
            d.ellipse((bx - r, by - r, bx + r, by + r), fill=(*GOLD, 255))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_left)

    if step >= 1:
        label(draw, (x0 + 86, y0 + 26), "偏差²", 17, GOLD)
        label(draw, (x1 - 88, y0 + 26), "方差", 17, CORAL)
    if step >= 2:
        label(draw, (328, 574), "教科书信条：参数必须少于样本", 20, GOLD, anchor="mm")

    # Center subtle divider
    draw.line((612, 208, 612, 582), fill=FAINT, width=1)

    # Right panel: 2019 PNAS Double Descent (smooth C1 Lorentzian peak, zero step artifact)
    if step >= 3:
        a_right = progress(elapsed, 0.7) if step == 3 else 1.0
        label(draw, (668, 206), "2019 · PNAS", 23, color(MINT, a_right), "math_bold")
        label(draw, (668, 234), "Belkin, Hsu, Ma & Mandal（双下降）", 17, color(MUTED, a_right))
        draw_axis(
            draw,
            right_box,
            x_ticks=((0.20, "欠参数"), (0.48, "p = n"), (0.85, "过参数化")),
            y_label="测试误差",
            show_y=True,
        )

        rx0, ry0, rx1, ry1 = right_box
        thresh_x = rx0 + 0.48 * (rx1 - rx0)
        dd_frac = progress(elapsed, 1.5) if step == 4 else (0.48 * progress(elapsed, 0.9) if step == 3 else 1.0)

        u_vals = np.linspace(0.05, 0.96, 200)
        dd_pts = []
        for u in u_vals:
            # Smooth C1 continuous double-descent profile: classical descent + sharp Lorentzian peak at 0.48 + deeper 2nd descent
            classical = 0.56 * math.exp(-10.5 * u)
            spike = 0.74 / (1.0 + ((u - 0.48) / 0.044) ** 2)
            floor = 0.17 - 0.08 * ck.smoothstep(0.48, 0.95, u)
            val = min(0.93, classical + spike + floor)
            dd_pts.append((rx0 + u * (rx1 - rx0), ry1 - (ry1 - ry0) * val))

        n_dd = max(2, int(len(dd_pts) * dd_frac))

        def _paint_right(d, m, s):
            draw_dashed_line(d, m(thresh_x, ry0 + 6), m(thresh_x, ry1), (*CORAL, 165), width=2 * s, dash=8 * s, gap=6 * s)
            split = next((i for i, (px, _) in enumerate(dd_pts) if px >= thresh_x), len(dd_pts))
            first_part = dd_pts[: min(n_dd, split + 1)]
            if len(first_part) >= 2:
                d.line([m(*pt) for pt in first_part], fill=(*BLUE, 255), width=3 * s, joint="curve")
            if n_dd > split:
                second_part = dd_pts[split:n_dd]
                if len(second_part) >= 2:
                    d.line([m(*pt) for pt in second_part], fill=(*MINT, 255), width=3 * s, joint="curve")
                tx, ty = m(*second_part[-1])
                r = (5.5 + 1.4 * math.sin(t * 3.2)) * s
                d.ellipse((tx - r, ty - r, tx + r, ty + r), fill=(*MINT, 255))

        aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_right)
        label(draw, (thresh_x + 12, ry0 + 12), "插值尖峰", 17, CORAL)

        if step >= 4:
            label(draw, (rx1 - 12, ry1 - 56), "第二次下降", 19, MINT, "sans_bold", anchor="rb")
        if step == 5:
            a5 = progress(elapsed, 0.55)
            label(draw, (904, 574), "推翻了偏差-方差，还是藏在同一等式？", 20, color(GOLD, a5), anchor="mm")


# ---------------------------------------------------------------------------
# Scene 2: dartboard (Bias vs Variance intuition)
# ---------------------------------------------------------------------------


def draw_dartboard(draw, step, elapsed, t):
    heading(draw, "误差的两种面孔：偏与晃")

    if step <= 1:
        subheading(draw, "固定测试点上的数据生成机制", "教学示意")
        a0 = progress(elapsed, 0.55) if step == 0 else 1.0
        formula(draw, (96, 278), r"y = f(x_0) + \varepsilon", 54, color(WHITE, a0))
        if step == 1:
            a1 = progress(elapsed, 0.55)
            formula(draw, (96, 392), r"\mathbb{E}[\varepsilon] = 0,\quad \text{Var}(\varepsilon) = \sigma^2", 42, color(WHITE, a1))
            label(draw, (96, 474), "新样本噪声 ε 与训练集 D 相互独立", 23, color(MUTED, a1))
        # Subtle generative schematic on the right
        box = (660, 236, 1130, 502)
        xs, y_true, x0, y0_true, _ = _poly_dartboard_sim()
        bx0, by0, bx1, by1 = box
        def to_xy(xv, yv):
            return (bx0 + (xv + 1.0) * 0.5 * (bx1 - bx0), by1 - (yv + 1.8) / 3.6 * (by1 - by0))
        pts = [to_xy(xv, yv) for xv, yv in zip(xs, y_true)]
        px0, py0 = to_xy(x0, y0_true)
        noise_dy = 0.36 * math.sin(t * 2.6)
        _, py_obs = to_xy(x0, y0_true + noise_dy)

        def _paint_gen(d, m, s):
            d.line([m(*pt) for pt in pts], fill=(*GOLD, 240), width=3 * s, joint="curve")
            if step == 1:
                d.line((*m(px0, py0), *m(px0, py_obs)), fill=(*CORAL, 230), width=3 * s)
                cx, cy = m(px0, py_obs)
                r = 6 * s
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*CORAL, 255))
            cx, cy = m(px0, py0)
            r = 6 * s
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*GOLD, 255))

        draw_axis(draw, box, x_ticks=((0.16, "测试点"), (0.5, "0")), show_y=True, y_label="y")
        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_gen)
        formula(draw, (px0 + 12, py0 - 12), r"f(x_0)", 21, GOLD)
        if step == 1:
            label(draw, (px0 + 14, py_obs), "ε", 22, CORAL, "math_it", anchor="lm")
        return

    # Steps 2..5: Real 16-draw polynomial fits + right bullseye spread at x0
    xs, y_true, x0, y0_true, results = _poly_dartboard_sim()
    if step in (2, 3):
        deg = 1
        tag = "1 次直线 · 16 批独立训练集"
        verdict = "高偏差 · 低方差（稳却打偏）"
        tone = GOLD
    elif step == 4:
        deg = 10
        tag = "10 次多项式 · 16 批独立训练集"
        verdict = "低偏差 · 高方差（平均准却乱晃）"
        tone = CORAL
    else:
        deg = 3
        tag = "3 次多项式 · 偏差与方差折中"
        verdict = "接下来用正交分解精确量化"
        tone = MINT

    subheading(draw, tag, "16 轮模拟 · 教学示意")

    # Left: function family plot
    lbox = (96, 276, 650, 520)
    lx0, ly0, lx1, ly1 = lbox
    label(draw, (96, 206), "金线：真实规律 f(x)    |    蓝线：16 次拟合及其平均", 18, MUTED)
    def to_xy(xv, yv):
        y_span = 5.9 if deg == 10 else 4.2
        return (lx0 + (xv + 1.0) * 0.5 * (lx1 - lx0), ly1 - (yv + y_span * 0.5) / y_span * (ly1 - ly0))

    curves, preds_x0 = results[deg]
    reveal_n = max(1, min(len(curves), int(len(curves) * progress(elapsed, 1.35)) + 1)) if step in (2, 4) else len(curves)
    mean_curve = np.mean(curves, axis=0)
    mean_x0 = float(np.mean(preds_x0))

    draw_axis(draw, lbox, x_ticks=((0.0, "−1"), (0.16, "测试点"), (0.5, "0"), (1.0, "+1")), y_label="预测曲线", show_y=True)
    x0_px = lx0 + (x0 + 1.0) * 0.5 * (lx1 - lx0)

    def _paint_curves(d, m, s):
        draw_dashed_line(d, m(x0_px, ly0 + 4), m(x0_px, ly1), (*FAINT, 220), width=2 * s, dash=6 * s, gap=5 * s)
        for c_idx in range(reveal_n):
            c_pts = [m(*to_xy(xv, yv)) for xv, yv in zip(xs, curves[c_idx])]
            d.line(c_pts, fill=(*BLUE, 62), width=2 * s, joint="curve")
        # Average prediction curve
        avg_pts = [m(*to_xy(xv, yv)) for xv, yv in zip(xs, mean_curve)]
        d.line(avg_pts, fill=(*BLUE, 255), width=3 * s, joint="curve")
        # True function in gold
        true_pts = [m(*to_xy(xv, yv)) for xv, yv in zip(xs, y_true)]
        d.line(true_pts, fill=(*GOLD, 255), width=3 * s, joint="curve")

    aa_overlay(draw, (lx0 - 6, ly0 - 6, lx1 + 6, ly1 + 6), _paint_curves)

    # Right: target / 1D-to-2D bullseye view at x0
    cx, cy = 888, 386
    R = 114

    def _paint_target(d, m, s):
        # Concentric target rings
        for frac in (1.0, 0.66, 0.33):
            rr = R * frac * s
            mx, my = m(cx, cy)
            d.ellipse((mx - rr, my - rr, mx + rr, my + rr), outline=(*FAINT, 200), width=2 * s)
        mx, my = m(cx, cy)
        # True center bullseye
        br = 6 * s
        d.ellipse((mx - br, my - br, mx + br, my + br), fill=(*GOLD, 255))

        # Place individual draws radially around the mean offset (deterministic angles)
        bias_dx = (mean_x0 - y0_true) * 175.0
        mean_cx, mean_cy = cx + ck.clamp(bias_dx, -82.0, 82.0), cy
        # Bias arrow from true center to average prediction
        if abs(mean_cx - cx) > 6:
            draw_arrow_hi(d, m(cx, cy), m(mean_cx, mean_cy), (*GOLD, 230), width=3 * s, head_len=11 * s)

        # Individual draw dots around mean_cx
        for idx in range(reveal_n):
            dev = (preds_x0[idx] - mean_x0) * (240.0 if deg == 10 else 115.0)
            ang = idx * 2.39996  # golden angle
            if deg == 10:
                r_dot = ck.clamp(abs(dev) + 22.0 + (idx % 4) * 13.0, 26.0, R - 14.0)
            else:
                r_dot = ck.clamp(abs(dev), 5.0, 24.0)
            dx = mean_cx + r_dot * math.cos(ang) * (1.0 if dev >= 0 else -1.0)
            dy = mean_cy + r_dot * math.sin(ang) * (0.92 if deg == 10 else 0.72)
            # Clamp inside outer ring
            dist = math.hypot(dx - cx, dy - cy)
            if dist > R - 8:
                dx = cx + (dx - cx) * (R - 8) / dist
                dy = cy + (dy - cy) * (R - 8) / dist
            px, py = m(dx, dy)
            dr = 5.0 * s
            dot_col = CORAL if deg == 10 else BLUE
            d.ellipse((px - dr, py - dr, px + dr, py + dr), fill=(*dot_col, 230))

        # Mean crosshair ring
        mmx, mmy = m(mean_cx, mean_cy)
        mr = 9 * s
        d.ellipse((mmx - mr, mmy - mr, mmx + mr, mmy + mr), outline=(*WHITE, 230), width=2 * s)

    aa_overlay(draw, (cx - R - 16, cy - R - 16, cx + R + 16, cy + R + 16), _paint_target)
    label(draw, (cx, cy - R - 42), "测试点处的预测落点", 20, WHITE, anchor="mm")
    label(draw, (cx, cy - R - 18), "金点：真值  |  白圈：平均预测", 15, MUTED, anchor="mm")
    label(draw, (cx, cy + R + 24), verdict, 20, tone, "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 3: decompose (Bias-Variance orthogonal decomposition)
# ---------------------------------------------------------------------------


def draw_decompose(draw, step, elapsed, t):
    heading(draw, "三行正交分解：误差从哪来？")
    # Clean symbol legend with Cambria Math symbols aligned to Chinese baseline
    label(draw, (86, 166), "固定测试点：真值", 19, MUTED)
    formula(draw, (248, 174), "f", 24, GOLD, color_map={})
    label(draw, (280, 166), "·  单次预测", 19, MUTED)
    formula(draw, (396, 174), r"\hat{f}", 24, BLUE, color_map={})
    label(draw, (432, 166), "·  跨训练集平均预测", 19, MUTED)
    formula(draw, (626, 174), r"\bar{f}", 25, WHITE, color_map={})

    # Left: clean step-by-step equations
    if step <= 2:
        entries = [
            r"\mathbb{E}[(y-\hat{f})^2] = \mathbb{E}[((y-f)+(f-\hat{f}))^2]",
            r"= \mathbb{E}[\varepsilon^2] + 2\mathbb{E}[\varepsilon]\mathbb{E}[f-\hat{f}] + \mathbb{E}[(f-\hat{f})^2]",
            r"= \sigma^2 + \mathbb{E}[(f-\hat{f})^2]",
        ]
        equations(draw, entries, step, x=88, y=268, spacing=98, size=32, elapsed=elapsed)
        if step >= 1:
            label(draw, (88, 558), "测试噪声独立且均值为 0，第一项交叉乘积精确归零", 21, BLUE)
    elif step <= 4:
        entries = [
            r"\mathbb{E}[(f-\hat{f})^2] = \mathbb{E}[((f-\bar{f})+(\bar{f}-\hat{f}))^2]",
            r"= (f-\bar{f})^2 + 2(f-\bar{f})\mathbb{E}[\bar{f}-\hat{f}] + \mathbb{E}[(\hat{f}-\bar{f})^2]",
        ]
        equations(draw, entries, step - 3, x=88, y=282, spacing=110, size=31, elapsed=elapsed)
        if step == 4:
            a4 = progress(elapsed, 0.5)
            formula(draw, (88, 494), r"\mathbb{E}[\bar{f}-\hat{f}] = \bar{f}-\bar{f} = 0", 36, color(GOLD, a4))
            label(draw, (88, 560), "常数提出来，平均预测与随机预测之差的期望再次为零", 20, color(MUTED, a4))
    else:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        # Draw each component sequentially so semantic colors AND exact centers align 100%
        fy = 286
        fsz = 35
        cur_x = 88.0
        no_cm = {}
        w0, _ = ck.measure_math_expr(draw, r"\mathbb{E}[(y-\hat{f})^2] = ", fsz)
        formula(draw, (cur_x, fy), r"\mathbb{E}[(y-\hat{f})^2] = ", fsz, color(WHITE, a5), color_map=no_cm)
        cur_x += w0

        t1 = r"(f-\bar{f})^2"
        w1, _ = ck.measure_math_expr(draw, t1, fsz)
        formula(draw, (cur_x, fy), t1, fsz, color(GOLD, a5), color_map=no_cm)
        c1 = cur_x + w1 * 0.5
        cur_x += w1

        w_p1, _ = ck.measure_math_expr(draw, " + ", fsz)
        formula(draw, (cur_x, fy), " + ", fsz, color(WHITE, a5), color_map=no_cm)
        cur_x += w_p1

        t2 = r"\mathbb{E}[(\hat{f}-\bar{f})^2]"
        w2, _ = ck.measure_math_expr(draw, t2, fsz)
        formula(draw, (cur_x, fy), t2, fsz, color(CORAL, a5), color_map=no_cm)
        c2 = cur_x + w2 * 0.5
        cur_x += w2

        w_p2, _ = ck.measure_math_expr(draw, " + ", fsz)
        formula(draw, (cur_x, fy), " + ", fsz, color(WHITE, a5), color_map=no_cm)
        cur_x += w_p2

        t3 = r"\sigma^2"
        w3, _ = ck.measure_math_expr(draw, t3, fsz)
        formula(draw, (cur_x, fy), t3, fsz, color(MUTED, a5), color_map=no_cm)
        c3 = cur_x + w3 * 0.5

        # Hairline vertical guide ticks + perfectly centered semantic labels
        for cx_t, txt_t, col_t in (
            (c1, "Bias²（偏差平方）", GOLD),
            (c2, "Var（方差）", CORAL),
            (c3, "不可约噪声", MUTED),
        ):
            draw.line((cx_t, fy + 26, cx_t, fy + 44), fill=color(col_t, 0.7 * a5), width=2)
            label(draw, (cx_t, fy + 52), txt_t, 19, color(col_t, a5), "sans_bold", anchor="mt")

        if step == 6:
            a6 = progress(elapsed, 0.55)
            label(draw, (88, 454), "这条恒等式不依赖任何模型假设，从未失效。", 24, color(WHITE, a6), "serif_heavy")
            label(draw, (88, 506), "双下降改写的，是方差 Var 如何随参数量 p 变化。", 23, color(MINT, a6))

    # Right: L² Orthogonal Pythagorean Triangle (shifted +34px right for wide margin)
    if step >= 2:
        a_geo = progress(elapsed, 0.7) if step == 2 else 1.0
        ox, oy = 876, 466
        bx, by = 1068, 466
        vx, vy = 1068, 316

        def _paint_tri(d, m, s):
            al = round(255 * a_geo)
            d.line((*m(bx - 16, by), *m(bx - 16, by - 16), *m(bx, by - 16)), fill=(*FAINT, al), width=2 * s)
            d.line((*m(ox, oy), *m(vx, vy)), fill=(*BLUE, al), width=3 * s)
            if step >= 4:
                d.line((*m(ox, oy), *m(bx, by)), fill=(*GOLD, al), width=4 * s)
                d.line((*m(bx, by), *m(vx, vy)), fill=(*CORAL, al), width=4 * s)
            else:
                draw_dashed_line(d, m(ox, oy), m(bx, by), (*FAINT, al), width=2 * s, dash=7 * s, gap=6 * s)
                draw_dashed_line(d, m(bx, by), m(vx, vy), (*FAINT, al), width=2 * s, dash=7 * s, gap=6 * s)
            for pt, tone in (((ox, oy), GOLD), ((bx, by), WHITE), ((vx, vy), CORAL)):
                px, py = m(*pt)
                r = 5.5 * s
                d.ellipse((px - r, py - r, px + r, py + r), fill=(*tone, al))

        aa_overlay(draw, (854, 290, 1126, 510), _paint_tri)
        label(draw, (986, 250), "L² 空间正交分解", 20, color(MUTED, a_geo), anchor="mm")
        if step >= 4:
            label(draw, (972, 488), "Bias", 21, GOLD, "math_bold", anchor="mt")
            formula(draw, (1080, 392), r"\sqrt{\text{Var}}", 23, CORAL, color_map={})
            label(draw, (944, 372), "模型误差", 18, BLUE, anchor="rb")


# ---------------------------------------------------------------------------
# Scene 4: linear_setup (p < n, p = n, p > n and Minimum-Norm solution)
# ---------------------------------------------------------------------------


def draw_linear_setup(draw, step, elapsed, t):
    heading(draw, "参数超过样本后，选了哪一个解？")
    subheading(draw, "线性回归  y = Xβ + ε  （n 条样本，p 个特征）")

    if step <= 2:
        # Three regimes side-by-side: fixed row height n=116, increasing column width p
        cols = [
            (116, "p < n", "欠参数化", 66, 116, BLUE, "唯一最小二乘解"),
            (474, "p = n", "插值阈值", 116, 116, CORAL, "方阵强行穿过噪声"),
            (842, "p > n", "过参数化", 184, 116, MINT, "无穷多零误差解"),
        ]
        active = step
        for idx, (cx_l, sym, title, mw, mh, tone, note) in enumerate(cols):
            if idx > active:
                continue
            a = progress(elapsed, 0.55) if idx == active else 1.0
            center_x = cx_l + 135
            label(draw, (center_x, 212), sym, 32, color(tone, a), "math_bold", anchor="mm")
            label(draw, (center_x, 248), title, 20, color(MUTED, a), anchor="mm")

            # Draw clean geometric matrix silhouette X (lowered so 'p' clears title by 38px+)
            mx0 = center_x - mw / 2
            my0 = 388 - mh / 2
            mx1 = center_x + mw / 2
            my1 = 388 + mh / 2
            draw.rectangle((mx0, my0, mx1, my1), fill=color(tone, 0.14 * a), outline=color(tone, 0.85 * a), width=2)
            label(draw, (center_x, 388), "X", 34, color(tone, a), "math_it", anchor="mm")
            label(draw, (mx0 - 12, 388), "n", 20, color(BLUE, a), "math_it", anchor="rm")
            label(draw, (center_x, my0 - 14), "p", 20, color(BLUE, a), "math_it", anchor="mb")
            label(draw, (center_x, 496), note, 20, color(WHITE if idx == active else MUTED, a), anchor="mm")

        if step == 1:
            formula(draw, (120, 562), r"\hat{\beta} = (X^{⊤}X)^{-1}X^{⊤}y", 34, color(BLUE, progress(elapsed)))
        elif step == 2:
            formula(draw, (455, 562), r"\hat{\beta} = X^{-1}y \quad (\text{零训练误差})", 32, color(CORAL, progress(elapsed)))
        return

    # Steps 3..5: 2D Parameter Space Geometry of Minimum-Norm Solution (p > n)
    ox, oy = 326, 420
    # Affine solution line: closest point to origin along normal (0.55, -0.835), distance d = 116 px
    nx_u, ny_u = 0.55, -0.835
    d_min = 116.0
    px_star = ox + d_min * nx_u
    py_star = oy + d_min * ny_u
    # Tangent vector (-ny_u, nx_u) = (0.835, 0.55)
    tx_u, ty_u = -ny_u, nx_u
    line_p0 = (px_star - 178 * tx_u, py_star - 178 * ty_u)
    line_p1 = (px_star + 178 * tx_u, py_star + 178 * ty_u)

    circle_grow = progress(elapsed, 1.3) if step == 5 else (0.55 * progress(elapsed, 0.9) if step == 4 else 0.0)

    def _paint_geom(d, m, s):
        # Axes (vertical axis extends 18px beyond outer circle bottom so full circle clears cleanly)
        d.line((*m(120, oy), *m(560, oy)), fill=(*FAINT, 220), width=2 * s)
        d.line((*m(ox, 214), *m(ox, 554)), fill=(*FAINT, 220), width=2 * s)
        # Expanding concentric L2 norm circles
        if step >= 4:
            for frac in (0.45, 0.72, 1.0):
                rr = d_min * frac * circle_grow * s
                if rr > 2:
                    mx, my = m(ox, oy)
                    alpha_c = 220 if frac == 1.0 and step == 5 else 95
                    c_col = MINT if frac == 1.0 and step == 5 else BLUE
                    d.ellipse((mx - rr, my - rr, mx + rr, my + rr), outline=(*c_col, alpha_c), width=2 * s)
        # Affine solution line X beta = y (infinite zero-error solutions)
        d.line((*m(*line_p0), *m(*line_p1)), fill=(*GOLD, 245), width=4 * s)
        # Gradient descent trajectory from origin to min-norm solution
        if step == 5:
            gx = ck.lerp(ox, px_star, circle_grow)
            gy = ck.lerp(oy, py_star, circle_grow)
            draw_arrow_hi(d, m(ox, oy), m(gx, gy), (*MINT, 255), width=3 * s, head_len=13 * s)
            # Perpendicular mark
            if circle_grow > 0.92:
                q1 = (px_star - 13 * nx_u, py_star - 13 * ny_u)
                q2 = (q1[0] + 13 * tx_u, q1[1] + 13 * ty_u)
                q3 = (px_star + 13 * tx_u, py_star + 13 * ty_u)
                d.line((*m(*q1), *m(*q2), *m(*q3)), fill=(*MINT, 210), width=2 * s)
            # Glowing star point
            sx, sy = m(px_star, py_star)
            r = (7 + 1.5 * math.sin(t * 3.0)) * s
            d.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(*MINT, 255))
        # Origin dot
        mx, my = m(ox, oy)
        d.ellipse((mx - 5 * s, my - 5 * s, mx + 5 * s, my + 5 * s), fill=(*WHITE, 230))

    aa_overlay(draw, (110, 206, 580, 568), _paint_geom)
    formula(draw, (544, oy + 20), r"\beta_1", 22, MUTED, anchor="rm")
    formula(draw, (ox - 12, 222), r"\beta_2", 22, MUTED, anchor="rm")
    label(draw, (368, 224), "Xβ = y（所有零误差解）", 19, GOLD, anchor="lt")
    if step == 5:
        label(draw, (px_star + 22, py_star - 30), "最小范数解", 20, MINT, "sans_bold", anchor="lb")

    # Right column formulas
    rx = 636
    label(draw, (rx, 232), "p > n · 欠定线性系统", 23, BLUE, "sans_bold")
    formula(draw, (rx, 304), r"\min_{\beta}\ ‖\beta‖_2^2 \quad \text{s.t.}\quad X\beta = y", 34, WHITE)
    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (rx, 384), "从 β = 0 出发的梯度下降：", 22, color(MUTED, a4))
        label(draw, (rx, 420), "每次更新都落在 X 的行空间内", 21, color(BLUE, a4))
    if step == 5:
        a5 = progress(elapsed, 0.55)
        formula(draw, (rx, 502), r"\hat{\beta} = X^{⊤}(XX^{⊤})^{-1}y = X^{+}y", 36, color(MINT, a5))


# ---------------------------------------------------------------------------
# Scene 5: singular (SVD singular-value collapse at p = n)
# ---------------------------------------------------------------------------


def draw_singular(draw, step, elapsed, t):
    heading(draw, "尖峰从哪来？奇异值在 p = n 处塌陷")

    if step <= 2:
        subheading(draw, "噪声经过矩阵伪逆之后的方差精确表达式")
        entries = [
            r"\hat{\beta} = X^{+}y = X^{+}X\beta + X^{+}\varepsilon",
            r"\text{Var} = \mathbb{E}[‖X^{+}\varepsilon‖_2^2] = \sigma^2\,\mathbb{E}[\text{Tr}((X^{+})^{⊤}X^{+})]",
            r"\text{Var} = \sigma^2\,\mathbb{E}\left[\sum_{k=1}^{\min(n,p)} \frac{1}{s_k^2}\right]",
        ]
        equations(draw, entries, step, x=94, y=268, spacing=108, size=38, elapsed=elapsed)
        if step == 2:
            a2 = progress(elapsed, 0.55)
            label(draw, (94, 566), "分母为矩阵 X 全部非零奇异值的平方；最小奇异值贴近 0 时，方差瞬间爆炸！", 21, color(CORAL, a2))
        return

    # Steps 3..5: Real NumPy SVD spectrum for n=40 at p=12, p=40, p=120
    n_val, svd_map = _svd_spectrum_sim()
    p_cur = (12, 40, 120)[step - 3]
    s_vals, inv_sq_sum = svd_map[p_cur]
    s_min = float(s_vals[-1])

    tone = BLUE if p_cur == 12 else (CORAL if p_cur == 40 else MINT)
    regime = "欠参数化 · 稳健" if p_cur == 12 else ("插值临界 · 最小奇异值塌陷！" if p_cur == 40 else "过参数化 · 高维重回正交！")
    subheading(draw, f"真实高斯矩阵 SVD 模拟 · 固定 n = {n_val}，p = {p_cur}（{regime}）", "NumPy 真实计算")

    # Compact formula reminder at top
    formula(draw, (92, 232), r"\text{Var} \propto \sum_{k=1}^{\min(n,p)} \frac{1}{s_k^2}", 34, WHITE)

    # Big live KPI on right (proper math typesetting, zero raw underscore)
    label(draw, (742, 206), f"p = {p_cur}", 38, tone, "math_bold")
    formula(draw, (932, 232), rf"s_{{\min}} = {s_min:.2f}", 32, CORAL if p_cur == 40 else tone, color_map={})

    # Singular value horizontal strip plot
    box = (96, 294, 1080, 424)
    bx0, by0, bx1, by1 = box
    s_axis_max = 18.0
    draw_axis(
        draw,
        box,
        x_ticks=tuple((v / s_axis_max, str(v)) for v in (0, 3, 6, 9, 12, 15, 18)),
        show_y=False,
    )
    label(draw, (bx1 - 36, by1 + 48), "奇异值大小", 18, MUTED, anchor="rt")
    formula(draw, (bx1 - 24, by1 + 59), r"s_k", 20, MUTED, color_map={})

    reveal = progress(elapsed, 0.8)
    dx1 = bx0 + (1.5 / s_axis_max) * (bx1 - bx0)
    min_px = bx0 + ck.clamp(s_min / s_axis_max, 0.0, 1.0) * (bx1 - bx0)
    # Dynamically clear the near-zero danger zone label with >= 28px horizontal margin
    label_x = max(min_px + 48.0, dx1 + 28.0)

    def _paint_svd(d, m, s):
        # Danger zone near 0
        d.rectangle((*m(bx0, by0 + 18), *m(dx1, by1)), fill=(*CORAL, 36))
        for idx, sv in enumerate(s_vals):
            px = bx0 + ck.clamp(sv / s_axis_max, 0.0, 1.0) * (bx1 - bx0)
            is_min = idx == len(s_vals) - 1
            col = CORAL if (is_min and p_cur == 40) else tone
            al = round(255 * reveal)
            h_stem = (48 if is_min else 28) * reveal
            d.line((*m(px, by1), *m(px, by1 - h_stem)), fill=(*col, al), width=(3 if is_min else 2) * s)
            mx, my = m(px, by1 - h_stem)
            r = (6.5 if is_min else 4.2) * s
            d.ellipse((mx - r, my - r, mx + r, my + r), fill=(*col, al))
        arr_col = CORAL if p_cur == 40 else tone
        draw_arrow_hi(
            d,
            m(label_x - 8.0, by0 + 18),
            m(min_px + 6.0, by1 - 56),
            (*arr_col, round(240 * reveal)),
            width=3 * s,
            head_len=11 * s,
        )

    aa_overlay(draw, (bx0 - 10, by0 - 10, bx1 + 20, by1 + 10), _paint_svd)
    label(draw, (bx0 + 2, by0 - 6), "近零塌陷区", 15, color(CORAL, 0.82))
    label(draw, (label_x, by0 + 6), "最小奇异值", 19, CORAL if p_cur == 40 else tone, "sans_bold")
    formula(draw, (label_x + 106, by0 + 18), rf"s_{{\min}} = {s_min:.2f}", 22, CORAL if p_cur == 40 else tone, color_map={})

    # Bottom noise amplification meter: sum(1/s_k^2)
    label(draw, (96, 506), "噪声放大倍数", 21, MUTED)
    formula(draw, (238, 518), r"\sum 1/s_k^2", 24, MUTED, color_map={})
    bar_x0, bar_x1, bar_y = 368, 900, 518
    draw.rectangle((bar_x0, bar_y - 10, bar_x1, bar_y + 10), fill=(22, 30, 44), outline=FAINT, width=1)
    frac_bar = ck.clamp(math.log1p(inv_sq_sum) / math.log1p(60.0), 0.04, 1.0) * reveal
    draw.rectangle((bar_x0, bar_y - 10, bar_x0 + (bar_x1 - bar_x0) * frac_bar, bar_y + 10), fill=tone)
    label(draw, (bar_x1 + 18, bar_y), f"{inv_sq_sum:.2f}", 28, tone, "math_bold", anchor="lm")

    # Highlight the currently active p regime in the bottom summary line
    regime_parts = [
        ("p = 12 稳健", BLUE if p_cur == 12 else MUTED, "sans_bold" if p_cur == 12 else "sans"),
        ("   |   ", FAINT, "sans"),
        ("p = 40 几乎共线，方差爆炸", CORAL if p_cur == 40 else MUTED, "sans_bold" if p_cur == 40 else "sans"),
        ("   |   ", FAINT, "sans"),
        ("p = 120 高维正交，方差回落", MINT if p_cur == 120 else MUTED, "sans_bold" if p_cur == 120 else "sans"),
    ]
    cx_r = 96.0
    for txt_r, col_r, fnt_r in regime_parts:
        label(draw, (cx_r, 566), txt_r, 18, col_r, fnt_r)
        cx_r += draw.textlength(txt_r, font=ck.get_font(fnt_r, 18))


# ---------------------------------------------------------------------------
# Scene 6: exact_formula (Finite-sample exact variance + 400 MC runs)
# ---------------------------------------------------------------------------


def draw_exact_formula(draw, step, elapsed, t):
    heading(draw, "有限样本精确公式：两条对称双曲线")
    subheading(draw, "独立标准高斯特征（每项独立服从标准正态），n = 40，σ = 1", "Belkin, Hsu & Xu 2020 · Hastie 等 2022")

    n_val, sim_pts = _wishart_double_descent_sim()

    # Left: Main exact curve + Monte Carlo scatter plot
    box = (98, 240, 690, 524)
    bx0, by0, bx1, by1 = box
    p_max = 160.0
    v_max = 12.0

    def to_xy(pv, vv):
        return (bx0 + (pv / p_max) * (bx1 - bx0), by1 - (min(vv, v_max) / v_max) * (by1 - by0))

    draw_axis(
        draw,
        box,
        x_ticks=((0.0, "0"), (40 / p_max, "n=40"), (80 / p_max, "80"), (120 / p_max, "120"), (1.0, "160")),
        y_ticks=((0.0, "0"), (0.25, "3"), (0.5, "6"), (0.75, "9"), (1.0, "12")),
        x_label="参数量 p",
        y_label="预测方差 / σ²",
        show_y=True,
    )

    p_under = np.linspace(1.0, n_val - 3.6, 100)
    pts_under = [to_xy(p, p / (n_val - p - 1.0)) for p in p_under]
    p_over = np.linspace(n_val + 4.3, p_max, 140)
    pts_over = [to_xy(p, n_val / (p - n_val - 1.0)) for p in p_over]

    a_under = progress(elapsed, 0.9) if step == 1 else (0.0 if step == 0 else 1.0)
    a_over = progress(elapsed, 0.9) if step == 2 else (0.0 if step < 2 else 1.0)
    a_mc = progress(elapsed, 1.0) if step == 3 else (0.0 if step < 3 else 1.0)

    def _paint_plot(d, m, s):
        # Vertical asymptote at p = n
        ax = bx0 + (n_val / p_max) * (bx1 - bx0)
        draw_dashed_line(d, m(ax, by0), m(ax, by1), (*CORAL, 165), width=2 * s, dash=8 * s, gap=6 * s)
        # Underparameterized branch
        if a_under > 0.01:
            nu = max(2, int(len(pts_under) * a_under))
            d.line([m(*pt) for pt in pts_under[:nu]], fill=(*BLUE, 255), width=3 * s, joint="curve")
        # Overparameterized branch
        if a_over > 0.01:
            no = max(2, int(len(pts_over) * a_over))
            d.line([m(*pt) for pt in pts_over[:no]], fill=(*MINT, 255), width=3 * s, joint="curve")
        # Monte Carlo simulation dots
        if a_mc > 0.01:
            n_pts = max(1, int(len(sim_pts) * a_mc))
            for pv, vv in sim_pts[:n_pts]:
                if vv <= v_max:
                    px, py = m(*to_xy(pv, vv))
                    r = 4.6 * s
                    d.ellipse((px - r, py - r, px + r, py + r), fill=(*GOLD, 240))

    aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_plot)
    if step >= 3:
        label(draw, (bx1 - 12, by0 + 14), "金点：400 轮蒙特卡洛模拟", 18, GOLD, anchor="rt")

    # Right column: Exact formulas
    rx = 740
    if step == 0:
        label(draw, (rx, 258), "逆威沙特矩阵迹精确期望", 23, GOLD, "sans_bold")
        label(draw, (rx, 304), "无需取 n → ∞ 渐近极限", 21, MUTED)
        formula(draw, (rx, 392), r"\text{Var} = \sigma^2\,\mathbb{E}[\text{Tr}((X^{⊤}X)^{-1})]", 30, WHITE)
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (rx, 244), "欠参数化（p ≤ n − 2）", 21, color(BLUE, a1), "sans_bold")
        formula(draw, (rx, 306), r"\text{Var} = \sigma^2 \frac{p}{n - p - 1}", 38, color(WHITE, a1))
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (rx, 384), "过参数化（p ≥ n + 2）", 21, color(MINT, a2), "sans_bold")
        formula(draw, (rx, 446), r"\text{Var} = \sigma^2 \frac{n}{p - n - 1}", 38, color(WHITE, a2))
    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (rx, 516), "高维比 γ = p/n ：对称双曲线", 20, color(GOLD, a3))
        formula(draw, (rx, 568), r"\frac{\gamma}{1-\gamma}\ \Leftrightarrow\ \frac{1}{\gamma-1}", 30, color(GOLD, a3))


# ---------------------------------------------------------------------------
# Scene 7: smooth_interp (Real 15-point Random ReLU Double Descent!)
# ---------------------------------------------------------------------------


def draw_smooth_interp(draw, step, elapsed, t):
    heading(draw, "多出的参数，为什么反而磨平了曲线？")
    x_tr, y_tr, x_te, y_te, featured, mse_curve = _relu_double_descent_sim()

    if step == 0:
        p_show = 4
        tag = "15 个带噪样本 · 单层随机 ReLU · 最小范数权重"
    elif step == 1:
        p_show = 8 if elapsed > 2.2 else 4
        tag = f"经典区间 · p = {p_show} 个神经元"
    elif step == 2:
        p_show = 18
        tag = "插值尖峰附近 · p = 18（剧烈震荡！）"
    else:
        p_show = 250
        tag = "深度过参数化 · p = 250（零训练误差 + 光滑插值！）"

    subheading(draw, tag, "真实数值模拟")

    pred, tr_mse, te_mse = featured[p_show]
    tone = BLUE if p_show == 4 else (GOLD if p_show == 8 else (CORAL if p_show == 18 else MINT))

    # Left: 1D function fit plot (top lowered to y=276 so legend & y_label have 38px air)
    lbox = (96, 276, 650, 514)
    lx0, ly0, lx1, ly1 = lbox
    ymin, ymax = -2.2, 2.2
    if p_show == 18:
        ymin, ymax = -6.8, 6.2
    label(draw, (96, 206), "金虚线：真实函数    |    白点：15 个带噪样本", 18, MUTED)

    def to_lxy(xv, yv):
        # Leave >= 8px vertical clearance above x-axis when extreme spikes clip
        yv_c = ck.clamp(float(yv), ymin + 0.35, ymax - 0.15)
        return (lx0 + (xv + 1.0) * 0.5 * (lx1 - lx0), ly1 - (yv_c - ymin) / (ymax - ymin) * (ly1 - ly0))

    draw_axis(draw, lbox, x_ticks=((0.0, "−1"), (0.5, "0"), (1.0, "+1")), y_label="拟合曲线", show_y=True)
    draw_frac = progress(elapsed, 0.9) if step in (0, 2, 3) else 1.0

    def _paint_fit(d, m, s):
        # True signal dashed gold
        t_pts = [to_lxy(xv, yv) for xv, yv in zip(x_te, y_te)]
        for k in range(0, len(t_pts) - 3, 5):
            d.line((*m(*t_pts[k]), *m(*t_pts[k + 2])), fill=(*GOLD, 185), width=2 * s)
        # Fitted ReLU curve
        f_pts = [to_lxy(xv, yv) for xv, yv in zip(x_te, pred)]
        nf = max(2, int(len(f_pts) * draw_frac))
        d.line([m(*pt) for pt in f_pts[:nf]], fill=(*tone, 255), width=3 * s, joint="curve")
        # 15 noisy training points
        for xv, yv in zip(x_tr, y_tr):
            px, py = m(*to_lxy(xv, yv))
            r = 5.2 * s
            d.ellipse((px - r, py - r, px + r, py + r), fill=(*WHITE, 245), outline=(*INK, 255), width=1 * s)

    aa_overlay(draw, (lx0 - 8, ly0 - 8, lx1 + 8, ly1 + 8), _paint_fit)

    # Metrics strip below left plot (use sans_bold so Chinese + numbers have 0 tofu!)
    label(draw, (96, 564), f"神经元 p = {p_show}", 21, tone, "sans_bold")
    label(draw, (280, 564), f"训练 MSE = {tr_mse:.4f}", 20, WHITE, "sans")
    label(draw, (504, 564), f"测试 MSE = {te_mse:.4f}", 21, CORAL if p_show == 18 else tone, "sans_bold")

    # Right: Real Double Descent Test MSE curve (narrowed right edge to 1068 -> >55px clear of Little Sigma!)
    rbox = (722, 276, 1068, 476)
    rx0, ry0, rx1, ry1 = rbox

    def map_p(pv):
        return rx0 + (math.log(pv) - math.log(2.0)) / (math.log(260.0) - math.log(2.0)) * (rx1 - rx0)

    def map_mse(mv):
        lm = ck.clamp(math.log10(max(0.006, mv)), math.log10(0.006), math.log10(5.5))
        frac = (lm - math.log10(0.006)) / (math.log10(5.5) - math.log10(0.006))
        return ry1 - frac * (ry1 - ry0)

    def _log_frac(mv):
        return (math.log10(mv) - math.log10(0.006)) / (math.log10(5.5) - math.log10(0.006))

    draw_axis(
        draw,
        rbox,
        x_ticks=(
            ((math.log(4) - math.log(2)) / (math.log(260) - math.log(2)), "4"),
            ((math.log(15) - math.log(2)) / (math.log(260) - math.log(2)), "n=15"),
            ((math.log(60) - math.log(2)) / (math.log(260) - math.log(2)), "60"),
            ((math.log(250) - math.log(2)) / (math.log(260) - math.log(2)), "250"),
        ),
        y_ticks=(
            (_log_frac(0.01), "0.01"),
            (_log_frac(0.1), "0.1"),
            (_log_frac(1.0), "1.0"),
        ),
        y_label="真实测试 MSE（对数）",
        show_y=True,
    )
    label(draw, ((rx0 + rx1) * 0.5, ry1 + 42), "神经元数 p（对数刻度）", 17, MUTED, anchor="mt")

    visible_pts = [(map_p(pv), map_mse(mv)) for pv, mv in mse_curve if pv <= p_show]

    def _paint_dd(d, m, s):
        tx = map_p(15.0)
        draw_dashed_line(d, m(tx, ry0 + 4), m(tx, ry1), (*CORAL, 155), width=2 * s, dash=6 * s, gap=5 * s)
        if step >= 4:
            classical_min = min(mv for pv, mv in mse_curve if pv < 15)
            by = map_mse(classical_min)
            draw_dashed_line(d, m(rx0, by), m(rx1, by), (*GOLD, 140), width=1 * s, dash=5 * s, gap=5 * s)
        if len(visible_pts) >= 2:
            d.line([m(*pt) for pt in visible_pts], fill=(*BLUE, 240), width=3 * s, joint="curve")
        cx, cy = m(map_p(p_show), map_mse(te_mse))
        r = (7.0 + 1.5 * math.sin(t * 3.5)) * s
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*tone, 255))

    aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_dd)
    if step >= 4:
        label(draw, (rx1 - 4, ry0 + 66), "低于经典谷底", 18, MINT, "sans_bold", anchor="rt")
        label(draw, (rx1 - 4, ry0 + 90), f"{featured[250][2]:.4f} < {featured[8][2]:.4f}", 17, MINT, "math_bold", anchor="rt")
    if step == 5:
        label(draw, (722, 564), "最小范数把多余自由度变成平滑样条", 19, GOLD)
