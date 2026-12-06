"""Act 1 & Act 2 animated scenes for S2E02 (history through multi-parameter KL geometry)."""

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
def _puzzle_hist_sim():
    """Real n=50 Monte Carlo distributions for Gaussian mean vs Cauchy mean & median."""
    rng = np.random.default_rng(20261205)
    n, reps = 50, 20_000
    g_raw = rng.normal(0.0, 1.0, size=(reps, n))
    g_means = g_raw.mean(axis=1)

    c_raw = rng.standard_cauchy(size=(reps, n))
    c_means = c_raw.mean(axis=1)
    c_meds = np.median(c_raw, axis=1)

    edges = np.linspace(-3.0, 3.0, 91)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def _smooth_density(vals):
        clipped = vals[(vals >= -3.0) & (vals <= 3.0)]
        hist, _ = np.histogram(clipped, bins=edges, density=False)
        dens = hist / (len(vals) * (edges[1] - edges[0]))
        kernel = np.array([0.15, 0.22, 0.26, 0.22, 0.15])
        return np.convolve(dens, kernel, mode="same")

    g_sample = g_raw[0]
    c_sample = np.clip(c_raw[0], -2.95, 2.95)
    return (
        centers,
        _smooth_density(g_means),
        _smooth_density(c_means),
        _smooth_density(c_meds),
        g_sample,
        c_sample,
    )


@lru_cache(maxsize=1)
def _score_cloud_sim():
    """200 real N(0, 1) draws and their score values s(0; x_i) = x_i."""
    rng = np.random.default_rng(1925)
    return rng.normal(0.0, 1.0, size=200)


# ---------------------------------------------------------------------------
# Scene 1: history (1925 Fisher -> 1945 Rao -> 1946 Cramér)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "三个人，一个误差的底线")
    subheading(draw, "从“信息如何量化”到无偏估计的方差底线", "第一幕 · 历史谜题")

    line_y = 454
    xs = [258, 606, 954]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 1:
        p1 = progress(elapsed, 0.75) if step == 1 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=MINT, width=3)
    if step >= 2:
        p2 = progress(elapsed, 0.75) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=MINT, width=3)

    people = [
        ("fisher", "1925", "罗纳德·费雪", "《统计估计理论》", "首次量化数据“信息量”", GOLD),
        ("rao", "1945", "C. R. 拉奥", "加尔各答 · 10 页论文", "证明无偏估计方差下界", MINT),
        ("cramer", "1946", "哈拉尔德·克拉默", "《统计数学方法》", "独立推导同一下界", BLUE),
    ]

    for idx, (key, year, name, work, desc, accent) in enumerate(people):
        if idx > step:
            continue
        a = progress(elapsed, 0.65) if idx == step else 1.0
        cx = xs[idx]
        is_active = (idx == step) or (step == 3)

        paste_portrait(
            draw,
            key,
            cx,
            310,
            width=168,
            height=196,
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

        label(draw, (cx, 424), year, 24, color(accent, a), "math_bold", anchor="mm")
        label(draw, (cx, 486), name, 24, color(WHITE, a), "serif_heavy", anchor="mm")
        label(draw, (cx, 517), work, 17, color(MUTED, a), "sans", anchor="mm")
        label(draw, (cx, 542), desc, 18, color(accent if is_active else MUTED, a), "sans", anchor="mm")

    if step == 2:
        a2 = progress(elapsed, 0.7)
        label(
            draw,
            (580, 588),
            "注：Fréchet (1943) 与 Darmois (1945) 亦曾独立得到相关下界",
            17,
            color(MUTED, a2),
            anchor="mm",
        )
    elif step == 3:
        a3 = progress(elapsed, 0.55)
        label(
            draw,
            (580, 588),
            "Cramér–Rao 下界：今天从头把它推出来",
            24,
            color(GOLD, a3),
            "serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 2: puzzle (Gaussian mean vs Cauchy mean / median)
# ---------------------------------------------------------------------------


def draw_puzzle(draw, step, elapsed, t):
    heading(draw, "同一批数据，两把尺")
    subheading(draw, "每次抽 n = 50 个样本估计中心位置 θ（20,000 轮蒙特卡洛）", "实测模拟")

    centers, g_dens, c_mean_dens, c_med_dens, g_sample, c_sample = _puzzle_hist_sim()

    lbox = (96, 304, 536, 518)
    rbox = (618, 304, 1054, 518)

    draw.line((578, 214, 578, 535), fill=FAINT, width=1)

    # Left panel: Gaussian N(0, 1)
    a_l = progress(elapsed, 0.6) if step == 0 else 1.0
    label(draw, (96, 208), "高斯分布  N(θ, 1)", 24, color(BLUE, a_l), "sans_bold")
    label(draw, (96, 238), "50 样本均值的抽样分布（灰点：单次 50 样本）", 16, color(MUTED, a_l))

    draw_axis(
        draw,
        lbox,
        x_ticks=((0.0, "−3"), (0.25, "−1.5"), (0.5, "θ=0"), (0.75, "+1.5"), (1.0, "+3")),
        y_label="密度",
        show_y=True,
    )

    lx0, ly0, lx1, ly1 = lbox
    g_max = float(np.max(g_dens)) * 1.24
    g_frac = progress(elapsed, 0.95) if step == 1 else (0.15 if step == 0 else 1.0)

    def _to_l(xv, yv):
        return (lx0 + (xv + 3.0) / 6.0 * (lx1 - lx0), ly1 - min(1.0, yv / g_max) * (ly1 - ly0))

    def _paint_left(d, m, s):
        zx = lx0 + 0.5 * (lx1 - lx0)
        draw_dashed_line(d, m(zx, ly0 + 26), m(zx, ly1), (*GOLD, 170), width=2 * s, dash=7 * s, gap=5 * s)
        for idx, sv in enumerate(g_sample):
            if -2.95 <= sv <= 2.95:
                px, py = m(lx0 + (sv + 3.0) / 6.0 * (lx1 - lx0), ly0 + 8 + (idx % 3) * 4)
                r = 2.3 * s
                d.ellipse((px - r, py - r, px + r, py + r), fill=(*MUTED, 115))
        if step >= 1:
            pts = [m(*_to_l(xv, yv * g_frac)) for xv, yv in zip(centers, g_dens)]
            d.polygon([m(lx0, ly1)] + pts + [m(lx1, ly1)], fill=(*BLUE, 55))
            d.line(pts, fill=(*BLUE, 255), width=3 * s, joint="curve")

    aa_overlay(draw, (lx0 - 8, ly0 - 8, lx1 + 8, ly1 + 8), _paint_left)
    if step >= 1:
        label(draw, (lx0 + 16, ly0 + 40), "样本均值：又窄又稳", 18, BLUE, "sans_bold")
        formula(draw, (lx0 + 16, ly0 + 102), r"\sigma_{\bar{x}} = \frac{1}{\sqrt{50}} \approx 0.14", 19, MUTED)

    # Right panel: Cauchy(0, 1)
    if step >= 2:
        a_r = progress(elapsed, 0.65) if step == 2 else 1.0
        label(draw, (618, 208), "柯西分布  Cauchy(θ, 1)", 24, color(CORAL, a_r), "sans_bold")
        label(draw, (618, 238), "样本均值（红） vs  样本中位数（绿）", 16, color(MUTED, a_r))

        draw_axis(
            draw,
            rbox,
            x_ticks=((0.0, "−3"), (0.25, "−1.5"), (0.5, "θ=0"), (0.75, "+1.5"), (1.0, "+3")),
            y_label="密度",
            show_y=True,
        )

        rx0, ry0, rx1, ry1 = rbox
        c_max = float(np.max(c_med_dens)) * 1.15
        c_frac = progress(elapsed, 1.15) if step == 2 else 1.0

        def _to_r(xv, yv):
            return (rx0 + (xv + 3.0) / 6.0 * (rx1 - rx0), ry1 - min(1.0, yv / c_max) * (ry1 - ry0))

        def _paint_right(d, m, s):
            zx = rx0 + 0.5 * (rx1 - rx0)
            draw_dashed_line(d, m(zx, ry0 + 6), m(zx, ry1), (*GOLD, 170), width=2 * s, dash=7 * s, gap=5 * s)
            pts_mean = [m(*_to_r(xv, yv * c_frac)) for xv, yv in zip(centers, c_mean_dens)]
            d.polygon([m(rx0, ry1)] + pts_mean + [m(rx1, ry1)], fill=(*CORAL, 55))
            d.line(pts_mean, fill=(*CORAL, 245), width=3 * s, joint="curve")
            med_grow = ck.smoothstep(0.25, 1.0, c_frac) if step == 2 else 1.0
            pts_med = [m(*_to_r(xv, yv * med_grow)) for xv, yv in zip(centers, c_med_dens)]
            d.polygon([m(rx0, ry1)] + pts_med + [m(rx1, ry1)], fill=(*MINT, 60))
            d.line(pts_med, fill=(*MINT, 255), width=3 * s, joint="curve")

        aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_right)
        label(draw, (rx1 - 12, ry0 + 28), "中位数  IQR ≈ 0.30", 17, MINT, "sans_bold", anchor="rt")
        label(draw, (rx1 - 12, ry0 + 54), "样本均值  IQR ≈ 2.01", 17, CORAL, "sans_bold", anchor="rt")
        label(draw, (rx1 - 12, ry0 + 78), "（与单个观测一样散）", 15, MUTED, anchor="rt")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(
            draw,
            (580, 582),
            "中位数已经是最好的吗？有没有不靠试错就能算出的理论天花板？",
            22,
            color(GOLD, a3),
            "serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 3: score (Score function & E[s] = 0)
# ---------------------------------------------------------------------------


def draw_score(draw, step, elapsed, t):
    heading(draw, "得分函数：平均值恒为零")
    subheading(draw, "数据在参数真值处的“推力”与期望归零证明", "第二幕 · 严密推导")

    a0 = progress(elapsed, 0.5) if step == 0 else 1.0
    formula(
        draw,
        (90, 248),
        r"s(\theta; x) = \frac{\partial}{\partial \theta}\log p_\theta(x) = \frac{\partial_\theta p_\theta(x)}{p_\theta(x)}",
        31,
        color(WHITE if step == 0 else MUTED, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        formula(
            draw,
            (90, 328),
            r"\mathbb{E}_\theta[s(\theta; X)] = 0",
            36,
            color(GOLD if step == 1 else WHITE, a1),
        )

    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        col2 = color(WHITE if step == 2 else MUTED, a2)
        formula(
            draw,
            (90, 404),
            r"\mathbb{E}_\theta[s] = \int \frac{\partial_\theta p_\theta}{p_\theta}\, p_\theta \, dx = \int \partial_\theta p_\theta \, dx",
            26,
            col2,
        )
        formula(
            draw,
            (136, 474),
            r"= \partial_\theta \int p_\theta(x)\, dx = \partial_\theta (1) = 0",
            28,
            color(MINT if step == 2 else MUTED, a2),
        )
        label(draw, (90, 520), "条件：积分与求导可互换（支撑集不随 θ 变化）", 17, color(MUTED, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (90, 566), "平均推力归零  →  真正决定信息量的是得分的方差：", 20, color(WHITE, a3))
        formula(draw, (568, 576), r"\text{Var}_\theta(s)", 28, color(MINT, a3))

    # Right-Top: log-likelihood curve & tangent slope s(theta; x)
    tbox = (696, 224, 1044, 340)
    tx0, ty0, tx1, ty1 = tbox
    draw_axis(draw, tbox, x_ticks=((0.5, "真值 θ"),), show_y=True, y_label="log p")

    xs_th = np.linspace(-2.2, 2.2, 120)
    x_obs = 0.85
    ll = -0.5 * (x_obs - xs_th) ** 2
    ll_min, ll_max = -4.6, 0.35

    def _to_t(th, v):
        return (tx0 + (th + 2.2) / 4.4 * (tx1 - tx0), ty1 - (v - ll_min) / (ll_max - ll_min) * (ty1 - ty0))

    th_probe = 0.28 * math.sin(t * 1.4) if step == 0 else 0.0
    v_probe = -0.5 * (x_obs - th_probe) ** 2
    slope = x_obs - th_probe

    def _paint_tangent(d, m, s):
        pts = [m(*_to_t(th, v)) for th, v in zip(xs_th, ll)]
        d.line(pts, fill=(*BLUE, 235), width=3 * s, joint="curve")
        dt = 0.85
        p0 = m(*_to_t(th_probe - dt, v_probe - slope * dt))
        p1 = m(*_to_t(th_probe + dt, v_probe + slope * dt))
        d.line((*p0, *p1), fill=(*MINT, 255), width=3 * s)
        cx, cy = m(*_to_t(th_probe, v_probe))
        r = 5.5 * s
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*GOLD, 255))

    aa_overlay(draw, (tx0 - 8, ty0 - 8, tx1 + 8, ty1 + 8), _paint_tangent)
    label(draw, (tx1, ty0 - 12), "切线斜率 = 得分 s", 17, MINT, "sans_bold", anchor="rb")

    # Right-Bottom: 200 real sample scores oscillating symmetrically around 0
    cbox = (696, 418, 1044, 538)
    cx0, cy0, cx1, cy1 = cbox
    draw_axis(draw, cbox, x_ticks=((0.0, "1"), (0.5, "样本序号"), (1.0, "200")), y_label="得分值 s", show_y=True)

    scores = _score_cloud_sim()
    n_show = int(len(scores) * (progress(elapsed, 0.9) if step == 1 else 1.0)) if step >= 1 else 40
    mid_y = 0.5 * (cy0 + cy1)

    def _paint_cloud(d, m, s):
        draw_dashed_line(d, m(cx0, mid_y), m(cx1, mid_y), (*GOLD, 215), width=2 * s, dash=8 * s, gap=6 * s)
        for i in range(n_show):
            px = cx0 + (i / max(1, len(scores) - 1)) * (cx1 - cx0)
            sv = ck.clamp(float(scores[i]), -2.8, 2.8)
            py = mid_y - (sv / 3.0) * (cy1 - cy0) * 0.46
            mx, my = m(px, py)
            r = 2.8 * s
            col = MINT if sv >= 0 else CORAL
            d.ellipse((mx - r, my - r, mx + r, my + r), fill=(*col, 210))

    aa_overlay(draw, (cx0 - 6, cy0 - 6, cx1 + 6, cy1 + 6), _paint_cloud)
    label(draw, (cx1 - 6, cy0 + 8), "200 样本平均推力 ≈ 0", 16, GOLD, anchor="rt")


# ---------------------------------------------------------------------------
# Scene 4: fisher_info (Var(s) = -E[d^2 log p] + 3 examples)
# ---------------------------------------------------------------------------


def draw_fisher_info(draw, step, elapsed, t):
    heading(draw, "Fisher 信息：方差等于曲率")

    if step <= 2:
        subheading(draw, "得分方差 = 负对数似然的期望二阶导", "曲率越大，信息越多")
        a0 = progress(elapsed, 0.5) if step == 0 else 1.0
        formula(
            draw,
            (90, 250),
            r"I(\theta) = \text{Var}_\theta(s) = \mathbb{E}_\theta[s(\theta; X)^2]",
            34,
            color(MINT if step == 0 else MUTED, a0),
        )
        if step >= 1:
            a1 = progress(elapsed, 0.6) if step == 1 else 1.0
            label(draw, (90, 314), "对  E[s] = 0  两边再求一次导：", 19, color(MUTED, a1))
            formula(
                draw,
                (90, 366),
                r"0 = \mathbb{E}_\theta[\partial_\theta s] + \mathbb{E}_\theta[s^2]",
                32,
                color(WHITE if step == 1 else MUTED, a1),
            )
            formula(
                draw,
                (90, 444),
                r"I(\theta) = -\,\mathbb{E}_\theta[\partial_\theta^2 \log p_\theta(X)]",
                36,
                color(MINT if step >= 1 else WHITE, a1),
            )
        if step >= 2:
            a2 = progress(elapsed, 0.55)
            label(draw, (90, 520), "二阶导数衡量峰顶的尖锐程度（曲率）：", 21, color(GOLD, a2))
            label(draw, (90, 554), "峰越尖，相邻参数越容易被数据区分开", 20, color(WHITE, a2))

        box = (682, 272, 1036, 508)
        bx0, by0, bx1, by1 = box
        label(draw, (682, 206), "绿尖峰：大曲率 → 大 I(θ)", 16, MINT, "sans_bold")
        label(draw, (878, 206), "红平峰：小曲率 → 小 I(θ)", 16, CORAL, "sans_bold")
        draw_axis(
            draw,
            box,
            x_ticks=((0.5, "真值 θ"), (0.68, "θ + Δ")),
            y_label="平均对数似然",
            show_y=True,
        )
        xs = np.linspace(-2.0, 2.0, 160)
        y_sharp = -0.5 * (xs / 0.62) ** 2
        y_flat = -0.5 * (xs / 1.55) ** 2
        y_min, y_max = -3.8, 0.35

        def _to_xy(xv, yv):
            return (
                bx0 + (xv + 2.0) / 4.0 * (bx1 - bx0),
                by1 - ck.clamp((yv - y_min) / (y_max - y_min), 0.0, 1.0) * (by1 - by0),
            )

        frac = progress(elapsed, 0.9) if step == 2 else 1.0

        def _paint_curv(d, m, s):
            zx = bx0 + 0.5 * (bx1 - bx0)
            dx_px = bx0 + 0.68 * (bx1 - bx0)
            draw_dashed_line(d, m(zx, by0 + 10), m(zx, by1), (*GOLD, 175), width=2 * s, dash=7 * s, gap=5 * s)
            if step >= 2:
                draw_dashed_line(d, m(dx_px, by0 + 10), m(dx_px, by1), (*FAINT, 210), width=2 * s, dash=5 * s, gap=5 * s)
            pts_flat = [m(*_to_xy(xv, yv)) for xv, yv in zip(xs, y_flat) if yv >= y_min]
            pts_sharp = [m(*_to_xy(xv, yv)) for xv, yv in zip(xs, y_sharp) if yv >= y_min]
            d.line(pts_flat, fill=(*CORAL, 230), width=3 * s, joint="curve")
            d.line(pts_sharp, fill=(*MINT, 255), width=3 * s, joint="curve")
            if step >= 2 and frac > 0.3:
                dth = 0.72
                p_top = m(*_to_xy(dth, 0.0))
                p_sh = m(*_to_xy(dth, -0.5 * (dth / 0.62) ** 2))
                p_fl = m(*_to_xy(dth, -0.5 * (dth / 1.55) ** 2))
                d.line((*p_top, *p_sh), fill=(*MINT, 190), width=3 * s)
                d.ellipse((p_sh[0] - 5 * s, p_sh[1] - 5 * s, p_sh[0] + 5 * s, p_sh[1] + 5 * s), fill=(*MINT, 255))
                d.ellipse((p_fl[0] - 5 * s, p_fl[1] - 5 * s, p_fl[0] + 5 * s, p_fl[1] + 5 * s), fill=(*CORAL, 255))

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_curv)
        return

    # Steps 3..4: Three canonical examples side-by-side
    subheading(draw, "三个基本例子与独立样本的可加性", "从单样本到 n 个样本")

    draw.line((438, 222, 438, 565), fill=FAINT, width=1)
    draw.line((796, 222, 796, 565), fill=FAINT, width=1)

    # Col 1: Gaussian mean
    label(draw, (96, 222), "1. 高斯均值", 24, GOLD, "serif_heavy")
    formula(draw, (96, 286), r"I(\mu) = \frac{1}{\sigma^2}", 34, WHITE)
    label(draw, (96, 344), "噪声 σ 越小，信息越大", 18, MUTED)

    gbox = (100, 386, 408, 536)
    draw_axis(draw, gbox, x_ticks=((0.5, "μ"),), show_y=False)
    gx0, gy0, gx1, gy1 = gbox
    xs1 = np.linspace(-2.0, 2.0, 100)
    peak_max = 1.0 / (0.55 * math.sqrt(2.0 * math.pi))

    def _paint_g(d, m, s):
        for sig, col in ((1.2, CORAL), (0.55, MINT)):
            ys = (1.0 / (sig * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * (xs1 / sig) ** 2) / peak_max
            pts = [m(gx0 + (xv + 2.0) / 4.0 * (gx1 - gx0), gy1 - yv * (gy1 - gy0) * 0.78) for xv, yv in zip(xs1, ys)]
            d.line(pts, fill=(*col, 240), width=3 * s, joint="curve")

    aa_overlay(draw, (gx0 - 6, gy0 - 6, gx1 + 6, gy1 + 6), _paint_g)
    label(draw, (gx0 + 6, gy0 - 6), "绿：小 σ   红：大 σ（密度）", 14, MUTED)

    # Col 2: Bernoulli p
    label(draw, (466, 222), "2. 伯努利概率", 24, BLUE, "serif_heavy")
    formula(draw, (466, 286), r"I(p) = \frac{1}{p(1-p)}", 34, WHITE)
    label(draw, (466, 344), "p = 0.5 处最小，靠 0 或 1 激增", 18, MUTED)

    bbox = (470, 386, 766, 536)
    draw_axis(draw, bbox, x_ticks=((0.0, "0"), (0.5, "0.5"), (1.0, "1")), show_y=True)
    bx0, by0, bx1, by1 = bbox
    ps = np.linspace(0.05, 0.95, 110)

    def _paint_b(d, m, s):
        vals = np.minimum(22.0, 1.0 / (ps * (1.0 - ps)))
        pts = [m(bx0 + pv * (bx1 - bx0), by1 - (v / 22.0) * (by1 - by0) * 0.92) for pv, v in zip(ps, vals)]
        d.line(pts, fill=(*BLUE, 250), width=3 * s, joint="curve")
        mx, my = m(bx0 + 0.5 * (bx1 - bx0), by1 - (4.0 / 22.0) * (by1 - by0) * 0.92)
        d.ellipse((mx - 5 * s, my - 5 * s, mx + 5 * s, my + 5 * s), fill=(*GOLD, 255))

    aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_b)

    # Col 3: n independent samples
    a4 = progress(elapsed, 0.55) if step == 4 else 0.30
    label(draw, (824, 222), "3. 独立同分布 n 样本", 24, color(MINT, a4), "serif_heavy")
    formula(draw, (824, 286), r"I_n(\theta) = n \cdot I(\theta)", 34, color(WHITE, a4))
    label(draw, (824, 344), "对数似然相加，信息直接相加", 18, color(MUTED, a4))

    n_bars = 5 if step == 4 else 2
    bar_reveal = int(round(n_bars * progress(elapsed, 0.85))) if step == 4 else 1
    bar_reveal = max(1, bar_reveal)
    for k in range(bar_reveal):
        bx = 828 + k * 52
        bh = 28 + k * 20
        by = 516 - bh
        col = BLUE if k < bar_reveal - 1 else MINT
        draw.rectangle((bx, by, bx + 36, 516), fill=color(col, a4 * 0.85))
        label(draw, (bx + 18, 526), f"{k + 1}I", 15, color(MUTED, a4), anchor="mt")


# ---------------------------------------------------------------------------
# Scene 5: cr_proof (Cauchy-Schwarz 3-step proof + L^2 vector geometry)
# ---------------------------------------------------------------------------


def draw_cr_proof(draw, step, elapsed, t):
    heading(draw, "柯西-施瓦茨三步，推出下界")
    subheading(draw, "无偏估计 T 与样本总得分 S，其中 Var(S) = n I(θ)", "三步零跳步证明")

    a0 = progress(elapsed, 0.45) if step == 0 else 1.0
    formula(
        draw,
        (90, 240),
        r"\mathbb{E}_\theta[T] = \theta,\quad\quad \text{Var}(S) = n\,I(\theta)",
        30,
        color(WHITE if step == 0 else MUTED, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (90, 290), "① 无偏性两边对 θ 求导：", 18, color(GOLD, a1), "sans_bold")
        formula(
            draw,
            (90, 336),
            r"\partial_\theta \int T\,p_\theta\,dx = \int T\,S\,p_\theta\,dx = \mathbb{E}[TS] = 1",
            26,
            color(WHITE if step == 1 else MUTED, a1),
        )

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (90, 386), "② 由 E[S] = 0 得协方差恒为 1：", 18, color(MINT, a2), "sans_bold")
        formula(
            draw,
            (90, 428),
            r"\text{Cov}(T, S) = \mathbb{E}[TS] - \mathbb{E}[T]\mathbb{E}[S] = 1",
            28,
            color(WHITE if step == 2 else MUTED, a2),
        )

    if step >= 3:
        a3 = progress(elapsed, 0.6) if step == 3 else 1.0
        label(draw, (90, 476), "③ 柯西-施瓦茨：Cov(T, S)² ≤ Var(T)·Var(S)", 18, color(CORAL, a3), "sans_bold")
        draw.rounded_rectangle((90, 504, 488, 594), radius=10, outline=color(MINT, a3), width=2)
        formula(
            draw,
            (289, 549),
            r"\text{Var}(T) \ge \frac{1}{n\,I(\theta)}",
            38,
            color(WHITE, a3),
            anchor="mm",
        )

    # Right: L^2 inner-product vector geometry
    ox, oy = 768, 490
    s_len = 250.0
    proj_x = ox + 135.0

    if step <= 2:
        dy_vec = -168.0
    elif step == 3:
        dy_vec = -168.0 + 35.0 * progress(elapsed, 0.8)
    else:
        wave = 0.5 * (1.0 - math.cos(min(1.0, elapsed / 2.6) * math.pi))
        dy_vec = -168.0 * (1.0 - 0.86 * wave) - 8.0 * math.sin(t * 2.1) * (1.0 - wave)

    tip_x = proj_x
    tip_y = oy + dy_vec

    def _paint_geom(d, m, s):
        draw_dashed_line(d, m(proj_x, 240), m(proj_x, oy + 12), (*GOLD, 200), width=2 * s, dash=7 * s, gap=6 * s)
        sq = 13
        d.line((*m(proj_x, oy - sq), *m(proj_x - sq, oy - sq), *m(proj_x - sq, oy)), fill=(*GOLD, 175), width=2 * s)
        if step >= 3:
            d.line((*m(ox, oy + 10), *m(proj_x, oy + 10)), fill=(*GOLD, 220), width=3 * s)
        draw_arrow_hi(d, m(ox, oy), m(ox + s_len, oy), (*MINT, 255), width=4 * s, head_len=14 * s)
        if step >= 1:
            draw_arrow_hi(d, m(ox, oy), m(tip_x, tip_y), (*CORAL, 255), width=4 * s, head_len=14 * s)
        mx, my = m(ox, oy)
        d.ellipse((mx - 5 * s, my - 5 * s, mx + 5 * s, my + 5 * s), fill=(*WHITE, 255))

    aa_overlay(draw, (740, 224, 1125, 535), _paint_geom)
    label(draw, (935, 222), "L² 空间里的向量几何", 20, WHITE, "sans_bold", anchor="mm")
    label(draw, (proj_x + 12, 266), "内积 (T − θ) · S = 1", 17, GOLD)
    label(draw, (ox + s_len + 8, oy), "S", 24, MINT, "math_it", anchor="lm")
    if step >= 1:
        label(draw, (tip_x - 16, tip_y - 16), "T − θ", 22, CORAL, "math_it", anchor="rb")
    if step >= 3:
        label(draw, (ox + 10, oy + 42), "最短长度 =", 16, GOLD, anchor="lm")
        formula(draw, (ox + 96, oy + 42), r"\frac{1}{\sqrt{nI}}", 19, GOLD, anchor="lm")


# ---------------------------------------------------------------------------
# Scene 6: sharp_or_not (Equality, Cauchy revisit, Uniform counterexample)
# ---------------------------------------------------------------------------


def draw_sharp_or_not(draw, step, elapsed, t):
    heading(draw, "何时取等？何时失效？")

    if step <= 1:
        subheading(draw, "柯西-施瓦茨取等条件：T − θ 与得分 S 线性共线", "① 什么时候刚好压在下界上")
        a0 = progress(elapsed, 0.5) if step == 0 else 1.0
        formula(draw, (96, 256), r"T - \theta = c(\theta) \cdot S", 40, color(MINT, a0))
        label(draw, (460, 245), "指数族样本均值满足取等条件", 21, color(MUTED, a0))

        if step == 1:
            a1 = progress(elapsed, 0.65)
            rows = [
                ("高斯均值  (n = 25, σ = 2)", "模拟方差 0.160", "CR 下界 0.160", BLUE),
                ("伯努利比例  (n = 50, p = 0.3)", "模拟方差 0.0042", "CR 下界 0.0042", MINT),
            ]
            for idx, (title, sim_lbl, bnd_lbl, col) in enumerate(rows):
                y = 342 + idx * 124
                label(draw, (96, y), title, 23, WHITE, "sans_bold")
                bar_w = int(520 * a1)
                draw.rectangle((96, y + 36, 96 + bar_w, y + 58), fill=col)
                label(draw, (96 + bar_w + 16, y + 47), sim_lbl, 19, col, anchor="lm")
                draw.rectangle((96, y + 66, 96 + bar_w, y + 88), fill=GOLD)
                label(draw, (96 + bar_w + 16, y + 77), bnd_lbl, 19, GOLD, anchor="lm")
        return

    if step == 2:
        subheading(draw, "回到开头的柯西谜题：n = 50, γ = 1（20,000 轮实测）", "② 谁最逼近天花板？")
        a2 = progress(elapsed, 0.7)
        formula(
            draw,
            (96, 244),
            r"I(\theta) = \frac{1}{2\gamma^2} \;\Rightarrow\; \text{CR 下界} = \frac{2\gamma^2}{n} = 0.04",
            32,
            GOLD,
        )

        x0, x1 = 270, 960
        max_v = 0.062

        def _vx(v):
            return x0 + (v / max_v) * (x1 - x0)

        wall_x = _vx(0.040)
        bars = [
            ("CR 下界", 0.0400, "0.0400（理论底线）", GOLD),
            ("最大似然估计", 0.0426, "0.0426（效率 ≈ 94%）", MINT),
            ("样本中位数", 0.0518, "0.0518（效率 ≈ 77%）", BLUE),
        ]

        def _paint_wall(d, m, s):
            draw_dashed_line(d, m(wall_x, 304), m(wall_x, 515), (*GOLD, 210), width=2 * s, dash=7 * s, gap=6 * s)

        aa_overlay(draw, (int(wall_x) - 10, 300, int(wall_x) + 10, 520), _paint_wall)

        for idx, (name, val, note, col) in enumerate(bars):
            y = 322 + idx * 66
            label(draw, (96, y + 14), name, 21, WHITE, "sans_bold", anchor="lm")
            w = (_vx(val) - x0) * a2
            draw.rectangle((x0, y, x0 + w, y + 28), fill=col)
            label(draw, (x0 + w + 14, y + 14), note, 18, col, anchor="lm")

        label(draw, (96, 542), "注：中位数渐近效率 8/π² ≈ 81%；柯西样本均值方差不存在；随 n → ∞，MLE 趋近 100%", 17, MUTED)
        return

    # Steps 3..4: Uniform(0, theta) counterexample
    subheading(draw, "正则性前提：样本取值范围（支撑集）不能随 θ 移动", "③ 什么时候下界失效？")

    ubox = (96, 260, 560, 492)
    ux0, uy0, ux1, uy1 = ubox
    shift = 0.06 + 0.08 * (0.5 + 0.5 * math.sin(t * 2.0))
    draw_axis(draw, ubox, x_ticks=((0.0, "0"), (0.64, "θ"), (0.64 + shift, "θ+dθ")), y_label="密度 1/θ", show_y=True)

    th_x = ux0 + (0.64 + shift) * (ux1 - ux0)
    th_y = uy1 - (uy1 - uy0) * (0.68 / (1.0 + shift))

    def _paint_unif(d, m, s):
        bx = ux0 + 0.64 * (ux1 - ux0)
        by = uy1 - (uy1 - uy0) * 0.68
        d.polygon([m(ux0, uy1), m(ux0, by), m(bx, by), m(bx, uy1)], fill=(*BLUE, 48))
        d.line([m(ux0, by), m(bx, by), m(bx, uy1)], fill=(*BLUE, 245), width=3 * s)
        d.line([m(ux0, th_y), m(th_x, th_y), m(th_x, uy1)], fill=(*CORAL, 245), width=3 * s)
        d.polygon([m(bx, uy1), m(bx, th_y), m(th_x, th_y), m(th_x, uy1)], fill=(*CORAL, 95))

    aa_overlay(draw, (ux0 - 8, uy0 - 8, ux1 + 8, uy1 + 8), _paint_unif)
    label(draw, (ux0 + 16, uy0 + 18), "Uniform(0, θ)：右边界随 θ 移动", 19, CORAL, "sans_bold")
    label(draw, (ux0 + 16, uy0 + 46), "积分上限含 θ → 求导与积分不能互换", 17, MUTED)

    if step >= 4:
        a4 = progress(elapsed, 0.6)
        label(draw, (628, 224), "反例：n = 20，θ = 1", 25, GOLD, "serif_heavy")
        formula(draw, (628, 286), r"T = \frac{n+1}{n} X_{(n)}\quad (\text{无偏})", 30, WHITE)
        formula(
            draw,
            (628, 360),
            r"\text{Var}(T) = \frac{\theta^2}{n(n+2)} = 0.00227",
            30,
            color(MINT, a4),
        )
        formula(
            draw,
            (628, 434),
            r"\text{盲套公式：}\frac{\theta^2}{n} = 0.0500",
            28,
            color(CORAL, a4),
        )
        label(draw, (628, 496), "真实方差比公式下界小了 22 倍！", 22, color(GOLD, a4), "sans_bold")
        label(draw, (628, 532), "公式没有错，是支撑集固定的前提不成立", 18, color(MUTED, a4))


# ---------------------------------------------------------------------------
# Scene 7: multi_geometry (Fisher matrix + 2-line KL Taylor expansion)
# ---------------------------------------------------------------------------


def draw_multi_geometry(draw, step, elapsed, t):
    heading(draw, "多个参数：矩阵与局部泰勒展开")

    if step <= 1:
        subheading(draw, "标量推广为矩阵：协方差下界与置信椭圆", "多参数 Fisher 信息矩阵")
        a0 = progress(elapsed, 0.55) if step == 0 else 1.0
        formula(draw, (90, 258), r"I(\theta) = \mathbb{E}_\theta[s\,s^T]", 34, color(MINT, a0))
        formula(draw, (90, 344), r"\text{Cov}(T) ≽ \frac{1}{n}\,I(\theta)^{-1}", 36, color(WHITE, a0))
        if step == 1:
            a1 = progress(elapsed, 0.6)
            label(draw, (90, 420), "例：高斯分布  (μ, σ)  的对角信息矩阵", 20, color(GOLD, a1), "sans_bold")
            formula(
                draw,
                (90, 484),
                r"I(\mu, \sigma) = \text{diag}\left(\frac{1}{\sigma^2},\; \frac{2}{\sigma^2}\right)",
                32,
                color(WHITE, a1),
            )
            label(draw, (90, 548), "σ 方向信息是 μ 的 2 倍 → 误差椭圆更窄", 19, color(MINT, a1))

        ebox = (668, 240, 1020, 504)
        ex0, ey0, ex1, ey1 = ebox
        draw_axis(draw, ebox, x_ticks=((0.5, "真值 μ"),), y_ticks=((0.5, "真值 σ"),), y_label="σ")
        label(draw, (ex1 + 14, ey1), "μ", 18, MUTED, role="sans", anchor="lm")
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        a_ell = 122.0
        b_ell = a_ell / math.sqrt(2.0)

        def _paint_ell(d, m, s):
            angs = np.linspace(0, 2 * math.pi, 140)
            pts = [m(ecx + a_ell * math.cos(th), ecy + b_ell * math.sin(th)) for th in angs]
            d.polygon(pts, fill=(*MINT, 40))
            d.line(pts, fill=(*MINT, 250), width=3 * s, joint="curve")
            draw_dashed_line(d, m(ecx - a_ell, ecy), m(ecx + a_ell, ecy), (*GOLD, 180), width=2 * s, dash=6 * s, gap=5 * s)
            draw_dashed_line(d, m(ecx, ecy - b_ell), m(ecx, ecy + b_ell), (*CORAL, 180), width=2 * s, dash=6 * s, gap=5 * s)
            mx, my = m(ecx, ecy)
            d.ellipse((mx - 5 * s, my - 5 * s, mx + 5 * s, my + 5 * s), fill=(*WHITE, 255))

        aa_overlay(draw, (ex0 - 8, ey0 - 8, ex1 + 8, ey1 + 8), _paint_ell)
        label(draw, (ecx, ey0 + 18), "置信椭圆形状由逆信息矩阵决定", 18, WHITE, anchor="mm")
        return

    # Steps 2..5: Zero-skip 2-line Taylor expansion of KL divergence + Euclidean vs KL ball
    subheading(draw, "两行二阶泰勒展开：Fisher 信息就是参数空间的度量尺", "零跳步证明")

    a2 = progress(elapsed, 0.55) if step == 2 else 1.0
    formula(
        draw,
        (86, 252),
        r"D_{\text{KL}}(p_\theta || p_{\theta+\delta}) = \mathbb{E}_\theta[\log p_\theta - \log p_{\theta+\delta}]",
        26,
        color(WHITE if step == 2 else MUTED, a2),
    )

    if step >= 3:
        a3 = progress(elapsed, 0.6) if step == 3 else 1.0
        col3 = color(WHITE if step == 3 else MUTED, a3)
        formula(
            draw,
            (86, 332),
            r"\approx -\,\delta^T \mathbb{E}_\theta[\nabla \log p_\theta] - \frac{1}{2}\,\delta^T \mathbb{E}_\theta[\nabla^2 \log p_\theta]\,\delta",
            25,
            col3,
        )
        label(draw, (176, 376), "↑ 得分期望 = 0（第 3 章）", 16, color(CORAL, a3), "sans_bold")
        label(draw, (428, 376), "↑ 期望海森 = −I(θ)（第 4 章）", 16, color(MINT, a3), "sans_bold")

    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        draw.rounded_rectangle((86, 424, 536, 506), radius=10, outline=color(MINT, a4), width=2)
        formula(
            draw,
            (311, 465),
            r"D_{\text{KL}}(p_\theta || p_{\theta+\delta}) \approx \frac{1}{2}\,\delta^T I(\theta)\,\delta",
            30,
            color(WHITE, a4),
            anchor="mm",
        )
        label(draw, (86, 530), "参数微移 δ 时，分布变化量直接由 I(θ) 度量", 20, color(GOLD, a4))

    if step >= 5:
        a5 = progress(elapsed, 0.5)
        label(draw, (86, 566), "记住这把尺：它马上要决定大模型的梯度方向", 19, color(MINT, a5), "sans_bold")

    cx, cy = 892, 392
    r_euc = 88.0
    a_kl, b_kl = 132.0, 52.0

    def _paint_metric(d, m, s):
        angs = np.linspace(0, 2 * math.pi, 140)
        for k in range(0, len(angs) - 2, 3):
            p0 = m(cx + r_euc * math.cos(angs[k]), cy + r_euc * math.sin(angs[k]))
            p1 = m(cx + r_euc * math.cos(angs[k + 1]), cy + r_euc * math.sin(angs[k + 1]))
            d.line((*p0, *p1), fill=(*MUTED, 190), width=2 * s)
        if step >= 4:
            kl_pts = [m(cx + a_kl * math.cos(th), cy + b_kl * math.sin(th)) for th in angs]
            d.polygon(kl_pts, fill=(*MINT, 45))
            d.line(kl_pts, fill=(*MINT, 255), width=3 * s, joint="curve")
        draw_arrow_hi(d, m(cx, cy), m(cx + r_euc, cy), (*BLUE, 245), width=3 * s, head_len=12 * s)
        draw_arrow_hi(d, m(cx, cy), m(cx, cy - r_euc), (*CORAL, 245), width=3 * s, head_len=12 * s)
        mx, my = m(cx, cy)
        d.ellipse((mx - 5 * s, my - 5 * s, mx + 5 * s, my + 5 * s), fill=(*GOLD, 255))

    aa_overlay(draw, (740, 280, 1052, 495), _paint_metric)
    label(draw, (cx, 218), "等长的一步，不等价的变化", 19, WHITE, "sans_bold", anchor="mm")
    label(draw, (cx, cy - r_euc - 24), "高信息方向：跨出 KL 球", 16, CORAL, "sans_bold", anchor="mm")
    label(draw, (cx, 502), "虚线圆：等欧氏步长  |  绿椭圆：等 KL 球", 16, MUTED, anchor="mm")
