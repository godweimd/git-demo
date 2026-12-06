"""Act 1 & Act 2 animated scenes for S2E01 (Fisher 1912 through KL / Cross-Entropy bridge)."""

import math
from functools import lru_cache
from pathlib import Path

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
    progress,
    subheading,
)

HERE = Path(__file__).resolve().parent
FISHER_PORTRAIT = HERE.parent / "S1E05_anova_f_distribution" / "assets" / "fisher.jpg"


# ---------------------------------------------------------------------------
# Cached real numerical data for Act 1 & Act 2
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _coin_curves():
    """Real normalized densities for n=10, k=7 coin toss: uniform p vs uniform p^2 vs likelihood."""
    ps = np.linspace(0.002, 0.998, 300)
    like = (ps ** 7) * ((1.0 - ps) ** 3)
    like_norm = like / float(np.max(like))
    post_u = like / float(np.trapezoid(like, ps))
    post_u_n = post_u / float(np.max(post_u))

    # Prior uniform on theta = p^2 => pi(p) = 2p => posterior propto p^8 (1-p)^3
    post_sq = (2.0 * ps) * like
    post_sq_n = post_sq / float(np.max(post_sq))

    # Likelihood plotted directly as a function of theta = p^2
    thetas = np.linspace(0.002, 0.998, 300)
    p_of_th = np.sqrt(thetas)
    like_th = (p_of_th ** 7) * ((1.0 - p_of_th) ** 3)
    like_th_n = like_th / float(np.max(like_th))
    return ps, post_u_n, post_sq_n, like_norm, thetas, like_th_n


@lru_cache(maxsize=1)
def _gaussian_samples():
    """Deterministic small sample for Gaussian MLE closed-form illustration."""
    rng = np.random.default_rng(1922)
    xs = rng.normal(0.15, 0.95, size=14)
    mu_hat = float(np.mean(xs))
    var_mle = float(np.mean((xs - mu_hat) ** 2))
    return xs, mu_hat, math.sqrt(var_mle)


def _norm_pdf(x, mu, sig):
    return np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))


# ---------------------------------------------------------------------------
# Scene 1: fisher_1912 (1912-1922 Absolute Criterion -> Likelihood -> MLE)
# ---------------------------------------------------------------------------


def draw_fisher_1912(draw, step, elapsed, t):
    canvas = getattr(draw, "_canvas", None)
    if canvas is not None and FISHER_PORTRAIT.is_file():
        prog = ck.clamp(t / 35.0, 0.0, 1.0)
        ck.draw_feathered_portrait_half(
            canvas,
            FISHER_PORTRAIT,
            side="left",
            name="",
            years="",
            progress=prog,
            alpha=0.92,
            width_frac=0.44,
            feather_frac=0.45,
            headroom_pad=0.10,
            warm_sepia=0.35,
            highlight_compress=0.20,
            zoom_start=1.01,
            zoom_end=1.07,
            pan_start=(0.50, 0.44),
            pan_end=(0.50, 0.40),
        )

    # Subtle portrait attribution in lower-left safe zone with dark legibility cushion
    def _paint_caption_scrim(d, m, s):
        d.rounded_rectangle((*m(72, 536), *m(416, 610)), radius=8 * s, fill=(4, 7, 13, 185))

    aa_overlay(draw, (68, 532, 422, 614), _paint_caption_scrim)
    label(draw, (86, 546), "Ronald A. Fisher", 26, WHITE, role="serif_heavy")
    label(draw, (86, 580), "1890 – 1962 · 1913 肖像（公有领域）", 15, MUTED, role="sans")

    # Right side editorial title & milestone timeline (x = 515..1160)
    rx = 516
    heading(draw, "一条 1912 年的绝对准则", size=38, x=rx)
    subheading(draw, "费雪用十年把“似然”送进统计学中心", x=rx)

    milestones = [
        (
            "1912",
            "Messenger of Mathematics · Vol. 41",
            "剑桥大三 6 页短文：《论拟合频率曲线的绝对准则》",
            GOLD,
            0,
        ),
        (
            "1921",
            "Metron · Vol. 1(4)",
            "首次以技术含义使用“似然”，明确与“概率”区分",
            BLUE,
            2,
        ),
        (
            "1922",
            "Phil. Trans. R. Soc. A · Vol. 222",
            "系统建立一致性、有效性、充分性与最大似然估计",
            MINT,
            3,
        ),
    ]

    # Vertical spine
    spine_x = rx + 26
    y_top, y_bot = 236, 434
    max_y = y_top if step == 0 else (334 if step <= 2 else y_bot)

    def _paint_spine(d, m, s):
        d.line((*m(spine_x, y_top), *m(spine_x, max_y)), fill=(*FAINT, 220), width=2 * s)
        for idx, (yr, journal, desc, tone, min_st) in enumerate(milestones):
            if step < min_st:
                continue
            cy = y_top + idx * 96
            a = progress(elapsed, 0.50) if step == min_st else 1.0
            r = 8 * s
            cx_m, cy_m = m(spine_x, cy)
            d.ellipse((cx_m - r, cy_m - r, cx_m + r, cy_m + r), fill=(*tone, int(255 * a)))
            if step == min_st:
                ro = 15 * s
                d.ellipse((cx_m - ro, cy_m - ro, cx_m + ro, cy_m + ro), outline=(*tone, int(130 * a)), width=2 * s)

    aa_overlay(draw, (spine_x - 24, y_top - 24, spine_x + 24, y_bot + 24), _paint_spine)

    for idx, (yr, journal, desc, tone, min_st) in enumerate(milestones):
        if step < min_st:
            continue
        cy = y_top + idx * 96
        a = progress(elapsed, 0.50) if step == min_st else 1.0
        is_active = (step == min_st) or (step == 1 and idx == 0)
        col_main = color(tone, a) if is_active else color(tone, 0.72)
        col_text = color(WHITE, a) if is_active else color(MUTED, 0.90)
        label(draw, (spine_x + 28, cy - 16), yr, 27, col_main, role="math_bold")
        label(draw, (spine_x + 106, cy - 10), journal, 16, color(MUTED, a), role="sans")
        label(draw, (spine_x + 28, cy + 18), desc, 19, col_text, role="sans")

    # Step 1 extra note about competing ad-hoc methods
    if step == 1:
        a1 = progress(elapsed, 0.55)
        label(draw, (rx, 488), "当时困境：矩估计 · 最小二乘 · 经验拟合各说各话", 19, color(CORAL, a1))
        label(draw, (rx, 522), "目标：一把不依赖个人偏好的客观尺子", 20, color(GOLD, a1))

    # Step 4 thesis bridge to modern LLMs
    if step >= 4:
        a4 = progress(elapsed, 0.65)
        draw.line((rx, 492, 1110, 492), fill=color(MINT, 0.55 * a4), width=1)
        label(draw, (rx, 508), "数据已经看见了，该问的是：", 19, color(MUTED, a4))
        label(draw, (rx, 540), "哪个参数让这批数据最不意外？", 27, color(MINT, a4), role="serif_heavy")


# ---------------------------------------------------------------------------
# Scene 2: inverse_prob (Why Inverse Probability depends on parameterization)
# ---------------------------------------------------------------------------


def draw_inverse_prob(draw, step, elapsed, t):
    heading(draw, "为什么“参数的概率”靠不住？")
    subheading(draw, "抛硬币 10 次得 7 次正面 · 逆概率先验困境 vs 似然不变性", "n = 10, k = 7（示意数据）")

    ps, post_u, post_sq, like_p, thetas, like_th = _coin_curves()

    # Left panel: Inverse Probability (Bayesian flat prior paradox)
    lbox = (96, 286, 550, 480)
    label(draw, (96, 206), "逆概率：不同参数化的“均匀先验”", 22, GOLD if step <= 3 else MUTED, "sans_bold")
    label(draw, (96, 236), "同一批数据，两个“无偏见”先验给出两个峰值", 16, MUTED)
    draw_axis(draw, lbox, x_ticks=((0.0, "0"), (0.5, "0.5"), (0.7, "0.7"), (1.0, "1.0")))
    label(draw, ((lbox[0] + lbox[2]) * 0.5, lbox[3] + 40), "正面概率 p", 16, MUTED, anchor="mt")

    lx0, ly0, lx1, ly1 = lbox
    a_u = progress(elapsed, 0.70) if step == 1 else (1.0 if step >= 2 else 0.0)
    a_sq = progress(elapsed, 0.70) if step == 2 else (1.0 if step >= 3 else 0.0)

    def _paint_left(d, m, s):
        if step == 0:
            # Flat uniform prior bar preview
            a0 = progress(elapsed, 0.65)
            y_flat = ly1 - 0.55 * (ly1 - ly0)
            d.line((*m(lx0, y_flat), *m(lx1, y_flat)), fill=(*GOLD, int(220 * a0)), width=3 * s)
        if a_u > 0.02:
            pts_u = [(lx0 + float(p) * (lx1 - lx0), ly1 - float(v) * (ly1 - ly0) * 0.88) for p, v in zip(ps, post_u)]
            n_show = max(2, int(len(pts_u) * a_u))
            d.line([m(*pt) for pt in pts_u[:n_show]], fill=(*GOLD, 240), width=3 * s, joint="curve")
            if a_u > 0.85:
                px7 = lx0 + 0.70 * (lx1 - lx0)
                py7 = ly1 - 0.88 * (ly1 - ly0)
                draw_dashed_line(d, m(px7, py7), m(px7, ly1), (*GOLD, 165), width=2 * s, dash=6 * s, gap=5 * s)
                cx, cy = m(px7, py7)
                d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*GOLD, 255))
        if a_sq > 0.02:
            pts_sq = [(lx0 + float(p) * (lx1 - lx0), ly1 - float(v) * (ly1 - ly0) * 0.88) for p, v in zip(ps, post_sq)]
            n_show = max(2, int(len(pts_sq) * a_sq))
            d.line([m(*pt) for pt in pts_sq[:n_show]], fill=(*CORAL, 245), width=3 * s, joint="curve")
            if a_sq > 0.85:
                p_mode = 8.0 / 11.0
                px8 = lx0 + p_mode * (lx1 - lx0)
                py8 = ly1 - 0.88 * (ly1 - ly0)
                draw_dashed_line(d, m(px8, py8), m(px8, ly1), (*CORAL, 175), width=2 * s, dash=6 * s, gap=5 * s)
                cx, cy = m(px8, py8)
                d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*CORAL, 255))

    aa_overlay(draw, (lx0 - 10, ly0 - 10, lx1 + 10, ly1 + 10), _paint_left)

    if step == 0:
        label(draw, (116, 350), "先设均匀先验  π(p) = 1", 19, color(GOLD, progress(elapsed, 0.55)))
    if step >= 1:
        label(draw, (108, 272), "均匀于 p (π=1) → 众数 0.700", 15, GOLD)
    if step >= 2:
        label(draw, (108, 296), "均匀于 p² (π=2p) → 众数 0.727", 15, CORAL)
    if step >= 3:
        a3 = progress(elapsed, 0.50) if step == 3 else 1.0
        label(draw, (96, 556), "问题：换一个参数写法，“均匀”就不再均匀", 19, color(CORAL, a3), "sans_bold")

    # Right panel: Fisher's Likelihood & Reparameterization Invariance (step >= 4)
    if step >= 4:
        rbox = (636, 314, 1074, 480)
        rx0, ry0, rx1, ry1 = rbox
        a_r = progress(elapsed, 0.65) if step == 4 else 1.0
        morph = progress(elapsed, 1.15) if step == 5 else 0.0

        title_r = "费雪的似然：参数化不变性" if step == 5 else "费雪的出路：直接最大化似然"
        label(draw, (636, 206), title_r, 22, color(MINT, a_r), "sans_bold")
        sub_r = "横轴换为 θ = p²，曲线拉伸，峰值仍是同一枚硬币" if step == 5 else "不配先验，只评估已见数据在参数下的可能性"
        label(draw, (636, 236), sub_r, 16, color(MUTED, a_r))

        if morph < 0.5:
            xticks = ((0.0, "0"), (0.5, "0.5"), (0.7, "0.70"), (1.0, "1.0"))
            xlbl = "参数 p"
        else:
            xticks = ((0.0, "0"), (0.49, "0.49"), (0.75, "0.75"), (1.0, "1.0"))
            xlbl = "换元参数 θ = p²"
        draw_axis(draw, rbox, x_ticks=xticks)
        label(draw, ((rx0 + rx1) * 0.5, ry1 + 40), xlbl, 16, MUTED, anchor="mt")

        # Morph curve smoothly from L(p) on [0,1] to L(sqrt(theta)) on [0,1]
        cur_vals = (1.0 - morph) * like_p + morph * like_th
        peak_x_val = (1.0 - morph) * 0.70 + morph * 0.49

        def _paint_right(d, m, s):
            pts = [(rx0 + float(u) * (rx1 - rx0), ry1 - float(v) * (ry1 - ry0) * 0.88) for u, v in zip(ps, cur_vals)]
            n_show = max(2, int(len(pts) * a_r))
            # Soft fill under likelihood curve
            poly = [m(pts[0][0], ry1)] + [m(*pt) for pt in pts[:n_show]] + [m(pts[n_show - 1][0], ry1)]
            d.polygon(poly, fill=(*MINT, int(36 * a_r)))
            d.line([m(*pt) for pt in pts[:n_show]], fill=(*MINT, int(245 * a_r)), width=3 * s, joint="curve")
            px = rx0 + peak_x_val * (rx1 - rx0)
            py = ry1 - 0.88 * (ry1 - ry0)
            draw_dashed_line(d, m(px, py), m(px, ry1), (*MINT, int(190 * a_r)), width=2 * s, dash=6 * s, gap=5 * s)
            cx, cy = m(px, py)
            d.ellipse((cx - 6 * s, cy - 6 * s, cx + 6 * s, cy + 6 * s), fill=(*MINT, int(255 * a_r)))

        aa_overlay(draw, (rx0 - 10, ry0 - 10, rx1 + 10, ry1 + 10), _paint_right)

        if step == 4:
            formula(draw, (646, 282), r"L(p) = p^{7}(1 - p)^{3}", 24, color(MINT, a_r))
            label(draw, (636, 556), "最高点锁定在 0.700（无需任何先验）", 19, color(MINT, a_r))
        else:
            formula(draw, (646, 282), r"\hat{p} = 0.70  \Leftrightarrow  \hat{\theta} = \hat{p}^{2} = 0.49", 23, MINT)
            label(draw, (636, 556), "同一枚硬币，无论怎么换元，最优解一致", 19, MINT, "sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: likelihood (Product -> Underflow -> Log-Sum -> Negative Log-Likelihood)
# ---------------------------------------------------------------------------


def draw_likelihood(draw, step, elapsed, t):
    heading(draw, "乘积、对数与负对数似然")
    subheading(draw, "为什么从 1922 到今天，所有人都先取对数再加负号？")

    # Left column: 4-stage formula stack (x = 92..640)
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    formula(
        draw,
        (92, 246),
        r"L(\theta) = \prod_{i=1}^{n} p_{\theta}(x_{i})",
        32,
        WHITE if step == 0 else MUTED,
    )
    if step == 0:
        label(draw, (92, 298), "独立同分布样本：联合概率 = 逐样本连乘", 19, color(BLUE, a0))
        formula(draw, (92, 358), r"\hat{\theta}_{\text{MLE}} = \argmax_{\theta} L(\theta)", 30, color(MINT, a0))

    if step >= 3:
        a3 = progress(elapsed, 0.60) if step == 3 else 1.0
        formula(
            draw,
            (92, 340),
            r"ℓ(\theta) = \log L(\theta) = \sum_{i=1}^{n} \log p_{\theta}(x_{i})",
            28,
            color(MINT, a3) if step == 3 else MUTED,
        )
        label(draw, (92, 392), "log 严格递增：最大值位置完全不变，连乘变求和", 17, color(MINT, a3) if step == 3 else MUTED)

    if step >= 4:
        a4 = progress(elapsed, 0.60)
        draw.line((92, 434, 620, 434), fill=color(CORAL, 0.55 * a4), width=1)
        formula(
            draw,
            (92, 480),
            r"\hat{\theta} = \argmin_{\theta} \left( -\frac{1}{n}\sum_{i=1}^{n} \log p_{\theta}(x_{i}) \right)",
            27,
            color(WHITE, a4),
        )
        label(draw, (92, 540), "平均负对数似然（NLL）：一切现代损失函数的原型", 19, color(CORAL, a4), "sans_bold")

    # Right panel: Step 1-2 Underflow Demo; Step 3-4 Aligned L(theta) vs log L(theta) curves
    if step in (1, 2):
        rx0, ry0, rx1, ry1 = 670, 224, 1140, 520
        label(draw, (rx0, 206), "数值实验：1000 个 0.01 连乘", 22, CORAL, "sans_bold")
        prog_m = progress(elapsed, 1.35) if step == 1 else 1.0
        m_val = max(1, int(round(1 + 999 * prog_m)))
        # Compute 0.01^m in float64
        prod_val = 0.01 ** m_val
        log_val = m_val * math.log(0.01)

        # Two horizontal gauges: Product vs Log-Sum
        label(draw, (rx0, 258), "连乘样本数", 19, MUTED, "sans")
        label(draw, (rx0 + 112, 257), f"m = {m_val}", 21, BLUE, "math_bold")

        # Bar 1: Raw product (collapses to 0 around m=162)
        bar_w = 430
        label(draw, (rx0, 302), "直接连乘  Π 0.01（float64）", 18, CORAL)
        frac_alive = max(0.0, 1.0 - m_val / 162.0)

        def _paint_underflow(d, m, s):
            # Track 1
            d.rounded_rectangle((*m(rx0, 334), *m(rx0 + bar_w, 366)), radius=6 * s, fill=(28, 36, 52, 230))
            if frac_alive > 0.01:
                d.rounded_rectangle(
                    (*m(rx0, 334), *m(rx0 + bar_w * frac_alive, 366)),
                    radius=6 * s,
                    fill=(*CORAL, 235),
                )
            # Track 2 (Log-sum steady linear growth)
            if step == 2:
                a2 = progress(elapsed, 0.70)
                d.rounded_rectangle((*m(rx0, 444), *m(rx0 + bar_w, 476)), radius=6 * s, fill=(28, 36, 52, 230))
                d.rounded_rectangle(
                    (*m(rx0, 444), *m(rx0 + bar_w * (0.15 + 0.85 * a2), 476)),
                    radius=6 * s,
                    fill=(*MINT, 235),
                )

        aa_overlay(draw, (rx0 - 8, 326, rx0 + bar_w + 8, 486), _paint_underflow)

        if prod_val == 0.0:
            label(draw, (rx0 + bar_w, 302), "= 0.0（彻底下溢！）", 18, CORAL, "sans_bold", anchor="rt")
        else:
            label(draw, (rx0 + bar_w, 302), f"= {prod_val:.2e}", 18, CORAL, "math", anchor="rt")

        if step == 2:
            a2 = progress(elapsed, 0.60)
            label(draw, (rx0, 410), "取自然对数求和  Σ ln(0.01)", 18, color(MINT, a2))
            label(draw, (rx0 + bar_w, 410), f"= {log_val:.2f}（完全稳定）", 18, color(MINT, a2), "sans_bold", anchor="rt")
            label(draw, (rx0, 502), "而且乘积求导变成逐项求和求导，大幅化简", 18, color(WHITE, a2))

    elif step >= 3:
        # Stacked aligned plots: top = L(theta), bottom = ell(theta) sharing identical argmax
        ps, _, _, like_p, _, _ = _coin_curves()
        ell_p = 7.0 * np.log(ps) + 3.0 * np.log(1.0 - ps)
        ell_max = float(np.max(ell_p))
        ell_floor = ell_max - 7.0

        tbox = (668, 230, 1038, 344)
        bbox = (668, 384, 1038, 498)
        draw_axis(draw, tbox, x_ticks=(), y_label="似然 L(θ)")
        draw_axis(draw, bbox, x_ticks=((0.0, "0"), (0.7, "峰值"), (1.0, "1")), y_label="对数似然 ℓ(θ)")

        a_c = progress(elapsed, 0.70) if step == 3 else 1.0

        def _clipped_curve_pts(x_arr, y_arr, y_lo, y_hi, box):
            x0, y0, x1, y1 = box
            to_x = lambda p: x0 + float(p) * (x1 - x0)
            to_y = lambda v: y1 - ((float(v) - y_lo) / (y_hi - y_lo)) * (y1 - y0) * 0.88
            out = []
            for k in range(len(x_arr)):
                y_cur = float(y_arr[k])
                if y_cur >= y_lo:
                    if k > 0 and float(y_arr[k - 1]) < y_lo:
                        y_prev = float(y_arr[k - 1])
                        frac = (y_lo - y_prev) / max(1e-9, y_cur - y_prev)
                        x_cross = float(x_arr[k - 1]) + frac * (float(x_arr[k]) - float(x_arr[k - 1]))
                        out.append((to_x(x_cross), to_y(y_lo)))
                    out.append((to_x(x_arr[k]), to_y(y_cur)))
                elif k > 0 and float(y_arr[k - 1]) >= y_lo:
                    y_prev = float(y_arr[k - 1])
                    dy = y_cur - y_prev
                    frac = ck.clamp((y_lo - y_prev) / dy, 0.0, 1.0) if abs(dy) > 1e-12 else 0.0
                    x_cross = float(x_arr[k - 1]) + frac * (float(x_arr[k]) - float(x_arr[k - 1]))
                    out.append((to_x(x_cross), to_y(y_lo)))
            return out

        def _paint_aligned(d, m, s):
            tx0, ty0, tx1, ty1 = tbox
            bx0, by0, bx1, by1 = bbox
            pts_t = [(tx0 + float(p) * (tx1 - tx0), ty1 - float(v) * (ty1 - ty0) * 0.88) for p, v in zip(ps, like_p)]
            pts_b = _clipped_curve_pts(ps, ell_p, ell_floor, ell_max, bbox)
            d.line([m(*pt) for pt in pts_t], fill=(*BLUE, 210), width=3 * s, joint="curve")
            n_b = max(2, int(len(pts_b) * a_c))
            d.line([m(*pt) for pt in pts_b[:n_b]], fill=(*MINT, 245), width=3 * s, joint="curve")
            # Shared vertical peak line cutting cleanly through both plots
            px = tx0 + 0.70 * (tx1 - tx0)
            draw_dashed_line(d, m(px, ty0 + 8), m(px, by1), (*GOLD, int(210 * a_c)), width=2 * s, dash=6 * s, gap=5 * s)
            for py_dot, col in ((ty1 - 0.88 * (ty1 - ty0), BLUE), (by1 - 0.88 * (by1 - by0), MINT)):
                cx, cy = m(px, py_dot)
                d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*col, 255))

        aa_overlay(draw, (658, 222, 1050, 506), _paint_aligned)
        label(draw, (853, 210), "同一峰值位置", 17, color(GOLD, a_c), "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 4: closed_form (Bernoulli frequency & Gaussian MSE / biased sigma^2)
# ---------------------------------------------------------------------------


def draw_closed_form(draw, step, elapsed, t):
    heading(draw, "两个闭式解：频率与最小二乘")
    subheading(draw, "令对数似然的导数为零，经典公式直接浮现")

    # Left column: Bernoulli (x = 90..560)
    a_b0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (90, 206), "一、伯努利分布（n 次试验，k 次成功）", 21, GOLD if step <= 1 else MUTED, "sans_bold")
    formula(draw, (90, 256), r"ℓ(p) = k\,\log p + (n - k)\,\log(1 - p)", 25, color(WHITE if step <= 1 else MUTED, a_b0))

    if step >= 1:
        a_b1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(
            draw,
            (90, 318),
            r"ℓ'(p) = \frac{k}{p} - \frac{n - k}{1 - p} = 0  \Rightarrow  \hat{p} = \frac{k}{n}",
            25,
            color(MINT if step == 1 else MUTED, a_b1),
        )

    # Mini concave log-likelihood curve for Bernoulli (y = 378..514) — cleanly enters from below x-axis
    bbox = (104, 378, 530, 514)
    draw_axis(draw, bbox, x_ticks=((0.0, "0"), (0.7, "k/n"), (1.0, "1")), y_label="ℓ(p)")
    ps, _, _, _, _, _ = _coin_curves()
    ell_b = 7.0 * np.log(ps) + 3.0 * np.log(1.0 - ps)
    ell_b_max = float(np.max(ell_b))
    ell_b_floor = ell_b_max - 7.5
    tang_a = progress(elapsed, 0.70) if step == 1 else (1.0 if step >= 2 else 0.0)

    def _paint_bern(d, m, s):
        x0, y0, x1, y1 = bbox
        to_x = lambda p: x0 + float(p) * (x1 - x0)
        to_y = lambda v: y1 - ((float(v) - ell_b_floor) / (ell_b_max - ell_b_floor)) * (y1 - y0) * 0.86
        pts = []
        for k in range(len(ps)):
            yc = float(ell_b[k])
            if yc >= ell_b_floor:
                if k > 0 and float(ell_b[k - 1]) < ell_b_floor:
                    yp = float(ell_b[k - 1])
                    frac = (ell_b_floor - yp) / max(1e-9, yc - yp)
                    xc = float(ps[k - 1]) + frac * (float(ps[k]) - float(ps[k - 1]))
                    pts.append((to_x(xc), to_y(ell_b_floor)))
                pts.append((to_x(ps[k]), to_y(yc)))
            elif k > 0 and float(ell_b[k - 1]) >= ell_b_floor:
                yp = float(ell_b[k - 1])
                dy = yc - yp
                frac = ck.clamp((ell_b_floor - yp) / dy, 0.0, 1.0) if abs(dy) > 1e-12 else 0.0
                xc = float(ps[k - 1]) + frac * (float(ps[k]) - float(ps[k - 1]))
                pts.append((to_x(xc), to_y(ell_b_floor)))
        d.line([m(*pt) for pt in pts], fill=(*MINT, 225 if step <= 1 else 140), width=3 * s, joint="curve")
        if tang_a > 0.02:
            px = x0 + 0.70 * (x1 - x0)
            py = y1 - 0.86 * (y1 - y0)
            half = 68 * tang_a
            d.line((*m(px - half, py), *m(px + half, py)), fill=(*GOLD, 240), width=2 * s)
            cx, cy = m(px, py)
            d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*GOLD, 255))

    aa_overlay(draw, (96, 370, 540, 522), _paint_bern)
    if step >= 1:
        label(draw, (402, 372), "峰值切线斜率 = 0", 15, GOLD if step == 1 else MUTED, anchor="mm")

    # Vertical hairline divider
    draw.line((586, 206, 586, 566), fill=FAINT, width=1)

    # Right column: Gaussian (step >= 2, x = 616..1150)
    if step >= 2:
        a_g0 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (616, 206), "二、高斯分布（均值 μ 与方差 σ²）", 21, color(BLUE, a_g0), "sans_bold")
        formula(
            draw,
            (616, 260),
            r"-ℓ(\mu,\sigma^{2}) = \frac{n}{2}\log(2\pi\sigma^{2}) + \frac{1}{2\sigma^{2}}\sum_{i=1}^{n}(x_{i}-\mu)^{2}",
            22,
            color(WHITE, a_g0),
        )
    if step >= 3:
        a_g1 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (616, 308), "σ 固定时：最小化负对数似然 ⇔ 最小二乘（MSE）", 18, color(GOLD, a_g1), "sans_bold")
    if step >= 4:
        a_g2 = progress(elapsed, 0.55) if step == 4 else 1.0
        formula(
            draw,
            (616, 360),
            r"\hat{\mu} = \bar{x}, \quad \hat{\sigma}^{2}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^{n}(x_{i}-\bar{x})^{2}",
            25,
            color(WHITE, a_g2),
        )
        # Coral emphasis ring around denominator n of 1/n
        def _paint_ring(d, m, s):
            cx, cy = m(809, 378)
            d.ellipse((cx - 15 * s, cy - 13 * s, cx + 15 * s, cy + 13 * s), outline=(*CORAL, int(235 * a_g2)), width=2 * s)

        aa_overlay(draw, (786, 356, 834, 400), _paint_ring)

    if step >= 2:
        # Mini Gaussian density fitted to deterministic sample ticks
        gbox = (628, 412, 1086, 514)
        xs_s, mu_h, sig_h = _gaussian_samples()
        draw_axis(draw, gbox, x_ticks=(), show_y=False)
        formula(draw, (857, 534), r"\hat{\mu} = \bar{x}", 19, GOLD, anchor="mm")
        gx_grid = np.linspace(mu_h - 3.0 * sig_h, mu_h + 3.0 * sig_h, 160)
        gy_grid = _norm_pdf(gx_grid, mu_h, sig_h)
        gy_n = gy_grid / float(np.max(gy_grid))

        def _paint_gauss(d, m, s):
            x0, y0, x1, y1 = gbox
            to_x = lambda v: x0 + ((v - (mu_h - 3.0 * sig_h)) / (6.0 * sig_h)) * (x1 - x0)
            pts = [(to_x(float(xv)), y1 - float(yv) * (y1 - y0) * 0.85) for xv, yv in zip(gx_grid, gy_n)]
            poly = [m(pts[0][0], y1)] + [m(*pt) for pt in pts] + [m(pts[-1][0], y1)]
            d.polygon(poly, fill=(*BLUE, 34))
            d.line([m(*pt) for pt in pts], fill=(*BLUE, 235), width=3 * s, joint="curve")
            mx = to_x(mu_h)
            draw_dashed_line(d, m(mx, y0 + 8), m(mx, y1), (*GOLD, 185), width=2 * s, dash=5 * s, gap=4 * s)
            for xv in xs_s:
                px = to_x(float(xv))
                if x0 + 4 <= px <= x1 - 4:
                    cx, cy = m(px, y1 - 4)
                    d.ellipse((cx - 4 * s, cy - 4 * s, cx + 4 * s, cy + 4 * s), fill=(*GOLD, 225))

        aa_overlay(draw, (620, 404, 1094, 522), _paint_gauss)

    if step >= 5:
        a_g3 = progress(elapsed, 0.55)
        label(draw, (616, 558), "分母是 n 而非 n − 1：MLE 有限样本可微偏，大样本一致", 17, color(CORAL, a_g3))


# ---------------------------------------------------------------------------
# Scene 5: kl_bridge (LLN -> Cross-Entropy = H + KL -> Jensen KL >= 0 -> Misspec)
# ---------------------------------------------------------------------------


def draw_kl_bridge(draw, step, elapsed, t):
    heading(draw, "最大似然 = 最小化 KL 散度 = 交叉熵")
    subheading(draw, "由大数定律出发，三行连接统计学与信息论")

    # Left formula stage (x = 90..660)
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    formula(
        draw,
        (90, 236),
        r"\frac{1}{n}\sum_{i=1}^{n}\log p_{\theta}(x_{i})  \to  \mathbb{E}_{p^{*}}[\log p_{\theta}(X)]",
        25,
        color(WHITE if step == 0 else MUTED, a0),
    )
    if step == 0:
        label(draw, (90, 282), "依据 S1E01 大数定律（n → ∞）：样本均值收敛到真分布期望", 17, color(BLUE, a0))

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(
            draw,
            (90, 316),
            r"-\mathbb{E}_{p^{*}}[\log p_{\theta}] = H(p^{*}) + \text{KL}(p^{*}\,∥\,p_{\theta}) = H(p^{*}, p_{\theta})",
            23,
            color(WHITE if step in (1, 2) else MUTED, a1),
        )
        if step >= 2:
            a2 = progress(elapsed, 0.50) if step == 2 else 1.0
            draw.line((258, 336, 258, 349), fill=color(GOLD, 0.75 * a2), width=1)
            label(draw, (258, 353), "与 θ 无关", 15, color(GOLD, a2), anchor="mt")
            draw.line((402, 336, 402, 349), fill=color(CORAL, 0.75 * a2), width=1)
            label(draw, (402, 353), "信息距离 ≥ 0", 15, color(CORAL, a2), anchor="mt")

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (90, 396), "为什么 KL ≥ 0？（Jensen 不等式，log 为凹函数）", 17, color(MINT, a3), "sans_bold")
        formula(
            draw,
            (90, 448),
            r"-\text{KL}(p^{*}∥p_{\theta}) = \mathbb{E}_{p^{*}}\left[\log\frac{p_{\theta}}{p^{*}}\right] \le \log\mathbb{E}_{p^{*}}\left[\frac{p_{\theta}}{p^{*}}\right]",
            22,
            color(WHITE if step == 3 else MUTED, a3),
        )
    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        formula(
            draw,
            (242, 502),
            r"= \log \sum_{x} p_{\theta}(x) = \log 1 = 0",
            25,
            color(MINT, a4),
        )
        formula(
            draw,
            (90, 558),
            r"\max_{\theta}\, ℓ(\theta)  \Leftrightarrow  \min_{\theta}\,\text{KL}(p^{*}\,∥\,p_{\theta})  \Leftrightarrow  \min_{\theta}\, H(p^{*}, p_{\theta})",
            22,
            color(GOLD, a4),
        )

    # Right geometric visualization (x = 696..1130): True p* vs Model p_theta
    pbox = (696, 250, 1126, 480)
    rx0, ry0, rx1, ry1 = pbox
    xs = np.linspace(-4.0, 4.0, 220)

    misspec = (step == 5)
    if misspec:
        # Bimodal true distribution vs unimodal Gaussian KL projection
        p_true = 0.52 * _norm_pdf(xs, -1.25, 0.65) + 0.48 * _norm_pdf(xs, 1.35, 0.72)
        # Moment-matched Gaussian = exact KL(p* || N(mu, sig^2)) minimizer!
        mu_proj = float(np.trapezoid(xs * p_true, xs))
        var_proj = float(np.trapezoid(((xs - mu_proj) ** 2) * p_true, xs))
        a_m = progress(elapsed, 0.90)
        mu_cur = -1.6 * (1.0 - a_m) + mu_proj * a_m
        sig_cur = 0.85 * (1.0 - a_m) + math.sqrt(var_proj) * a_m
        p_mod = _norm_pdf(xs, mu_cur, sig_cur)
        title_r = "模型误设：仍找到 KL 最近投影"
        sub_r = "真分布双峰、模型单峰 → 覆盖两峰的最近高斯"
    else:
        p_true = _norm_pdf(xs, 0.25, 0.88)
        # Model slides smoothly closer to p* as steps progress
        if step == 0:
            s_t = 0.0
        elif step == 1:
            s_t = 0.35 * progress(elapsed, 0.90)
        elif step == 2:
            s_t = 0.35 + 0.40 * progress(elapsed, 0.90)
        elif step == 3:
            s_t = 0.75
        else:
            s_t = 0.75 + 0.25 * progress(elapsed, 0.90)
        mu_cur = -1.45 * (1.0 - s_t) + 0.25 * s_t
        sig_cur = 1.42 * (1.0 - s_t) + 0.88 * s_t
        p_mod = _norm_pdf(xs, mu_cur, sig_cur)
        title_r = "几何直觉：拉近模型与真分布"
        sub_r = "金线：真分布    蓝线：模型分布    红区：差异"

    kl_val = float(np.trapezoid(p_true * np.log(np.maximum(p_true, 1e-12) / np.maximum(p_mod, 1e-12)), xs))
    ymax = max(float(np.max(p_true)), float(np.max(p_mod)), 0.48)

    label(draw, (rx0, 200), title_r, 20, MINT if misspec else WHITE, "sans_bold")
    label(draw, (rx0, 228), sub_r, 15, MUTED)
    draw_axis(draw, pbox, x_ticks=(), show_y=False)

    def _paint_kl(d, m, s):
        to_x = lambda v: rx0 + ((v + 4.0) / 8.0) * (rx1 - rx0)
        to_y = lambda v: ry1 - (v / ymax) * (ry1 - ry0) * 0.88
        pts_t = [(to_x(float(x)), to_y(float(y))) for x, y in zip(xs, p_true)]
        pts_m = [(to_x(float(x)), to_y(float(y))) for x, y in zip(xs, p_mod)]
        # Coral discrepancy fill between curves
        poly = [m(*pt) for pt in pts_t] + [m(*pt) for pt in reversed(pts_m)]
        d.polygon(poly, fill=(*CORAL, 58))
        d.line([m(*pt) for pt in pts_t], fill=(*GOLD, 245), width=3 * s, joint="curve")
        d.line([m(*pt) for pt in pts_m], fill=(*BLUE, 245), width=3 * s, joint="curve")

    aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_kl)

    kl_col = MINT if kl_val < 0.03 else CORAL
    formula(
        draw,
        (rx0 + 10, 508),
        r"\text{KL}(p^{*}\,∥\,p_{\theta}) = " + f"{max(0.0, kl_val):.3f}" + r"\,\text{ nats}",
        21,
        kl_col,
    )
    if misspec:
        label(draw, (rx0 + 10, 536), "White (1982)：唯一极值下一致收敛至 KL 投影", 15, MUTED)
