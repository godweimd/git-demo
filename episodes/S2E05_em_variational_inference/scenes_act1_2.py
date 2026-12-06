"""Act 1 & Act 2 animated scenes for S2E05 (history through variational inference bridge)."""

import math
from functools import lru_cache

import numpy as np

import cinekit as ck

from .sim_check import gmm_em_trace, gmm_log_likelihood, norm_pdf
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
# Cached real numerical data (100% consistent with sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _gmm_data_and_trace():
    rng = np.random.default_rng(42)
    x_a = rng.normal(-1.8, 0.80, size=27)
    x_b = rng.normal(1.9, 0.85, size=33)
    x = np.concatenate([x_a, x_b])
    true_z = np.concatenate([np.zeros(27, dtype=int), np.ones(33, dtype=int)])
    trace = gmm_em_trace(x, init_params=(0.50, -0.35, 0.45, 1.35, 1.35), n_iters=10)
    # Deterministic y-jitter for 1D rug/swarm display
    rng_j = np.random.default_rng(108)
    jitter = rng_j.uniform(-1.0, 1.0, size=len(x))
    return x, true_z, jitter, trace


@lru_cache(maxsize=1)
def _em_slice_curves():
    """Exact 1D parameter slice ll(theta) and tangent ELBO curves (matches sim_check.py)."""
    x, _, _, _ = _gmm_data_and_trace()
    thetas = np.linspace(-0.45, 3.15, 220)

    def ll_at(th):
        return gmm_log_likelihood(x, 0.55, -1.8, th, 0.80, 0.85)

    def resp_at(th):
        pa = 0.45 * norm_pdf(x, -1.8, 0.80)
        pb = 0.55 * norm_pdf(x, th, 0.85)
        return pb / (pa + pb + 1e-300)

    def elbo_at(th, gamma):
        log_pa = np.log(0.45 * norm_pdf(x, -1.8, 0.80) + 1e-300)
        log_pb = np.log(0.55 * norm_pdf(x, th, 0.85) + 1e-300)
        qa = np.clip(1.0 - gamma, 1e-15, 1.0)
        qb = np.clip(gamma, 1e-15, 1.0)
        return float(np.sum(qa * (log_pa - np.log(qa)) + qb * (log_pb - np.log(qb))))

    th0 = 0.25
    g0 = resp_at(th0)
    th1 = float(np.sum(g0 * x) / np.sum(g0))
    g1 = resp_at(th1)
    th2 = float(np.sum(g1 * x) / np.sum(g1))

    lls = np.array([ll_at(float(th)) for th in thetas])
    e0 = np.array([elbo_at(float(th), g0) for th in thetas])
    e1 = np.array([elbo_at(float(th), g1) for th in thetas])
    return {
        "thetas": thetas,
        "lls": lls,
        "e0": e0,
        "e1": e1,
        "th0": th0,
        "th1": th1,
        "th2": th2,
        "ll0": ll_at(th0),
        "e0_th1": elbo_at(th1, g0),
        "ll1": ll_at(th1),
        "e1_th2": elbo_at(th2, g1),
        "ll2": ll_at(th2),
    }


def _lerp_rgb(c0, c1, frac):
    f = ck.clamp(float(frac), 0.0, 1.0)
    return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))


# ---------------------------------------------------------------------------
# Scene 1: history (1894 Pearson -> 1906 Jensen -> 1977 Dempster-Laird-Rubin)
# ---------------------------------------------------------------------------


def _draw_archival_paper_medallion(draw, cx, cy, width, height, alpha, accent):
    """Minimalist museum-grade oval archival monograph emblem for JRSS-B 1977 EM paper."""
    if alpha <= 0.01:
        return
    rx, ry = width * 0.45, height * 0.45

    def _paint(d, m, s):
        p0 = m(cx - rx, cy - ry)
        p1 = m(cx + rx, cy + ry)
        d.ellipse((*p0, *p1), fill=(15, 22, 34, int(235 * alpha)), outline=(*accent, int(185 * alpha)), width=2 * s)
        # Subtle inner filigree ring
        p2 = m(cx - rx + 8, cy - ry + 8)
        p3 = m(cx + rx - 8, cy + ry - 8)
        d.ellipse((*p2, *p3), outline=(*FAINT, int(150 * alpha)), width=1 * s)
        # Delicate horizontal rule inside medallion
        d.line((*m(cx - 46, cy - 18), *m(cx + 46, cy - 18)), fill=(*accent, int(120 * alpha)), width=1 * s)
        d.line((*m(cx - 46, cy + 36), *m(cx + 46, cy + 36)), fill=(*accent, int(120 * alpha)), width=1 * s)

    aa_overlay(draw, (cx - width // 2 - 6, cy - height // 2 - 6, cx + width // 2 + 6, cy + height // 2 + 6), _paint)
    label(draw, (cx, cy - 46), "JRSS · Series B", 15, color(accent, alpha), role="math_bold", anchor="mm")
    label(draw, (cx, cy - 30), "Vol. 39 · 1977", 13, color(MUTED, alpha), role="sans", anchor="mm")
    label(draw, (cx, cy + 8), "EM", 38, color(WHITE, alpha), role="serif_heavy", anchor="mm")
    label(draw, (cx, cy + 48), "Dempster · Laird", 12, color(MUTED, alpha), role="sans", anchor="mm")
    label(draw, (cx, cy + 63), "& Rubin", 12, color(MUTED, alpha), role="sans", anchor="mm")


def draw_history(draw, step, elapsed, t):
    heading(draw, "从混杂螃蟹到 EM")
    subheading(draw, "跨越八十余年的“隐变量推断”接力", "第一幕 · 历史谜题")

    line_y = 452
    xs = [258, 606, 954]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 1:
        p1 = progress(elapsed, 0.75) if step == 1 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=GOLD, width=3)
    if step >= 2:
        p2 = progress(elapsed, 0.75) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=MINT, width=3)

    milestones = [
        ("pearson", "1894", "卡尔·皮尔逊", "Phil. Trans. R. Soc. A", "拆解千只混合螃蟹，手解九次方程", BLUE),
        ("jensen", "1906", "约汉·詹森", "Acta Mathematica", "写下凸函数不等式，埋下钥匙", GOLD),
        ("dlr", "1977", "登普斯特·莱尔德·鲁宾", "哈佛大学 · JRSS-B", "统一命名 EM 算法，证明单调上升", MINT),
    ]

    for idx, (key, year, name, work, desc, accent) in enumerate(milestones):
        if idx > step:
            continue
        a = progress(elapsed, 0.65) if idx == step else 1.0
        cx = xs[idx]
        is_active = (idx == step) or (step == 3)

        if key == "dlr":
            _draw_archival_paper_medallion(
                draw, cx, 308, 168, 196, a * (1.0 if is_active else 0.80), accent if is_active else FAINT
            )
        else:
            paste_portrait(
                draw,
                key,
                cx,
                308,
                width=168,
                height=196,
                alpha=a * (1.0 if is_active else 0.78),
                ring_color=accent if is_active else FAINT,
                ring_alpha=180 if is_active else 95,
            )

        pulse = 1.0 + 0.14 * math.sin(t * 2.6 + idx) if is_active else 1.0

        def _dot(d, m, s, _cx=cx, _col=accent, _a=a, _p=pulse):
            r = 7.0 * _p
            d.ellipse((*m(_cx - r, line_y - r), *m(_cx + r, line_y + r)), fill=(*_col, int(255 * _a)))

        aa_overlay(draw, (cx - 14, line_y - 14, cx + 14, line_y + 14), _dot)

        label(draw, (cx, line_y - 26), year, 22, color(accent, a), role="math_bold", anchor="ms")
        label(draw, (cx, line_y + 28), name, 21, color(WHITE, a), role="serif_heavy", anchor="ms")
        label(draw, (cx, line_y + 56), work, 16, color(MUTED, a), role="sans", anchor="ms")
        label(draw, (cx, line_y + 82), desc, 16, color(accent if is_active else MUTED, a), role="sans", anchor="ms")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        formula(
            draw,
            (580, 584),
            r"\log p_\theta(x) = \text{ELBO}(q, \theta) + D_{\text{KL}}(q(z) ‖ p_\theta(z|x))",
            27,
            color(WHITE, a3),
            anchor="mm",
            color_map={"p": BLUE, "x": BLUE, "q": GOLD, "z": GOLD, "θ": VIOLET, "D": CORAL},
        )


# ---------------------------------------------------------------------------
# Scene 2: hidden_puzzle (Chicken-and-egg deadlock with 60 bimodal points)
# ---------------------------------------------------------------------------


def draw_hidden_puzzle(draw, step, elapsed, t):
    heading(draw, "鸡生蛋的死锁")
    subheading(draw, "60 个失去分组标签的观测点：为什么直接极大似然会卡死？", "第一幕 · 直觉冲突")

    x, true_z, jitter, _ = _gmm_data_and_trace()
    ax_box = (96, 226, 1084, 396)
    x0, y0, x1, y1 = ax_box
    xmin, xmax = -4.2, 4.5
    draw_axis(
        draw,
        ax_box,
        x_ticks=(((0.0 - xmin) / (xmax - xmin), "0"), ((-2.0 - xmin) / (xmax - xmin), "-2"), ((2.0 - xmin) / (xmax - xmin), "+2")),
        show_y=False,
    )
    label(draw, (x1, y1 + 24), "观测值 x", 16, MUTED, role="sans", anchor="rt")

    def to_px(xv, dens=0.0):
        px = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (dens / 0.34) * (y1 - y0)
        return px, py

    xs_grid = np.linspace(xmin, xmax, 260)
    ca_pdf = 0.45 * norm_pdf(xs_grid, -1.8, 0.80)
    cb_pdf = 0.55 * norm_pdf(xs_grid, 1.9, 0.85)
    mix_pdf = ca_pdf + cb_pdf

    # Reveal fraction for curves & point colors
    a_step = progress(elapsed, 0.65)
    show_true_colors = 1.0 if step == 1 else (0.0 if step in (0, 3) else 0.72 * a_step)
    if step == 1:
        show_true_colors = a_step

    def _paint_stage(d, m, s):
        # Always draw faint total mixture envelope in step 0/3 to hint hidden structure
        if step == 0:
            pts_m = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, mix_pdf)]
            draw_dashed_line(d, pts_m[0], pts_m[0], (*MUTED, 0))
            d.line(pts_m, fill=(*MUTED, int(90 * a_step)), width=2 * s)
        if step in (1, 2):
            c_alpha = int(235 * (a_step if step == 1 else 1.0))
            pts_a = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, ca_pdf)]
            pts_b = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, cb_pdf)]
            d.polygon([m(x0, y1)] + pts_a + [m(x1, y1)], fill=(*BLUE, int(36 * (c_alpha / 255))))
            d.polygon([m(x0, y1)] + pts_b + [m(x1, y1)], fill=(*GOLD, int(36 * (c_alpha / 255))))
            d.line(pts_a, fill=(*BLUE, c_alpha), width=3 * s)
            d.line(pts_b, fill=(*GOLD, c_alpha), width=3 * s)
        elif step == 3:
            pts_m = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, mix_pdf)]
            d.line(pts_m, fill=(*CORAL, int(190 * a_step)), width=3 * s)

        # Draw 60 observed points hovering gently along rug
        for i, (xv, zv, jy) in enumerate(zip(x, true_z, jitter)):
            px, _ = to_px(float(xv), 0.0)
            py = y1 - 24 - jy * 14 + 2.2 * math.sin(t * 1.9 + i * 0.45)
            if step == 2:
                # Posterior responsibility coloring
                pa = 0.45 * norm_pdf(xv, -1.8, 0.80)
                pb = 0.55 * norm_pdf(xv, 1.9, 0.85)
                resp = float(pb / (pa + pb + 1e-12))
                col = _lerp_rgb(BLUE, GOLD, resp)
            elif step == 1:
                col = _lerp_rgb((196, 206, 222), GOLD if zv == 1 else BLUE, show_true_colors)
            else:
                col = (196, 206, 222)
            r = 5.2
            d.ellipse((*m(px - r, py - r), *m(px + r, py + r)), fill=(*col, 230), outline=(*INK, 190), width=1 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_stage)

    # Lower half: step-by-step deadlock narrative
    if step == 0:
        label(draw, (96, 456), "观测到：60 个样本点 x1, …, x60", 24, color(WHITE, a_step), role="sans_bold")
        label(draw, (96, 496), "丢失了：每个点究竟来自哪一群？隐变量 z ∈ {A, B} 看不见。", 22, color(GOLD, a_step))
    elif step == 1:
        label(draw, (96, 448), "假设一：上帝先剧透隐标签 z", 22, color(BLUE, a_step), role="sans_bold")
        formula(
            draw,
            (96, 502),
            r"\hat\mu_k = \frac{1}{n_k}\sum_{z_i = k} x_i, \qquad \hat\sigma_k^2 = \frac{1}{n_k}\sum_{z_i = k}(x_i - \hat\mu_k)^2",
            28,
            color(WHITE, a_step),
        )
        label(draw, (96, 558), "→ 退化回 S2E01 普通最大似然，一秒闭式解出参数 θ！", 20, color(MINT, a_step))
    elif step == 2:
        label(draw, (96, 448), "假设二：上帝先剧透分布参数", 22, color(GOLD, a_step), role="sans_bold")
        formula(draw, (396, 459), r"\theta = (\mu_A, \mu_B, \sigma_A, \sigma_B, \pi)", 22, color(GOLD, a_step))
        formula(
            draw,
            (96, 504),
            r"p_\theta(z_i = B \mid x_i) = \frac{\pi_B\,\mathcal{N}(x_i; \mu_B, \sigma_B^2)}{\pi_A\,\mathcal{N}(x_i; \mu_A, \sigma_A^2) + \pi_B\,\mathcal{N}(x_i; \mu_B, \sigma_B^2)}",
            25,
            color(WHITE, a_step),
        )
        label(draw, (96, 560), "→ 退化回 S2E03 贝叶斯后验，立刻算出软归属概率！", 20, color(MINT, a_step))
    else:
        label(draw, (96, 442), "现实死锁：z 与 θ 两头未知！直接边缘化隐变量：", 22, color(CORAL, a_step), role="sans_bold")
        formula(
            draw,
            (96, 498),
            r"L(\theta) = \sum_{i=1}^{n} \log \left(\sum_{z_i} p_\theta(x_i, z_i)\right)",
            34,
            color(WHITE, a_step),
        )
        # Coral callout highlight around log(sum)
        label(draw, (704, 488), "← 对数里锁着求和号！", 22, color(CORAL, a_step), role="sans_bold")
        label(draw, (704, 520), "求导后所有参数互相耦合，无解析解", 19, color(MUTED, a_step))


# ---------------------------------------------------------------------------
# Scene 3: jensen_key (Concave ln(u) chord geometry + numeric 0.824 vs 0.530)
# ---------------------------------------------------------------------------


def draw_jensen_key(draw, step, elapsed, t):
    heading(draw, "詹森不等式：撬开对数的钥匙")
    subheading(draw, "1906 年的凸函数几何：把 log 推进求和号里面", "第二幕 · 核心引理")

    # Left column: formula progression
    lx = 88
    if step == 0:
        a0 = progress(elapsed, 0.55)
        label(draw, (lx, 250), "眼前的障碍：", 22, color(MUTED, a0))
        formula(draw, (lx, 306), r"\log \left(\sum_z p_\theta(x, z)\right)", 36, color(CORAL, a0))
        label(draw, (lx, 376), "若能把对数搬进求和号内部，", 22, color(WHITE, a0))
        label(draw, (lx, 412), "乘法变加法，求导瞬间解耦！", 22, color(MINT, a0), role="sans_bold")
    else:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 224), "严格上凸（凹）函数 f(u) = ln u：", 20, color(BLUE, a1), role="sans_bold")
        formula(
            draw,
            (lx, 276),
            r"\ln(w_1 u_1 + w_2 u_2) \ge w_1 \ln u_1 + w_2 \ln u_2",
            25,
            color(WHITE, a1),
        )
        if step >= 2:
            a2 = progress(elapsed, 0.55) if step == 2 else 1.0
            label(draw, (lx, 336), "数值实测（u1=0.6, u2=3.4, 权重 0.4 / 0.6）：", 18, color(MUTED, a2))
            label(draw, (lx, 370), "均值  E[U] = 0.4×0.6 + 0.6×3.4 = 2.28", 19, color(WHITE, a2))
            label(draw, (lx, 404), "曲线高  ln(E[U]) = ln(2.28) = 0.824", 20, color(MINT, a2), role="sans_bold")
            label(draw, (lx, 436), "弦上高  E[ln U]  = 0.530", 20, color(GOLD, a2), role="sans_bold")
            label(draw, (lx + 300, 436), "间隙 Δ = 0.294 > 0", 19, color(CORAL, a2), role="sans_bold")
        if step >= 3:
            a3 = progress(elapsed, 0.60)
            label(draw, (lx, 488), "推广到任意概率分布 q(z)（Σ q(z) = 1）：", 19, color(GOLD, a3), role="sans_bold")
            formula(
                draw,
                (lx, 544),
                r"\ln \left(\sum_z q(z)\,u(z)\right) \ge \sum_z q(z)\,\ln u(z)",
                28,
                color(MINT, a3),
                color_map={"q": GOLD, "z": GOLD},
            )

    # Right stage: smooth 3x AA concave ln(u) curve + chord + vertical gap
    ax_box = (696, 224, 1116, 496)
    x0, y0, x1, y1 = ax_box
    u_min, u_max = 0.15, 4.0
    v_min, v_max = -1.25, 1.55

    def to_px(u, v):
        px = x0 + (u - u_min) / (u_max - u_min) * (x1 - x0)
        py = y1 - (v - v_min) / (v_max - v_min) * (y1 - y0)
        return px, py

    _, zy = to_px(u_min, 0.0)
    draw.line((x0, zy, x1, zy), fill=FAINT, width=2)
    draw.line((x0, y0, x0, y1), fill=FAINT, width=2)
    label(draw, (x1 - 4, zy + 20), "u", 18, MUTED, role="math_it", anchor="rt")
    label(draw, (x0 + 8, y0 - 6), "y = ln u", 18, BLUE, role="math_it", anchor="lt")

    for tk in (1, 2, 3):
        tx, _ = to_px(tk, 0.0)
        draw.line((tx, zy - 4, tx, zy + 4), fill=FAINT, width=2)
        # Keep tick "1" cleanly above axis so it never intersects the gold chord
        ty_lbl = zy - 12 if tk == 1 else zy + 24
        anc_lbl = "ms" if tk == 1 else "ms"
        label(draw, (tx, ty_lbl), str(tk), 16, MUTED, role="sans", anchor=anc_lbl)

    us = np.linspace(0.28, 3.92, 240)
    lns = np.log(us)
    u1, u2 = 0.6, 3.4
    v1, v2 = math.log(u1), math.log(u2)

    # Lock exact numerical weights (0.4, 0.6) -> u_bar = 2.28 so figure matches left numbers 100%!
    w1, w2 = 0.4, 0.6
    u_bar = w1 * u1 + w2 * u2
    v_curve = math.log(u_bar)
    v_chord = w1 * v1 + w2 * v2

    curve_a = 0.45 if step == 0 else (progress(elapsed, 0.6) if step == 1 else 1.0)
    chord_a = 0.0 if step == 0 else (progress(elapsed, 0.65) if step == 1 else 1.0)
    gap_a = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    pulse_r = 6.5 + 1.4 * math.sin(t * 2.6)

    def _paint_jensen(d, m, s):
        pts = [m(*to_px(float(u), float(v))) for u, v in zip(us, lns)]
        # Filled lens between curve and chord
        if chord_a > 0.02:
            sub_u = np.linspace(u1, u2, 90)
            pts_arc = [m(*to_px(float(u), math.log(float(u)))) for u in sub_u]
            d.polygon(pts_arc + [m(*to_px(u2, v2)), m(*to_px(u1, v1))], fill=(*MINT, int(26 * chord_a)))
            d.line((*m(*to_px(u1, v1)), *m(*to_px(u2, v2))), fill=(*GOLD, int(240 * chord_a)), width=3 * s)
            for ux, vx in ((u1, v1), (u2, v2)):
                px, py = to_px(ux, vx)
                d.ellipse((*m(px - 6, py - 6), *m(px + 6, py + 6)), fill=(*GOLD, int(250 * chord_a)))

        d.line(pts, fill=(*BLUE, int(250 * curve_a)), width=3 * s)

        if gap_a > 0.02:
            pc = to_px(u_bar, v_curve)
            pl = to_px(u_bar, v_chord)
            pz = to_px(u_bar, 0.0)
            draw_dashed_line(d, m(*pz), m(*pl), (*FAINT, int(200 * gap_a)), width=2 * s, dash=6 * s, gap=5 * s)
            d.line((*m(*pl), *m(*pc)), fill=(*CORAL, int(245 * gap_a)), width=4 * s)
            d.ellipse((*m(pc[0] - pulse_r - 4, pc[1] - pulse_r - 4), *m(pc[0] + pulse_r + 4, pc[1] + pulse_r + 4)),
                      outline=(*MINT, int(95 * gap_a)), width=2 * s)
            d.ellipse((*m(pc[0] - 6.5, pc[1] - 6.5), *m(pc[0] + 6.5, pc[1] + 6.5)), fill=(*MINT, int(255 * gap_a)))
            d.ellipse((*m(pl[0] - 6.5, pl[1] - 6.5), *m(pl[0] + 6.5, pl[1] + 6.5)), fill=(*GOLD, int(255 * gap_a)))

    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 12, y1 + 12), _paint_jensen)

    if step >= 2:
        pc = to_px(u_bar, v_curve)
        pl = to_px(u_bar, v_chord)
        pz = to_px(u_bar, 0.0)
        label(draw, (pc[0] - 10, pc[1] - 24), "ln(E[U]) = 0.824", 16, color(MINT, gap_a), role="math_bold", anchor="rm")
        label(draw, (pl[0] + 12, pl[1] + 12), "E[ln U] = 0.530", 16, color(GOLD, gap_a), role="math_bold", anchor="lm")
        label(draw, (pz[0] + 6, zy + 24), "2.28", 15, color(CORAL, gap_a), role="math_bold", anchor="lt")


# ---------------------------------------------------------------------------
# Scene 4: elbo_derivation (Zero-skip 4-step proof + animated vertical bar)
# ---------------------------------------------------------------------------


def draw_elbo_derivation(draw, step, elapsed, t):
    heading(draw, "ELBO 恒等式：零跳步推导")
    subheading(draw, "把上一集的 Gibbs 不等式，变成拆解边缘似然的精确等式", "第二幕 · 核心推导")

    lx = 86
    eqs = [
        (r"\log p_\theta(x) = \log \sum_z q(z)\,\frac{p_\theta(x, z)}{q(z)}", 246, 31),
        (r"\ge \sum_z q(z)\,\log\frac{p_\theta(x, z)}{q(z)} \;\equiv\; \text{ELBO}(q, \theta)", 332, 29),
        (r"\log p_\theta(x) - \text{ELBO} = \sum_z q(z)\,\log\frac{q(z)}{p_\theta(z|x)} = D_{\text{KL}}(q ‖ p)", 420, 26),
        (r"\log p_\theta(x) = \text{ELBO}(q, \theta) + D_{\text{KL}}(q(z) ‖ p_\theta(z|x))", 514, 28),
    ]

    max_line = min(step, 3)
    for idx in range(max_line + 1):
        expr, yy, sz = eqs[idx]
        is_new = (step == idx)
        is_focus = is_new or (step == 4 and idx == 3)
        a_l = progress(elapsed, 0.58) if is_new else 1.0
        base_c = MINT if idx == 3 else (WHITE if is_focus else MUTED)
        formula(
            draw,
            (lx, yy),
            expr,
            sz,
            color(base_c, a_l),
            color_map={"p": BLUE, "x": BLUE, "q": GOLD, "z": GOLD, "θ": VIOLET, "D": CORAL},
        )
        if idx == 0 and step == 0:
            label(draw, (lx, 286), "① 引入任意分布 q(z)，分子分母同乘同除", 17, color(GOLD, a_l))
        elif idx == 1 and step == 1:
            label(draw, (lx, 372), "② 套用詹森不等式，对数进入求和号 → 证据下界 ELBO", 17, color(MINT, a_l))
        elif idx == 2 and step == 2:
            label(draw, (lx, 460), "③ 代入 p(x,z) = p(z|x)·p(x) 作差，间隙精确等于反向 KL", 17, color(CORAL, a_l))
        elif idx == 3 and step >= 3:
            formula(
                draw,
                (lx, 566),
                r"\text{④ 由 S2E04 Gibbs 不等式：} D_{\text{KL}} \ge 0\text{，仅当 } q(z) = p(z|x) \text{ 取零}",
                19,
                color(MINT, a_l),
            )

    # Right side: exact discrete 2-state vertical stacked decomposition (matches sim_check.py)
    # p(x, z0)=0.12, p(x, z1)=0.28 -> log p(x) = -0.9163 (fixed ceiling!)
    bar_x0, bar_x1 = 918, 1026
    bar_top, bar_bot = 248, 486
    # Map values from [-1.65, -0.9163] linearly to [bar_bot, bar_top]
    v_floor, v_ceil = -1.65, -0.9163

    def val_to_y(val):
        frac = ck.clamp((val - v_floor) / (v_ceil - v_floor), 0.0, 1.0)
        return bar_bot - frac * (bar_bot - bar_top)

    # Animate q moving from bad (0.80,0.20) -> mid (0.50,0.50) -> exact posterior (0.30,0.70)
    if step < 3:
        q0_val = 0.80
    elif step == 3:
        q0_val = 0.80 - 0.30 * progress(elapsed, 1.1)
    else:
        # Smooth slide down to exact posterior 0.30 with subtle hold
        p4 = progress(elapsed, 1.4)
        q0_val = 0.50 - 0.20 * p4

    q1_val = 1.0 - q0_val
    joint = (0.12, 0.28)
    post = (0.30, 0.70)
    elbo_v = q0_val * math.log(joint[0] / q0_val) + q1_val * math.log(joint[1] / q1_val)
    kl_v = q0_val * math.log(q0_val / post[0]) + q1_val * math.log(q1_val / post[1])

    bar_a = 0.35 if step < 2 else (progress(elapsed, 0.6) if step == 2 else 1.0)
    y_split = val_to_y(elbo_v)

    def _paint_bar(d, m, s):
        # Ceiling line log p(x)
        d.line((*m(bar_x0 - 26, bar_top), *m(bar_x1 + 26, bar_top)), fill=(*BLUE, int(245 * bar_a)), width=3 * s)
        # Bottom segment: ELBO (MINT)
        d.rectangle((*m(bar_x0, y_split), *m(bar_x1, bar_bot)), fill=(*MINT, int(195 * bar_a)))
        # Top segment: KL gap (CORAL)
        if y_split - bar_top > 1.5:
            d.rectangle((*m(bar_x0, bar_top), *m(bar_x1, y_split)), fill=(*CORAL, int(190 * bar_a)))
        d.line((*m(bar_x0, y_split), *m(bar_x1, y_split)), fill=(*WHITE, int(230 * bar_a)), width=2 * s)

    aa_overlay(draw, (bar_x0 - 32, bar_top - 10, bar_x1 + 32, bar_bot + 10), _paint_bar)

    label(draw, ((bar_x0 + bar_x1) / 2, bar_top - 22), "log p(x) = -0.92", 18, color(BLUE, bar_a), role="math_bold", anchor="ms")
    label(draw, (bar_x1 + 14, (y_split + bar_bot) / 2), f"ELBO\n{elbo_v:.2f}", 16, color(MINT, bar_a), role="sans_bold", anchor="lm")
    if kl_v > 0.015:
        label(draw, (bar_x1 + 14, (bar_top + y_split) / 2), f"KL = {kl_v:.2f}", 16, color(CORAL, bar_a), role="sans_bold", anchor="lm")
    else:
        label(draw, (bar_x1 + 14, bar_top + 12), "KL = 0 !", 18, color(MINT, bar_a), role="math_bold", anchor="lm")

    q_tag = f"q = ({q0_val:.2f}, {q1_val:.2f})"
    label(draw, ((bar_x0 + bar_x1) / 2, bar_bot + 18), q_tag, 16, color(GOLD, bar_a), role="math_bold", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 5: em_ascent (Real 1D slice touching lower-bound curve + monotonicity)
# ---------------------------------------------------------------------------


def draw_em_ascent(draw, step, elapsed, t):
    heading(draw, "EM 算法：交替抬升证据下界")
    subheading(draw, "E 步把下界贴上真值，M 步滑向顶点，每一步似然绝不倒退", "第二幕 · 坐标上升")

    sim = _em_slice_curves()
    thetas = sim["thetas"]
    lls, e0, e1 = sim["lls"], sim["e0"], sim["e1"]
    th0, th1, th2 = sim["th0"], sim["th1"], sim["th2"]

    ax_box = (102, 234, 686, 518)
    x0, y0, x1, y1 = ax_box
    th_min, th_max = -0.45, 3.15
    y_min, y_max = -225.0, -90.0

    draw_axis(
        draw,
        ax_box,
        x_ticks=(),
        y_ticks=((0.15, "-205"), (0.55, "-150"), (0.91, "-102")),
        x_label="参数 θ",
        y_label="对数似然 L(θ)",
    )
    # Render crisp mathematical x-ticks hiding theta^(2) until step >= 4
    tick_specs = [(0.25, r"\theta^{(0)}"), (1.70, r"\theta^{(1)}")]
    if step >= 4:
        tick_specs.append((2.01, r"\theta^{(2)}"))
    for th_tk, tex_tk in tick_specs:
        tx = x0 + (th_tk - th_min) / (th_max - th_min) * (x1 - x0)
        draw.line((tx, y1, tx, y1 + 6), fill=FAINT, width=2)
        formula(draw, (tx, y1 + 22), tex_tk, 17, MUTED, anchor="mm")

    def to_px(th, val):
        px = x0 + (th - th_min) / (th_max - th_min) * (x1 - x0)
        py = y1 - ck.clamp((val - y_min) / (y_max - y_min), 0.0, 1.05) * (y1 - y0)
        return px, py

    a_step = progress(elapsed, 0.65)
    # Sliding animation along M-step 1 (step==2) and M-step 2 (step==4)
    if step == 2:
        th_cur = th0 + (th1 - th0) * progress(elapsed, 1.15)
    elif step >= 3:
        th_cur = th1
    else:
        th_cur = th0

    if step == 4:
        th_cur2 = th1 + (th2 - th1) * progress(elapsed, 1.15)
    else:
        th_cur2 = th1

    def _paint_em(d, m, s):
        # True marginal log-likelihood curve (BLUE)
        pts_ll = [m(*to_px(float(th), float(v))) for th, v in zip(thetas, lls) if v >= y_min]
        d.line(pts_ll, fill=(*BLUE, 250), width=3 * s)

        # Tangent ELBO curve 1 (step >= 1)
        if step >= 1:
            e0_a = a_step if step == 1 else (0.55 if step >= 4 else 1.0)
            pts_e0 = [m(*to_px(float(th), float(v))) for th, v in zip(thetas, e0) if v >= y_min]
            d.line(pts_e0, fill=(*MINT, int(235 * e0_a)), width=3 * s)

            # Tangent dot at theta_0
            p0 = to_px(th0, sim["ll0"])
            draw_dashed_line(d, m(p0[0], y1), m(*p0), (*FAINT, int(180 * e0_a)), width=2 * s, dash=6 * s, gap=5 * s)
            d.ellipse((*m(p0[0] - 6, p0[1] - 6), *m(p0[0] + 6, p0[1] + 6)), fill=(*GOLD, int(255 * e0_a)))

        # M-step 1 climb arrow & new KL gap at theta_1 (step >= 2)
        if step >= 2:
            # Interpolate e0 at th_cur
            v_e0_cur = float(np.interp(th_cur, thetas, e0))
            v_ll_cur = float(np.interp(th_cur, thetas, lls))
            pe = to_px(th_cur, v_e0_cur)
            pl = to_px(th_cur, v_ll_cur)
            draw_dashed_line(d, m(pe[0], y1), m(*pl), (*FAINT, 175), width=2 * s, dash=6 * s, gap=5 * s)
            # Coral KL gap opening up between ELBO and true LL at theta_1
            if pe[1] - pl[1] > 3:
                d.line((*m(*pe), *m(*pl)), fill=(*CORAL, 235), width=4 * s)
            d.ellipse((*m(pe[0] - 6, pe[1] - 6), *m(pe[0] + 6, pe[1] + 6)), fill=(*MINT, 255))
            d.ellipse((*m(pl[0] - 6, pl[1] - 6), *m(pl[0] + 6, pl[1] + 6)), fill=(*BLUE, 255))

        # E-step 2 + M-step 2 curve (step >= 4)
        if step >= 4:
            pts_e1 = [m(*to_px(float(th), float(v))) for th, v in zip(thetas, e1) if v >= y_min]
            d.line(pts_e1, fill=(*GOLD, int(240 * a_step)), width=3 * s)
            v_ll2 = float(np.interp(th_cur2, thetas, lls))
            p2 = to_px(th_cur2, v_ll2)
            draw_dashed_line(d, m(p2[0], y1), m(*p2), (*GOLD, 160), width=2 * s, dash=5 * s, gap=5 * s)
            d.ellipse((*m(p2[0] - 7, p2[1] - 7), *m(p2[0] + 7, p2[1] + 7)), fill=(*GOLD, 255))

    aa_overlay(draw, (x0 - 10, y0 - 10, x1 + 10, y1 + 10), _paint_em)

    # Curve legend near top-left of plot (consistent with E-step q^{(t+1)} indexing!)
    label(draw, (x0 + 20, y0 + 14), "— 真实似然 L(θ)", 16, BLUE, role="sans_bold")
    if step >= 1:
        draw.line((x0 + 20, y0 + 49, x0 + 36, y0 + 49), fill=MINT, width=3)
        formula(draw, (x0 + 44, y0 + 49), r"\text{下界 } \text{ELBO}(q^{(1)}, \theta)", 17, MINT)
    if step >= 4:
        draw.line((x0 + 20, y0 + 76, x0 + 36, y0 + 76), fill=GOLD, width=3)
        formula(draw, (x0 + 44, y0 + 76), r"\text{新下界 } \text{ELBO}(q^{(2)}, \theta)", 17, GOLD)

    # Right column: E-step, M-step, and 2-line monotonicity proof
    rx = 724
    if step >= 1:
        a1 = a_step if step == 1 else 1.0
        label(draw, (rx, 224), "E 步（Expectation · 贴合下界）", 20, color(MINT, a1), role="sans_bold")
        formula(
            draw,
            (rx, 268),
            r"q^{(t+1)}(z) = p(z \mid x;\, \theta^{(t)})",
            25,
            color(WHITE, a1),
        )
        formula(
            draw,
            (rx, 306),
            r"\text{KL 归零：}\text{ELBO}(q^{(t+1)}, \theta^{(t)}) = L(\theta^{(t)})",
            18,
            color(MUTED, a1),
        )

    if step >= 2:
        a2 = a_step if step == 2 else 1.0
        label(draw, (rx, 344), "M 步（Maximization · 爬上顶点）", 20, color(GOLD, a2), role="sans_bold")
        formula(
            draw,
            (rx, 388),
            r"\theta^{(t+1)} = \arg\max_\theta \; \mathbb{E}_{q^{(t+1)}}[\log p_\theta(x, z)]",
            23,
            color(WHITE, a2),
        )
        label(draw, (rx, 420), "对数已在期望内，求导极简闭式解", 16, color(MUTED, a2))

    if step >= 3:
        a3 = a_step if step == 3 else 1.0
        label(draw, (rx, 462), "单调收敛保证（三连不等式）：", 19, color(BLUE, a3), role="sans_bold")
        formula(
            draw,
            (rx, 502),
            r"L(\theta^{(t+1)}) \ge \text{ELBO}(q^{(t+1)}, \theta^{(t+1)})",
            22,
            color(WHITE, a3),
        )
        formula(
            draw,
            (rx + 28, 538),
            r"\ge \text{ELBO}(q^{(t+1)}, \theta^{(t)}) = L(\theta^{(t)})",
            22,
            color(MINT, a3),
        )


# ---------------------------------------------------------------------------
# Scene 6: gmm_em_live (Real 60-point 1D GMM EM convergence + LL ascent inset)
# ---------------------------------------------------------------------------


def draw_gmm_em_live(draw, step, elapsed, t):
    heading(draw, "亲眼看 GMM 拆出双峰")
    subheading(draw, "60 个无标签观测点的真实 EM 迭代（Iter 0 → 10）", "第二幕 · 实操直觉")

    x, _, jitter, trace = _gmm_data_and_trace()
    # Map step 0,1,2,3 to smooth iteration progression: 0 -> 0..1 -> 1..5 -> 5..10
    p = progress(elapsed, 1.35)
    if step == 0:
        f_it = 0.0
    elif step == 1:
        f_it = p * 1.0
    elif step == 2:
        f_it = 1.0 + p * 4.0
    else:
        f_it = 5.0 + p * 5.0

    i0 = int(math.floor(f_it))
    i1 = min(10, i0 + 1)
    frac = f_it - i0
    r0, r1 = trace[i0], trace[i1]
    mu_a = r0["mu_a"] + (r1["mu_a"] - r0["mu_a"]) * frac
    mu_b = r0["mu_b"] + (r1["mu_b"] - r0["mu_b"]) * frac
    sd_a = r0["sd_a"] + (r1["sd_a"] - r0["sd_a"]) * frac
    sd_b = r0["sd_b"] + (r1["sd_b"] - r0["sd_b"]) * frac
    pi_b = r0["pi_b"] + (r1["pi_b"] - r0["pi_b"]) * frac
    ll_now = r0["ll"] + (r1["ll"] - r0["ll"]) * frac
    gamma = r0["gamma"] + (r1["gamma"] - r0["gamma"]) * frac

    # Left main plot: 60 points + evolving A/B Gaussian densities
    ax_box = (96, 250, 720, 516)
    x0, y0, x1, y1 = ax_box
    xmin, xmax = -4.2, 4.5
    draw_axis(
        draw,
        ax_box,
        x_ticks=(((0.0 - xmin) / (xmax - xmin), "0"), ((-2.0 - xmin) / (xmax - xmin), "-2"), ((2.0 - xmin) / (xmax - xmin), "+2")),
        y_ticks=((0.0, "0"), (0.5, "0.20"), (1.0, "0.40")),
        x_label="观测值 x",
        y_label="拟合密度",
    )

    def to_px(xv, dens):
        px = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - ck.clamp(dens / 0.40, 0.0, 1.05) * (y1 - y0)
        return px, py

    xs_grid = np.linspace(xmin, xmax, 260)
    pa_g = (1.0 - pi_b) * norm_pdf(xs_grid, mu_a, sd_a)
    pb_g = pi_b * norm_pdf(xs_grid, mu_b, sd_b)
    pm_g = pa_g + pb_g
    peak_a_dens = float((1.0 - pi_b) * norm_pdf(mu_a, mu_a, sd_a))
    peak_b_dens = float(pi_b * norm_pdf(mu_b, mu_b, sd_b))

    def _paint_gmm(d, m, s):
        pts_a = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, pa_g)]
        pts_b = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, pb_g)]
        pts_m = [m(*to_px(float(xv), float(dv))) for xv, dv in zip(xs_grid, pm_g)]
        d.polygon([m(x0, y1)] + pts_a + [m(x1, y1)], fill=(*BLUE, 42))
        d.polygon([m(x0, y1)] + pts_b + [m(x1, y1)], fill=(*GOLD, 42))
        d.line(pts_a, fill=(*BLUE, 245), width=3 * s)
        d.line(pts_b, fill=(*GOLD, 245), width=3 * s)
        d.line(pts_m, fill=(*WHITE, 130), width=2 * s)

        # Mean marker ticks cleanly capped at each Gaussian peak height (never stabbing readout!)
        px_a, py_a_top = to_px(mu_a, peak_a_dens)
        px_b, py_b_top = to_px(mu_b, peak_b_dens)
        draw_dashed_line(d, m(px_a, py_a_top), m(px_a, y1), (*BLUE, 165), width=2 * s, dash=6 * s, gap=5 * s)
        draw_dashed_line(d, m(px_b, py_b_top), m(px_b, y1), (*GOLD, 165), width=2 * s, dash=6 * s, gap=5 * s)
        d.ellipse((*m(px_a - 4.5, py_a_top - 4.5), *m(px_a + 4.5, py_a_top + 4.5)), fill=(*BLUE, 255))
        d.ellipse((*m(px_b - 4.5, py_b_top - 4.5), *m(px_b + 4.5, py_b_top + 4.5)), fill=(*GOLD, 255))

        # 60 points colored smoothly by responsibility gamma_i
        for i, (xv, gi, jy) in enumerate(zip(x, gamma, jitter)):
            px, _ = to_px(float(xv), 0.0)
            py = y1 - 18 - jy * 11 + 1.8 * math.sin(t * 2.0 + i * 0.4)
            col = _lerp_rgb(BLUE, GOLD, float(gi))
            r = 4.6
            d.ellipse((*m(px - r, py - r), *m(px + r, py + r)), fill=(*col, 235), outline=(*INK, 185), width=1 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_gmm)

    # Readout strip cleanly placed ABOVE plot top with rendered subscripts (zero raw underscores!)
    iter_disp = int(round(f_it))
    ry_hdr = y0 - 24
    label(draw, (x0 + 102, ry_hdr), f"Iter {iter_disp:2d}", 20, MINT, role="math_bold", anchor="lm")
    formula(draw, (x0 + 206, ry_hdr), rf"\mu_A = {mu_a:+.2f}", 20, BLUE, color_map={"μ": BLUE})
    formula(draw, (x0 + 356, ry_hdr), rf"\mu_B = {mu_b:+.2f}", 20, GOLD, color_map={"μ": GOLD})
    formula(draw, (x0 + 506, ry_hdr), rf"\pi_B = {pi_b:.2f}", 20, MUTED, color_map={"π": MUTED})

    # Right chart: Monotone log-likelihood ascent curve shifted left & up for generous Little sigma clearance
    rx_box = (786, 240, 1084, 456)
    rx0, ry0, rx1, ry1 = rx_box
    draw_axis(
        draw,
        rx_box,
        x_ticks=((0.0, "0"), (0.5, "5"), (1.0, "10")),
        y_ticks=((0.0, "-140"), (0.5, "-118"), (1.0, "-96")),
        y_label="对数似然 LL",
    )
    # Center x_label below tick "5" so it stays > 110 px clear of Little sigma!
    label(draw, ((rx0 + rx1) / 2, ry1 + 42), "迭代轮次", 17, MUTED, role="sans", anchor="mt")

    def ll_px(it_v, ll_v):
        px = rx0 + (it_v / 10.0) * (rx1 - rx0)
        py = ry1 - ck.clamp((ll_v - (-140.0)) / (44.0), 0.0, 1.0) * (ry1 - ry0)
        return px, py

    def _paint_ll(d, m, s):
        # Full faint guide
        pts_all = [m(*ll_px(r["iter"], r["ll"])) for r in trace]
        d.line(pts_all, fill=(*FAINT, 150), width=2 * s)

        # Active monotonic climb up to f_it
        active_pts = [m(*ll_px(r["iter"], r["ll"])) for r in trace if r["iter"] <= i0]
        active_pts.append(m(*ll_px(f_it, ll_now)))
        if len(active_pts) >= 2:
            d.line(active_pts, fill=(*MINT, 250), width=3 * s)
        for r in trace:
            if r["iter"] <= i0:
                px, py = ll_px(r["iter"], r["ll"])
                d.ellipse((*m(px - 4, py - 4), *m(px + 4, py + 4)), fill=(*MINT, 240))
        pcx, pcy = ll_px(f_it, ll_now)
        d.ellipse((*m(pcx - 6.5, pcy - 6.5), *m(pcx + 6.5, pcy + 6.5)), fill=(*GOLD, 255))

    aa_overlay(draw, (rx0 - 10, ry0 - 10, rx1 + 10, ry1 + 10), _paint_ll)
    label(draw, (rx0 + 14, ry0 + 12), f"LL = {ll_now:.1f}", 22, MINT, role="math_bold")
    if step >= 3:
        label(draw, (rx0 + 14, ry0 + 44), "ΔLL ≥ 0 每步严格不降", 16, MINT, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: vi_bridge (Intractable posterior -> Variational manifold projection)
# ---------------------------------------------------------------------------


def draw_vi_bridge(draw, step, elapsed, t):
    heading(draw, "变分推断：用简单分布逼近后验")
    subheading(draw, "当高维后验积分算不出时，放弃清零 KL，把推断变成优化问题", "第二幕 · 迈向现代 AI")

    a_step = progress(elapsed, 0.60)

    # Left geometric diagram: True posterior p(z|x) outside variational family Q
    cx, cy = 344, 392

    def _paint_manifold(d, m, s):
        # Smooth tractable variational manifold Q (amber-tinted curved region)
        q_pts = []
        for ang in np.linspace(0, 2 * math.pi, 90):
            rx = 188 + 18 * math.cos(2 * ang)
            ry = 98 + 14 * math.sin(3 * ang)
            q_pts.append(m(cx + rx * math.cos(ang), cy + 56 + ry * math.sin(ang)))
        d.polygon(q_pts, fill=(*GOLD, 24), outline=(*GOLD, 185))
        d.line(q_pts + [q_pts[0]], fill=(*GOLD, 195), width=2 * s)

        # True posterior p_theta(z|x) floating ABOVE manifold Q (complex intractable)
        px_true, py_true = cx - 22, cy - 118
        # Subtle multi-ring contour aura around p(z|x)
        for rad_i, al in ((34, 48), (22, 90)):
            d.ellipse((*m(px_true - rad_i, py_true - rad_i * 0.72), *m(px_true + rad_i, py_true + rad_i * 0.72)),
                      outline=(*BLUE, al), width=2 * s)
        d.ellipse((*m(px_true - 8, py_true - 8), *m(px_true + 8, py_true + 8)), fill=(*BLUE, 255))

        if step >= 1:
            proj_a = a_step if step == 1 else 1.0
            # Optimal q_phi*(z) on boundary of Q
            qx_opt, qy_opt = cx + 12, cy - 36
            # Animated probe q_phi sliding toward optimal projection in step 2
            if step == 2:
                sl = progress(elapsed, 1.2)
                qx_cur = (cx - 110) + (qx_opt - (cx - 110)) * sl
                qy_cur = (cy + 58) + (qy_opt - (cy + 58)) * sl
                # Optimization trail inside Q
                draw_dashed_line(d, m(cx - 110, cy + 58), m(qx_cur, qy_cur), (*MINT, 210), width=3 * s, dash=8 * s, gap=5 * s)
            else:
                qx_cur, qy_cur = qx_opt, qy_opt

            # Reverse KL projection line (CORAL)
            draw_arrow_hi(d, m(qx_cur, qy_cur), m(px_true, py_true), (*CORAL, int(230 * proj_a)), width=3 * s, head_len=12 * s)
            d.ellipse((*m(qx_cur - 7.5, qy_cur - 7.5), *m(qx_cur + 7.5, qy_cur + 7.5)), fill=(*GOLD, int(255 * proj_a)))

    aa_overlay(draw, (110, 218, 578, 576), _paint_manifold)

    formula(draw, (cx - 22, cy - 166), r"\text{真实后验 } p_\theta(z \mid x)", 20, BLUE, anchor="mm", color_map={"p": BLUE, "z": GOLD, "x": BLUE, "θ": VIOLET})
    label(draw, (cx + 12, cy + 52), "简单变分族 Q", 19, GOLD, role="sans_bold", anchor="mm")
    label(draw, (cx + 12, cy + 78), "（如对角高斯族）", 15, MUTED, role="sans", anchor="mm")
    if step >= 1:
        label(draw, (cx + 20, cy - 82), "最小化反向 KL", 17, CORAL, role="sans_bold", anchor="lm")
        formula(draw, (cx + 26, cy - 22), r"q_\phi^*(z)", 20, GOLD, anchor="lm", color_map={"q": GOLD, "z": GOLD, "φ": VIOLET})

    # Right column: Intractability -> Variational projection -> Reconstruction - KL split
    rx = 612
    if step == 0:
        label(draw, (rx, 240), "精确 E 步的死穴：", 22, color(CORAL, a_step), role="sans_bold")
        formula(
            draw,
            (rx, 306),
            r"p_\theta(z \mid x) = \frac{p_\theta(x, z)}{\int p_\theta(x, z)\,dz}",
            34,
            color(WHITE, a_step),
        )
        label(draw, (rx, 376), "当 z 是高维连续隐向量时，", 21, color(WHITE, a_step))
        label(draw, (rx, 412), "分母上的高维积分根本算不出来！", 21, color(CORAL, a_step), role="sans_bold")
    else:
        a1 = a_step if step == 1 else 1.0
        label(draw, (rx, 224), "1998–1999 · 变分推断（Neal & Hinton / Jordan 等）", 18, color(GOLD, a1), role="sans_bold")
        formula(
            draw,
            (rx, 276),
            r"\max_{q_\phi \in Q} \text{ELBO}(q_\phi, \theta) \;\Leftrightarrow\; \min_{q_\phi \in Q} D_{\text{KL}}(q_\phi(z) ‖ p_\theta(z|x))",
            21,
            color(WHITE, a1),
        )
        if step >= 3:
            a3 = a_step if step == 3 else 1.0
            label(draw, (rx, 336), "代入 p(x, z) = p(x|z) p(z)，ELBO 拆成经典两项：", 19, color(MINT, a3), role="sans_bold")
            formula(
                draw,
                (rx, 396),
                r"\text{ELBO}(\theta, \phi) = \mathbb{E}_{q_\phi}[\log p_\theta(x|z)] - D_{\text{KL}}(q_\phi(z) ‖ p(z))",
                21,
                color(WHITE, a3),
                color_map={"p": BLUE, "x": BLUE, "q": GOLD, "z": GOLD, "θ": VIOLET, "φ": VIOLET, "D": CORAL},
            )
            # Clean two-term callouts below
            label(draw, (rx + 126, 444), "▲ 重构贴合项", 18, color(MINT, a3), role="sans_bold")
            label(draw, (rx + 126, 470), "让解码还原尽量逼真", 16, color(MUTED, a3))
            label(draw, (rx + 362, 444), "▲ 先验正则项", 18, color(CORAL, a3), role="sans_bold")
            label(draw, (rx + 362, 470), "把隐空间拉向规整先验", 16, color(MUTED, a3))
        if step >= 4:
            a4 = a_step
            label(draw, (rx, 524), "→ 这场“重构 vs 正则”的拔河，推开了现代生成模型的大门", 18, color(BLUE, a4), role="sans_bold")
