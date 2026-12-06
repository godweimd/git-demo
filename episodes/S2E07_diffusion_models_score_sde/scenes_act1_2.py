"""Act 1 & Act 2 animated scenes for S2E07 (Brown 1827 through Reverse SDE, DSM & Probability Flow ODE)."""

import math
from functools import lru_cache

import numpy as np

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
    draw_curved_arrow_hi,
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


def _beta_t(t, b_min=0.1, b_max=10.0):
    return b_min + t * (b_max - b_min)


def _alpha_bar(t, b_min=0.1, b_max=10.0):
    return math.exp(-(b_min * t + 0.5 * (b_max - b_min) * (t ** 2)))


def _gmm_1d_pdf(x, t):
    ab = _alpha_bar(t)
    sa = math.sqrt(ab)
    var_noise = 1.0 - ab
    comps = [(0.40, -1.15, 0.28), (0.60, 0.767, 0.30)]
    pdf = np.zeros_like(x, dtype=np.float64)
    for w, mu0, s0 in comps:
        mu_t = sa * mu0
        var_t = ab * (s0 ** 2) + var_noise
        pdf += w * np.exp(-0.5 * ((x - mu_t) ** 2) / var_t) / math.sqrt(2.0 * math.pi * var_t)
    return pdf


def _gmm_2d_pdf_and_score(pts, t):
    ab = _alpha_bar(t)
    sa = math.sqrt(ab)
    var_noise = 1.0 - ab
    comps = [
        (0.45, np.array([-2.0, -0.7]), 0.48),
        (0.55, np.array([2.0, 0.7]), 0.52),
    ]
    pts = np.asarray(pts, dtype=np.float64)
    log_ws = []
    grads = []
    pdf = np.zeros(pts.shape[:-1], dtype=np.float64)
    for w, mu0, s0 in comps:
        mu_t = sa * mu0
        var_t = ab * (s0 ** 2) + var_noise
        diff = pts - mu_t
        sq = np.sum(diff ** 2, axis=-1)
        p_comp = w * np.exp(-0.5 * sq / var_t) / (2.0 * math.pi * var_t)
        pdf += p_comp
        log_p = math.log(w) - math.log(2.0 * math.pi * var_t) - 0.5 * sq / var_t
        log_ws.append(log_p)
        grads.append(-diff / var_t)
    log_ws = np.stack(log_ws, axis=-1)
    m = np.max(log_ws, axis=-1, keepdims=True)
    ws = np.exp(log_ws - m)
    ws /= np.sum(ws, axis=-1, keepdims=True)
    grads = np.stack(grads, axis=-2)
    score = np.sum(ws[..., :, None] * grads, axis=-2)
    return pdf, score


@lru_cache(maxsize=1)
def _brownian_cache():
    """Exact 400-particle 2D Brownian motion matching sim_check.py."""
    rng = np.random.default_rng(1905)
    n_particles, n_steps, dt, D = 400, 200, 0.05, 0.5
    sigma = math.sqrt(2.0 * D * dt)
    steps = rng.normal(0.0, sigma, size=(n_particles, n_steps, 2))
    pos = np.concatenate([np.zeros((n_particles, 1, 2)), np.cumsum(steps, axis=1)], axis=1)
    ts = np.arange(n_steps + 1) * dt
    msd_x = np.mean(pos[:, :, 0] ** 2, axis=0)
    theory_x = 2.0 * D * ts
    return {"pos": pos, "ts": ts, "msd_x": msd_x, "theory_x": theory_x}


@lru_cache(maxsize=1)
def _reverse_sim_cache():
    """Exact 2D Reverse SDE (100 steps) and Probability Flow ODE (20 steps) trajectories."""
    rng = np.random.default_rng(2021)
    n = 2000
    x0_noise = rng.normal(0.0, 1.0, size=(n, 2))

    # Store full trajectories for a representative subset of 28 particles, plus snapshots for 240 particles
    x_sde = x0_noise.copy()
    ts_sde = np.linspace(1.0, 0.002, 101)
    sde_hist = np.empty((len(ts_sde), 240, 2), dtype=np.float64)
    sde_hist[0] = x_sde[:240]
    for i in range(len(ts_sde) - 1):
        tc, tn = ts_sde[i], ts_sde[i + 1]
        dt = tn - tc
        b = _beta_t(tc)
        _, score = _gmm_2d_pdf_and_score(x_sde, tc)
        drift = -0.5 * b * x_sde - b * score
        noise = rng.normal(0.0, 1.0, size=x_sde.shape) if i < len(ts_sde) - 2 else 0.0
        x_sde = x_sde + drift * dt + math.sqrt(b * abs(dt)) * noise
        sde_hist[i + 1] = x_sde[:240]

    x_ode = x0_noise.copy()
    ts_ode = np.linspace(1.0, 0.002, 21)
    ode_hist = np.empty((len(ts_ode), 240, 2), dtype=np.float64)
    ode_hist[0] = x_ode[:240]
    for i in range(len(ts_ode) - 1):
        tc, tn = ts_ode[i], ts_ode[i + 1]
        dt = tn - tc
        b1 = _beta_t(tc)
        _, s1 = _gmm_2d_pdf_and_score(x_ode, tc)
        f1 = -0.5 * b1 * x_ode - 0.5 * b1 * s1
        x_pred = x_ode + f1 * dt
        b2 = _beta_t(tn)
        _, s2 = _gmm_2d_pdf_and_score(x_pred, tn)
        f2 = -0.5 * b2 * x_pred - 0.5 * b2 * s2
        x_ode = x_ode + 0.5 * (f1 + f2) * dt
        ode_hist[i + 1] = x_ode[:240]

    # Pick 14 clean trajectories covering both modes and not flying outside [-3.7, 3.7] x [-2.5, 2.5]
    good = [
        k for k in range(240)
        if np.max(np.abs(sde_hist[:, k, 0])) < 3.6 and np.max(np.abs(sde_hist[:, k, 1])) < 2.4
        and np.max(np.abs(ode_hist[:, k, 0])) < 3.6 and np.max(np.abs(ode_hist[:, k, 1])) < 2.4
    ][:14]

    return {
        "sde_hist": sde_hist,
        "ode_hist": ode_hist,
        "good_idx": good,
        "sde_right": float(np.mean(x_sde[:, 0] > 0.0)) * 100.0,
        "ode_right": float(np.mean(x_ode[:, 0] > 0.0)) * 100.0,
    }


# ---------------------------------------------------------------------------
# Scene 1: history (1827 Brown -> 1905 Einstein -> 1908 Langevin)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "永不停歇的微粒")
    subheading(draw, "从 1827 花粉颤动到现代 AI 扩散模型的两个世纪", "第一幕 · 历史谜题")

    line_y = 450
    xs = [258, 606, 954]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 2:
        p1 = progress(elapsed, 0.75) if step == 2 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=BLUE, width=3)
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p1, line_y), fill=GOLD, width=3)

    people = [
        ("brown", "1827", "罗伯特·布朗", "伦敦 · 粉花克拉花花粉微粒", "排除生命力，发现布朗运动", BLUE),
        ("einstein", "1905", "阿尔伯特·爱因斯坦", "伯尔尼 · 奇迹年论文", "由随机游走导出热扩散方程", GOLD),
        ("langevin", "1908", "保罗·朗之万", "巴黎 · 法兰西公学院", "写下首条随机微分方程 SDE", MINT),
    ]

    visible_idx = 0 if step <= 1 else 2
    for idx, (key, year, name, work, desc, accent) in enumerate(people):
        if idx > visible_idx:
            continue
        if idx == 0:
            a = progress(elapsed, 0.65) if step == 0 else 1.0
        else:
            a = progress(elapsed, 0.65) if step == 2 else 1.0
        cx = xs[idx]
        is_active = (step <= 1 and idx == 0) or (step == 2 and idx >= 1) or (step == 3)

        paste_portrait(
            draw,
            key,
            cx,
            306,
            width=168,
            height=196,
            alpha=a * (1.0 if is_active else 0.72),
            ring_color=accent if is_active else FAINT,
            ring_alpha=155 if is_active else 70,
        )

        def _node(d, m, s, _cx=cx, _accent=accent, _a=a):
            r = 8 * s
            p = m(_cx, line_y)
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*_accent, int(255 * _a)))

        aa_overlay(draw, (cx - 16, line_y - 16, cx + 16, line_y + 16), _node)

        label(draw, (cx, 420), year, 26, color(accent, a), role="math_bold", anchor="ms")
        label(draw, (cx, 476), name, 22, color(WHITE, a), role="sans_bold", anchor="mt")
        label(draw, (cx, 508), work, 16, color(MUTED, a), anchor="mt")
        label(draw, (cx, 533), desc, 16, color(accent if is_active else MUTED, a), anchor="mt")

    if step == 1:
        a1 = progress(elapsed, 0.65)
        rx = 520
        label(draw, (rx, 250), "布朗的严苛对照实验（1827）：", 22, color(GOLD, a1), role="sans_bold")
        items = [
            ("活花粉微粒", "永不停歇地随机颤动", BLUE),
            ("枯死百年植物标本", "照样疯狂颤动", BLUE),
            ("磨碎玻璃与狮身人面像石粉", "依然永不停止！", CORAL),
        ]
        for i, (k, v, col) in enumerate(items):
            yy = 304 + i * 44
            label(draw, (rx, yy), f"· {k}", 20, color(WHITE, a1), role="sans_bold")
            label(draw, (rx + 265, yy), f"→  {v}", 20, color(col, a1))
        label(draw, (rx, 452), "结论：不是生命力，而是看不见的物理碰撞", 20, color(MINT, a1), role="sans_bold")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        label(
            draw,
            (580, 586),
            "物理世界铁打熵增：散开的墨水，扩散模型凭什么倒放时间？",
            22,
            color(CORAL, a3),
            role="sans_bold",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 2: brownian_einstein (2D Brownian cloud + Einstein MSD = 2Dt + Heat PDE)
# ---------------------------------------------------------------------------


def draw_brownian_einstein(draw, step, elapsed, t):
    heading(draw, "布朗运动与扩散方程")
    subheading(draw, "400 颗粒子随机游走的真实仿真：微观无序，宏观服从精确线性定律", "第一幕 · 物理直觉")

    data = _brownian_cache()
    pos, ts, msd_x, theory_x = data["pos"], data["ts"], data["msd_x"], data["theory_x"]

    # Left: Dark-field microscope circle
    cx, cy, rad = 300, 392, 166
    frac = 0.25 + 0.75 * progress(elapsed, 1.6) if step == 0 else 1.0
    step_idx = min(pos.shape[1] - 1, max(2, int(round(frac * (pos.shape[1] - 1)))))
    scale_px = rad / 9.2

    def _draw_microscope(d, m, s):
        # Soft dark-field boundary ring & crosshair
        d.ellipse((*m(cx - rad, cy - rad), *m(cx + rad, cy + rad)), fill=(10, 18, 30, 155), outline=(*FAINT, 210), width=2 * s)
        for rr in (0.35, 0.70):
            rr_px = rad * rr
            d.ellipse((*m(cx - rr_px, cy - rr_px), *m(cx + rr_px, cy + rr_px)), outline=(*FAINT, 75), width=1 * s)
        d.line((*m(cx - rad + 8, cy), *m(cx + rad - 8, cy)), fill=(*FAINT, 70), width=1 * s)
        d.line((*m(cx, cy - rad + 8), *m(cx, cy + rad - 8)), fill=(*FAINT, 70), width=1 * s)

        # 400 diffused particles at current step
        cur = pos[:, step_idx, :]
        for k in range(pos.shape[0]):
            px = cx + cur[k, 0] * scale_px
            py = cy - cur[k, 1] * scale_px
            if math.hypot(px - cx, py - cy) < rad - 5:
                p = m(px, py)
                r_dot = 2.1 * s
                d.ellipse((p[0] - r_dot, p[1] - r_dot, p[0] + r_dot, p[1] + r_dot), fill=(*BLUE, 155))

        # Highlight 3 hero random walk trajectories
        hero_cols = [GOLD, CORAL, MINT]
        for idx, h_id in enumerate((3, 19, 44)):
            pts = []
            for j in range(0, step_idx + 1, 2):
                px = cx + pos[h_id, j, 0] * scale_px
                py = cy - pos[h_id, j, 1] * scale_px
                if math.hypot(px - cx, py - cy) < rad - 4:
                    pts.append(m(px, py))
            if len(pts) >= 2:
                d.line(pts, fill=(*hero_cols[idx], 230), width=2 * s, joint="curve")
                tip = pts[-1]
                rt = 4.2 * s
                d.ellipse((tip[0] - rt, tip[1] - rt, tip[0] + rt, tip[1] + rt), fill=(*WHITE, 250))

    aa_overlay(draw, (cx - rad - 10, cy - rad - 10, cx + rad + 10, cy + rad + 10), _draw_microscope)
    label(draw, (cx, cy - rad - 16), "显微镜暗视野 · 400 颗布朗粒子", 18, BLUE, role="sans_bold", anchor="ms")
    label(draw, (cx, cy + rad + 18), f"t = {ts[step_idx]:.1f} s（高亮 3 条单粒子轨迹）", 16, MUTED, anchor="mt")

    # Right: Einstein MSD curve E[Delta x^2] = 2 D t
    ax_box = (576, 252, 1136, 442)
    x0, y0, x1, y1 = ax_box
    y_max = 11.2
    draw_axis(
        draw,
        ax_box,
        x_ticks=((0.0, "0"), (0.5, "5"), (1.0, "10 s")),
        y_ticks=((0.0, "0"), (5.0 / y_max, "5"), (10.0 / y_max, "10")),
        x_label="演化时间 t",
        y_label="",
    )
    label(draw, (x0, y0 - 14), "均方位移", 17, MUTED, anchor="lb")
    formula(draw, (x0 + 78, y0 - 22), r"\mathbb{E}[\Delta x^2]", 19, GOLD, anchor="lm")

    if step >= 1:
        p_msd = progress(elapsed, 1.1) if step == 1 else 1.0
        n_show = max(2, int(round(p_msd * (len(ts) - 1))))

        def _draw_msd(d, m, s):
            # Theory line 2Dt (dashed gold) strictly passing through (5, 5) and (10, 10)
            if step >= 2:
                a2 = progress(elapsed, 0.70) if step == 2 else 1.0
                draw_dashed_line(
                    d,
                    m(x0, y1),
                    m(x1, y1 - (y1 - y0) * (10.0 / y_max)),
                    (*GOLD, int(235 * a2)),
                    width=3 * s,
                    dash=9 * s,
                    gap=6 * s,
                )
            # Empirical MSD curve
            pts = []
            for j in range(n_show + 1):
                px = x0 + (x1 - x0) * (ts[j] / 10.0)
                py = y1 - (y1 - y0) * min(1.0, msd_x[j] / y_max)
                pts.append(m(px, py))
            d.line(pts, fill=(*BLUE, 245), width=3 * s, joint="curve")

        aa_overlay(draw, (x0 - 4, y0 - 4, x1 + 6, y1 + 4), _draw_msd)

    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        formula(draw, (x0 + 28, y0 + 24), r"\mathbb{E}[\Delta x^2] = 2 D t", 27, color(GOLD, a2), anchor="lm")
        label(draw, (x0 + 28, y0 + 58), "实测期末 10.025 vs 理论 10.000  (R² = 0.990)", 16, color(BLUE, a2), anchor="lt")

    if step >= 3:
        a3 = progress(elapsed, 0.65)
        draw.line((576, 514, 1102, 514), fill=FAINT, width=1)
        label(draw, (576, 526), "宏观概率密度满足热扩散方程（1905 爱因斯坦）：", 17, color(MINT, a3), role="sans_bold")
        formula(draw, (576, 586), r"\frac{\partial p_t(x)}{\partial t} = D \nabla^2 p_t(x)", 27, color(WHITE, a3), anchor="lm")
        label(draw, (868, 586), "尖峰抹平 · 熵增不可逆", 17, color(CORAL, a3), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 3: forward_sde (Forward VP-SDE & 4-slice marginal collapse to N(0,1))
# ---------------------------------------------------------------------------


def draw_forward_sde(draw, step, elapsed, t):
    heading(draw, "前向加噪：融化为高斯")
    subheading(draw, "主动把复杂数据推进布朗扩散：结构抹平，熵升至标准高斯极限", "第二幕 · 前向过程")

    # Top formulas
    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        label(draw, (90, 214), "闭式一步加噪（DDPM）：", 17, color(BLUE, a1), role="sans_bold")
        formula(
            draw,
            (90, 258),
            r"x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon, \quad \varepsilon \sim \mathcal{N}(0, I)",
            24,
            color(WHITE, a1),
            anchor="lm",
        )
    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        label(draw, (730, 214), "连续时间前向 SDE：", 17, color(CORAL, a2), role="sans_bold")
        formula(
            draw,
            (730, 258),
            r"\text{d}x = f(x, t)\,\text{d}t + g(t)\,\text{d}w",
            25,
            color(WHITE, a2),
            anchor="lm",
        )

    # Bottom 4-panel exact VP-SDE evolution
    slices = [
        (0.00, "t = 0.00", "1.000", "H = 0.859", "KL = 0.544", BLUE),
        (0.25, "t = 0.25", "0.716", "H = 1.361", "KL = 0.046", MINT),
        (0.60, "t = 0.60", "0.159", "H = 1.416", "KL = 0.0001", GOLD),
        (1.00, "t = 1.00", "0.006", "H = 1.419", "KL = 0.0000", CORAL),
    ]
    xs = np.linspace(-3.4, 3.4, 240)
    std_pdf = np.exp(-0.5 * xs ** 2) / math.sqrt(2.0 * math.pi)
    panel_w = 232
    gap = 34
    start_x = 92
    y_top, y_bot = 338, 496

    n_vis = 1 if step == 0 else (2 if step == 1 else (3 if step == 2 else 4))
    for i in range(n_vis):
        t_val, t_str, ab_str, h_str, kl_str, accent = slices[i]
        px0 = start_x + i * (panel_w + gap)
        px1 = px0 + panel_w
        a = progress(elapsed, 0.65) if (i == n_vis - 1 and step <= 3) else 1.0
        pdf = _gmm_1d_pdf(xs, t_val)
        y_max = 0.88

        def _paint_panel(d, m, s, _px0=px0, _px1=px1, _pdf=pdf, _accent=accent, _a=a):
            # Baseline
            d.line((*m(_px0, y_bot), *m(_px1, y_bot)), fill=(*FAINT, int(220 * _a)), width=2 * s)
            # Reference N(0,1) dashed curve
            ref_pts = [
                m(_px0 + (_px1 - _px0) * ((xv + 3.4) / 6.8), y_bot - (y_bot - y_top) * min(1.0, sv / y_max))
                for xv, sv in zip(xs[::3], std_pdf[::3])
            ]
            for j in range(0, len(ref_pts) - 1, 2):
                d.line((ref_pts[j], ref_pts[j + 1]), fill=(*FAINT, int(175 * _a)), width=1 * s)

            # Filled density curve
            curve_pts = [
                m(_px0 + (_px1 - _px0) * ((xv + 3.4) / 6.8), y_bot - (y_bot - y_top) * min(1.0, pv / y_max))
                for xv, pv in zip(xs, _pdf)
            ]
            poly = [m(_px0, y_bot)] + curve_pts + [m(_px1, y_bot)]
            d.polygon(poly, fill=(*_accent, int(44 * _a)))
            d.line(curve_pts, fill=(*_accent, int(245 * _a)), width=3 * s, joint="curve")

            # Forward arrow between panels
            if i < n_vis - 1:
                arr_y = (y_top + y_bot) * 0.52
                draw_arrow_hi(d, m(_px1 + 5, arr_y), m(_px1 + gap - 5, arr_y), (*MUTED, int(190 * _a)), width=2 * s, head_len=9 * s)

        aa_overlay(draw, (px0 - 4, y_top - 6, px1 + gap + 4, y_bot + 6), _paint_panel)

        cx = (px0 + px1) / 2
        label(draw, (cx, y_top - 16), t_str, 19, color(accent, a), role="math_bold", anchor="ms")
        formula(draw, (cx, y_bot + 24), rf"\bar{{\alpha}} = {ab_str}", 18, color(WHITE, a), anchor="mm")
        label(draw, (cx, y_bot + 44), f"{h_str} nats", 15, color(MUTED, a), anchor="mt")
        label(draw, (cx, y_bot + 66), kl_str, 15, color(accent if i == 3 else MUTED, a), anchor="mt")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        label(
            draw,
            (92, 594),
            "虚线：标准高斯 N(0, 1)（理论熵 1.419 nats）  ·  加噪抹平双峰，KL 散度单调归零",
            17,
            color(CORAL, a3),
            anchor="lt",
        )


# ---------------------------------------------------------------------------
# Scene 4: reverse_sde (1982 Anderson Reverse-Time SDE & Score Function)
# ---------------------------------------------------------------------------


def draw_reverse_sde(draw, step, elapsed, t):
    heading(draw, "时间倒流：1982 反向 SDE")
    subheading(draw, "安德森定理：只要知道每刻的对数密度梯度，扩散就能精确倒放", "第二幕 · 核心定理")

    # Step 0: Forward vs Reverse visual contrast bar
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    def _draw_bridge(d, m, s):
        # Left circle: Data p_0; Right circle: Noise N(0,I)
        d.ellipse((*m(124, 218), *m(240, 276)), fill=(*BLUE, int(36 * a0)), outline=(*BLUE, int(230 * a0)), width=2 * s)
        d.ellipse((*m(980, 218), *m(1096, 276)), fill=(*CORAL, int(36 * a0)), outline=(*CORAL, int(230 * a0)), width=2 * s)
        draw_arrow_hi(d, m(252, 236), m(968, 236), (*CORAL, int(205 * a0)), width=3 * s, head_len=13 * s)
        if step >= 1:
            a1 = progress(elapsed, 0.70) if step == 1 else 1.0
            draw_arrow_hi(d, m(968, 260), m(252, 260), (*GOLD, int(240 * a1)), width=3 * s, head_len=13 * s)

    aa_overlay(draw, (110, 210, 1110, 286), _draw_bridge)
    label(draw, (182, 247), "真实数据", 18, color(BLUE, a0), role="sans_bold", anchor="mm")
    label(draw, (1038, 247), "纯高斯噪声", 17, color(CORAL, a0), role="sans_bold", anchor="mm")
    label(draw, (610, 222), "前向扩散：t = 0 → 1（容易）", 16, color(CORAL, a0), anchor="ms")
    if step >= 1:
        a1 = progress(elapsed, 0.70) if step == 1 else 1.0
        label(draw, (610, 286), "反向去噪：t = 1 → 0（安德森精确逆过程）", 17, color(GOLD, a1), role="sans_bold", anchor="mt")

    # Step 1+: Hero Reverse SDE equation
    if step >= 1:
        a1 = progress(elapsed, 0.70) if step == 1 else 1.0
        formula(
            draw,
            (610, 368),
            r"\text{d}x = \left[\,f(x, t) - g(t)^2 \,\nabla_x \log p_t(x)\,\right]\text{d}t + g(t)\,\text{d}\bar{w}",
            34,
            color(WHITE, a1),
            anchor="mm",
        )

    # Step 2+: Callout annotations under the three terms
    if step >= 2:
        a2 = progress(elapsed, 0.70) if step == 2 else 1.0
        def _draw_callouts(d, m, s):
            # Underline / bracket for Score Function term
            d.line((*m(556, 404), *m(754, 404)), fill=(*GOLD, int(240 * a2)), width=3 * s)
            d.line((*m(655, 404), *m(655, 434)), fill=(*GOLD, int(220 * a2)), width=2 * s)
            # Subtle callouts for f and g dw_bar
            d.line((*m(396, 404), *m(396, 430)), fill=(*MINT, int(165 * a2)), width=2 * s)
            d.line((*m(910, 404), *m(910, 430)), fill=(*CORAL, int(165 * a2)), width=2 * s)

        aa_overlay(draw, (320, 396, 1020, 444), _draw_callouts)
        label(draw, (396, 446), "原漂移项", 17, color(MINT, a2), anchor="mt")
        label(draw, (648, 446), "唯一钥匙：分数函数 (Score)", 20, color(GOLD, a2), role="sans_bold", anchor="mt")
        label(draw, (910, 446), "反向布朗噪声", 17, color(CORAL, a2), anchor="mt")

    # Step 3: Partition function Z vanishes! (Connects to S2E06 Langevin)
    if step >= 3:
        a3 = progress(elapsed, 0.70)
        draw.line((112, 496, 1090, 496), fill=FAINT, width=1)
        label(draw, (112, 510), "衔接上集 S2E06 朗之万动力学：对数求导直接消灭配分函数 Z", 18, color(VIOLET, a3), role="sans_bold")
        formula(
            draw,
            (112, 562),
            r"\nabla_x \log p_t(x) = \nabla_x \log \frac{p_t^*(x)}{Z_t} = \nabla_x \log p_t^*(x) - \nabla_x \log Z_t = \nabla_x \log p_t^*(x)",
            24,
            color(WHITE, a3),
            anchor="lm",
        )
        label(draw, (614, 598), "↑ 常数求导 = 0", 15, color(CORAL, a3), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: score_field (2D Score vector field + 2,000-particle denoising)
# ---------------------------------------------------------------------------


def draw_score_field(draw, step, elapsed, t):
    heading(draw, "亲眼看见分数场")
    subheading(draw, "铺满空间的金色指南针：从高噪声粗略导航到低噪声精细雕刻", "第二幕 · 几何直觉")

    sim = _reverse_sim_cache()
    sde_hist = sim["sde_hist"]

    # Determine current noise level t_diff and particle index
    if step == 0:
        t_diff = 0.12
        idx_p = 0
    elif step == 1:
        u = progress(elapsed, 1.4)
        t_diff = 0.95 - 0.35 * u
        idx_p = int(round(u * 35))
    elif step == 2:
        t_diff = 0.60
        idx_p = 35
    else:
        u = progress(elapsed, 1.5)
        t_diff = 0.60 * (1.0 - u) + 0.01 * u
        idx_p = 35 + int(round(u * 65))
    idx_p = min(sde_hist.shape[0] - 1, max(0, idx_p))

    box = (96, 236, 746, 566)
    x0, y0, x1, y1 = box
    xmin, xmax = -3.8, 3.8
    ymin, ymax = -2.4, 2.4

    def to_px(wx, wy):
        px = x0 + (wx - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (wy - ymin) / (ymax - ymin) * (y1 - y0)
        return px, py

    def _paint_field(d, m, s):
        # Soft frame & center axes
        d.line((*m(x0, y1), *m(x1, y1)), fill=(*FAINT, 190), width=2 * s)
        d.line((*m(x0, y0), *m(x0, y1)), fill=(*FAINT, 190), width=2 * s)
        ox, oy = to_px(0.0, 0.0)
        d.line((*m(x0, oy), *m(x1, oy)), fill=(*FAINT, 65), width=1 * s)
        d.line((*m(ox, y0), *m(ox, y1)), fill=(*FAINT, 65), width=1 * s)

        # Target density contour ellipses at current t_diff
        ab = _alpha_bar(t_diff)
        sa = math.sqrt(ab)
        for mu0, s0, col in (((-2.0, -0.7), 0.48, BLUE), ((2.0, 0.7), 0.52, MINT)):
            sig = math.sqrt(ab * s0 * s0 + (1.0 - ab))
            mx, my = sa * mu0[0], sa * mu0[1]
            for mult, alp in ((1.0, 145), (1.8, 75)):
                p_tl = to_px(mx - mult * sig, my + mult * sig)
                p_br = to_px(mx + mult * sig, my - mult * sig)
                d.ellipse((*m(*p_tl), *m(*p_br)), outline=(*col, alp), width=2 * s)

        # Vector field grid of exact Score Function nabla_x log p_t(x)
        gx = np.linspace(-3.3, 3.3, 13)
        gy = np.linspace(-1.95, 1.95, 9)
        XX, YY = np.meshgrid(gx, gy)
        grid = np.stack([XX, YY], axis=-1)
        _, sc = _gmm_2d_pdf_and_score(grid, t_diff)
        mags = np.linalg.norm(sc, axis=-1)
        max_len = 26.0
        for iy in range(len(gy)):
            for ix in range(len(gx)):
                vx, vy = float(sc[iy, ix, 0]), float(sc[iy, ix, 1])
                mg = float(mags[iy, ix])
                if mg < 1e-4:
                    continue
                # Log-compressed arrow length so both near & far arrows read clearly
                L = max_len * math.tanh(mg * 0.45)
                ux, uy = vx / mg, vy / mg
                p0 = to_px(float(XX[iy, ix]), float(YY[iy, ix]))
                p1 = (p0[0] + ux * L, p0[1] - uy * L)
                al = int(90 + 145 * min(1.0, mg / 2.2))
                draw_arrow_hi(d, m(*p0), m(*p1), (*GOLD, al), width=2 * s, head_len=7 * s, head_ang=0.48)

        # Particles evolving under reverse SDE (step >= 1), strictly clipped inside axis frame
        if step >= 1:
            pts = sde_hist[idx_p]
            for k in range(pts.shape[0]):
                wx, wy = float(pts[k, 0]), float(pts[k, 1])
                if (xmin + 0.14) < wx < (xmax - 0.14) and (ymin + 0.14) < wy < (ymax - 0.14):
                    px, py = to_px(wx, wy)
                    p = m(px, py)
                    r = 2.8 * s
                    pcol = MINT if wx > 0 else BLUE
                    d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*pcol, 215))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_field)

    label(draw, (x0, y0 - 12), f"当前噪声时刻  t = {t_diff:.2f}  （精确解析分数场）", 17, GOLD, role="sans_bold", anchor="lb")
    label(draw, (x1, y1 + 18), "金色箭头：对数密度梯度分数场   ·   点云：反向 SDE 粒子", 15, MUTED, anchor="rt")

    # Right explanation column (safely above sigma mascot)
    rx = 788
    label(draw, (rx, 240), "分数场的几何意义", 21, GOLD, role="sans_bold")
    formula(draw, (rx, 286), r"s_t(x) = \nabla_x \log p_t(x)", 24, WHITE, anchor="lm")
    label(draw, (rx, 324), "· 每点箭头指向概率山峰最陡上坡", 17, MUTED)

    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        draw.line((rx, 360, 1180, 360), fill=FAINT, width=1)
        label(draw, (rx, 376), "为什么要加多尺度噪声？", 19, color(CORAL, a1), role="sans_bold")
        label(draw, (rx, 408), "高噪声 t → 1：大尺度平滑，覆盖低密度荒漠", 16, color(WHITE, a1))
        label(draw, (rx, 434), "低噪声 t → 0：显露锐利双峰，精雕细节", 16, color(BLUE, a1))

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        draw.line((rx, 468, 1180, 468), fill=FAINT, width=1)
        label(draw, (rx, 484), "2,000 颗粒子 100 步反向 SDE 复原：", 17, color(MINT, a3), role="sans_bold")
        label(draw, (rx, 514), f"右峰实测 {sim['sde_right']:.1f}%  vs  真值 55.0%", 18, color(WHITE, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 6: dsm_derivation (Zero-skip ESM -> DSM -> DDPM Noise Prediction)
# ---------------------------------------------------------------------------


def draw_dsm_derivation(draw, step, elapsed, t):
    heading(draw, "去噪即学分数：零跳步证明")
    subheading(draw, "Hyvärinen (2005) → Vincent (2011) → Ho et al. (2020) DDPM", "第二幕 · 绝杀推导")

    lx = 90
    # Step 0: Intractable ESM
    a0 = progress(elapsed, 0.60) if step == 0 else 1.0
    label(draw, (lx, 206), "① 目标：让网络逼近真分数（但边缘密度未知，算不出！）", 16, color(CORAL if step == 0 else MUTED, a0), role="sans_bold")
    formula(
        draw,
        (lx, 246),
        r"\mathcal{L}_{\text{ESM}}(\theta) = \mathbb{E}_{p_t(x_t)}\left[\,‖ s_\theta(x_t, t) - \nabla_{x_t}\log p_t(x_t) ‖^2\,\right]",
        21,
        color(WHITE if step == 0 else MUTED, a0),
        anchor="lm",
    )

    # Step 1: Vincent 2011 DSM theorem
    if step >= 1:
        a1 = progress(elapsed, 0.60) if step == 1 else 1.0
        label(draw, (lx, 286), "② 全期望展开等价定理（Vincent 2011，仅差与 θ 无关常数 C）：", 16, color(GOLD if step == 1 else MUTED, a1), role="sans_bold")
        formula(
            draw,
            (lx, 326),
            r"\mathcal{L}_{\text{DSM}}(\theta) = \mathbb{E}_{x_0, x_t}\left[\,‖ s_\theta(x_t, t) - \nabla_{x_t}\log p_t(x_t \mid x_0) ‖^2\,\right] = \mathcal{L}_{\text{ESM}} + C",
            20,
            color(WHITE if step == 1 else MUTED, a1),
            anchor="lm",
        )

    # Step 2: Closed-form conditional Gaussian score
    if step >= 2:
        a2 = progress(elapsed, 0.60) if step == 2 else 1.0
        label(draw, (lx, 364), "③ 条件分布是精确高斯，一步求导得解析条件分数：", 16, color(BLUE if step == 2 else MUTED, a2), role="sans_bold")
        formula(
            draw,
            (lx, 442),
            r"\nabla_{x_t}\log p_t(x_t \mid x_0) = -\frac{x_t - \sqrt{\bar{\alpha}_t}\,x_0}{1 - \bar{\alpha}_t} = -\frac{\varepsilon}{\sqrt{1 - \bar{\alpha}_t}}",
            22,
            color(WHITE if step == 2 else MUTED, a2),
            anchor="lm",
        )

    # Step 3+: Reparameterize -> DDPM simple noise prediction loss
    if step >= 3:
        a3 = progress(elapsed, 0.65) if step == 3 else 1.0
        draw.line((lx, 492, 1086, 492), fill=FAINT, width=1)
        label(draw, (lx, 504), "④ 重参数化为噪声预测网络，损失坍缩为极简均方误差（DDPM）：", 17, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (lx, 558),
            r"\mathcal{L}_{\text{simple}}(\theta) = \mathbb{E}_{t, x_0, \varepsilon}\left[\,‖ \varepsilon - \varepsilon_\theta(x_t, t) ‖^2\,\right]",
            27,
            color(GOLD, a3),
            anchor="lm",
        )

        # Compact numerical verification badge on the right (above mascot)
        rx = 748
        label(draw, (rx, 514), "数值核验 (N=40,000, t=0.35)：", 15, color(MUTED, a3))
        label(draw, (rx, 538), "DSM − ESM ≡ 1.011（跨 θ 漂移 0.004）", 15, color(BLUE, a3), role="sans_bold")
        if step >= 4:
            a4 = progress(elapsed, 0.60)
            label(draw, (rx, 566), "同步优化 S2E05 变分下界 ELBO", 16, color(MINT, a4), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: prob_flow_ode (Side-by-side Reverse SDE 100 steps vs ODE 20 steps)
# ---------------------------------------------------------------------------


def draw_prob_flow_ode(draw, step, elapsed, t):
    heading(draw, "随机 SDE 与概率流 ODE")
    subheading(draw, "Song et al. (2021)：同一分布演化的两枚硬币，随机震荡 vs 确定性流线", "第二幕 · 统一框架")

    sim = _reverse_sim_cache()
    sde_hist, ode_hist, good = sim["sde_hist"], sim["ode_hist"], sim["good_idx"]

    # Top equations
    formula(
        draw,
        (338, 224),
        r"\text{d}x = \left[f - g^2 \nabla \log p_t\right]\text{d}t + g\,\text{d}\bar{w}",
        21,
        CORAL,
        anchor="mm",
    )
    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        formula(
            draw,
            (896, 224),
            r"\text{d}x = \left[f - \frac{1}{2} g^2 \nabla \log p_t\right]\text{d}t",
            22,
            color(MINT, a1),
            anchor="mm",
        )

    lbox = (96, 266, 580, 536)
    rbox = (646, 266, 1130, 536)
    xmin, xmax = -3.7, 3.7
    ymin, ymax = -2.4, 2.4

    def map_pt(box, wx, wy):
        bx0, by0, bx1, by1 = box
        return (
            bx0 + (wx - xmin) / (xmax - xmin) * (bx1 - bx0),
            by1 - (wy - ymin) / (ymax - ymin) * (by1 - by0),
        )

    frac = progress(elapsed, 1.65) if step == 2 else (0.12 if step <= 1 else 1.0)
    sde_k = max(1, int(round(frac * (sde_hist.shape[0] - 1))))
    ode_k = max(1, int(round(frac * (ode_hist.shape[0] - 1))))

    def _draw_side(box, hist, k_end, line_col, show_all=True):
        bx0, by0, bx1, by1 = box

        def _paint(d, m, s):
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 190), width=2 * s)
            d.line((*m(bx0, by0), *m(bx0, by1)), fill=(*FAINT, 190), width=2 * s)
            # True target mode circles
            for mu0, rad_w, col in (((-2.0, -0.7), 0.72, BLUE), ((2.0, 0.7), 0.78, MINT)):
                p_tl = map_pt(box, mu0[0] - rad_w, mu0[1] + rad_w)
                p_br = map_pt(box, mu0[0] + rad_w, mu0[1] - rad_w)
                d.ellipse((*m(*p_tl), *m(*p_br)), fill=(*col, 24), outline=(*col, 130), width=2 * s)

            if not show_all:
                return
            # Background particle cloud at final state
            if frac > 0.35:
                pts = hist[k_end]
                for idx in range(pts.shape[0]):
                    wx, wy = float(pts[idx, 0]), float(pts[idx, 1])
                    if xmin < wx < xmax and ymin < wy < ymax:
                        px, py = map_pt(box, wx, wy)
                        p = m(px, py)
                        r = 2.0 * s
                        d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*MUTED, 110))

            # Highlight trajectories
            for tid in good:
                pts = [m(*map_pt(box, float(hist[j, tid, 0]), float(hist[j, tid, 1]))) for j in range(k_end + 1)]
                if len(pts) >= 2:
                    d.line(pts, fill=(*line_col, 215), width=2 * s, joint="curve")
                tip = pts[-1]
                r = 3.5 * s
                d.ellipse((tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r), fill=(*WHITE, 245))

        aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint)

    _draw_side(lbox, sde_hist, sde_k, CORAL, show_all=True)
    _draw_side(rbox, ode_hist, ode_k, MINT, show_all=(step >= 1))

    label(draw, (338, 554), f"反向 SDE · 100 步随机震荡（右峰 {sim['sde_right']:.1f}%）", 17, CORAL, role="sans_bold", anchor="mt")
    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        label(draw, (888, 554), f"概率流 ODE · 20 步光滑直达（右峰 {sim['ode_right']:.1f}%）", 17, color(MINT, a1), role="sans_bold", anchor="mt")

    if step >= 3:
        a3 = progress(elapsed, 0.65)
        label(
            draw,
            (590, 594),
            "每一时刻边缘分布完全相同  ·  支撑 DDIM / DPM-Solver 极速采样与精确对数似然",
            17,
            color(GOLD, a3),
            role="sans_bold",
            anchor="mm",
        )
