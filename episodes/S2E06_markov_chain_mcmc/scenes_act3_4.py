"""Act 3 & Act 4 animated scenes for S2E06 (EBM/Langevin, LLM Decoding, Protein Landscape, Replica Exchange)."""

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
    draw_curved_arrow_hi,
    draw_dashed_line,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached real numerical data (100% consistent with sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _llm_decoding_data():
    tokens = ["概率", "世界", "模型", "矩阵", "秩序", "分子", "彩虹", "薯条"]
    logits = np.array([4.20, 3.65, 3.20, 2.55, 2.15, 1.50, 0.25, -0.35], dtype=np.float64)
    dists = {}
    for T in (0.2, 1.0, 1.8):
        z = (logits - np.max(logits)) / T
        p = np.exp(z)
        p /= np.sum(p)
        dists[T] = p
    # Renormalized Top-p=0.90 at T=1.0 (keeps first 4 tokens, cumulative 0.904)
    p_top = dists[1.0].copy()
    p_top[4:] = 0.0
    p_top /= np.sum(p_top)
    return tokens, dists, p_top


def _double_well_energy(x):
    return 0.42 * (x ** 2 - 3.6) ** 2 - 0.28 * x + 0.35


@lru_cache(maxsize=1)
def _replica_exchange_cache():
    """Exact cold-only MH vs 4-replica Parallel Tempering simulation matching sim_check.py."""
    xs = np.linspace(-3.0, 3.0, 360)
    E = _double_well_energy(xs)
    e_min = float(np.min(E))
    E_shift = E - e_min

    T_cold = 0.45
    n_steps = 3000

    # Single cold chain starting in left misfolded trap
    rng = np.random.default_rng(7)
    x = -1.9
    ex = float(_double_well_energy(x))
    cold_traj = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        prop = x + rng.normal(0.0, 0.35)
        ep = float(_double_well_energy(prop))
        if rng.random() < min(1.0, math.exp(-(ep - ex) / T_cold)):
            x, ex = prop, ep
        cold_traj[i] = x

    # 4-replica exchange MCMC
    rng = np.random.default_rng(7)
    temps = [0.45, 0.95, 1.85, 3.40]
    betas = [1.0 / T for T in temps]
    sigmas = [0.35, 0.55, 0.85, 1.25]
    xr = [-1.9, -1.9, -1.9, -1.9]
    er = [float(_double_well_energy(v)) for v in xr]
    remc_cold = np.empty(n_steps, dtype=np.float64)
    remc_hot = np.empty(n_steps, dtype=np.float64)
    for i in range(n_steps):
        for k in range(4):
            prop = xr[k] + rng.normal(0.0, sigmas[k])
            ep = float(_double_well_energy(prop))
            if rng.random() < min(1.0, math.exp(-betas[k] * (ep - er[k]))):
                xr[k], er[k] = prop, ep
        if i % 4 == 0:
            parity = (i // 4) % 2
            for k in range(parity, 3, 2):
                delta = (betas[k] - betas[k + 1]) * (er[k] - er[k + 1])
                if delta >= 0 or rng.random() < math.exp(delta):
                    xr[k], xr[k + 1] = xr[k + 1], xr[k]
                    er[k], er[k + 1] = er[k + 1], er[k]
        remc_cold[i] = xr[0]
        remc_hot[i] = xr[-1]

    return {
        "xs": xs,
        "E_shift": E_shift,
        "cold_traj": cold_traj,
        "remc_cold": remc_cold,
        "remc_hot": remc_hot,
        "e_min": e_min,
    }


@lru_cache(maxsize=1)
def _ridge_paths():
    """2D correlated Gaussian ridge: blind Random-Walk MH vs smooth Langevin/HMC glide."""
    # Target: rotated Gaussian with std_major=2.2, std_minor=0.38, angle=32 deg
    ang = math.radians(32.0)
    ca, sa = math.cos(ang), math.sin(ang)

    def log_p(x, y):
        u = x * ca + y * sa
        v = -x * sa + y * ca
        return -0.5 * ((u / 2.2) ** 2 + (v / 0.38) ** 2)

    def grad_log_p(x, y):
        u = x * ca + y * sa
        v = -x * sa + y * ca
        du = -u / (2.2 ** 2)
        dv = -v / (0.38 ** 2)
        return du * ca - dv * sa, du * sa + dv * ca

    # Blind random-walk MH
    rng = np.random.default_rng(11)
    x, y = -2.8, -1.6
    lp = log_p(x, y)
    rw = [(x, y)]
    for _ in range(95):
        px, py = x + rng.normal(0.0, 0.55), y + rng.normal(0.0, 0.55)
        plp = log_p(px, py)
        if rng.random() < min(1.0, math.exp(plp - lp)):
            x, y, lp = px, py, plp
        rw.append((x, y))

    # Momentum-assisted HMC-like smooth trajectory along the ridge
    rng2 = np.random.default_rng(29)
    x, y = -2.8, -1.6
    vx, vy = 1.15, 0.72
    hmc = [(x, y)]
    dt = 0.14
    for _ in range(52):
        gx, gy = grad_log_p(x, y)
        vx += 0.5 * dt * gx
        vy += 0.5 * dt * gy
        x += dt * vx
        y += dt * vy
        gx2, gy2 = grad_log_p(x, y)
        vx += 0.5 * dt * gx2 + rng2.normal(0.0, 0.03)
        vy += 0.5 * dt * gy2 + rng2.normal(0.0, 0.03)
        hmc.append((x, y))
    return rw, hmc


# ---------------------------------------------------------------------------
# Scene 8: ebm_langevin (Energy-Based Models, Langevin Dynamics & HMC)
# ---------------------------------------------------------------------------


def draw_ebm_langevin(draw, step, elapsed, t):
    heading(draw, "能量模型与梯度加速")
    subheading(draw, "给随机游走装上对数密度梯度，无需 Z 即可顺坡滑行", "第三幕 · 现代 AI")

    # Left: EBM formula + 1D energy shaping visual + Langevin update (clean vertical separation!)
    lx = 92
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    label(draw, (lx, 212), "能量模型（Energy-Based Model）", 18, color(BLUE, a0), role="sans_bold")
    formula(draw, (lx, 266), r"p_\theta(x) = \frac{1}{Z_\theta}\,\exp(-E_\theta(x))", 25, color(WHITE, a0), anchor="lm")

    # 1D Energy landscape showing push-down (x+) and push-up (x-)
    ex0, ey0, ex1, ey1 = 96, 336, 566, 452
    draw_axis(draw, (ex0, ey0, ex1, ey1), x_label="", y_label="", show_y=True)
    label(draw, (ex0, ey0 - 12), "能量", 16, MUTED, anchor="lb")
    formula(draw, (ex0 + 40, ey0 - 20), r"E_\theta(x)", 17, MUTED, anchor="lm", color_map={})
    label(draw, (ex1, ey1 + 10), "输入 x", 16, MUTED, anchor="rt")

    def _paint_ebm_curve(d, m, s):
        xs = np.linspace(-3.0, 3.0, 220)
        push = 0.55 * progress(elapsed, 1.0) if step == 0 else 0.55
        E = 1.65 - 1.15 * np.exp(-((xs + 1.2) / 0.72) ** 2) - (0.95 - push) * np.exp(-((xs - 1.4) / 0.68) ** 2)
        pts = [
            m(ex0 + (ex1 - ex0) * ((xv + 3.0) / 6.0), ey1 - (ey1 - ey0) * (ev / 2.2))
            for xv, ev in zip(xs, E)
        ]
        d.line(pts, fill=(*GOLD, 235), width=3 * s, joint="curve")

        px_pos = ex0 + (ex1 - ex0) * ((-1.2 + 3.0) / 6.0)
        draw_arrow_hi(d, m(px_pos, ey0 + 40), m(px_pos, ey1 - 20), (*MINT, 240), width=3 * s, head_len=11 * s)
        px_neg = ex0 + (ex1 - ex0) * ((1.4 + 3.0) / 6.0)
        draw_arrow_hi(d, m(px_neg, ey1 - 28), m(px_neg, ey0 + 30), (*CORAL, 240), width=3 * s, head_len=11 * s)

    aa_overlay(draw, (ex0 - 6, ey0 - 6, ex1 + 6, ey1 + 6), _paint_ebm_curve)
    # Mathtext x^+ / x^- (zero Unicode superscript tofu boxes)
    label(draw, (148, 352), "真样本", 15, MINT, role="sans_bold", anchor="lm")
    formula(draw, (198, 352), r"x^+", 16, MINT, anchor="lm", color_map={})
    label(draw, (224, 352), "（压低能量）", 15, MINT, role="sans_bold", anchor="lm")

    label(draw, (346, 352), "MCMC 负样本", 15, CORAL, role="sans_bold", anchor="lm")
    formula(draw, (448, 352), r"x^-", 16, CORAL, anchor="lm", color_map={})
    label(draw, (474, 352), "（抬高幻觉）", 15, CORAL, role="sans_bold", anchor="lm")

    # Step 2-3: Score function & Langevin update cleanly below x-axis with real Greek η!
    if step >= 2:
        a2 = progress(elapsed, 0.70) if step == 2 else 1.0
        formula(
            draw,
            (lx, 526),
            r"\nabla_x \log p_\theta(x) = -\nabla_x E_\theta(x) \quad (\text{常数 } Z_\theta \text{ 求导归零})",
            21,
            color(VIOLET, a2),
            anchor="lm",
        )
    if step >= 3:
        a3 = progress(elapsed, 0.70)
        formula(
            draw,
            (lx, 578),
            r"x_{t+1} = x_t + η\,\nabla_x \log \pi^*(x_t) + \sqrt{2η}\,\varepsilon_t",
            22,
            color(WHITE, a3),
            anchor="lm",
        )
        label(draw, (644, 578), "朗之万 / HMC · 铺垫下集扩散模型", 17, color(MINT, a3), role="sans_bold", anchor="lm")

    # Right: 2D anisotropic contour map (title lifted cleanly above plot, open L-axes, full clipping!)
    cx0, cy0, cx1, cy1 = 640, 254, 1138, 496
    label(draw, (cx0, 224), "高维狭长高密度带：蒙眼游走 vs 梯度滑行", 17, MUTED)
    rw, hmc = _ridge_paths()
    ang = math.radians(32.0)
    ca, sa = math.cos(ang), math.sin(ang)

    def map2d(x, y):
        px = (cx0 + cx1) * 0.5 + x * 46.0
        py = (cy0 + cy1) * 0.5 - y * 42.0
        px = max(cx0 + 10.0, min(cx1 - 10.0, px))
        py = max(cy0 + 10.0, min(cy1 - 10.0, py))
        return (px, py)

    def _paint_contours(d, m, s):
        # Minimalist open L-axes matching 3B1B aesthetic
        d.line((*m(cx0, cy0), *m(cx0, cy1)), fill=(*FAINT, 200), width=s)
        d.line((*m(cx0, cy1), *m(cx1, cy1)), fill=(*FAINT, 200), width=s)
        # Draw 3 nested tilted Gaussian contours (all cleanly inside plot bounds)
        for r_scale, al in ((0.95, 155), (1.55, 100), (2.15, 58)):
            pts = []
            for k in range(65):
                th = 2.0 * math.pi * k / 64.0
                u = 2.1 * r_scale * math.cos(th)
                v = 0.38 * r_scale * math.sin(th)
                xw = u * ca - v * sa
                yw = u * sa + v * ca
                pts.append(m(*map2d(xw, yw)))
            d.line(pts, fill=(*BLUE, al), width=2 * s, joint="curve")

        if step >= 1:
            n_rw = int(len(rw) * (progress(elapsed, 1.2) if step == 1 else 1.0))
            if n_rw >= 2:
                pts_rw = [m(*map2d(px, py)) for px, py in rw[:n_rw]]
                d.line(pts_rw, fill=(*CORAL, 215), width=2 * s)
                hx, hy = map2d(*rw[n_rw - 1])
                d.ellipse((*m(hx - 4.5, hy - 4.5), *m(hx + 4.5, hy + 4.5)), fill=(*CORAL, 255))

        if step >= 2:
            n_h = int(len(hmc) * (progress(elapsed, 1.3) if step == 2 else 1.0))
            if n_h >= 2:
                pts_h = [m(*map2d(px, py)) for px, py in hmc[:n_h]]
                d.line(pts_h, fill=(*MINT, 240), width=3 * s, joint="curve")
                hx, hy = map2d(*hmc[n_h - 1])
                d.ellipse((*m(hx - 5.5, hy - 5.5), *m(hx + 5.5, hy + 5.5)), fill=(*WHITE, 255))

    aa_overlay(draw, (cx0 - 4, cy0 - 4, cx1 + 4, cy1 + 4), _paint_contours)
    if step >= 1:
        label(draw, (cx0 + 16, cy0 + 14), "珊瑚红：随机游走 MH（频频踩空）", 15, CORAL)
    if step >= 2:
        label(draw, (cx0 + 16, cy0 + 36), "薄荷绿：梯度朗之万 / HMC（顺脊滑行）", 15, MINT)


# ---------------------------------------------------------------------------
# Scene 9: llm_decoding (Boltzmann Softmax Temperature & Top-p Nucleus)
# ---------------------------------------------------------------------------


def draw_llm_decoding(draw, step, elapsed, t):
    heading(draw, "大语言模型解码：Temperature 与 Top-p")
    subheading(draw, "logits 即负能量，温度控制分布胖瘦，Top-p 截断长尾噪声", "第三幕 · 大模型采样")

    tokens, dists, p_top = _llm_decoding_data()

    # Top Boltzmann softmax formula (lifted slightly + mathtext z_i = -E_i, zero overlap with y_label!)
    formula(
        draw,
        (92, 232),
        r"P_T(w_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}",
        25,
        WHITE,
        anchor="lm",
    )
    label(draw, (448, 232), "与统计物理玻尔兹曼分布同形（", 18, GOLD, anchor="lm")
    formula(draw, (704, 232), r"z_i = -E_i", 19, GOLD, anchor="lm", color_map={})
    label(draw, (788, 232), "）", 18, GOLD, anchor="lm")

    # Interpolate displayed distribution cleanly per step
    if step == 0:
        probs = dists[1.0]
        cur_T_txt = "T = 1.0（标准分布）"
        bar_accent = BLUE
    elif step == 1:
        u = progress(elapsed, 0.80)
        probs = (1.0 - u) * dists[1.0] + u * dists[0.2]
        cur_T_txt = "T = 0.2（低温尖锐 · 易复读）"
        bar_accent = GOLD
    elif step == 2:
        u = progress(elapsed, 0.80)
        probs = (1.0 - u) * dists[0.2] + u * dists[1.8]
        cur_T_txt = "T = 1.8（高温拉平 · 尾词混入）"
        bar_accent = CORAL
    else:
        u = progress(elapsed, 0.85)
        probs = (1.0 - u) * dists[1.0] + u * p_top
        cur_T_txt = "T = 1.0 + Top-p = 0.90（截断长尾）"
        bar_accent = MINT

    ax_box = (114, 326, 804, 548)
    y_max = 1.00
    draw_axis(
        draw,
        ax_box,
        x_ticks=[((i + 0.5) / 8.0, tok) for i, tok in enumerate(tokens)],
        y_ticks=((0.0, "0%"), (0.50, "50%"), (1.00, "100%")),
        y_label="下一个词采样概率",
    )
    x0, y0, x1, y1 = ax_box
    slot_w = (x1 - x0) / 8.0
    bw = 54

    for i, (tok, pr) in enumerate(zip(tokens, probs)):
        cx = x0 + (i + 0.5) * slot_w
        top_y = y1 - (y1 - y0) * (float(pr) / y_max)
        if step == 2 and i >= 6:
            col = CORAL
        elif step == 3 and i >= 4:
            col = FAINT
        else:
            col = bar_accent
        if top_y < y1 - 2:
            draw.rectangle((cx - bw / 2, top_y, cx + bw / 2, y1 - 2), fill=(*col, 220))
        pct_txt = f"{pr * 100:.1f}%"
        txt_col = FAINT if (step == 3 and i >= 4) else WHITE
        label(draw, (cx, top_y - 10), pct_txt, 15, txt_col, role="math_bold", anchor="ms")

    # Step 3: Top-p = 0.90 vertical cut knife right after token 4
    if step == 3:
        a3 = progress(elapsed, 0.70)
        cut_x = x0 + 4.0 * slot_w
        def _cut_line(d, m, s):
            draw_dashed_line(d, m(cut_x, y0 - 8), m(cut_x, y1), (*MINT, int(240 * a3)), width=3 * s, dash=8 * s, gap=6 * s)
        aa_overlay(draw, (cut_x - 8, y0 - 12, cut_x + 8, y1 + 4), _cut_line)
        label(draw, (cut_x + 12, y0 + 18), "← 累积 90.4% 保留核", 16, color(MINT, a3), role="sans_bold")
        label(draw, (cut_x + 12, y0 + 44), "尾部 4 词归零剪除 →", 16, color(CORAL, a3), role="sans_bold")

    # Right summary panel (kept above y=496 so Little Sigma has full clearance)
    rx = 846
    label(draw, (rx, 308), "当前解码模式", 17, MUTED)
    label(draw, (rx, 338), cur_T_txt, 19, bar_accent, role="sans_bold")
    draw.line((rx, 376, 1140, 376), fill=FAINT, width=1)
    notes = [
        ("T = 0.2", "首词 93.4%，稳妥但死板", GOLD, step == 1),
        ("T = 1.0", "前 4 词累积 90.4%", BLUE, step == 0),
        ("T = 1.8", "彩虹/薯条升至 5.5%", CORAL, step == 2),
        ("Top-p", "仅留核心核重归一化", MINT, step == 3),
    ]
    for idx, (k, desc, col, active) in enumerate(notes):
        ny = 398 + idx * 28
        label(draw, (rx, ny), k, 16, col if active else MUTED, role="math_bold")
        label(draw, (rx + 78, ny), desc, 16, WHITE if active else MUTED)


# ---------------------------------------------------------------------------
# Scene 10: protein_landscape (Levinthal Paradox & Rugged Free-Energy Funnel)
# ---------------------------------------------------------------------------


def draw_protein_landscape(draw, step, elapsed, t):
    heading(draw, "在天文数字构象空间里寻宝")
    subheading(draw, "莱文塔尔悖论、玻尔兹曼构象权重与低温能垒陷阱", "第四幕 · 生物医药")

    # Left: 3x supersampled rugged protein folding free-energy landscape
    ax_box = (104, 254, 626, 526)
    draw_axis(draw, ax_box, x_label="分子构象坐标 r", y_label="自由能 U(r)")
    x0, y0, x1, y1 = ax_box

    def rugged_u(z):
        # High unfolded plateau on left, misfolded local trap around -1.4, barrier at 0.1, deep native basin at +1.7
        base = 2.6 + 0.14 * (z ** 2)
        trap = -1.65 * np.exp(-((z + 1.55) / 0.58) ** 2)
        barrier = 1.35 * np.exp(-((z - 0.05) / 0.52) ** 2)
        native = -2.75 * np.exp(-((z - 1.65) / 0.62) ** 2)
        ripples = 0.12 * np.sin(5.8 * z)
        return base + trap + barrier + native + ripples

    zs = np.linspace(-3.0, 3.0, 360)
    us = rugged_u(zs)
    u_min, u_max = -0.3, 4.6

    def map_u(zv, uv):
        px = x0 + (x1 - x0) * ((zv + 3.0) / 6.0)
        py = y1 - (y1 - y0) * ((uv - u_min) / (u_max - u_min))
        return (px, py)

    def _paint_funnel(d, m, s):
        pts = [m(*map_u(zv, uv)) for zv, uv in zip(zs, us)]
        # Subtle fill beneath landscape
        poly = pts + [m(x1, y1), m(x0, y1)]
        d.polygon(poly, fill=(*BLUE, 22))
        d.line(pts, fill=(*BLUE, 235), width=3 * s, joint="curve")

        # Highlight local trap (CORAL) and global native basin (MINT)
        tx, ty = map_u(-1.55, float(rugged_u(-1.55)))
        nx, ny = map_u(1.65, float(rugged_u(1.65)))
        d.ellipse((*m(tx - 8, ty - 8), *m(tx + 8, ty + 8)), outline=(*CORAL, 235), width=2 * s)
        d.ellipse((*m(nx - 9, ny - 9), *m(nx + 9, ny + 9)), fill=(*MINT, 235))

        # Step 3: Trapped cold particle oscillating helplessly inside local trap
        if step >= 3:
            osc = -1.55 + 0.24 * math.sin(t * 5.2)
            ox, oy = map_u(osc, float(rugged_u(osc)))
            d.ellipse((*m(ox - 6.5, oy - 6.5), *m(ox + 6.5, oy + 6.5)), fill=(*CORAL, 255))
            # Barrier height double arrow
            bx, by_top = map_u(0.05, float(rugged_u(0.05)))
            draw_dashed_line(d, m(tx, ty), m(bx, ty), (*CORAL, 165), width=2 * s, dash=6 * s, gap=5 * s)
            draw_arrow_hi(d, m(bx, ty), m(bx, by_top + 4), (*CORAL, 230), width=2 * s, head_len=10 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_funnel)

    tx, ty = map_u(-1.55, float(rugged_u(-1.55)))
    nx, ny = map_u(1.65, float(rugged_u(1.65)))
    label(draw, (tx, ty + 28), "亚稳态错误折叠坑", 16, CORAL, role="sans_bold", anchor="ms")
    label(draw, (nx - 10, ny + 26), "天然低能活性态", 16, MINT, role="sans_bold", anchor="ms")
    if step >= 3:
        bx, by_top = map_u(0.05, float(rugged_u(0.05)))
        label(draw, (bx, by_top - 14), "高能垒 ΔE", 16, CORAL, role="sans_bold", anchor="ms")

    # Right: Levinthal Paradox numbers + Boltzmann weight (mathtext powers & clean spacing!)
    rx = 672
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    label(draw, (rx, 224), "莱文塔尔悖论（Levinthal, 1969）", 19, color(GOLD, a0), role="sans_bold")
    label(draw, (rx, 258), "100 个氨基酸残基的主链构象数：", 17, color(MUTED, a0))
    formula(draw, (rx, 296), r"3^{100} \approx 5.2 \times 10^{47}", 28, color(WHITE, a0), anchor="lm")

    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        label(draw, (rx, 336), "每秒试", 16, color(CORAL, a1), role="sans_bold")
        formula(draw, (rx + 56, 345), r"10^{13}", 18, color(CORAL, a1), anchor="lm", color_map={})
        label(draw, (rx + 100, 336), "次穷举：需", 16, color(CORAL, a1), role="sans_bold")
        formula(draw, (rx + 188, 345), r"1.6 \times 10^{27}", 18, color(CORAL, a1), anchor="lm", color_map={})
        label(draw, (rx + 280, 336), "年", 16, color(CORAL, a1), role="sans_bold")

        label(draw, (rx, 368), "宇宙年龄仅", 16, color(MINT, a1))
        formula(draw, (rx + 88, 377), r"1.38 \times 10^{10}", 17, color(MINT, a1), anchor="lm", color_map={})
        label(draw, (rx + 184, 368), "年 · 蛋白却毫秒折叠", 16, color(MINT, a1))

    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        draw.line((rx, 404, 1140, 404), fill=FAINT, width=1)
        label(draw, (rx, 418), "玻尔兹曼构象分布（小分子与蛋白通用）", 17, color(BLUE, a2), role="sans_bold")
        formula(draw, (rx, 480), r"P(r) \propto \exp\left(-\frac{U(r)}{k_B T}\right)", 24, color(WHITE, a2), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        label(draw, (rx, 540), "低温跨垒概率：", 16, color(CORAL, a3), role="sans_bold")
        formula(draw, (rx + 114, 549), r"\exp(-\Delta E / (k_B T)) \approx 0", 18, color(CORAL, a3), anchor="lm", color_map={})


# ---------------------------------------------------------------------------
# Scene 11: replica_exchange (Real Cold MH 0.0% vs REMC 91.1% = Exact Truth!)
# ---------------------------------------------------------------------------


def draw_replica_exchange(draw, step, elapsed, t):
    heading(draw, "翻越能垒：副本交换与药物设计")
    subheading(draw, "真实双阱势能模拟：单低温链 0.0% 锁死 vs 副本交换精准命中 91.1%", "第四幕 · 破壁利器")

    sim = _replica_exchange_cache()
    xs, E_shift = sim["xs"], sim["E_shift"]
    cold_tr, remc_tr = sim["cold_traj"], sim["remc_cold"]

    # Left: Double-well potential + Cold & Hot replicas + Swap arc
    ax_box = (104, 246, 558, 490)
    x_min, x_max = -3.0, 3.0
    e_max = 7.4
    draw_axis(
        draw,
        ax_box,
        x_ticks=((( -1.9 - x_min) / 6.0, "左陷阱"), (0.5, "能垒"), ((1.9 - x_min) / 6.0, "天然态")),
        y_ticks=((0.0, "0"), (3.0 / e_max, "3"), (6.0 / e_max, "6")),
        y_label="势能 E(x)",
    )
    x0, y0, x1, y1 = ax_box

    def map_e(xv, ev):
        px = x0 + (x1 - x0) * ((xv - x_min) / (x_max - x_min))
        py = y1 - (y1 - y0) * (ev / e_max)
        return (px, py)

    def _paint_well(d, m, s):
        pts = [m(*map_e(xv, ev)) for xv, ev in zip(xs, E_shift)]
        d.line(pts, fill=(*WHITE, 225), width=3 * s, joint="curve")

        # Mark left trap (1.06), barrier (5.98), right native well (0.00)
        p_left = map_e(-1.86, 1.06)
        p_right = map_e(1.93, 0.0)

        # Step 1: Cold walker stuck in left trap
        if step >= 1:
            osc_l = -1.86 + 0.16 * math.sin(t * 4.5)
            el = float(_double_well_energy(osc_l)) - sim["e_min"]
            cx_l, cy_l = map_e(osc_l, el)
            d.ellipse((*m(cx_l - 7, cy_l - 7), *m(cx_l + 7, cy_l + 7)), fill=(*BLUE, 255))

        # Step 2-3: Hot replica gliding across the barrier + violet swap arc into native well!
        if step >= 2:
            a2 = progress(elapsed, 0.70) if step == 2 else 1.0
            hot_x = 1.93 * math.sin(t * 1.45)
            hot_e = float(_double_well_energy(hot_x)) - sim["e_min"]
            hx, hy = map_e(hot_x, hot_e)
            d.ellipse((*m(hx - 7.5, hy - 7.5), *m(hx + 7.5, hy + 7.5)), fill=(*CORAL, int(245 * a2)))
            # Swap curved arrow connecting cold and native well
            draw_curved_arrow_hi(
                d, m(p_left[0] + 10, p_left[1] - 18), m((p_left[0] + p_right[0]) / 2, y0 + 28), m(p_right[0] - 10, p_right[1] - 18),
                (*VIOLET, int(235 * a2)), width=3 * s, head_len=14 * s,
            )
            # Cold replica landed in native well (step 3)
            if step >= 3:
                osc_r = 1.93 + 0.16 * math.cos(t * 4.5)
                er = float(_double_well_energy(osc_r)) - sim["e_min"]
                rx_n, ry_n = map_e(osc_r, er)
                d.ellipse((*m(rx_n - 8, ry_n - 8), *m(rx_n + 8, ry_n + 8)), fill=(*MINT, 255))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_well)

    label(draw, (map_e(-0.18, 5.98)[0], map_e(0.0, 5.98)[1] - 14), "ΔE = 4.92", 16, CORAL, role="math_bold", anchor="ms")
    label(draw, (map_e(1.18, 0.0)[0], y0 + 10), "玻尔兹曼真值：91.1%", 16, MINT, role="sans_bold", anchor="ms")

    # Bottom swap formula (left of x=1060)
    if step >= 2:
        a2 = progress(elapsed, 0.70) if step == 2 else 1.0
        formula(
            draw,
            (104, 566),
            r"\alpha_{\text{swap}} = \min\left(1,\; \exp((\beta_1 - \beta_2)(E_1 - E_2))\right)",
            22,
            color(VIOLET, a2),
            anchor="lm",
        )

    # Right: Stacked real 3,000-step trajectory comparison (external left region labels, zero overlap!)
    rx0, rx1 = 654, 1094
    tracks = [
        ("单条低温链（T = 0.45）", "0 次跨垒 · 天然态 0.0%", cold_tr, CORAL, 252, 362, step >= 1),
        ("副本交换 REMC（4 温度梯队）", "46 次跨垒 · 天然态 91.1%", remc_tr, MINT, 404, 514, step >= 3),
    ]
    for title_t, stat_t, tr, col, ty0, ty1, visible in tracks:
        if not visible:
            continue
        is_new = (step == 1 and col == CORAL) or (step == 3 and col == MINT)
        a_t = progress(elapsed, 0.75) if is_new else 1.0
        label(draw, (rx0, ty0 - 22), title_t, 16, color(WHITE, a_t), role="sans_bold")
        label(draw, (rx1, ty0 - 22), stat_t, 16, color(col, a_t), role="sans_bold", anchor="rt")

        def _paint_tr(d, m, s, _tr=tr, _col=col, _ty0=ty0, _ty1=ty1, _a=a_t):
            d.line((*m(rx0, _ty0), *m(rx0, _ty1)), fill=(*FAINT, int(210 * _a)), width=s)
            d.line((*m(rx0, _ty1), *m(rx1, _ty1)), fill=(*FAINT, int(210 * _a)), width=s)
            mid_y = (_ty0 + _ty1) * 0.5
            draw_dashed_line(d, m(rx0, mid_y), m(rx1, mid_y), (*FAINT, int(170 * _a)), width=s, dash=6 * s, gap=5 * s)
            d.rectangle((*m(rx0 + 1, _ty0 + 1), *m(rx1 - 1, mid_y)), fill=(*MINT, int(16 * _a)))
            n = len(_tr)
            pts = []
            for k in range(0, n, 6):
                px = rx0 + (rx1 - rx0) * (k / float(n - 1))
                v = max(-2.8, min(2.8, float(_tr[k])))
                py = _ty1 - (_ty1 - _ty0) * ((v + 2.8) / 5.6)
                pts.append(m(px, py))
            d.line(pts, fill=(*_col, int(235 * _a)), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (rx0 - 4, ty0 - 4, rx1 + 4, ty1 + 4), _paint_tr)
        # External left-side y-region labels completely clear of trajectories
        label(draw, (rx0 - 10, ty0 + 26), "天然态", 14, color(MINT, a_t), anchor="rm")
        label(draw, (rx0 - 10, ty1 - 24), "陷阱", 14, color(MUTED, a_t), anchor="rm")


# ---------------------------------------------------------------------------
# Scene 12: takeaway (One Blueprint, Three Worlds)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "用局部比较绕开全局配分函数，贯通统计、AI 与生物物理", "全集总结")

    cols = [
        (
            106,
            "数理统计",
            "核心骨架",
            BLUE,
            [
                "马尔可夫链：未来只看现在",
                "平稳分布：πP = π 忘掉起点",
                "细致平衡：双向流量严格打平",
                "M-H 准则：比值消去配分函数 Z",
            ],
        ),
        (
            458,
            "AI 与大模型",
            "采样与解码",
            GOLD,
            [
                "能量模型 EBM：MCMC 抽负样本",
                "朗之万 / HMC：借梯度顺坡提速",
                "Temperature：控制 Softmax 胖瘦",
                "Top-p 核采样：截断长尾噪声",
            ],
        ),
        (
            810,
            "生物医药",
            "构象寻宝",
            MINT,
            [
                "莱文塔尔悖论：3^100 天文迷宫",
                "玻尔兹曼权重：低能态主宰药效",
                "副本交换 REMC：高温助冷链跨垒",
                "落地药物 FEP 与蛋白折叠模拟",
            ],
        ),
    ]

    a0 = progress(elapsed, 0.70) if step == 0 else 1.0
    for idx, (cx, title_c, tag_c, accent, bullets) in enumerate(cols):
        if step == 0 and idx == 2:
            col_a = a0 * 0.45
        else:
            col_a = progress(elapsed, 0.70) if (step == 1 and idx >= 1) else 1.0
        draw.line((cx, 250, cx + 296, 250), fill=color(accent, col_a), width=3)
        label(draw, (cx, 266), title_c, 26, color(WHITE, col_a), role="serif_heavy")
        label(draw, (cx + 296, 274), tag_c, 16, color(accent, col_a), role="sans_bold", anchor="rt")
        for b_idx, b_txt in enumerate(bullets):
            by = 326 + b_idx * 44
            draw.ellipse((cx, by + 8, cx + 7, by + 15), fill=color(accent, col_a))
            if b_txt == "莱文塔尔悖论：3^100 天文迷宫":
                c_txt = color(WHITE if col_a > 0.7 else MUTED, col_a)
                label(draw, (cx + 18, by), "莱文塔尔悖论：", 18, c_txt)
                formula(draw, (cx + 148, by + 10), r"3^{100}", 19, c_txt, anchor="lm", color_map={})
                label(draw, (cx + 190, by), "天文迷宫", 18, c_txt)
            else:
                label(draw, (cx + 18, by), b_txt, 18, color(WHITE if col_a > 0.7 else MUTED, col_a))

    if step >= 1:
        a1 = progress(elapsed, 0.75)
        draw.line((106, 526, 1080, 526), fill=FAINT, width=1)
        formula(
            draw,
            (580, 568),
            r"\alpha(x \to y) = \min\left(1,\; \frac{\pi^*(y)\,q(x \mid y)}{\pi^*(x)\,q(y \mid x)}\right)",
            25,
            color(MINT, a1),
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 13: outro (Minimalist Closing Quote + S2E07 Season Finale Teaser)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.85) if step == 0 else 1.0
    label(
        draw,
        (640, 322),
        "算不出全宇宙的总和，也能靠局部比较走出真相。",
        38,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    draw.line((440, 376, 840, 376), fill=color(BLUE, a0 * 0.7), width=2)

    if step >= 1:
        a1 = progress(elapsed, 0.85)
        label(
            draw,
            (640, 420),
            "下集预告 · S2E07（第二季终章）：扩散模型的统计起源——从布朗运动到 AI 造药",
            21,
            color(GOLD, a1),
            role="sans_bold",
            anchor="mm",
        )
        label(
            draw,
            (640, 466),
            "Markov (1913) · Metropolis et al. (1953) · Hastings (1970) · Levinthal (1969) · Swendsen & Wang (1986) · Holtzman et al. (2020)",
            14,
            color(MUTED, a1 * 0.85),
            role="sans",
            anchor="mm",
        )
        label(
            draw,
            (640, 504),
            "钟形之外 · BeyondTheBell",
            19,
            color(MUTED, a1),
            role="sans",
            anchor="mm",
        )
