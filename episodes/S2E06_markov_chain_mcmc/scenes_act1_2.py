"""Act 1 & Act 2 animated scenes for S2E06 (Markov 1913 through Metropolis-Hastings simulation)."""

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
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached real numerical data (100% consistent with sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _pushkin_trajectories():
    """Exact Pushkin (1913) 2x2 transition matrix trajectories for 3 initial states."""
    p_vv = 1104.0 / 8638.0
    p_vc = 1.0 - p_vv
    p_cv = (8638.0 - 1104.0) / 11362.0
    p_cc = 1.0 - p_cv
    P = np.array([[p_vv, p_vc], [p_cv, p_cc]], dtype=np.float64)
    out = {}
    for key, p0 in (("V", [1.0, 0.0]), ("half", [0.5, 0.5]), ("C", [0.0, 1.0])):
        v = np.array(p0, dtype=np.float64)
        ys = [float(v[0])]
        for _ in range(6):
            v = v @ P
            ys.append(float(v[0]))
        out[key] = ys
    return out


def _bimodal_pdf(x):
    g1 = 0.35 * np.exp(-0.5 * ((x + 2.4) / 0.70) ** 2) / (0.70 * math.sqrt(2.0 * math.pi))
    g2 = 0.65 * np.exp(-0.5 * ((x - 2.0) / 0.95) ** 2) / (0.95 * math.sqrt(2.0 * math.pi))
    return g1 + g2


@lru_cache(maxsize=1)
def _mh_sim_cache():
    """Exact NumPy Metropolis-Hastings runs matching sim_check.py."""
    xs = np.linspace(-6.5, 6.0, 420)
    pdf = _bimodal_pdf(xs)

    def run_chain(sigma_q, n_steps=4500, burn_in=200, x0=-6.0, seed=42):
        rng = np.random.default_rng(seed)
        x = float(x0)
        px = float(_bimodal_pdf(x))
        chain = np.empty(n_steps, dtype=np.float64)
        acc = 0
        for i in range(n_steps):
            prop = x + rng.normal(0.0, sigma_q)
            p_prop = float(_bimodal_pdf(prop))
            if rng.random() < min(1.0, p_prop / max(px, 1e-300)):
                x, px = prop, p_prop
                acc += 1
            chain[i] = x
        return chain, acc / n_steps, float(np.mean(chain[burn_in:] > 0.0))

    c_small, acc_small, _ = run_chain(0.15)
    c_opt, acc_opt, rmass_opt = run_chain(1.80)
    c_large, acc_large, _ = run_chain(12.0)

    bins = np.linspace(-5.5, 5.5, 45)
    hist, edges = np.histogram(c_opt[200:], bins=bins, density=True)
    return {
        "xs": xs,
        "pdf": pdf,
        "hist": hist,
        "edges": edges,
        "c_small": c_small,
        "c_opt": c_opt,
        "c_large": c_large,
        "acc_small": acc_small,
        "acc_opt": acc_opt,
        "acc_large": acc_large,
        "rmass_opt": rmass_opt,
    }


# ---------------------------------------------------------------------------
# Scene 1: history (1913 Markov -> 1949 Ulam -> 1953 Metropolis / 1970 Hastings)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "打破独立性教条")
    subheading(draw, "从手数普希金长诗到现代 MCMC 的半世纪接力", "第一幕 · 历史谜题")

    line_y = 454
    xs = [258, 606, 954]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 1:
        p1 = progress(elapsed, 0.75) if step == 2 else (0.45 * progress(elapsed, 0.75) if step == 1 else 1.0)
        if step >= 2:
            draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=BLUE, width=3)
    if step >= 2:
        p2 = progress(elapsed, 0.75) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=GOLD, width=3)

    people = [
        ("markov", "1913", "安德烈·马尔可夫", "圣彼得堡 ·《叶甫盖尼·奥涅金》", "手数 20,000 字母奠基相依链条", BLUE),
        ("ulam", "1949", "斯坦尼斯瓦夫·乌拉姆", "洛斯阿拉莫斯 · 与冯·诺伊曼合作", "提出蒙特卡洛随机抽样方法", GOLD),
        ("metropolis", "1953 / 1970", "尼古拉斯·梅特罗波利斯", "MANIAC 团队 · 1970 黑斯廷斯推广", "合体成就 Metropolis-Hastings", MINT),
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
            310,
            width=168,
            height=196,
            alpha=a * (1.0 if is_active else 0.78),
            ring_color=accent if is_active else FAINT,
            ring_alpha=175 if is_active else 95,
        )

        def _dot(d, m, s, _cx=cx, _col=accent, _a=a):
            p0 = m(_cx - 7, line_y - 7)
            p1 = m(_cx + 7, line_y + 7)
            d.ellipse((*p0, *p1), fill=(*_col, int(255 * _a)))
        aa_overlay(draw, (cx - 12, line_y - 12, cx + 12, line_y + 12), _dot)

        label(draw, (cx, line_y - 26), year, 21, color(accent, a), role="math_bold", anchor="ms")
        label(draw, (cx, line_y + 28), name, 22, color(WHITE, a), role="serif_heavy", anchor="ms")
        label(draw, (cx, line_y + 56), work, 16, color(MUTED, a), role="sans", anchor="ms")
        label(draw, (cx, line_y + 82), desc, 16, color(accent if is_active else MUTED, a), role="sans", anchor="ms")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        formula(
            draw,
            (580, 586),
            r"\pi(x)P(x \to y) = \pi(y)P(y \to x) \;\to\; \text{EBM · LLM 解码 · 分子构象}",
            24,
            color(WHITE, a3),
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 2: pushkin_chain (1913 Eugene Onegin exact counts & 2x2 matrix)
# ---------------------------------------------------------------------------


def draw_pushkin_chain(draw, step, elapsed, t):
    heading(draw, "普希金长诗里的链条")
    subheading(draw, "《叶甫盖尼·奥涅金》前 20,000 字母真实统计（Markov, 1913）", "第一幕 · 直觉冲突")

    # Left: Bar comparison of Expected Independent VV (3,731) vs Observed VV (1,104)
    ax_box = (118, 266, 466, 514)
    y_max = 4200.0
    draw_axis(
        draw,
        ax_box,
        x_ticks=((0.28, "独立假设"), (0.74, "马尔可夫手数")),
        y_ticks=((0.0, "0"), (2000 / y_max, "2,000"), (4000 / y_max, "4,000")),
        y_label="连续双元音 (VV) 次数",
    )
    x0, y0, x1, y1 = ax_box
    bar_w = 78

    if step >= 1:
        g1 = progress(elapsed, 0.65) if step == 1 else 1.0
        cx1 = x0 + (x1 - x0) * 0.28
        top1 = y1 - (y1 - y0) * (3731.0 / y_max) * g1
        if top1 < y1 - 2:
            draw.rectangle((cx1 - bar_w / 2, top1, cx1 + bar_w / 2, y1 - 2), fill=(*CORAL, 165), outline=(*CORAL, 245), width=2)
        label(draw, (cx1, min(top1, y1 - 4) - 12), "3,731", 21, color(CORAL, g1), role="math_bold", anchor="ms")

    if step >= 2:
        g2 = progress(elapsed, 0.65) if step == 2 else 1.0
        cx2 = x0 + (x1 - x0) * 0.74
        top2 = y1 - (y1 - y0) * (1104.0 / y_max) * g2
        if top2 < y1 - 2:
            draw.rectangle((cx2 - bar_w / 2, top2, cx2 + bar_w / 2, y1 - 2), fill=(*BLUE, 225))
        label(draw, (cx2, min(top2, y1 - 4) - 12), "1,104", 21, color(BLUE, g2), role="math_bold", anchor="ms")
        # Dramatic ratio annotation
        a2 = progress(elapsed, 0.70) if step == 2 else 1.0
        label(draw, (cx2, min(top2, y1 - 4) - 44), "不足独立预测的 1/3", 16, color(MINT, a2), role="sans_bold", anchor="ms")

    # Summary strip beneath left chart (Step 0+)
    label(draw, (118, 566), "总计 20,000 字母：", 17, MUTED)
    label(draw, (268, 566), "元音 V = 8,638 (43.2%)", 17, BLUE, role="sans_bold")
    label(draw, (268, 592), "辅音 C = 11,362 (56.8%)", 17, GOLD, role="sans_bold")

    # Right: 2-state Markov chain diagram + 2x2 transition matrix
    vx, vy = 682, 336
    cx_n, cy_n = 964, 336
    rad = 42

    def _draw_chain(d, m, s):
        # Nodes V and C
        for nx, ny, col in ((vx, vy, BLUE), (cx_n, cy_n, GOLD)):
            p0, p1 = m(nx - rad, ny - rad), m(nx + rad, ny + rad)
            d.ellipse((*p0, *p1), fill=(*col, 38), outline=(*col, 240), width=3 * s)

        if step >= 3:
            a3 = progress(elapsed, 0.75)
            al = int(235 * a3)
            # Top arc V -> C (0.872)
            draw_curved_arrow_hi(
                d, m(vx + 32, vy - 30), m((vx + cx_n) / 2, vy - 96), m(cx_n - 32, cy_n - 30),
                (*BLUE, al), width=3 * s, head_len=14 * s,
            )
            # Bottom arc C -> V (0.663)
            draw_curved_arrow_hi(
                d, m(cx_n - 32, cy_n + 30), m((vx + cx_n) / 2, cy_n + 96), m(vx + 32, vy + 30),
                (*GOLD, al), width=3 * s, head_len=14 * s,
            )
            # Self-loop V -> V (left) with crisp directional arrowhead
            pts_v = []
            for k in range(36):
                ang = math.radians(40 + 272 * k / 35.0)
                px = vx - 62 + 30 * math.cos(ang)
                py = vy + 30 * math.sin(ang)
                pts_v.append(m(px, py))
            d.line(pts_v, fill=(*BLUE, int(215 * a3)), width=2 * s, joint="curve")
            ang_v = math.atan2(pts_v[-1][1] - pts_v[-4][1], pts_v[-1][0] - pts_v[-4][0])
            tip_v = pts_v[-1]
            hl = 10 * s
            d.polygon([
                tip_v,
                (tip_v[0] - hl * math.cos(ang_v - 0.45), tip_v[1] - hl * math.sin(ang_v - 0.45)),
                (tip_v[0] - hl * math.cos(ang_v + 0.45), tip_v[1] - hl * math.sin(ang_v + 0.45)),
            ], fill=(*BLUE, int(225 * a3)))
            # Self-loop C -> C (right) with crisp directional arrowhead
            pts_c = []
            for k in range(36):
                ang = math.radians(-140 + 272 * k / 35.0)
                px = cx_n + 62 + 30 * math.cos(ang)
                py = cy_n + 30 * math.sin(ang)
                pts_c.append(m(px, py))
            d.line(pts_c, fill=(*GOLD, int(215 * a3)), width=2 * s, joint="curve")
            ang_c = math.atan2(pts_c[-1][1] - pts_c[-4][1], pts_c[-1][0] - pts_c[-4][0])
            tip_c = pts_c[-1]
            d.polygon([
                tip_c,
                (tip_c[0] - hl * math.cos(ang_c - 0.45), tip_c[1] - hl * math.sin(ang_c - 0.45)),
                (tip_c[0] - hl * math.cos(ang_c + 0.45), tip_c[1] - hl * math.sin(ang_c + 0.45)),
            ], fill=(*GOLD, int(225 * a3)))

    aa_overlay(draw, (540, 224, 1120, 444), _draw_chain)

    label(draw, (vx, vy - 4), "V", 28, BLUE, role="math_bold", anchor="mm")
    label(draw, (vx, vy + 22), "元音", 14, MUTED, anchor="mm")
    label(draw, (cx_n, cy_n - 4), "C", 28, GOLD, role="math_bold", anchor="mm")
    label(draw, (cx_n, cy_n + 22), "辅音", 14, MUTED, anchor="mm")

    if step >= 3:
        a3 = progress(elapsed, 0.75)
        label(draw, ((vx + cx_n) / 2, vy - 76), "0.872", 20, color(BLUE, a3), role="math_bold", anchor="ms")
        label(draw, ((vx + cx_n) / 2, vy + 78), "0.663", 20, color(GOLD, a3), role="math_bold", anchor="mt")
        label(draw, (vx - 98, vy), "0.128", 18, color(BLUE, a3), role="math_bold", anchor="rm")
        label(draw, (cx_n + 98, cy_n), "0.337", 18, color(GOLD, a3), role="math_bold", anchor="lm")

        # Exact 2x2 transition matrix below diagram (shifted down 14px with both row & column labels)
        mx, my = 650, 528
        label(draw, (mx, my), "P =", 28, color(WHITE, a3), role="math_bold", anchor="rm")
        bx0, bx1, by0, by1 = mx + 44, mx + 276, my - 44, my + 44
        bcol = color(MUTED, a3)
        draw.line((bx0 + 12, by0, bx0, by0, bx0, by1, bx0 + 12, by1), fill=bcol, width=2)
        draw.line((bx1 - 12, by0, bx1, by0, bx1, by1, bx1 - 12, by1), fill=bcol, width=2)
        # Column headers
        label(draw, (bx0 + 62, by0 - 12), "V", 16, color(BLUE, a3), role="math_bold", anchor="ms")
        label(draw, (bx0 + 172, by0 - 12), "C", 16, color(GOLD, a3), role="math_bold", anchor="ms")
        # Row headers
        label(draw, (bx0 - 14, my - 20), "V", 16, color(BLUE, a3), role="math_bold", anchor="rm")
        label(draw, (bx0 - 14, my + 22), "C", 16, color(GOLD, a3), role="math_bold", anchor="rm")
        label(draw, (bx0 + 62, my - 20), "0.128", 23, color(BLUE, a3), role="math_bold", anchor="mm")
        label(draw, (bx0 + 172, my - 20), "0.872", 23, color(BLUE, a3), role="math_bold", anchor="mm")
        label(draw, (bx0 + 62, my + 22), "0.663", 23, color(GOLD, a3), role="math_bold", anchor="mm")
        label(draw, (bx0 + 172, my + 22), "0.337", 23, color(GOLD, a3), role="math_bold", anchor="mm")
        label(draw, (bx1 + 20, my), "每行之和 = 1", 17, color(MUTED, a3), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 3: stationary_ergodic (Convergence to pi = (0.432, 0.568))
# ---------------------------------------------------------------------------


def draw_stationary_ergodic(draw, step, elapsed, t):
    heading(draw, "忘掉起点：平稳分布与收敛")
    subheading(draw, "用普希金转移矩阵 P 反复演化，三条起点 6 步锁死同一极限", "第二幕 · 数学基石")

    trajs = _pushkin_trajectories()
    ax_box = (112, 260, 616, 524)
    draw_axis(
        draw,
        ax_box,
        x_ticks=[(k / 6.0, str(k)) for k in range(7)],
        y_ticks=((0.0, "0.0"), (0.432, "0.432"), (1.0, "1.0")),
        x_label="迭代步数 t",
        y_label="",
    )
    x0, y0, x1, y1 = ax_box
    label(draw, (x0, y0 - 14), "元音占比", 17, MUTED, anchor="lb")
    formula(draw, (x0 + 78, y0 - 22), r"P(X_t = V)", 18, MUTED, anchor="lm", color_map={})

    def pt_xy(k, val):
        return (x0 + (x1 - x0) * (k / 6.0), y1 - (y1 - y0) * val)

    # Reveal up to how many steps
    max_k = 0.0 if step == 0 else (6.0 * progress(elapsed, 1.35) if step == 1 else 6.0)

    def _paint_curves(d, m, s):
        # Stationary target line y = 0.432
        pi_y = y1 - (y1 - y0) * 0.4319
        draw_dashed_line(d, m(x0, pi_y), m(x1, pi_y), (*MINT, 195), width=2 * s, dash=9 * s, gap=6 * s)

        specs = [
            ("V", BLUE),
            ("half", GOLD),
            ("C", CORAL),
        ]
        for key, col in specs:
            ys = trajs[key]
            pts = [pt_xy(0, ys[0])]
            full_steps = int(math.floor(max_k))
            frac = max_k - full_steps
            for k in range(1, min(full_steps, 6) + 1):
                pts.append(pt_xy(k, ys[k]))
            if full_steps < 6 and frac > 1e-3:
                p_prev = pt_xy(full_steps, ys[full_steps])
                p_next = pt_xy(full_steps + 1, ys[full_steps + 1])
                pts.append((p_prev[0] + (p_next[0] - p_prev[0]) * frac, p_prev[1] + (p_next[1] - p_prev[1]) * frac))

            if len(pts) >= 2:
                d.line([m(*p) for p in pts], fill=(*col, 235), width=3 * s, joint="curve")
            for k in range(min(full_steps, 6) + 1):
                px, py = pt_xy(k, ys[k])
                r = 5.5
                d.ellipse((*m(px - r, py - r), *m(px + r, py + r)), fill=(*col, 255))

    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 12, y1 + 12), _paint_curves)

    # Legend cleanly placed top-right inside plot (mathtext p_0 so zero tofu boxes)
    leg_x = 422
    for idx, (prefix, expr, col) in enumerate([
        ("纯元音", r"p_0 = (1, 0)", BLUE),
        ("五五开", r"p_0 = (0.5, 0.5)", GOLD),
        ("纯辅音", r"p_0 = (0, 1)", CORAL),
    ]):
        ly = 256 + idx * 26
        draw.line((leg_x, ly, leg_x + 18, ly), fill=col, width=3)
        label(draw, (leg_x + 24, ly), prefix, 15, col, anchor="lm")
        formula(draw, (leg_x + 76, ly), expr, 16, col, anchor="lm", color_map={})

    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        pi_y = y1 - (y1 - y0) * 0.4319
        formula(draw, (x1 - 4, pi_y - 16), r"\pi_V = 0.432", 18, color(MINT, a2), anchor="rm", color_map={})

    # Right column: Rigorous equations & conditions
    rx = 668
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    label(draw, (rx, 240), "① 马尔可夫性质（无记忆）", 19, color(BLUE, a0), role="sans_bold")
    formula(
        draw,
        (rx, 286),
        r"P(X_{t+1} \mid X_t, \dots, X_0) = P(X_{t+1} \mid X_t)",
        22,
        color(WHITE, a0),
        anchor="lm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        label(draw, (rx, 336), "② 分布一步推进", 19, color(GOLD, a1), role="sans_bold")
        formula(draw, (rx, 376), r"p_t = p_0 P^t", 25, color(WHITE, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        label(draw, (rx, 418), "③ 指数衰减速率（第二特征值）", 19, color(VIOLET, a2), role="sans_bold")
        formula(
            draw,
            (rx, 456),
            r"|\lambda_2| = |0.128 - 0.663| = 0.535 \;\Rightarrow\; 0.535^6 \approx 0.023",
            20,
            color(WHITE, a2),
            anchor="lm",
        )

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        draw.line((rx, 492, 1086, 492), fill=FAINT, width=1)
        formula(draw, (rx, 526), r"\pi P = \pi", 30, color(MINT, a3), anchor="lm")
        label(draw, (rx + 124, 514), "不可约（任意状态互通）", 16, color(WHITE, a3), anchor="lm")
        label(draw, (rx + 124, 540), "非周期（不死板来回卡死）", 16, color(MUTED, a3), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 4: intractable_z (Combinatorial wall & ratio cancellation)
# ---------------------------------------------------------------------------


def draw_intractable_z(draw, step, elapsed, t):
    heading(draw, "天文数字的墙：配分函数 Z")
    subheading(draw, "算不出全空间求和，但比值里分母 Z 精确约掉", "第二幕 · 困境与破局")

    # Left: Target distribution decomposition
    lx = 96
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    formula(draw, (lx, 286), r"\pi(x) = \frac{\pi^*(x)}{Z}", 40, color(WHITE, a0), anchor="lm")

    # Numerator callout
    label(draw, (lx, 360), "分子（未归一化权重）", 17, color(MINT, a0), role="sans_bold")
    formula(draw, (lx, 396), r"\pi^*(x) = \exp(-E(x))", 23, color(WHITE, a0), anchor="lm")
    label(draw, (lx + 265, 396), "单点极快可算", 16, color(MINT, a0), anchor="lm")

    # Denominator callout
    label(draw, (lx, 444), "分母（配分函数）", 17, color(CORAL, a0), role="sans_bold")
    formula(draw, (lx, 482), r"Z = \sum_{x \in \Omega} \pi^*(x)", 24, color(WHITE, a0), anchor="lm")
    label(draw, (lx + 210, 482), "高维求和彻底撞墙", 16, color(CORAL, a0), anchor="lm")

    # Right: Log-scale dimensional explosion staircase (mathtext powers, zero Unicode superscripts)
    if step >= 1:
        rx0, ry0, rx1, ry1 = 626, 248, 1144, 486
        label(draw, (rx0, 224), "状态空间规模（对数尺度", 18, MUTED)
        formula(draw, (rx0 + 204, 234), r"\log_{10} |\Omega|", 19, MUTED, anchor="lm", color_map={})
        label(draw, (rx0 + 278, 224), "）", 18, MUTED)
        items = [
            ("1D 十格划分", 1.0, r"10^1 = 10", BLUE),
            ("10 个二值自旋", 3.01, r"2^{10} = 1,024", BLUE),
            ("10 根可旋转键", 10.79, r"12^{10} \approx 6.2 \times 10^{10}", GOLD),
            ("100 残基蛋白", 47.71, r"3^{100} \approx 5.2 \times 10^{47}", CORAL),
        ]
        max_log = 50.0
        row_h = 56
        g_bars = progress(elapsed, 0.90) if step == 1 else 1.0
        for idx, (name, lg, expr, col) in enumerate(items):
            by = ry0 + 18 + idx * row_h
            label(draw, (rx0, by + 12), name, 17, WHITE, anchor="lm")
            bar_x0 = rx0 + 148
            bar_max_w = rx1 - bar_x0 - 180
            bw = max(8.0, bar_max_w * (lg / max_log) * g_bars)
            draw.rectangle((bar_x0, by, bar_x0 + bw, by + 24), fill=(*col, 215))
            formula(draw, (bar_x0 + bw + 12, by + 12), expr, 18, col, anchor="lm", color_map={})

        if step >= 2:
            a2 = progress(elapsed, 0.65) if step == 2 else 1.0
            label(draw, (rx0, 492), "穷举 100 残基蛋白需", 17, color(CORAL, a2), role="sans_bold")
            formula(draw, (rx0 + 172, 502), r"1.6 \times 10^{27}", 19, color(CORAL, a2), anchor="lm", color_map={})
            label(draw, (rx0 + 266, 492), "年（远超宇宙年龄）", 17, color(CORAL, a2), role="sans_bold")

    # Step 3: Breakthrough ratio cancellation across bottom (safely left of x=1065)
    if step >= 3:
        a3 = progress(elapsed, 0.75)
        draw.line((96, 526, 1065, 526), fill=FAINT, width=1)
        label(draw, (96, 568), "破局关键：", 20, color(MINT, a3), role="sans_bold", anchor="lm")
        formula(
            draw,
            (210, 568),
            r"\frac{\pi(y)}{\pi(x)} = \frac{\pi^*(y) / Z}{\pi^*(x) / Z} = \frac{\pi^*(y)}{\pi^*(x)}",
            30,
            color(WHITE, a3),
            anchor="lm",
        )
        label(draw, (686, 568), "天文数字 Z 干脆约掉！", 20, color(MINT, a3), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 5: detailed_balance (Two-reservoir flux & zero-skip 3-line proof)
# ---------------------------------------------------------------------------


def draw_detailed_balance(draw, step, elapsed, t):
    heading(draw, "反过来造链：细致平衡条件")
    subheading(draw, "任意两点间来回流量严格打平，三行证得平稳分布", "第二幕 · 核心定理")

    # Left: Glowing probability reservoirs x & y + bidirectional animated flux pipes
    x_cx, x_cy, x_r = 204, 396, 58
    y_cx, y_cy, y_r = 456, 396, 48

    def _draw_reservoirs(d, m, s):
        # Reservoirs
        d.ellipse((*m(x_cx - x_r, x_cy - x_r), *m(x_cx + x_r, x_cy + x_r)), fill=(*BLUE, 40), outline=(*BLUE, 240), width=3 * s)
        d.ellipse((*m(y_cx - y_r, y_cy - y_r), *m(y_cx + y_r, y_cy + y_r)), fill=(*GOLD, 40), outline=(*GOLD, 240), width=3 * s)

        if step >= 1:
            a1 = progress(elapsed, 0.70) if step == 1 else 1.0
            al = int(235 * a1)
            # Top curved pipe x -> y
            p0_t, ctrl_t, p1_t = (x_cx + 40, x_cy - 44), ((x_cx + y_cx) / 2, x_cy - 114), (y_cx - 34, y_cy - 38)
            draw_curved_arrow_hi(d, m(*p0_t), m(*ctrl_t), m(*p1_t), (*BLUE, al), width=4 * s, head_len=15 * s)
            # Bottom curved pipe y -> x
            p0_b, ctrl_b, p1_b = (y_cx - 34, y_cy + 38), ((x_cx + y_cx) / 2, x_cy + 114), (x_cx + 40, x_cy + 44)
            draw_curved_arrow_hi(d, m(*p0_b), m(*ctrl_b), m(*p1_b), (*GOLD, al), width=4 * s, head_len=15 * s)

            # Animated flowing beads showing equal flux
            if step >= 2:
                for idx in range(3):
                    u = (t * 0.55 + idx / 3.0) % 1.0
                    inv = 1.0 - u
                    bx = inv * inv * p0_t[0] + 2 * inv * u * ctrl_t[0] + u * u * p1_t[0]
                    by = inv * inv * p0_t[1] + 2 * inv * u * ctrl_t[1] + u * u * p1_t[1]
                    d.ellipse((*m(bx - 5, by - 5), *m(bx + 5, by + 5)), fill=(*WHITE, 235))

                    bx2 = inv * inv * p0_b[0] + 2 * inv * u * ctrl_b[0] + u * u * p1_b[0]
                    by2 = inv * inv * p0_b[1] + 2 * inv * u * ctrl_b[1] + u * u * p1_b[1]
                    d.ellipse((*m(bx2 - 5, by2 - 5), *m(bx2 + 5, by2 + 5)), fill=(*WHITE, 235))

    aa_overlay(draw, (112, 260, 536, 540), _draw_reservoirs)

    label(draw, (x_cx, x_cy - 8), "状态 x", 20, WHITE, role="sans_bold", anchor="mm")
    formula(draw, (x_cx, x_cy + 20), r"\pi(x)", 22, BLUE, anchor="mm")
    label(draw, (y_cx, y_cy - 8), "状态 y", 20, WHITE, role="sans_bold", anchor="mm")
    formula(draw, (y_cx, y_cy + 20), r"\pi(y)", 22, GOLD, anchor="mm")

    if step >= 1:
        a1 = progress(elapsed, 0.70) if step == 1 else 1.0
        formula(draw, (330, 272), r"\pi(x)\,P(x \to y)", 23, color(BLUE, a1), anchor="mm")
        formula(draw, (330, 524), r"\pi(y)\,P(y \to x)", 23, color(GOLD, a1), anchor="mm")
    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        label(draw, (330, 396), "通量相等", 18, color(MINT, a2), role="sans_bold", anchor="mm")

    # Right: Zero-skip 3-line proof
    rx = 590
    if step == 0:
        a0 = progress(elapsed, 0.65)
        label(draw, (rx, 290), "正向问题（已知 P 求 π）：", 20, color(MUTED, a0))
        formula(draw, (rx, 336), r"P \;\longrightarrow\; \pi", 28, color(MUTED, a0), anchor="lm")
        label(draw, (rx, 412), "MCMC 逆向思维（已知目标 π 造 P）：", 21, color(MINT, a0), role="sans_bold")
        formula(draw, (rx, 464), r"\pi \;\longrightarrow\; \text{设计 } P \text{ 使 } \pi P = \pi", 27, color(WHITE, a0), anchor="lm")
    else:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        label(draw, (rx, 240), "细致平衡条件（Detailed Balance）", 19, color(MINT, a1), role="sans_bold")
        formula(draw, (rx, 286), r"\pi(x)\,P(x \to y) = \pi(y)\,P(y \to x)", 26, color(WHITE, a1), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.75)
        draw.line((rx, 326, 1140, 326), fill=FAINT, width=1)
        label(draw, (rx, 350), "三行零跳步证明（细致平衡 ⇒ 平稳分布）：", 18, color(BLUE, a3), role="sans_bold")
        formula(
            draw,
            (rx, 404),
            r"\sum_x \pi(x)\,P(x \to y) = \sum_x \pi(y)\,P(y \to x)",
            24,
            color(WHITE, a3),
            anchor="lm",
        )
        formula(
            draw,
            (rx + 206, 468),
            r"= \pi(y) \sum_x P(y \to x) = \pi(y)",
            24,
            color(GOLD, a3),
            anchor="lm",
        )
        label(draw, (rx + 286, 502), "（行和恒等于 1）", 15, color(MUTED, a3), anchor="lm")
        formula(
            draw,
            (rx, 554),
            r"\Rightarrow\;\; \pi P = \pi \quad (\text{平稳分布证毕})",
            27,
            color(MINT, a3),
            anchor="lm",
        )


# ---------------------------------------------------------------------------
# Scene 6: mh_derivation (Metropolis-Hastings zero-skip derivation & valve)
# ---------------------------------------------------------------------------


def draw_mh_derivation(draw, step, elapsed, t):
    heading(draw, "Metropolis-Hastings：拒绝的艺术")
    subheading(draw, "加装接受率阀门 α，让任意提议分布强行满足细致平衡", "第二幕 · 核心推导")

    lx = 92
    # Step 0
    a0 = progress(elapsed, 0.60) if step == 0 else 1.0
    c0 = WHITE if step == 0 else MUTED
    label(draw, (lx, 224), "① 任选易抽样提议 q(y | x)（通常打破平衡）：", 17, color(GOLD if step == 0 else MUTED, a0), role="sans_bold")
    formula(draw, (lx, 260), r"\pi(x)\,q(y \mid x) \neq \pi(y)\,q(x \mid y)", 23, color(c0, a0), anchor="lm")

    # Step 1
    if step >= 1:
        a1 = progress(elapsed, 0.60) if step == 1 else 1.0
        c1 = WHITE if step == 1 else MUTED
        label(draw, (lx, 298), "② 乘上接受率阀门 α(x → y) ∈ [0, 1]：", 17, color(MINT if step == 1 else MUTED, a1), role="sans_bold")
        formula(draw, (lx, 332), r"P(x \to y) = q(y \mid x)\,\alpha(x \to y)", 23, color(c1, a1), anchor="lm")

    # Step 2
    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        c2 = WHITE if step == 2 else MUTED
        label(draw, (lx, 370), "③ 代入细致平衡移项（配分函数 Z 自动消去）：", 17, color(BLUE if step == 2 else MUTED, a2), role="sans_bold")
        formula(
            draw,
            (lx, 420),
            r"\frac{\alpha(x \to y)}{\alpha(y \to x)} = \frac{\pi(y)\,q(x \mid y)}{\pi(x)\,q(y \mid x)} = \frac{\pi^*(y)\,q(x \mid y)}{\pi^*(x)\,q(y \mid x)}",
            23,
            color(c2, a2),
            anchor="lm",
        )

    # Step 3
    if step >= 3:
        a3 = progress(elapsed, 0.70) if step == 3 else 1.0
        label(draw, (lx, 474), "④ 较大一方取满 1（最大化游走效率）：", 17, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (lx, 532),
            r"\alpha(x \to y) = \min\left(1,\; \frac{\pi^*(y)\,q(x \mid y)}{\pi^*(x)\,q(y \mid x)}\right)",
            26,
            color(WHITE, a3),
            anchor="lm",
        )

    # Right column: Flow throttle valve diagram + Step 4 symmetric Metropolis & rejection rule
    rx = 774
    label(draw, (rx, 224), "接受率阀门：强行拉平双向通量", 18, MUTED)

    bar_x0 = rx + 82
    max_w = 278
    raw_xy = 1.00
    raw_yx = 0.56
    # Before step 1: show raw imbalance; step >= 1: throttle the larger flow down to match 0.56!
    bal_prog = 0.0 if step == 0 else (progress(elapsed, 0.90) if step == 1 else 1.0)
    eff_xy = raw_xy - (raw_xy - raw_yx) * bal_prog
    eff_yx = raw_yx

    # Row 1: x -> y (throttled right segment darkened with dashed outline for crisp contrast!)
    y_r1 = 272
    label(draw, (rx, y_r1 + 14), "x → y", 18, BLUE, role="math_bold", anchor="lm")
    keep_x = bar_x0 + max_w * eff_xy
    full_x = bar_x0 + max_w * raw_xy
    draw.rectangle((bar_x0, y_r1, keep_x, y_r1 + 28), fill=(*BLUE, 215))
    if full_x - keep_x > 4:
        draw.rectangle((keep_x, y_r1, full_x, y_r1 + 28), fill=(18, 28, 44, 215))
        def _dash_cut(d, m, s):
            draw_dashed_line(d, m(keep_x, y_r1), m(full_x, y_r1), (*FAINT, 210), width=s, dash=6 * s, gap=4 * s)
            draw_dashed_line(d, m(keep_x, y_r1 + 28), m(full_x, y_r1 + 28), (*FAINT, 210), width=s, dash=6 * s, gap=4 * s)
            draw_dashed_line(d, m(full_x, y_r1), m(full_x, y_r1 + 28), (*FAINT, 210), width=s, dash=5 * s, gap=4 * s)
        aa_overlay(draw, (keep_x - 2, y_r1 - 2, full_x + 2, y_r1 + 30), _dash_cut)
    if step >= 1:
        label(draw, ((keep_x + full_x) * 0.5, y_r1 + 14), "× α < 1", 16, WHITE, role="math_bold", anchor="mm")

    # Row 2: y -> x
    y_r2 = 322
    label(draw, (rx, y_r2 + 14), "y → x", 18, GOLD, role="math_bold", anchor="lm")
    draw.rectangle((bar_x0, y_r2, bar_x0 + max_w * eff_yx, y_r2 + 28), fill=(*GOLD, 215))
    if step >= 1:
        label(draw, (bar_x0 + max_w * eff_yx + 12, y_r2 + 14), "× α = 1", 16, MINT, role="math_bold", anchor="lm")

    # Dashed alignment guide when balanced
    if bal_prog > 0.5:
        gx = bar_x0 + max_w * raw_yx
        draw.line((gx, y_r1 - 8, gx, y_r2 + 34), fill=MINT, width=2)
        label(draw, (gx, y_r2 + 52), "通量严格对齐！", 16, MINT, role="sans_bold", anchor="ms")

    # Step 4: Symmetric 1953 Metropolis & crucial rejection rule (generous gap above tall parens)
    if step >= 4:
        a4 = progress(elapsed, 0.70)
        draw.line((rx, 396, 1140, 396), fill=FAINT, width=1)
        label(draw, (rx, 410), "⑤ 对称提议 q(y|x)=q(x|y)（1953）", 16, color(GOLD, a4), role="sans_bold")
        formula(draw, (rx, 470), r"\alpha = \min\left(1,\; \frac{\pi^*(y)}{\pi^*(x)}\right)", 22, color(WHITE, a4), anchor="lm")
        label(draw, (rx, 526), "铁律：被拒时须把当前 x 再记入样本！", 16, color(CORAL, a4), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: mh_visual_sim (Real NumPy bimodal MH + step-size diagnostics)
# ---------------------------------------------------------------------------


def draw_mh_visual_sim(draw, step, elapsed, t):
    heading(draw, "亲眼看见 MCMC 寻宝与诊断")
    subheading(draw, "4,500 步双峰目标真实模拟与提议步长诊断", "第二幕 · 实战验证")

    sim = _mh_sim_cache()
    xs, pdf = sim["xs"], sim["pdf"]
    hist, edges = sim["hist"], sim["edges"]

    # Left main plot: target bimodal density + burn-in walker (step 0) or histogram (step >= 1)
    ax_box = (108, 256, 718, 532)
    x_min, x_max = -6.2, 5.8
    y_max = 0.34
    draw_axis(
        draw,
        ax_box,
        x_ticks=[((v - x_min) / (x_max - x_min), str(v)) for v in (-6, -4, -2, 0, 2, 4)],
        y_ticks=((0.0, "0"), (0.15 / y_max, "0.15"), (0.30 / y_max, "0.30")),
        x_label="状态 x",
        y_label="概率密度 π(x)",
    )
    x0, y0, x1, y1 = ax_box

    def map_pt(xv, yv):
        px = x0 + (x1 - x0) * ((xv - x_min) / (x_max - x_min))
        py = y1 - (y1 - y0) * (yv / y_max)
        return (px, py)

    def _paint_main(d, m, s):
        # Histogram bars (step >= 1)
        if step >= 1:
            hg = progress(elapsed, 0.85) if step == 1 else 1.0
            for val, e0, e1 in zip(hist, edges[:-1], edges[1:]):
                if val <= 1e-4:
                    continue
                p_tl = m(*map_pt(e0 + 0.02, val * hg))
                p_br = m(*map_pt(e1 - 0.02, 0.0))
                if p_br[1] > p_tl[1] + 1 and p_br[0] > p_tl[0] + 1:
                    d.rectangle((p_tl[0], p_tl[1], p_br[0], p_br[1]), fill=(*MINT, 115), outline=(*MINT, 175), width=max(1, s // 2))

        # Exact target bimodal curve
        pts = [m(*map_pt(xv, yv)) for xv, yv in zip(xs, pdf) if x_min <= xv <= x_max]
        d.line(pts, fill=(*BLUE, 245), width=3 * s, joint="curve")

        # Step 0: Burn-in climb from x0=-6.0
        if step == 0:
            burn_chain = sim["c_opt"][:45]
            k_cur = min(len(burn_chain) - 1, int(progress(elapsed, 2.2) * (len(burn_chain) - 1)))
            # Draw trail on x-axis climbing into target
            for k in range(k_cur + 1):
                xv = float(burn_chain[k])
                yv = float(_bimodal_pdf(xv))
                px, py = map_pt(xv, yv)
                al = int(60 + 180 * (k / max(1, k_cur)))
                r = 3.5 if k < k_cur else 7.5
                col = GOLD if k < 10 else MINT
                d.ellipse((*m(px - r, py - r), *m(px + r, py + r)), fill=(*col, al))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_main)

    if step == 0:
        px_s, py_s = map_pt(-6.0, 0.0)
        # Two-line label in pure-black space far left of density slope + thin leader line
        lbl_x, lbl_y = x0 + 26, y1 - 122
        label(draw, (lbl_x, lbl_y), "起点", 16, GOLD, role="sans_bold")
        formula(draw, (lbl_x + 38, lbl_y + 9), r"x_0 = -6", 17, GOLD, anchor="lm", color_map={})
        label(draw, (lbl_x, lbl_y + 24), "预热期丢弃", 15, MUTED)
        draw.line((px_s + 2, lbl_y + 48, px_s + 2, py_s - 10), fill=GOLD, width=2)
    else:
        label(draw, (x0 + 18, y0 + 12), "冰蓝线：精确双峰目标 π(x)", 16, BLUE)
        label(draw, (x0 + 18, y0 + 34), "薄荷柱：4,500 步 MH 采样直方图", 16, MINT)
        label(draw, (x1 - 6, y0 + 12), "右峰实测 62.2%（真值 63.8%）", 16, WHITE, role="sans_bold", anchor="rt")

    # Right: 3 diagnostic trace strips (open L-axes, extra vertical rhythm, 100% clear of Sigma)
    rx0, rx1 = 766, 1094
    strips = [
        ("步长太小 σ=0.15", "接受率 93.4% · 困死左峰", sim["c_small"][:600], CORAL, 246, 316, step >= 2),
        ("步长适中 σ=1.80", "接受率 55.7% · 高效混合", sim["c_opt"][:600], MINT, 356, 426, step >= 1),
        ("步长太大 σ=12.0", "接受率 16.8% · 卡成台阶", sim["c_large"][:600], GOLD, 466, 536, step >= 3),
    ]
    for title_s, sub_s, tr, col, sy0, sy1, visible in strips:
        if not visible:
            continue
        is_new = (step == 1 and col == MINT) or (step == 2 and col == CORAL) or (step == 3 and col == GOLD)
        a_s = progress(elapsed, 0.70) if is_new else 1.0
        label(draw, (rx0, sy0 - 22), title_s, 16, color(col, a_s), role="sans_bold")
        label(draw, (rx1, sy0 - 22), sub_s, 15, color(MUTED, a_s), anchor="rt")

        def _paint_trace(d, m, s, _tr=tr, _col=col, _sy0=sy0, _sy1=sy1, _a=a_s):
            # Minimalist open L-axis (no closed box border)
            d.line((*m(rx0, _sy0), *m(rx0, _sy1)), fill=(*FAINT, int(210 * _a)), width=s)
            d.line((*m(rx0, _sy1), *m(rx1, _sy1)), fill=(*FAINT, int(210 * _a)), width=s)
            mid_y = (_sy0 + _sy1) * 0.5
            draw_dashed_line(d, m(rx0, mid_y), m(rx1, mid_y), (*FAINT, int(160 * _a)), width=s, dash=6 * s, gap=5 * s)
            n = len(_tr)
            pts = []
            for k in range(0, n, 2):
                px = rx0 + (rx1 - rx0) * (k / float(n - 1))
                v = max(-5.2, min(5.2, float(_tr[k])))
                py = _sy1 - (_sy1 - _sy0) * ((v + 5.2) / 10.4)
                pts.append(m(px, py))
            d.line(pts, fill=(*_col, int(235 * _a)), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (rx0 - 4, sy0 - 4, rx1 + 4, sy1 + 4), _paint_trace)
