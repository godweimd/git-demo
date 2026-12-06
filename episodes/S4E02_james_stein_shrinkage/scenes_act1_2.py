"""Act I & Act II scene drawers for S4E02: James-Stein Paradox & Shrinkage Estimation.

Scenes:
  1. stein_paradox_hook    — 1956 Stein shock + century timeline (Gauss, Wald, Stein, Efron)
  2. baseball_1970         — 1970 MLB 18 players real dataset shrinkage & 3.53x SSE drop
  3. geometry_overlength   — High-D noise orthogonality & Pythagorean overlength proof
  4. js_formula_intro      — James-Stein formula, (p-2) threshold & positive-part JS+
  5. stein_lemma_proof     — Stein's Lemma zero-skip integration by parts
  6. risk_dominance_proof  — 3-line SURE risk dominance proof + exact curves (p=3,5,10,20)
  7. empirical_bayes_view  — Empirical Bayes prior interpretation & The Clemente Problem
"""

import math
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
    draw_glow_polyline_hi,
    draw_shrinkage_emblem_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: 1956 Stein's Paradox Hook & Century Timeline
# ---------------------------------------------------------------------------
def draw_stein_paradox_hook(draw, step, elapsed, t):
    heading(draw, "三维以上，样本均值不再最优？", size=44)
    if step < 3:
        subheading(draw, "1956 年查尔斯 · 斯坦因投下的统计深水炸弹", "Berkeley Symposium · 1956 / 1961")
    else:
        subheading(draw, "从高斯样本均值到高维收缩估计的百年演进", "1809 → 1950 → 1956/61 → 1975")

    p = progress(elapsed, 0.55)

    if step <= 2:
        # Left side: Dimension gate visual p=1, p=2 (Admissible) vs p>=3 (Inadmissible!)
        # Right side: Radial shrinkage sphere demonstration
        cols_x = [200, 390, 610]
        dim_specs = [
            ("p = 1", "一维数轴", "样本均值可容许", BLUE, True),
            ("p = 2", "二维平面", "样本均值仍可容许", BLUE, True),
            ("p ≥ 3", "三维及高维", "样本均值不可容许！", CORAL if step >= 1 else MUTED, False),
        ]

        def _paint_dims(d, m, s):
            # p=1 number line
            cx1, cy1 = cols_x[0], 348
            d.line((*m(cx1 - 68, cy1), *m(cx1 + 68, cy1)), fill=(*BLUE, 210), width=max(2, int(2.6 * s)))
            dx1 = 16 * math.sin(t * 1.4)
            d.ellipse((*m(cx1 + dx1 - 7, cy1 - 7), *m(cx1 + dx1 + 7, cy1 + 7)), fill=(*GOLD, 245))
            d.ellipse((*m(cx1 - 4, cy1 - 4), *m(cx1 + 4, cy1 + 4)), fill=(*WHITE, 200))

            # p=2 circle plane
            cx2, cy2 = cols_x[1], 348
            r2 = 54
            d.line((*m(cx2 - r2 - 12, cy2), *m(cx2 + r2 + 12, cy2)), fill=(*FAINT, 190), width=max(1, int(1.6 * s)))
            d.line((*m(cx2, cy2 - r2 - 12), *m(cx2, cy2 + r2 + 12)), fill=(*FAINT, 190), width=max(1, int(1.6 * s)))
            d.ellipse((*m(cx2 - r2, cy2 - r2), *m(cx2 + r2, cy2 + r2)), outline=(*BLUE, 210), width=max(2, int(2.4 * s)))
            ang2 = t * 0.9
            px2, py2 = cx2 + 34 * math.cos(ang2), cy2 + 34 * math.sin(ang2)
            d.ellipse((*m(px2 - 6, py2 - 6), *m(px2 + 6, py2 + 6)), fill=(*GOLD, 245))

            # p>=3 3D wireframe sphere glowing when step >= 1
            cx3, cy3 = cols_x[2], 348
            r3 = 66
            hi3 = 1.0 if step >= 1 else 0.35
            col3 = CORAL if step == 1 else (MINT if step >= 2 else BLUE)
            d.ellipse(
                (*m(cx3 - r3, cy3 - r3), *m(cx3 + r3, cy3 + r3)),
                fill=(*col3, int(26 * hi3)),
                outline=(*col3, int(235 * hi3)),
                width=max(2, int(2.8 * s)),
            )
            # Equator & meridian ellipses
            d.ellipse(
                (*m(cx3 - r3, cy3 - r3 * 0.34), *m(cx3 + r3, cy3 + r3 * 0.34)),
                outline=(*col3, int(150 * hi3)),
                width=max(1, int(1.8 * s)),
            )
            d.ellipse(
                (*m(cx3 - r3 * 0.36, cy3 - r3), *m(cx3 + r3 * 0.36, cy3 + r3)),
                outline=(*col3, int(150 * hi3)),
                width=max(1, int(1.8 * s)),
            )
            if step >= 2:
                # Inward shrinkage arrows toward origin
                pull = 0.5 + 0.5 * math.sin(t * 2.0)
                for ang in (0.4, 2.3, 4.1, 5.5):
                    sx = cx3 + r3 * 0.92 * math.cos(ang)
                    sy = cy3 + r3 * 0.92 * math.sin(ang)
                    ex = cx3 + r3 * (0.46 + 0.08 * pull) * math.cos(ang)
                    ey = cy3 + r3 * (0.46 + 0.08 * pull) * math.sin(ang)
                    draw_arrow_hi(d, m(sx, sy), m(ex, ey), (*MINT, 245), width=max(2, int(2.4 * s)), head_len=9 * s)
            d.ellipse((*m(cx3 - 5, cy3 - 5), *m(cx3 + 5, cy3 + 5)), fill=(*GOLD, 245))

        aa_overlay(draw, (110, 250, 710, 445), _paint_dims)

        for idx, (dim_txt, sub_txt, status_txt, col_t, ok) in enumerate(dim_specs):
            cx = cols_x[idx]
            active = 1.0 if (idx < 2 or step >= 1) else 0.45
            if idx == 2 and step >= 2:
                col_t = MINT
                status_txt = "集体向原点收缩更优！"
            label(draw, (cx, 232), dim_txt, 26, color(col_t, active), role="math_bold", anchor="mm")
            label(draw, (cx, 456), sub_txt, 19, color(WHITE, active), role="sans_bold", anchor="mm")
            label(draw, (cx, 486), status_txt, 17, color(col_t, active), role="sans", anchor="mm")

        # Vertical subtle divider
        draw.line((735, 224, 735, 520), fill=FAINT, width=1)

        # Right side: Key statement & formula preview
        if step == 0:
            label(draw, (775, 244), "经典估计信条", 24, GOLD, role="serif_heavy")
            formula(draw, (775, 312), "X ~ N(θ, σ^2 I_p)", 28, WHITE, anchor="lm")
            label(draw, (775, 372), "估计未知均值向量 θ：", 20, MUTED, role="sans")
            formula(draw, (775, 424), r"\hat{\theta}_{MLE} = X", 32, BLUE, anchor="lm")
            label(draw, (775, 478), "无偏、极小极大、最直观", 19, MUTED, role="sans")
        elif step == 1:
            a1 = p
            label(draw, (775, 244), "1956 斯坦因定理", 24, color(CORAL, a1), role="serif_heavy")
            label(draw, (775, 294), "只要同时估计的维度", 20, color(WHITE, a1), role="sans")
            formula(draw, (775, 344), "p ≥ 3", 36, color(CORAL, a1), anchor="lm")
            label(draw, (775, 398), "存在另一个估计量，", 20, color(WHITE, a1), role="sans")
            label(draw, (775, 434), "对空间里每一个真值 θ：", 20, color(WHITE, a1), role="sans")
            formula(draw, (775, 484), r"E‖\hat{\theta} - \theta‖^2 < E‖X - \theta‖^2", 24, color(MINT, a1), anchor="lm")
        else:
            a2 = p
            label(draw, (775, 236), "1961 James-Stein 构造", 24, color(MINT, a2), role="serif_heavy")
            formula(
                draw,
                (775, 326),
                r"\hat{\theta}_{JS} = \left(1 - \frac{(p-2)\sigma^2}{‖X‖^2}\right) X",
                27,
                WHITE,
                anchor="lm",
                alpha=a2,
            )
            label(draw, (775, 412), "把样本均值集体往原点拉回一截", 20, color(GOLD, a2), role="sans_bold")
            label(draw, (775, 450), "无论真值 θ 藏在哪，总误差必更低", 19, color(MUTED, a2), role="sans")

        # Bottom crisp footnote
        label(draw, (86, 566), "损失函数：总平方误差", 19, MUTED, role="sans")
        formula(draw, (292, 577), r"L(\theta, \hat{\theta}) = \sum (\hat{\theta}_i - \theta_i)^2", 21, MUTED, anchor="lm")
    else:
        # Step 3: Clean 4-milestone century timeline with 3 archival portraits + Stein emblem
        xs = [195, 465, 735, 1005]
        y_line = 432

        def _paint_timeline(d, m, s):
            d.line((*m(110, y_line), *m(1090, y_line)), fill=(*FAINT, 220), width=max(2, int(2.4 * s)))
            prog_x = 110 + 980 * ck.smoothstep(0.0, 0.85, elapsed)
            d.line((*m(110, y_line), *m(prog_x, y_line)), fill=(*GOLD, 230), width=max(2, int(3.0 * s)))
            for cx, col_n in zip(xs, (BLUE, VIOLET, MINT, GOLD)):
                d.ellipse((*m(cx - 7, y_line - 7), *m(cx + 7, y_line + 7)), fill=(*col_n, 255))
            # Stein geometric emblem at xs[2]
            draw_shrinkage_emblem_hi(d, xs[2], 304, 68, m, s, alpha=int(255 * p), phase=t)

        aa_overlay(draw, (90, 210, 1110, 460), _paint_timeline)

        # Portraits at 0 (Gauss), 1 (Wald), 3 (Efron)
        paste_portrait(draw, "gauss", xs[0], 304, width=136, height=160, alpha=p, ring_color=BLUE)
        paste_portrait(draw, "wald", xs[1], 304, width=136, height=160, alpha=p, ring_color=VIOLET)
        paste_portrait(draw, "efron", xs[3], 304, width=136, height=160, alpha=p, ring_color=GOLD)

        cards = [
            ("1809", "高斯", "最小二乘与样本均值", BLUE),
            ("1950", "沃德", "统计决策与可容许性", VIOLET),
            ("1956 / 1961", "斯坦因 & 詹姆斯", "三维以上收缩占优", MINT),
            ("1973 / 1975", "埃弗隆 & 莫里斯", "经验贝叶斯与棒球实证", GOLD),
        ]
        for cx, (yr, nm, desc, col_c) in zip(xs, cards):
            label(draw, (cx, 464), yr, 21, color(col_c, p), role="math_bold", anchor="mm")
            label(draw, (cx, 496), nm, 22, color(WHITE, p), role="serif_heavy", anchor="mm")
            label(draw, (cx, 526), desc, 16, color(MUTED, p), role="sans", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 2: 1970 MLB 18 Players Baseball Miracle (Efron & Morris 1975)
# ---------------------------------------------------------------------------
def draw_baseball_1970(draw, step, elapsed, t):
    bb = sim_data()["baseball"]
    players = bb["players"]

    heading(draw, "1970 棒球 18 人：向均值收缩的奇迹", size=42)
    subheading(draw, "Efron & Morris (1975, JASA) · 前 45 次击球预测剩余赛季", "n = 45 · k = 18 位 MLB 球员")

    # Left visual: 18-player 3-row slope/shrinkage diagram (x = batting average [0.14, 0.42])
    x0, x1 = 104, 710
    y_top, y_mid, y_bot = 282, 398, 516
    vmin, vmax = 0.14, 0.42

    def vx(val):
        return x0 + (x1 - x0) * (val - vmin) / (vmax - vmin)

    shrink_prog = 0.0
    if step == 2:
        shrink_prog = ck.smoothstep(0.0, 1.35, elapsed)
    elif step >= 3:
        shrink_prog = 1.0

    g_x = vx(bb["grand_mean"])

    def _paint_baseball(d, m, s):
        # Three horizontal reference rails
        rails = [(y_top, BLUE, 160), (y_mid, MINT, 180 if step >= 2 else 70), (y_bot, GOLD, 175 if step >= 1 else 70)]
        for ry, rcol, ra in rails:
            d.line((*m(x0, ry), *m(x1, ry)), fill=(*rcol, ra), width=max(1, int(1.8 * s)))

        # Grand mean vertical dashed guide
        draw_dashed_line(d, m(g_x, y_top - 22), m(g_x, y_bot + 24), (*GOLD, 165), width=max(1, int(1.8 * s)), dash=int(7 * s), gap=int(5 * s))

        # Lines from MLE -> JS -> Truth
        for idx, pl in enumerate(players):
            xm = vx(pl["mle"])
            xj = vx(pl["mle"] + (pl["js"] - pl["mle"]) * shrink_prog)
            xt = vx(pl["truth"])
            is_hi = idx in (0, 1, 16, 17)

            # MLE -> JS connecting lines when step >= 2
            if step >= 2:
                la = 220 if is_hi else 95
                lcol = CORAL if idx == 0 else (MINT if is_hi else BLUE)
                d.line((*m(xm, y_top), *m(xj, y_mid)), fill=(*lcol, la), width=max(1, int((2.3 if is_hi else 1.2) * s)))
                # JS -> Truth connecting lines
                d.line((*m(xj, y_mid), *m(xt, y_bot)), fill=(*MINT, int(la * 0.72)), width=max(1, int((1.8 if is_hi else 1.0) * s)))
            elif step == 1:
                # Direct MLE -> Truth error lines
                la = 195 if is_hi else 80
                d.line((*m(xm, y_top), *m(xt, y_bot)), fill=(*CORAL, la), width=max(1, int((2.0 if is_hi else 1.1) * s)))

            # Dots on top rail (MLE)
            r_dot = 5.4 if is_hi else 3.8
            d.ellipse((*m(xm - r_dot, y_top - r_dot), *m(xm + r_dot, y_top + r_dot)), fill=(*BLUE, 245))
            # Dots on mid rail (JS)
            if step >= 2:
                d.ellipse((*m(xj - r_dot, y_mid - r_dot), *m(xj + r_dot, y_mid + r_dot)), fill=(*MINT, 250))
            # Dots on bottom rail (Truth)
            if step >= 1:
                d.ellipse((*m(xt - r_dot, y_bot - r_dot), *m(xt + r_dot, y_bot + r_dot)), fill=(*GOLD, 245))

    aa_overlay(draw, (86, 224, 732, 560), _paint_baseball)

    # Rail labels on left / above (zero overlap with connecting rays)
    label(draw, (104, 204), "前 45 次击球均值（MLE）", 17, BLUE, role="sans_bold")
    label(draw, (g_x, 224), f"群体均值 .{int(round(bb['grand_mean']*1000))}", 16, GOLD, role="sans_bold", anchor="mb")
    # Place mid-rail JS title in the completely open dark zone to the left of the shrunk cluster
    if step >= 2:
        label(draw, (104, y_mid + 8), "James-Stein 收缩", 16, MINT, role="sans_bold")
        label(draw, (104, y_mid + 30), "（向均值拉回 78.8%）", 14, MINT, role="sans")
    else:
        label(draw, (104, y_mid - 26), "收缩轨道", 17, FAINT, role="sans_bold")
    label(draw, (104, y_bot + 16), "赛季剩余真实击球率（真值 θ）", 17, GOLD if step >= 1 else FAINT, role="sans_bold")

    # Highlight key players cleanly in pure-black space above top rail / outside ray bundle
    label(draw, (vx(0.400), y_top - 14), "克莱门特 .400", 15, WHITE, role="sans_bold", anchor="rb")
    label(draw, (vx(0.156) - 8, y_top - 12), "阿尔维斯 .156", 14, MUTED, role="sans", anchor="lb")
    if step >= 1:
        label(draw, (vx(0.346) + 8, y_bot + 14), ".346", 15, GOLD, role="math_bold", anchor="lt")
        label(draw, (vx(0.178) + 2, y_top - 34), "芒森 .178", 14, BLUE, role="sans", anchor="lb")
    if step >= 2:
        label(draw, (vx(0.294) + 22, y_mid - 10), ".294", 15, MINT, role="math_bold", anchor="lm")

    # Axis ticks along bottom
    for tv in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        tx = vx(tv)
        label(draw, (tx, 562), f".{int(round(tv*1000))}", 15, MUTED, role="sans", anchor="mm")

    # Right side: SSE Bar Comparison + Paradox Question
    draw.line((752, 224, 752, 565), fill=FAINT, width=1)
    bx0, by0, bx1, by1 = 795, 260, 1110, 446

    if step == 0:
        label(draw, (782, 248), "数据设定", 24, GOLD, role="serif_heavy")
        label(draw, (782, 296), "· 1970 赛季初 18 位 MLB 球员", 19, WHITE, role="sans")
        label(draw, (782, 334), "· 每人恰好记录前 45 次击球", 19, WHITE, role="sans")
        label(draw, (782, 372), "· 目标：预测剩余赛季真实击球率", 19, WHITE, role="sans")
        label(draw, (782, 424), "直觉问题：", 20, BLUE, role="sans_bold")
        label(draw, (782, 458), "直接用每个人自己的均值，", 19, MUTED, role="sans")
        label(draw, (782, 490), "还能被谁打败？", 19, MUTED, role="sans")
    else:
        label(draw, (790, 226), "18 人总平方误差（SSE）", 21, WHITE, role="sans_bold")
        max_sse = 0.085
        mle_h = (bb["sse_mle"] / max_sse) * (by1 - by0) * (progress(elapsed, 0.6) if step == 1 else 1.0)
        js_h = (bb["sse_js"] / max_sse) * (by1 - by0) * (ck.smoothstep(0.2, 1.0, elapsed) if step == 2 else (1.0 if step >= 3 else 0.0))

        def _paint_bars(d, m, s):
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 220), width=max(2, int(2.0 * s)))
            # MLE bar
            x_m0, x_m1 = bx0 + 36, bx0 + 118
            d.rounded_rectangle(
                (*m(x_m0, by1 - mle_h), *m(x_m1, by1)),
                radius=int(6 * s),
                fill=(*CORAL, 185),
                outline=(*CORAL, 245),
                width=max(2, int(2.0 * s)),
            )
            # JS bar
            if step >= 2 and js_h > 2:
                x_j0, x_j1 = bx0 + 168, bx0 + 250
                d.rounded_rectangle(
                    (*m(x_j0, by1 - js_h), *m(x_j1, by1)),
                    radius=int(6 * s),
                    fill=(*MINT, 200),
                    outline=(*MINT, 255),
                    width=max(2, int(2.0 * s)),
                )

        aa_overlay(draw, (780, 250, 1130, 462), _paint_bars)

        label(draw, (bx0 + 77, by1 + 20), "个人均值 MLE", 16, CORAL, role="sans_bold", anchor="mm")
        label(draw, (bx0 + 77, by1 - mle_h - 14), f"{bb['sse_mle']:.4f}", 19, CORAL, role="math_bold", anchor="mb")
        if step >= 2:
            label(draw, (bx0 + 209, by1 + 20), "James-Stein", 16, MINT, role="sans_bold", anchor="mm")
            label(draw, (bx0 + 209, by1 - js_h - 14), f"{bb['sse_js']:.4f}", 19, MINT, role="math_bold", anchor="mb")

        if step == 2:
            a2 = progress(elapsed, 0.7)
            label(draw, (790, 490), f"误差骤降 {bb['reduction_pct']:.1f}%（精度 {bb['ratio_mle_over_js']}×）", 21, color(MINT, a2), role="sans_bold")
            label(draw, (790, 524), f"18 人里足足 {bb['better_count']} 人预测更准！", 18, color(GOLD, a2), role="sans")
        elif step >= 3:
            a3 = progress(elapsed, 0.55)
            label(draw, (790, 488), "悖论追问：", 20, color(GOLD, a3), role="sans_bold")
            label(draw, (790, 520), "就算把棒球、苹果价格与火星气温", 17, color(WHITE, a3), role="sans")
            label(draw, (790, 548), "打包一起收缩，总误差也严格下降！", 17, color(CORAL, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: High-D Geometry — Noise Orthogonality & Overlength
# ---------------------------------------------------------------------------
def draw_geometry_overlength(draw, step, elapsed, t):
    geo = sim_data()["geometry"]
    rows = geo["rows"]

    heading(draw, "高维几何破案：观测为何必然过长？", size=42)
    subheading(draw, "噪声 ε 几乎垂直于真值 θ，勾股定理锁死斜边更长", "‖θ‖ = 3.0 · 30,000 次蒙特卡洛")

    # Left panel: High-D right triangle geometry (Origin O, Truth theta, Observation X, Shrunk theta_JS)
    ox, oy = 186, 494
    tx, ty = 424, 494
    # Subtle animated oscillation around orthogonal direction in step>=1
    ang_eps = -math.pi * 0.5 + (0.04 * math.sin(t * 1.6) if step >= 1 else 0.55 * math.sin(t * 1.8))
    eps_len = 160.0
    xx = tx + eps_len * math.cos(ang_eps)
    xy = ty + eps_len * math.sin(ang_eps)

    # Projection of theta onto ray O->X (closest point on ray OX to theta!)
    dx, dy = xx - ox, xy - oy
    ray_len2 = dx * dx + dy * dy
    proj_s = ((tx - ox) * dx + (ty - oy) * dy) / max(ray_len2, 1e-6)
    shrink_anim = ck.smoothstep(0.0, 1.1, elapsed) if step == 3 else (1.0 if step > 3 else 0.0)
    cur_s = 1.0 - (1.0 - proj_s) * shrink_anim
    sx, sy = ox + dx * cur_s, oy + dy * cur_s
    px, py = ox + dx * proj_s, oy + dy * proj_s

    r_true = math.hypot(tx - ox, ty - oy)
    r_obs = math.hypot(xx - ox, xy - oy)

    def _paint_triangle(d, m, s):
        # Concentric arc showing radius ||theta|| and ||X||
        d.arc(
            (*m(ox - r_true, oy - r_true), *m(ox + r_true, oy + r_true)),
            start=285,
            end=360,
            fill=(*GOLD, 125),
            width=max(1, int(1.8 * s)),
        )
        if step >= 2:
            d.arc(
                (*m(ox - r_obs, oy - r_obs), *m(ox + r_obs, oy + r_obs)),
                start=302,
                end=358,
                fill=(*BLUE, 95),
                width=max(1, int(1.6 * s)),
            )

        # Right-angle square marker at theta when step >= 1
        if step >= 1:
            sq = 16
            d.line((*m(tx - sq, ty), *m(tx - sq, ty - sq), *m(tx, ty - sq)), fill=(*CORAL, 200), width=max(1, int(1.8 * s)))

        # Vector theta (O -> T)
        draw_arrow_hi(d, m(ox, oy), m(tx, ty), (*GOLD, 250), width=max(2, int(3.2 * s)), head_len=13 * s)
        # Noise vector eps (T -> X)
        draw_arrow_hi(d, m(tx, ty), m(xx, xy), (*CORAL, 240), width=max(2, int(2.8 * s)), head_len=12 * s)
        # Observation vector X (O -> X)
        draw_arrow_hi(d, m(ox, oy), m(xx, xy), (*BLUE, 245), width=max(2, int(3.0 * s)), head_len=13 * s)

        # Step 3: Perpendicular drop from theta to ray OX and shrunk point
        if step >= 3:
            draw_dashed_line(d, m(tx, ty), m(px, py), (*MINT, 210), width=max(2, int(2.0 * s)), dash=int(7 * s), gap=int(5 * s))
            # Highlight arrow along ray backward from X to shrunk point
            if shrink_anim > 0.08:
                draw_arrow_hi(d, m(xx, xy), m(sx, sy), (*MINT, 255), width=max(2, int(3.2 * s)), head_len=11 * s)
            d.ellipse((*m(sx - 7, sy - 7), *m(sx + 7, sy + 7)), fill=(*MINT, 255))

        # Origin dot
        d.ellipse((*m(ox - 5, oy - 5), *m(ox + 5, oy + 5)), fill=(*WHITE, 245))

    aa_overlay(draw, (110, 224, 620, 560), _paint_triangle)

    label(draw, (ox - 12, oy + 14), "原点 0", 17, MUTED, role="sans", anchor="mt")
    label(draw, (0.5 * (ox + tx), oy + 22), "真值向量 θ", 20, GOLD, role="sans_bold", anchor="mt")
    label(draw, (tx + 18, 0.5 * (ty + xy)), "高维噪声 ε", 19, CORAL, role="sans_bold", anchor="lm")
    label(draw, (0.5 * (ox + xx) - 24, 0.5 * (oy + xy) - 18), "观测 X = θ + ε", 20, BLUE, role="sans_bold", anchor="rm")
    if step >= 1:
        label(draw, (tx - 24, ty - 24), "≈ 90°", 16, CORAL, role="math_bold", anchor="rb")
    if step >= 2:
        formula(draw, (118, 214), "‖X‖^2 ≈ ‖θ‖^2 + p σ^2 > ‖θ‖^2", 24, WHITE, anchor="lm")
    if step >= 3:
        label(draw, (px - 44, py - 24), "收缩落点", 18, MINT, role="sans_bold", anchor="rm")
        formula(draw, (px - 38, py - 24), r"\hat{\theta}_{JS}", 20, MINT, anchor="lm")
        label(draw, (118, 558), "直角边", 19, MINT, role="sans_bold", anchor="lm")
        formula(draw, (186, 558), r"‖\hat{\theta}_{JS} - \theta‖ < ‖X - \theta‖", 21, MINT, anchor="lm")
        label(draw, (376, 558), "，几何距离严格更短！", 19, MINT, role="sans_bold", anchor="lm")

    # Right panel: Probability P(||X|| > ||theta||) vs dimension p (exact MC curve)
    box = (712, 244, 1106, 444)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "1"), (0.16, "3"), (0.33, "5"), (0.55, "10"), (0.78, "20"), (1.0, "50")],
        y_ticks=[(0.0, "40%"), (0.5, "70%"), (1.0, "100%")],
        x_label="维度 p（对数标尺）",
        y_label="观测过长概率 P(‖X‖ > ‖θ‖)",
    )

    x_ratios = [0.0, 0.08, 0.16, 0.33, 0.55, 0.78, 1.0]
    y_vals = [r["prob_longer"] for r in rows]
    bx0, by0, bx1, by1 = box
    draw_prog = ck.smoothstep(0.0, 1.0, elapsed) if step == 2 else (1.0 if step >= 3 else 0.35)

    def _paint_prob_curve(d, m, s):
        # 50% coin-flip baseline
        y50 = by1 - (0.50 - 0.40) / 0.60 * (by1 - by0)
        draw_dashed_line(d, m(bx0, y50), m(bx1, y50), (*FAINT, 200), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))

        pts = []
        for xr, yv in zip(x_ratios, y_vals):
            px_i = bx0 + (bx1 - bx0) * xr
            py_i = by1 - (yv - 0.40) / 0.60 * (by1 - by0)
            pts.append((px_i, py_i))

        n_show = max(2, int(round(2 + (len(pts) - 2) * draw_prog)))
        vis_pts = [m(*pt) for pt in pts[:n_show]]
        draw_glow_polyline_hi(d, vis_pts, CORAL, s, width=3.2, alpha=250, glow=True)
        for pt in pts[:n_show]:
            d.ellipse((*m(pt[0] - 5, pt[1] - 5), *m(pt[0] + 5, pt[1] + 5)), fill=(*GOLD, 255))

    aa_overlay(draw, (698, 230, 1122, 460), _paint_prob_curve)

    # Compact numeric callouts safely below x_label (y=488) and left of mascot zone
    if step >= 1:
        label(draw, (bx0 + 8, 524), "p=10：均值夹角 75.1° · 过长率 93.5%", 17, GOLD, role="sans_bold")
        label(draw, (bx0 + 8, 554), "p=50：均值夹角 83.5° · 过长率 100.0%", 17, CORAL, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 4: James-Stein Formula, (p-2) Threshold & Positive-Part JS+
# ---------------------------------------------------------------------------
def draw_js_formula_intro(draw, step, elapsed, t):
    heading(draw, "James-Stein 公式与正部修正", size=42)
    subheading(draw, "多大的收缩刚好把误差压到严格低于样本均值？", "James & Stein (1961)")

    p_anim = progress(elapsed, 0.55)

    # Top hero equation centered cleanly
    if step < 3:
        formula(
            draw,
            (640, 244),
            r"\hat{\theta}_{JS} = \left(1 - \frac{(p - 2)\sigma^2}{‖X‖^2}\right) X",
            36,
            WHITE,
            anchor="mm",
        )
    else:
        formula(
            draw,
            (640, 244),
            r"\hat{\theta}_{JS^+} = \max\left(0,\; 1 - \frac{(p - 2)\sigma^2}{‖X‖^2}\right) X",
            34,
            WHITE,
            anchor="mm",
        )

    # Left panel: Semantic breakdown & (p-2) gate
    if step == 0:
        label(draw, (96, 336), "符号语义拆解", 22, GOLD, role="serif_heavy")
        label(draw, (96, 382), "· X ：原始观测向量（样本均值）", 19, BLUE, role="sans")
        label(draw, (96, 420), "· p ：同时估计的参数维度", 19, BLUE, role="sans")
        label(draw, (96, 458), "· σ²：单分量观测噪声方差", 19, CORAL, role="sans")
        label(draw, (96, 496), "· 括号整体：自适应径向收缩系数", 19, MINT, role="sans_bold")
    elif step == 1:
        a1 = p_anim
        label(draw, (96, 332), "为何分子恰好是 (p - 2)？", 22, color(GOLD, a1), role="serif_heavy")
        rows_p = [
            ("p = 1", "p - 2 = -1", "不收缩（样本均值可容许）", MUTED),
            ("p = 2", "p - 2 = 0", "系数恒为 1（临界边界）", BLUE),
            ("p = 3", "p - 2 = +1", "三维门槛突破，收缩开启！", MINT),
            ("p = 10", "p - 2 = +8", "维度越高，收缩增益越猛", GOLD),
        ]
        for i, (ps, diff_s, desc, col_r) in enumerate(rows_p):
            yy = 382 + i * 44
            label(draw, (96, yy), ps, 20, color(col_r, a1), role="math_bold")
            label(draw, (192, yy), diff_s, 20, color(col_r, a1), role="math_bold")
            label(draw, (324, yy), desc, 18, color(WHITE if i >= 2 else MUTED, a1), role="sans")
    elif step == 2:
        a2 = p_anim
        label(draw, (96, 332), "自适应调节机制", 22, color(MINT, a2), role="serif_heavy")
        label(draw, (96, 382), "· 信号强（‖X‖ 很大）：", 19, color(BLUE, a2), role="sans_bold")
        label(draw, (118, 414), "(p-2)σ² / ‖X‖² → 0，几乎不缩", 18, color(WHITE, a2), role="sans")
        label(draw, (96, 462), "· 噪声主导（‖X‖ 很小）：", 19, color(CORAL, a2), role="sans_bold")
        label(draw, (118, 494), "分母变小，强力往原点拉回！", 18, color(WHITE, a2), role="sans")
    else:
        a3 = p_anim
        label(draw, (96, 332), "正部截断（Baranchik 1964）", 22, color(MINT, a3), role="serif_heavy")
        label(draw, (96, 382), "当 ‖X‖² < (p-2)σ² 时：", 19, color(CORAL, a3), role="sans_bold")
        label(draw, (118, 414), "普通 JS 因子变负，缩过原点反号！", 18, color(WHITE, a3), role="sans")
        label(draw, (96, 464), "套上 max(0, ·) 正部截断：", 19, color(MINT, a3), role="sans_bold")
        label(draw, (118, 496), "停在原点 0，风险严格压过普通 JS！", 18, color(GOLD, a3), role="sans")

    # Right panel: Radial shrinkage mapping ||X|| -> signed radial scale of estimator (p=10, sigma=1)
    # Kept strictly <= x=1056 so Little Sigma & wand star enjoy >= 65px absolute clearance
    box = (644, 326, 1056, 512)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.354, "√(p-2)"), (0.625, "5"), (1.0, "8")],
        y_ticks=[(0.0, "-2"), (0.2, "0"), (0.6, "4"), (1.0, "8")],
        x_label="观测长度 ‖X‖（p=10, σ=1）",
        y_label="估计量径向坐标",
    )

    bx0, by0, bx1, by1 = box
    r_max = 8.0
    y_min, y_max = -2.0, 8.0

    def map_pt(rv, yv):
        px = bx0 + (bx1 - bx0) * (rv / r_max)
        py = by1 - (by1 - by0) * ((yv - y_min) / (y_max - y_min))
        return px, py

    def _paint_radial(d, m, s):
        # y = 0 horizontal dashed axis
        _, y_zero = map_pt(0, 0)
        draw_dashed_line(d, m(bx0, y_zero), m(bx1, y_zero), (*FAINT, 220), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))

        # MLE y = r across full [0, 8] (stays strictly inside [y_min, y_max])
        p_mle0 = m(*map_pt(0.0, 0.0))
        p_mle1 = m(*map_pt(8.0, 8.0))
        draw_dashed_line(d, p_mle0, p_mle1, (*BLUE, 195), width=max(2, int(2.2 * s)), dash=int(8 * s), gap=int(6 * s))

        # Ordinary JS: y = r - 8/r (strictly clipped to [y_min, y_max])
        rs_js = np.linspace(1.9, 8.0, 100)
        js_pts = [
            m(*map_pt(float(rv), float(rv - 8.0 / rv)))
            for rv in rs_js
            if y_min <= (rv - 8.0 / rv) <= y_max
        ]
        js_col = CORAL if step == 3 else MINT
        draw_glow_polyline_hi(d, js_pts, js_col, s, width=2.8, alpha=215 if step == 3 else 250, glow=(step < 3))

        # Positive-part JS+ curve in step 3 (strictly clipped to [y_min, y_max])
        if step >= 3:
            rs_pos = np.linspace(0.0, 8.0, 130)
            pos_pts = [
                m(*map_pt(float(rv), max(0.0, float(rv - 8.0 / max(rv, 1e-4)))))
                for rv in rs_pos
                if max(0.0, float(rv - 8.0 / max(rv, 1e-4))) <= y_max
            ]
            draw_glow_polyline_hi(d, pos_pts, MINT, s, width=3.4, alpha=255, glow=True)
            rx_th, ry_th = map_pt(math.sqrt(8.0), 0.0)
            d.ellipse((*m(rx_th - 6, ry_th - 6), *m(rx_th + 6, ry_th + 6)), fill=(*GOLD, 255))

        # Moving probe dot in step 2 showing adaptive shrinkage gap
        if step == 2:
            r_probe = 3.6 + 2.6 * (0.5 + 0.5 * math.sin(t * 1.4))
            p_mle = map_pt(r_probe, min(r_probe, y_max))
            p_js = map_pt(r_probe, r_probe - 8.0 / r_probe)
            draw_arrow_hi(d, m(*p_mle), m(*p_js), (*GOLD, 240), width=max(2, int(2.2 * s)), head_len=9 * s)
            d.ellipse((*m(p_js[0] - 5, p_js[1] - 5), *m(p_js[0] + 5, p_js[1] + 5)), fill=(*GOLD, 255))

    aa_overlay(draw, (634, 314, 1072, 526), _paint_radial)

    # Zero-collision legends placed cleanly in open black pockets
    label(draw, (bx0 + 132, by0 + 22), "MLE (y = ‖X‖)", 15, BLUE, role="sans_bold", anchor="lm")
    if step < 3:
        label(draw, (bx1 - 10, by1 - 68), "普通 JS", 16, MINT, role="sans_bold", anchor="rm")
    else:
        label(draw, (bx1 - 10, by1 - 74), "正部 JS+（绿）", 16, MINT, role="sans_bold", anchor="rm")
        label(draw, (bx0 + 170, by1 - 16), "普通 JS 翻号区", 15, CORAL, role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 5: Stein's Lemma — Zero-Skip Integration by Parts
# ---------------------------------------------------------------------------
def draw_stein_lemma_proof(draw, step, elapsed, t):
    heading(draw, "斯坦因引理：一行分部积分消去真值", size=42)
    subheading(draw, "Stein (1973 / 1981) · 把未知真值 θ 神奇化作函数导数", "高斯均值模型 · N(θ, σ²)")

    p = progress(elapsed, 0.55)

    # Left column: 3-step algebraic proof without skipping a single step
    if step >= 0:
        label(draw, (86, 212), "① 展开任意估计量 X + g(X) 的均方风险", 20, GOLD, role="sans_bold")
        formula(
            draw,
            (102, 264),
            "E‖X + g(X) - θ‖^2 = p σ^2 + 2 E[(X - θ)·g(X)] + E‖g(X)‖^2",
            22,
            WHITE,
            anchor="lm",
        )
        if step == 0:
            label(draw, (102, 312), "核心拦路虎：交叉项里藏着未知真值 θ！", 19, CORAL, role="sans_bold")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (86, 326), "② 斯坦因引理（Stein's Lemma）", 20, color(MINT, a1), role="sans_bold")
        formula(
            draw,
            (102, 378),
            r"E\left[(X_i - \theta_i)\, g_i(X)\right] = \sigma^2\, E\left[\frac{\partial g_i}{\partial X_i}(X)\right]",
            25,
            WHITE,
            anchor="lm",
            alpha=a1,
        )

    if step >= 2:
        a2 = p
        label(draw, (86, 444), "③ 零跳步分部积分（利用高斯密度导数性质）", 20, color(VIOLET, a2), role="sans_bold")
        formula(
            draw,
            (102, 496),
            r"\int (x - \theta)\, g(x)\, \phi(x)\, dx = -\sigma^2 \int g(x)\, \phi'(x)\, dx",
            22,
            WHITE,
            anchor="lm",
            alpha=a2,
        )
        formula(
            draw,
            (280, 558),
            r"= \sigma^2 \int g'(x)\, \phi(x)\, dx = \sigma^2 E[g'(X)]",
            24,
            MINT,
            anchor="lm",
            alpha=a2,
        )

    # Right panel: Gaussian density phi(x) vs its derivative phi'(x) = -((x-theta)/sigma^2) phi(x)
    # Right edge pulled back to 1118 so mascot corner stays spotless; x label sits cleanly at axis tip
    box = (786, 272, 1118, 456)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.15, "-2σ"), (0.5, "θ"), (0.85, "+2σ")],
        y_ticks=[(0.5, "0")],
        x_label="",
        y_label="",
        show_y=False,
    )
    bx0, by0, bx1, by1 = box
    ymid = 0.5 * (by0 + by1)
    xs = np.linspace(-3.0, 3.0, 160)
    phi = np.exp(-0.5 * xs * xs) / math.sqrt(2.0 * math.pi)
    dphi = -xs * phi  # phi'(x) = -z * phi(x)
    sc_y = (by1 - by0) * 0.44 / 0.42

    def _paint_gauss(d, m, s):
        # Horizontal zero line
        d.line((*m(bx0, ymid), *m(bx1, ymid)), fill=(*FAINT, 210), width=max(1, int(1.6 * s)))
        # Center vertical dashed line at theta
        cx = 0.5 * (bx0 + bx1)
        draw_dashed_line(d, m(cx, by0), m(cx, by1), (*GOLD, 160), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))

        # phi(x) curve
        pts_phi = [m(bx0 + (bx1 - bx0) * (float(z) + 3.0) / 6.0, ymid - float(v) * sc_y) for z, v in zip(xs, phi)]
        draw_glow_polyline_hi(d, pts_phi, BLUE, s, width=2.8, alpha=245, glow=True)

        # phi'(x) curve highlighted in step >= 1
        if step >= 1:
            pts_dp = [m(bx0 + (bx1 - bx0) * (float(z) + 3.0) / 6.0, ymid - float(v) * sc_y * 1.15) for z, v in zip(xs, dphi)]
            draw_glow_polyline_hi(d, pts_dp, CORAL, s, width=2.8, alpha=240, glow=(step >= 2))

        # Moving tangent indicator along phi(x)
        z_cur = 1.45 * math.sin(t * 1.1)
        px = bx0 + (bx1 - bx0) * (z_cur + 3.0) / 6.0
        py = ymid - (math.exp(-0.5 * z_cur * z_cur) / math.sqrt(2.0 * math.pi)) * sc_y
        d.ellipse((*m(px - 5, py - 5), *m(px + 5, py + 5)), fill=(*GOLD, 255))

    aa_overlay(draw, (774, 256, 1134, 472), _paint_gauss)

    # Legends seated cleanly above curves (zero intersection with bell slope)
    label(draw, (bx0, by0 - 24), "φ(x) 高斯密度", 16, BLUE, role="sans_bold")
    label(draw, (bx1 + 10, ymid), "x", 17, MUTED, role="math_bold", anchor="lm")
    if step >= 1:
        label(draw, (bx1 + 20, by0 - 24), "φ'(x) = -(x-θ)φ(x)/σ²", 15, CORAL, role="sans_bold", anchor="rt")
    if step >= 2:
        label(draw, (bx0 + 4, 514), "边界项：", 17, MUTED, role="sans", anchor="lm")
        formula(draw, (bx0 + 74, 514), r"[g(x)\phi(x)]_{-\infty}^{+\infty} = 0", 18, MUTED, anchor="lm")
        label(draw, (bx0 + 4, 554), "真值 θ 彻底消失，只剩散度 ∇·g！", 17, MINT, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 6: 3-Line SURE Risk Dominance Proof & Exact Risk Curves
# ---------------------------------------------------------------------------
def draw_risk_dominance_proof(draw, step, elapsed, t):
    rc = sim_data()["risk_curves"]
    s_grid = rc["s_grid"]
    curves = rc["curves"]

    heading(draw, "三行绝杀：风险处处严格低于样本均值", size=42)
    subheading(draw, "SURE 无偏风险恒等式 + 精确非中心卡方风险曲线", "三维以上处处严格占优")

    p = progress(elapsed, 0.55)

    # Left half: 3-line killer derivation
    label(draw, (84, 212), "① SURE 风险恒等式", 19, GOLD, role="sans_bold")
    formula(draw, (96, 256), "R(θ, X+g) = p σ^2 + E[ 2σ^2 (∇·g) + ‖g‖^2 ]", 21, WHITE, anchor="lm")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (84, 304), "② 代入 g(X) = -((p-2)σ² / ‖X‖²) X 求散度", 19, color(BLUE, a1), role="sans_bold")
        formula(
            draw,
            (96, 358),
            r"\nabla \cdot g(X) = -(p-2)\sigma^2 \left(\frac{p}{‖X‖^2} - \frac{2‖X‖^2}{‖X‖^4}\right) = -\frac{(p-2)^2 \sigma^2}{‖X‖^2}",
            19,
            WHITE,
            anchor="lm",
            alpha=a1,
        )

    if step >= 2:
        a2 = p if step == 2 else 1.0
        label(draw, (84, 418), "③ 交叉项 (-2) + 平方项 (+1) = 净负收益！", 19, color(MINT, a2), role="sans_bold")
        formula(
            draw,
            (96, 478),
            r"R(\theta, \hat{\theta}_{JS}) = p\sigma^2 - (p-2)^2\sigma^4\, E\left[\frac{1}{‖X‖^2}\right] < p\sigma^2",
            21,
            MINT,
            anchor="lm",
            alpha=a2,
        )
        label(draw, (96, 536), "只要 p ≥ 3，减去项严格为正，对空间里任意 θ 全线占优！", 18, color(GOLD, a2), role="sans_bold")

    # Right half: Exact normalized risk R / (p sigma^2) vs ||theta|| / sqrt(p)
    box = (696, 240, 1086, 458)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.333, "1"), (0.667, "2"), (1.0, "3")],
        y_ticks=[(0.0, "0.0"), (0.2, "0.2"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="真值相对范数 ‖θ‖ / √p",
        y_label="归一化风险 R / (pσ²)",
    )

    bx0, by0, bx1, by1 = box
    draw_prog = ck.smoothstep(0.0, 1.0, elapsed) if step == 3 else (1.0 if step > 3 else (0.55 if step == 2 else 0.18))

    def _paint_risk_curves(d, m, s):
        # MLE baseline at y = 1.0 (top of axis)
        draw_dashed_line(d, m(bx0, by0), m(bx1, by0), (*CORAL, 235), width=max(2, int(2.6 * s)), dash=int(9 * s), gap=int(6 * s))

        # Plot JS curves for p=3, 5, 10, 20
        specs = [
            ("3", BLUE, 2.2),
            ("5", VIOLET, 2.4),
            ("10", GOLD, 2.8),
            ("20", MINT, 3.2),
        ]
        n_pts = max(2, int(round(2 + (len(s_grid) - 2) * draw_prog)))
        for p_str, col_c, w_c in specs:
            ys = curves[p_str]["js"][:n_pts]
            xs_c = s_grid[:n_pts]
            pts = [m(bx0 + (bx1 - bx0) * (xv / 3.0), by1 - (by1 - by0) * yv) for xv, yv in zip(xs_c, ys)]
            draw_glow_polyline_hi(d, pts, col_c, s, width=w_c, alpha=245, glow=(p_str in ("10", "20")))

        # In step 3, also show p=20 JS+ dashed curve (even lower near 0: 0.059!)
        if step >= 3:
            ys_p = curves["20"]["js_plus"][:n_pts]
            pts_p = [m(bx0 + (bx1 - bx0) * (xv / 3.0), by1 - (by1 - by0) * yv) for xv, yv in zip(s_grid[:n_pts], ys_p)]
            d.line(pts_p, fill=(*WHITE, 210), width=max(2, int(2.0 * s)), joint="curve")

    aa_overlay(draw, (682, 228, 1102, 474), _paint_risk_curves)

    label(draw, (bx1 - 6, by0 - 16), "样本均值 MLE = 1.00", 16, CORAL, role="sans_bold", anchor="rb")
    # Clean non-overlapping curve legends cleanly off every polyline
    label(draw, (bx0 + 14, by1 - (by1 - by0) * 0.78), "p=3", 15, BLUE, role="math_bold", anchor="lm")
    label(draw, (bx0 + 14, by1 - (by1 - by0) * 0.34), "p=5", 15, VIOLET, role="math_bold", anchor="lm")
    label(draw, (bx0 + 154, by1 - 64), "p=10 (零点 0.20)", 15, GOLD, role="sans_bold")
    label(draw, (bx0 + 154, by1 - 38), "p=20 (零点 0.10)", 15, MINT, role="sans_bold")
    if step >= 3:
        label(draw, (bx0, 540), "白线：p=20 正部 JS+（零点压低至 0.059）", 16, WHITE, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: Empirical Bayes Interpretation & The Clemente Problem
# ---------------------------------------------------------------------------
def draw_empirical_bayes_view(draw, step, elapsed, t):
    heading(draw, "经验贝叶斯：为什么“借力”真的有效？", size=42)
    subheading(draw, "Efron & Morris (1973) · 从数据自己学出群体先验方差", "Borrowing Strength + 克莱门特难题")

    p = progress(elapsed, 0.55)

    # Left panel: Hierarchical Empirical Bayes diagram (Prior N(0, tau^2) -> theta_i -> X_i)
    cx_top, cy_top = 340, 250
    node_xs = [180, 286, 394, 500]
    y_th = 368
    y_x = 478

    def _paint_hier(d, m, s):
        # Top prior node (hyper-prior)
        d.rounded_rectangle(
            (*m(cx_top - 118, cy_top - 24), *m(cx_top + 118, cy_top + 24)),
            radius=int(10 * s),
            fill=(*VIOLET, 38),
            outline=(*VIOLET, 235),
            width=max(2, int(2.4 * s)),
        )
        for nx in node_xs:
            # Arrows from prior -> theta_i
            draw_arrow_hi(d, m(cx_top, cy_top + 26), m(nx, y_th - 22), (*VIOLET, 185), width=max(1, int(1.9 * s)), head_len=9 * s)
            # theta_i circle
            d.ellipse((*m(nx - 20, y_th - 20), *m(nx + 20, y_th + 20)), fill=(*GOLD, 38), outline=(*GOLD, 240), width=max(2, int(2.2 * s)))
            # Arrows theta_i -> X_i
            draw_arrow_hi(d, m(nx, y_th + 22), m(nx, y_x - 22), (*BLUE, 195), width=max(1, int(1.9 * s)), head_len=9 * s)
            # X_i circle
            d.ellipse((*m(nx - 20, y_x - 20), *m(nx + 20, y_x + 20)), fill=(*BLUE, 38), outline=(*BLUE, 240), width=max(2, int(2.2 * s)))

        # Feedback arrow in step >= 2: all X_i estimate tau^2 back to top!
        if step >= 2:
            fb_alpha = int(245 * (p if step == 2 else 1.0))
            pts_fb = [m(524, y_x), m(548, y_x), m(548, cy_top), m(cx_top + 124, cy_top)]
            d.line(pts_fb, fill=(*MINT, fb_alpha), width=max(2, int(2.6 * s)))
            draw_arrow_hi(d, m(546, cy_top), m(cx_top + 122, cy_top), (*MINT, fb_alpha), width=max(2, int(2.6 * s)), head_len=11 * s)

    aa_overlay(draw, (110, 212, 570, 520), _paint_hier)

    label(draw, (cx_top, cy_top), "群体先验  N(0, τ²)", 20, VIOLET, role="sans_bold", anchor="mm")
    for idx, nx in enumerate(node_xs):
        sub_k = ("1", "2", "…", "p")[idx]
        label(draw, (nx, y_th), f"θ{sub_k}" if sub_k != "…" else "…", 19, GOLD, role="math_bold", anchor="mm")
        label(draw, (nx, y_x), f"X{sub_k}" if sub_k != "…" else "…", 19, BLUE, role="math_bold", anchor="mm")

    if step >= 2:
        label(draw, (560, 354), "全体估", 15, MINT, role="sans_bold", anchor="lm")
        label(draw, (560, 378), "τ²", 17, MINT, role="math_bold", anchor="lm")

    label(draw, (340, 540), "所有分量共享群体方差 τ²，彼此“借力”校准噪声", 18, MUTED, role="sans", anchor="mm")

    # Right panel: Bayes posterior -> Empirical Bayes plug-in -> Clemente Problem
    draw.line((628, 220, 628, 560), fill=FAINT, width=1)

    if step == 0:
        label(draw, (662, 240), "拆解直觉疙瘩", 24, GOLD, role="serif_heavy")
        label(draw, (662, 294), "为什么估计第 i 个分量时，", 20, WHITE, role="sans")
        label(draw, (662, 330), "用上其他分量的平方和反而更准？", 20, WHITE, role="sans")
        label(draw, (662, 390), "埃弗隆 & 莫里斯（1973）：", 20, VIOLET, role="sans_bold")
        label(draw, (662, 428), "不是因为它们存在物理因果，", 19, MUTED, role="sans")
        label(draw, (662, 462), "而是全体数据告诉你“真值离散度”！", 19, MINT, role="sans_bold")
    elif step == 1:
        a1 = p
        label(draw, (662, 236), "贝叶斯后验均值", 24, color(VIOLET, a1), role="serif_heavy")
        formula(
            draw,
            (662, 314),
            r"E[\theta \mid X] = \left(1 - \frac{\sigma^2}{\sigma^2 + \tau^2}\right) X",
            28,
            WHITE,
            anchor="lm",
            alpha=a1,
        )
        label(draw, (662, 396), "· 若真值离散度 τ² 很小 → 强力向 0 收缩", 19, color(MINT, a1), role="sans")
        label(draw, (662, 434), "· 若真值离散度 τ² 很大 → 收缩自然变轻", 19, color(BLUE, a1), role="sans")
        label(draw, (662, 480), "缺点：现实中我们并不知道 τ²！", 19, color(CORAL, a1), role="sans_bold")
    elif step == 2:
        a2 = p
        label(draw, (662, 232), "经验贝叶斯：边际分布自估 τ²", 23, color(MINT, a2), role="serif_heavy")
        formula(draw, (662, 294), "X_i ~ N(0, σ^2 + τ^2)", 25, VIOLET, anchor="lm", alpha=a2)
        formula(
            draw,
            (662, 366),
            r"E\left[\frac{p - 2}{‖X‖^2}\right] = \frac{1}{\sigma^2 + \tau^2}",
            28,
            GOLD,
            anchor="lm",
            alpha=a2,
        )
        label(draw, (662, 434), "代入后验均值，瞬间长出 James-Stein！", 20, color(MINT, a2), role="sans_bold")
        formula(
            draw,
            (662, 512),
            r"\hat{\theta}_{EB} = \left(1 - \frac{(p-2)\sigma^2}{‖X‖^2}\right) X",
            25,
            WHITE,
            anchor="lm",
            alpha=a2,
        )
    else:
        a3 = p
        label(draw, (662, 226), "悖论真相：克莱门特难题", 24, color(CORAL, a3), role="serif_heavy")
        # Visual number line for Clemente: .265 (mean) -> .294 (JS) -> .346 (Truth) -> .400 (MLE)
        lx0, lx1, ly = 674, 1086, 332

        def cx_v(v):
            return lx0 + (lx1 - lx0) * (v - 0.25) / 0.16

        def _paint_clem(d, m, s):
            d.line((*m(lx0, ly), *m(lx1, ly)), fill=(*FAINT, 220), width=max(2, int(2.4 * s)))
            draw_arrow_hi(d, m(cx_v(0.400), ly - 24), m(cx_v(0.294), ly - 24), (*CORAL, 230), width=max(2, int(2.4 * s)), head_len=10 * s)
            for v, col_d in ((0.265, MUTED), (0.294, MINT), (0.346, GOLD), (0.400, BLUE)):
                px = cx_v(v)
                d.ellipse((*m(px - 6, ly - 6), *m(px + 6, ly + 6)), fill=(*col_d, 255))

        aa_overlay(draw, (658, 286, 1102, 365), _paint_clem)

        label(draw, (cx_v(0.265), ly + 18), "均值 .265", 14, MUTED, role="sans", anchor="mt")
        label(draw, (cx_v(0.294), ly + 18), "JS .294", 15, MINT, role="sans_bold", anchor="mt")
        label(draw, (cx_v(0.346), ly - 46), "真值 .346", 16, GOLD, role="sans_bold", anchor="mb")
        label(draw, (cx_v(0.400), ly + 18), "MLE .400", 15, BLUE, role="sans_bold", anchor="mt")

        label(draw, (662, 412), "· 巨星克莱门特被轻微拉过头（误差 .052 ≈ .054）", 17, color(WHITE, a3), role="sans")
        label(draw, (662, 446), "· 收缩不承诺保护单个极端离群天才", 17, color(CORAL, a3), role="sans_bold")
        label(draw, (662, 480), "· 它赢的是 18 人加总平方误差骤降 71.7%！", 17, color(MINT, a3), role="sans_bold")
        label(draw, (662, 514), "· 无关量之所以有效：总平方损失允许拆东补西", 17, color(MUTED, a3), role="sans")
