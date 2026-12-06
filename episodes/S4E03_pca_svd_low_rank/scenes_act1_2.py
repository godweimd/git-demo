"""Act I & Act II scene drawers for S4E03: PCA, SVD & the Low-Rank World.

Scenes:
  1. pearson_1901_hook        — 1901 Pearson orthogonal fit vs OLS vertical fit + portrait & timeline
  2. pca_two_faces_pythagoras — Rotating unit vector u + live Pythagorean identity & dual sweep curves
  3. lagrange_eigen_proof     — Zero-skip 4-line Lagrange multiplier derivation + 2D covariance ellipse
  4. svd_geometry_dance       — 3B1B Rotate (V^T) -> Stretch (Sigma) -> Rotate (U) animated pipeline
  5. eckart_young_theorem     — Truncated SVD spectrum + 4-line subspace-intersection optimality proof
  6. rank_energy_spectrum     — 72x72 visual matrix rank 1/3/6/12 gallery + singular cliff & cumulative energy
"""

import math
import numpy as np
from PIL import Image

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
    colormap_value,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    paste_portrait,
    pearson_portrait,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: 1901 Pearson Orthogonal Fit vs OLS + Century Timeline
# ---------------------------------------------------------------------------
def draw_pearson_1901_hook(draw, step, elapsed, t):
    heading(draw, "1901 · 皮尔逊的垂直拟合", size=44)
    if step < 3:
        subheading(draw, "当两个生物指标地位平等，最小二乘为何失衡？", "Philosophical Magazine · 1901")
    else:
        subheading(draw, "从皮尔逊超平面到千亿大模型低秩微调的百年主线", "1901 → 1933 → 1936 → 2021/22")

    p = progress(elapsed, 0.55)
    p2 = sim_data()["pearson_2d"]
    pts = p2["points"]

    if step <= 2:
        # Left plot: OLS vertical residuals; Right plot: Pearson 1901 orthogonal residuals
        # Far right (step >= 1): Archival portrait of Karl Pearson (1910)
        box_ols = (92, 246, 462, 538)
        box_pca = (520, 246, 890, 538)
        x_lim, y_lim = 5.4, 5.0

        def _to_px(box, x, y):
            x0, y0, x1, y1 = box
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            sx = (x1 - x0) * 0.46 / x_lim
            sy = (y1 - y0) * 0.46 / y_lim
            return cx + x * sx, cy - y * sy

        ols_k = p2["ols_slope"]
        v1 = p2["v1"]
        pca_k = p2["pca_slope"]

        ols_alpha = 1.0 if step >= 1 else 0.72
        pca_alpha = 1.0 if step >= 2 else (0.30 if step == 1 else 0.72)

        def _paint_plots(d, m, s):
            for box, mode, a_val in ((box_ols, "ols", ols_alpha), (box_pca, "pca", pca_alpha)):
                x0, y0, x1, y1 = box
                cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                # Subtle centered cross axes
                d.line((*m(x0, cy), *m(x1, cy)), fill=(*FAINT, int(185 * a_val)), width=max(1, int(1.6 * s)))
                d.line((*m(cx, y0), *m(cx, y1)), fill=(*FAINT, int(185 * a_val)), width=max(1, int(1.6 * s)))

                if mode == "ols":
                    line_p0 = _to_px(box, -4.6, -4.6 * ols_k)
                    line_p1 = _to_px(box, 4.6, 4.6 * ols_k)
                    line_col = CORAL
                else:
                    line_p0 = _to_px(box, -4.4, -4.4 * pca_k)
                    line_p1 = _to_px(box, 4.4, 4.4 * pca_k)
                    line_col = MINT

                # Draw residual drops for first 18 well-spaced points
                drop_prog = p if (mode == "ols" and step == 1) or (mode == "pca" and step == 2) else 1.0
                if (mode == "ols" and step >= 1) or (mode == "pca" and step >= 2):
                    for idx, (px, py) in enumerate(pts):
                        if idx % 2 != 0:
                            continue
                        p_pt = _to_px(box, px, py)
                        if mode == "ols":
                            p_foot = _to_px(box, px, ols_k * px)
                        else:
                            proj = px * v1[0] + py * v1[1]
                            p_foot = _to_px(box, proj * v1[0], proj * v1[1])
                        mx = p_pt[0] + (p_foot[0] - p_pt[0]) * drop_prog
                        my = p_pt[1] + (p_foot[1] - p_pt[1]) * drop_prog
                        d.line((*m(*p_pt), *m(mx, my)), fill=(*line_col, int(165 * a_val)), width=max(1, int(1.6 * s)))
                        # Tiny right-angle tick on a couple of prominent points in PCA mode
                        if mode == "pca" and idx in (2, 10, 18) and drop_prog > 0.85:
                            vx, vy = p_pt[0] - p_foot[0], p_pt[1] - p_foot[1]
                            vn = math.hypot(vx, vy)
                            if vn > 14:
                                ux, uy = vx / vn * 6.5, vy / vn * 6.5
                                tx, ty = -uy, ux
                                q1 = (p_foot[0] + ux, p_foot[1] + uy)
                                q2 = (q1[0] + tx, q1[1] + ty)
                                q3 = (p_foot[0] + tx, p_foot[1] + ty)
                                d.line([m(*q1), m(*q2), m(*q3)], fill=(*GOLD, int(215 * a_val)), width=max(1, int(1.4 * s)))

                # Fitted line
                if (mode == "ols" and step >= 1) or (mode == "pca" and step >= 2):
                    draw_glow_polyline_hi(d, [m(*line_p0), m(*line_p1)], line_col, s, width=2.8, alpha=int(240 * a_val), glow=True)

                # Points
                for px, py in pts:
                    sx_p, sy_p = _to_px(box, px, py)
                    r_pt = 3.6
                    d.ellipse((*m(sx_p - r_pt, sy_p - r_pt), *m(sx_p + r_pt, sy_p + r_pt)), fill=(*BLUE, int(235 * a_val)))

        aa_overlay(draw, (82, 236, 902, 550), _paint_plots)

        # Panel titles & metrics
        label(draw, (277, 224), "最小二乘回归（OLS）", 21, color(CORAL if step >= 1 else WHITE, ols_alpha), role="sans_bold", anchor="mm")
        label(draw, (705, 224), "1901 皮尔逊正交拟合（PCA）", 21, color(MINT if step >= 2 else WHITE, pca_alpha), role="sans_bold", anchor="mm")

        if step >= 1:
            label(draw, (277, 560), f"只压竖直误差（纵坐标残差）  斜率 {ols_k:.2f}", 16, color(CORAL, ols_alpha), role="sans", anchor="mm")
            label(draw, (277, 586), f"正交均方残差 = {p2['ols_orth_mse']:.4f}", 16, color(MUTED, ols_alpha), role="sans", anchor="mm")
        if step >= 2:
            label(draw, (705, 560), f"最小化垂直距离   斜率 {pca_k:.2f}", 17, color(MINT, pca_alpha), role="sans_bold", anchor="mm")
            label(draw, (705, 586), f"正交均方残差 = {p2['pca_orth_mse']:.4f}（全局最小）", 16, color(GOLD, pca_alpha), role="sans", anchor="mm")

        # Archival Pearson portrait on far right (well above mascot y=515!)
        port_a = p if step == 1 else (1.0 if step >= 2 else 0.0)
        if port_a > 0.02:
            paste_portrait(draw, pearson_portrait(152, 184), 1068, 336, alpha=port_a, ring_color=GOLD)
            label(draw, (1068, 444), "Karl Pearson", 19, color(WHITE, port_a), role="serif_heavy", anchor="mm")
            label(draw, (1068, 468), "卡尔 · 皮尔逊 (1857–1936)", 15, color(MUTED, port_a), role="sans", anchor="mm")
            label(draw, (1068, 492), "1901 奠基主成分分析", 15, color(GOLD, port_a), role="sans_bold", anchor="mm")
    else:
        # Step 3: Clean 4-milestone century timeline (1901 -> 1933 -> 1936 -> 2021)
        milestones = [
            ("1901", "Karl Pearson", "垂直距离最小", "《哲学杂志》PCA 诞生", BLUE),
            ("1933", "Harold Hotelling", "投影方差最大", "主成分分析正式定名", MINT),
            ("1936", "Eckart & Young", "最佳低秩逼近", "任意矩阵 SVD 截断冠军", GOLD),
            ("2021/22", "Hu et al. (LoRA)", "千亿模型低秩微调", "arXiv 2021 · ICLR 2022", VIOLET),
        ]
        xs = [210, 480, 750, 1020]
        y_line = 392

        def _paint_timeline(d, m, s):
            end_x = xs[0] + (xs[-1] - xs[0]) * p
            d.line((*m(xs[0], y_line), *m(end_x, y_line)), fill=(*GOLD, 215), width=max(2, int(2.6 * s)))
            for idx, (cx, col_m) in enumerate(zip(xs, [m_it[4] for m_it in milestones])):
                if end_x >= cx - 12:
                    d.ellipse((*m(cx - 10, y_line - 10), *m(cx + 10, y_line + 10)), fill=(*INK, 255), outline=(*col_m, 250), width=max(2, int(3.0 * s)))
                    d.ellipse((*m(cx - 4.5, y_line - 4.5), *m(cx + 4.5, y_line + 4.5)), fill=(*col_m, 255))

        aa_overlay(draw, (140, 355, 1100, 430), _paint_timeline)

        # Pearson portrait quietly floating above 1901 node
        paste_portrait(draw, pearson_portrait(112, 134), xs[0], 274, alpha=0.95 * p, ring_color=BLUE)

        for idx, (yr, who, head_txt, sub_txt, col_m) in enumerate(milestones):
            cx = xs[idx]
            a_m = progress(elapsed - idx * 0.10, 0.35)
            if idx > 0:
                label(draw, (cx, 338), yr, 28, color(col_m, a_m), role="math_bold", anchor="mm")
                label(draw, (cx, 302), who, 18, color(WHITE, a_m), role="sans_bold", anchor="mm")
            else:
                label(draw, (cx, 360), yr, 24, color(col_m, a_m), role="math_bold", anchor="mm")
            label(draw, (cx, 434), head_txt, 20, color(col_m, a_m), role="sans_bold", anchor="mm")
            label(draw, (cx, 466), sub_txt, 16, color(MUTED, a_m), role="sans", anchor="mm")
            if idx == 0:
                label(draw, (cx, 492), who, 15, color(WHITE, a_m), role="sans", anchor="mm")

        formula(draw, (640, 560), r"X \;\approx\; \sum_{i=1}^{k} \sigma_i u_i v_i^T", 32, GOLD, anchor="mm")


# ---------------------------------------------------------------------------
# Scene 2: Pythagoras Unites Min-Residual & Max-Variance
# ---------------------------------------------------------------------------
def draw_pca_two_faces_pythagoras(draw, step, elapsed, t):
    heading(draw, "勾股定理：最小误差即最大方差", size=44)
    subheading(draw, "中心化点云下，皮尔逊与霍特林为何找到同一条轴？", "Pythagorean Identity")

    p2 = sim_data()["pearson_2d"]
    pts = p2["points"]
    v1 = p2["v1"]
    opt_deg = math.degrees(math.atan2(v1[1], v1[0]))

    # Smoothly sweep angle u during step 0/1, then lock into optimal PC1 angle at step 2
    if step == 0:
        cur_deg = 18.0 + 48.0 * (0.5 + 0.5 * math.sin(t * 0.75))
    elif step == 1:
        cur_deg = 22.0 + 36.0 * (0.5 + 0.5 * math.sin(t * 0.85))
    else:
        cur_deg = opt_deg + (16.0 * (1.0 - progress(elapsed, 0.9))) * math.cos(t * 2.0)

    rad = math.radians(cur_deg)
    ux, uy = math.cos(rad), math.sin(rad)

    # Left visual: Centered 2D point cloud + rotating unit axis u + glowing Pythagorean triangle for a hero point
    box = (96, 224, 578, 562)
    cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
    sc = 42.0

    # Pick a prominent off-axis hero point so both projection (mint) and residual (coral) legs stay crisp even at optimal PC1
    hero_x, hero_y = 1.65, 3.35
    proj_s = hero_x * ux + hero_y * uy
    foot_x, foot_y = proj_s * ux, proj_s * uy

    def _mxy(x, y):
        return cx + x * sc, cy - y * sc

    def _paint_cloud(d, m, s):
        # Crosshair axes
        d.line((*m(box[0] + 10, cy), *m(box[2] - 10, cy)), fill=(*FAINT, 175), width=max(1, int(1.5 * s)))
        d.line((*m(cx, box[1] + 10), *m(cx, box[3] - 10)), fill=(*FAINT, 175), width=max(1, int(1.5 * s)))

        # Rotating axis line spanning through origin
        p_neg = _mxy(-5.0 * ux, -5.0 * uy)
        p_pos = _mxy(5.0 * ux, 5.0 * uy)
        draw_glow_polyline_hi(d, [m(*p_neg), m(*p_pos)], MINT, s, width=2.4, alpha=210, glow=True)

        # Unit vector u arrow
        u_tip = _mxy(1.65 * ux, 1.65 * uy)
        draw_arrow_hi(d, m(cx, cy), m(*u_tip), (*MINT, 250), width=max(2, int(3.0 * s)), head_len=11 * s)

        # Data cloud points + subtle projections
        for px, py in pts:
            sp = _mxy(px, py)
            pr = px * ux + py * uy
            sf = _mxy(pr * ux, pr * uy)
            d.line((*m(*sp), *m(*sf)), fill=(*CORAL, 72), width=max(1, int(1.2 * s)))
            d.ellipse((*m(sp[0] - 3.2, sp[1] - 3.2), *m(sp[0] + 3.2, sp[1] + 3.2)), fill=(*BLUE, 180))
            d.ellipse((*m(sf[0] - 2.3, sf[1] - 2.3), *m(sf[0] + 2.3, sf[1] + 2.3)), fill=(*MINT, 190))

        # Highlighted Pythagorean right triangle for hero point x_i (step >= 1)
        if step >= 1:
            pO = _mxy(0.0, 0.0)
            pX = _mxy(hero_x, hero_y)
            pF = _mxy(foot_x, foot_y)
            # Soft triangle fill
            d.polygon([m(*pO), m(*pX), m(*pF)], fill=(*GOLD, 28))
            # Hypotenuse ||x_i|| (GOLD)
            draw_glow_polyline_hi(d, [m(*pO), m(*pX)], GOLD, s, width=3.2, alpha=250, glow=True)
            # Projection leg (x_i^T u) (MINT)
            draw_glow_polyline_hi(d, [m(*pO), m(*pF)], MINT, s, width=3.4, alpha=250, glow=True)
            # Residual leg r_i (CORAL)
            draw_glow_polyline_hi(d, [m(*pF), m(*pX)], CORAL, s, width=3.2, alpha=250, glow=True)
            # Right-angle square marker at pF
            rx_v, ry_v = pX[0] - pF[0], pX[1] - pF[1]
            rn = math.hypot(rx_v, ry_v)
            ox_v, oy_v = pO[0] - pF[0], pO[1] - pF[1]
            on = math.hypot(ox_v, oy_v)
            if rn > 10 and on > 10:
                sz = 10.0
                e1 = (rx_v / rn * sz, ry_v / rn * sz)
                e2 = (ox_v / on * sz, oy_v / on * sz)
                q1 = (pF[0] + e1[0], pF[1] + e1[1])
                q2 = (pF[0] + e1[0] + e2[0], pF[1] + e1[1] + e2[1])
                q3 = (pF[0] + e2[0], pF[1] + e2[1])
                d.line([m(*q1), m(*q2), m(*q3)], fill=(*WHITE, 235), width=max(1, int(1.8 * s)))
            d.ellipse((*m(pX[0] - 6, pX[1] - 6), *m(pX[0] + 6, pX[1] + 6)), fill=(*GOLD, 255))

    aa_overlay(draw, (86, 214, 590, 574), _paint_cloud)

    if step >= 1:
        pX = _mxy(hero_x, hero_y)
        formula(draw, (pX[0] + 12, pX[1] - 14), r"x_i", 22, GOLD, anchor="lm")
        label(draw, (cx + 10, cy + 16), "O (均值中心)", 15, MUTED, role="sans", anchor="lt")

    # Right side: Top Pythagorean equation + Bottom complementary Variance vs Residual sweep chart
    formula(draw, (636, 224), r"‖x_i‖^2 = (x_i^T u)^2 + ‖x_i - (x_i^T u)u‖^2", 24, WHITE, anchor="lm")
    label(draw, (638, 256), "总平方距离（常数）  =  投影长度²（绿）  +  垂直残差²（红）", 15, MUTED, role="sans", anchor="lt")

    if step >= 2:
        formula(draw, (636, 300), r"\frac{1}{n}\sum ‖x_i‖^2 = u^T S u + \text{MSE}_\perp(u)", 23, GOLD, anchor="lm")

    # Clean live telemetry readout strip well ABOVE the sweep graph (36px clear of y_label!)
    cur_var = float(np.mean([(px * ux + py * uy) ** 2 for px, py in pts]))
    tot_e = p2["total_energy"]
    cur_res = tot_e - cur_var
    label(draw, (668, 342), f"投影方差 = {cur_var:.2f}", 16, MINT, role="sans_bold", anchor="lt")
    label(draw, (848, 342), f"垂直残差 = {cur_res:.2f}", 16, CORAL, role="sans_bold", anchor="lt")
    label(draw, (1086, 342), f"总能量 = {tot_e:.2f}", 15, GOLD, role="sans_bold", anchor="rt")

    # Sweep plot (strictly clear of telemetry above & mascot on right!)
    gbox = (668, 412, 1086, 540)
    gx0, gy0, gx1, gy1 = gbox
    draw_axis(
        draw,
        gbox,
        x_ticks=[(0.0, "0°"), (0.25, "45°"), (0.5, "90°"), (0.75, "135°"), (1.0, "180°")],
        y_ticks=[(0.0, "0"), (0.5, "3.0"), (1.0, "6.0")],
        x_label="方向角 θ",
        y_label="能量",
    )

    angs = p2["angles_deg"]
    s_var = p2["sweep_var"]
    s_res = p2["sweep_res"]
    ymax = 6.0

    def _paint_sweep(d, m, s):
        # Constant total energy horizontal dashed line
        ytot = gy1 - (gy1 - gy0) * (tot_e / ymax)
        draw_dashed_line(d, m(gx0, ytot), m(gx1, ytot), (*GOLD, 185), width=max(1, int(1.8 * s)), dash=int(8 * s), gap=int(6 * s))

        pts_v = [m(gx0 + (gx1 - gx0) * (a / 180.0), gy1 - (gy1 - gy0) * (v / ymax)) for a, v in zip(angs, s_var)]
        pts_r = [m(gx0 + (gx1 - gx0) * (a / 180.0), gy1 - (gy1 - gy0) * (r / ymax)) for a, r in zip(angs, s_res)]
        draw_glow_polyline_hi(d, pts_v, MINT, s, width=2.8, alpha=245, glow=True)
        draw_glow_polyline_hi(d, pts_r, CORAL, s, width=2.6, alpha=235, glow=False)

        # Live vertical tracker at cur_deg
        xc = gx0 + (gx1 - gx0) * ((cur_deg % 180.0) / 180.0)
        yv = gy1 - (gy1 - gy0) * (cur_var / ymax)
        yr = gy1 - (gy1 - gy0) * (cur_res / ymax)
        draw_dashed_line(d, m(xc, gy0), m(xc, gy1), (*WHITE, 145), width=max(1, int(1.5 * s)), dash=int(6 * s), gap=int(5 * s))
        d.ellipse((*m(xc - 6, yv - 6), *m(xc + 6, yv + 6)), fill=(*MINT, 255))
        d.ellipse((*m(xc - 6, yr - 6), *m(xc + 6, yr + 6)), fill=(*CORAL, 255))

    aa_overlay(draw, (gx0 - 12, gy0 - 12, gx1 + 12, gy1 + 12), _paint_sweep)


# ---------------------------------------------------------------------------
# Scene 3: Zero-Skip Lagrange Multiplier & Covariance Eigendecomposition
# ---------------------------------------------------------------------------
def draw_lagrange_eigen_proof(draw, step, elapsed, t):
    heading(draw, "拉格朗日乘子与协方差特征分解", size=44)
    subheading(draw, "一步不跳：从方差最大化直接推出特征值方程 Su = λu", "Constrained Optimization → Eigenproblem")

    p = progress(elapsed, 0.55)
    p2 = sim_data()["pearson_2d"]
    pts = p2["points"]
    v1, v2 = p2["v1"], p2["v2"]
    l1, l2 = p2["lambda1"], p2["lambda2"]

    # Left column: 4-step zero-skip proof
    steps_math = [
        ("第 1 步 · 建立拉格朗日函数", r"\mathcal{L}(u,\lambda) = u^T S u - \lambda (u^T u - 1)", BLUE),
        ("第 2 步 · 对向量 u 求梯度令零", r"\nabla_u \mathcal{L} = 2Su - 2\lambda u = 0 \;\Rightarrow\; Su = \lambda u", GOLD),
        ("第 3 步 · 左乘 u 转置得方差等于 λ", r"u^T S u = u^T (\lambda u) = \lambda (u^T u) = \lambda", MINT),
        ("第 4 步 · 对称矩阵保证特征向量正交", r"\lambda_1 (v_1^T v_2) = \lambda_2 (v_1^T v_2) \;\Rightarrow\; v_1^T v_2 = 0", VIOLET),
    ]

    ys = [244, 336, 428, 520]
    for idx, (tag, eq, col_s) in enumerate(steps_math):
        if idx > step:
            continue
        a_s = p if idx == step else 1.0
        dim = 1.0 if idx == step else 0.78
        y = ys[idx]
        # Left vertical accent tick (minimalist, no heavy card!)
        draw.line((88, y - 12, 88, y + 48), fill=color(col_s, a_s * dim), width=4 if idx == step else 2)
        label(draw, (104, y - 10), tag, 17, color(col_s, a_s * dim), role="sans_bold", anchor="lt")
        formula(draw, (106, y + 32), eq, 25 if idx < 3 else 23, color(WHITE, a_s * dim), anchor="lm")

    # Right panel: 2D Covariance Ellipse with principal semi-axes sqrt(lambda1) v1 & sqrt(lambda2) v2
    cx, cy = 922, 376
    sc = 42.0
    a_r = math.sqrt(l1) * 1.42  # visual 1.42-sigma ellipse
    b_r = math.sqrt(l2) * 1.42
    ang = math.atan2(v1[1], v1[0])

    def _paint_ellipse(d, m, s):
        # Soft background axes
        d.line((*m(752, cy), *m(1092, cy)), fill=(*FAINT, 155), width=max(1, int(1.5 * s)))
        d.line((*m(cx, 232), *m(cx, 512)), fill=(*FAINT, 155), width=max(1, int(1.5 * s)))

        # Point cloud
        for px, py in pts:
            sx_p, sy_p = cx + px * sc * 0.72, cy - py * sc * 0.72
            d.ellipse((*m(sx_p - 3.0, sy_p - 3.0), *m(sx_p + 3.0, sy_p + 3.0)), fill=(*BLUE, 150))

        # Covariance ellipse
        ca, sa = math.cos(ang), math.sin(ang)
        epts = []
        for k in range(73):
            th = (2.0 * math.pi * k) / 72.0
            lx = a_r * sc * math.cos(th)
            ly = b_r * sc * math.sin(th)
            ex = cx + lx * ca - ly * sa
            ey = cy - (lx * sa + ly * ca)
            epts.append(m(ex, ey))
        draw_glow_polyline_hi(d, epts, VIOLET, s, width=2.8, alpha=230, glow=True)

        # PC1 vector v1 (GOLD/MINT)
        if step >= 1:
            g1 = p if step == 1 else 1.0
            p1 = (cx + a_r * sc * ca * g1, cy - a_r * sc * sa * g1)
            draw_arrow_hi(d, m(cx, cy), m(*p1), (*GOLD, 250), width=max(2, int(3.2 * s)), head_len=12 * s)

        # PC2 vector v2 (MINT) + right angle square
        if step >= 3:
            g2 = p
            p2_tip = (cx - b_r * sc * sa * g2, cy - b_r * sc * ca * g2)
            draw_arrow_hi(d, m(cx, cy), m(*p2_tip), (*MINT, 250), width=max(2, int(2.8 * s)), head_len=11 * s)
            # Right angle symbol
            sz = 12.0 * g2
            q1 = (cx + sz * ca, cy - sz * sa)
            q2 = (cx + sz * ca - sz * sa, cy - sz * sa - sz * ca)
            q3 = (cx - sz * sa, cy - sz * ca)
            d.line([m(*q1), m(*q2), m(*q3)], fill=(*WHITE, 235), width=max(1, int(1.8 * s)))

        d.ellipse((*m(cx - 4.5, cy - 4.5), *m(cx + 4.5, cy + 4.5)), fill=(*WHITE, 245))

    aa_overlay(draw, (742, 218, 1110, 524), _paint_ellipse)

    # Clean annotations well outside purple ellipse & arrow tips!
    label(draw, (922, 212), "协方差等高椭圆（主轴即特征向量）", 18, VIOLET, role="sans_bold", anchor="mm")
    if step >= 2:
        label(draw, (1126, 252), "PC1 (v1)", 17, GOLD, role="sans_bold", anchor="mm")
        label(draw, (1126, 274), f"λ1 = {l1:.2f} (90.2%)", 15, GOLD, role="sans", anchor="mm")
    if step >= 3:
        label(draw, (782, 260), "PC2 (v2 ⊥ v1)", 17, MINT, role="sans_bold", anchor="mm")
        label(draw, (782, 282), f"λ2 = {l2:.2f} (9.8%)", 15, MINT, role="sans", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 4: SVD Geometry Dance (Rotate V^T -> Stretch Sigma -> Rotate U)
# ---------------------------------------------------------------------------
def draw_svd_geometry_dance(draw, step, elapsed, t):
    heading(draw, "奇异值分解：旋转、拉伸、再旋转", size=44)
    subheading(draw, "任意 n × p 长方形矩阵，都是三步几何动作的复合", "Singular Value Decomposition")

    p = progress(elapsed, 0.70)
    svd = sim_data()["svd_2x2"]
    U = np.array(svd["U"])
    sig = np.array(svd["sigma"])
    Vt = np.array(svd["Vt"])
    V = Vt.T

    # Top equation strip
    if step == 0:
        label(draw, (640, 224), "当 X 是 400 × 800 或 10,000 × 20,000 长方形矩阵，直接特征分解不再适用", 20, MUTED, role="sans", anchor="mm")
    elif step == 1:
        formula(draw, (640, 228), r"X_{n \times p} \;=\; U_{n \times r} \,\Sigma_{r \times r}\, V_{p \times r}^T", 32, WHITE, anchor="mm")
    elif step == 2:
        formula(draw, (640, 226), r"X \,x \;=\; U \,( \Sigma \,( V^T x ) )", 30, GOLD, anchor="mm")
    else:
        formula(draw, (370, 228), r"X = \sum_{i=1}^{r} \sigma_i u_i v_i^T", 28, GOLD, anchor="mm")
        formula(draw, (880, 228), r"X^T X = V \Sigma^2 V^T \;\Rightarrow\; \lambda_i = \frac{\sigma_i^2}{n}", 28, MINT, anchor="mm")

    # 4-panel horizontal geometric transformation stage:
    # Panel 0: Unit circle with orthogonal basis (v1, v2)
    # Panel 1: After V^T (rotated onto standard axes e1, e2)
    # Panel 2: After Sigma (stretched along axes by sigma1, sigma2)
    # Panel 3: After U (final rotated ellipse with sigma1 u1, sigma2 u2)
    centers_x = [194, 466, 738, 1010]
    cy = 398
    rad_px = 36.0

    # Unit circle points
    th = np.linspace(0, 2 * math.pi, 73)
    circ = np.vstack([np.cos(th), np.sin(th)])  # 2 x 73

    # Build 4 stages' transforms
    M0 = np.eye(2)
    M1 = Vt
    M2 = np.diag(sig) @ Vt
    M3 = U @ np.diag(sig) @ Vt

    # Basis vectors v1, v2 in input space
    bv1 = V[:, 0]
    bv2 = V[:, 1]

    stage_specs = [
        (M0, "输入单位圆", "正交基 (v1, v2)", BLUE, 0),
        (M1, "① 旋转", "对齐到坐标轴", BLUE, 1),
        (M2, "② 拉伸  Σ", f"σ1={sig[0]:.2f}, σ2={sig[1]:.2f}", GOLD, 2),
        (M3, "③ 再旋转  U", "输出主轴 (u1, u2)", MINT, 2),
    ]

    # Animate continuous morph during step 2!
    def _paint_dance(d, m, s):
        for idx, (M, title_s, sub_s, col_s, min_st) in enumerate(stage_specs):
            cx = centers_x[idx]
            active = step >= min_st
            a_v = 1.0 if active else 0.25
            if step == 2 and idx >= 1:
                a_v = progress(elapsed - (idx - 1) * 0.22, 0.45)

            # Subtle compact coordinate cross (plenty of clearance to connecting arrows!)
            d.line((*m(cx - 96, cy), *m(cx + 96, cy)), fill=(*FAINT, int(155 * a_v)), width=max(1, int(1.3 * s)))
            d.line((*m(cx, cy - 90), *m(cx, cy + 90)), fill=(*FAINT, int(155 * a_v)), width=max(1, int(1.3 * s)))

            # Transformed curve
            pts_t = M @ circ
            poly = [m(cx + float(pts_t[0, k]) * rad_px, cy - float(pts_t[1, k]) * rad_px) for k in range(pts_t.shape[1])]
            d.polygon(poly, fill=(*col_s, int(24 * a_v)))
            draw_glow_polyline_hi(d, poly, col_s, s, width=2.6, alpha=int(235 * a_v), glow=active)

            # Transformed basis vectors v1 (GOLD) & v2 (MINT)
            t1 = M @ bv1
            t2 = M @ bv2
            draw_arrow_hi(d, m(cx, cy), m(cx + float(t1[0]) * rad_px, cy - float(t1[1]) * rad_px),
                          (*GOLD, int(245 * a_v)), width=max(2, int(2.8 * s)), head_len=9 * s)
            draw_arrow_hi(d, m(cx, cy), m(cx + float(t2[0]) * rad_px, cy - float(t2[1]) * rad_px),
                          (*MINT, int(245 * a_v)), width=max(2, int(2.6 * s)), head_len=9 * s)

            # Connecting arrows between stages with generous 16px+ margin from ellipses
            if idx < 3:
                ax0 = cx + 114
                ax1 = centers_x[idx + 1] - 114
                aa_arr = a_v if step >= 2 else (0.55 if step == 1 else 0.20)
                draw_arrow_hi(d, m(ax0, cy), m(ax1, cy), (*MUTED, int(220 * aa_arr)), width=max(2, int(2.0 * s)), head_len=8 * s)

    aa_overlay(draw, (76, 275, 1145, 515), _paint_dance)

    for idx, (_, title_s, sub_s, col_s, min_st) in enumerate(stage_specs):
        cx = centers_x[idx]
        active = step >= min_st
        a_v = 1.0 if active else 0.35
        if idx == 1:
            label(draw, (cx - 14, 286), "① 旋转", 19, color(col_s, a_v), role="sans_bold", anchor="mm")
            formula(draw, (cx + 28, 286), r"V^T", 20, color(col_s, a_v), anchor="lm")
        else:
            label(draw, (cx, 286), title_s, 19, color(col_s, a_v), role="sans_bold", anchor="mm")
        label(draw, (cx, 520), sub_s, 16, color(MUTED, a_v), role="sans", anchor="mm")

    # Bottom takeaway strip (stay left of mascot!)
    if step >= 3:
        label(draw, (570, 574), "无需先算协方差矩阵：SVD 直接给出右奇异向量 V（PCA主轴）与左奇异向量 U（样本坐标）", 18, MINT, role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: Eckart-Young Optimal Low-Rank Approximation + 4-Line Proof
# ---------------------------------------------------------------------------
def draw_eckart_young_theorem(draw, step, elapsed, t):
    heading(draw, "Eckart–Young 最佳低秩逼近定理", size=44)
    subheading(draw, "为什么“砍掉小奇异值”在所有秩 k 矩阵中绝对最优？", "Eckart & Young · 1936")

    p = progress(elapsed, 0.55)
    svs = [5.4, 4.1, 3.0, 2.1, 1.35, 0.72, 0.44, 0.25, 0.14]
    k_cut = 4  # keep top 4, drop tail 5..9

    # Left panel: Singular value bar spectrum showing kept top-k (MINT) vs dropped tail (CORAL)
    bx0, by0, bx1, by1 = 96, 246, 526, 424
    draw_axis(
        draw,
        (bx0, by0, bx1, by1),
        x_ticks=[((i + 0.5) / len(svs), f"σ{i + 1}") for i in range(len(svs))],
        y_ticks=[(0.0, "0"), (0.5, "3"), (1.0, "6")],
        y_label="奇异值 σ",
    )

    def _paint_bars(d, m, s):
        bw = (bx1 - bx0) / len(svs) * 0.60
        for i, val in enumerate(svs):
            cx = bx0 + (bx1 - bx0) * ((i + 0.5) / len(svs))
            bh = (by1 - by0) * (val / 6.0)
            kept = i < k_cut
            col_b = MINT if kept else (CORAL if step >= 1 else FAINT)
            al = 230 if kept else (210 if step >= 1 else 140)
            d.rectangle((*m(cx - bw * 0.5, by1 - bh), *m(cx + bw * 0.5, by1)), fill=(*col_b, al))
        # Cutoff vertical dashed line between k=4 and k+1=5
        xcut = bx0 + (bx1 - bx0) * (k_cut / len(svs))
        draw_dashed_line(d, m(xcut, by0 - 6), m(xcut, by1), (*GOLD, 235), width=max(2, int(2.2 * s)), dash=int(7 * s), gap=int(5 * s))

    aa_overlay(draw, (84, 234, 540, 440), _paint_bars)
    label(draw, (196, 254), "保留前 k 项 (Xk)", 17, MINT, role="sans_bold", anchor="mm")
    label(draw, (416, 254), "截断丢弃尾巴", 17, CORAL if step >= 1 else MUTED, role="sans_bold", anchor="mm")

    # Left bottom: Theorem statement (plenty of vertical breathing room, standard double-bar norm!)
    formula(draw, (96, 476), r"X_k = \sum_{i=1}^{k} \sigma_i u_i v_i^T", 23, MINT, anchor="lm")
    if step >= 1:
        formula(draw, (96, 532), r"\min_{\text{rank}(B)\le k} ‖X - B‖_2 = \sigma_{k+1}", 21, GOLD, anchor="lm")
        formula(draw, (96, 588), r"\min_{\text{rank}(B)\le k} ‖X - B‖_F = \sqrt{\sum_{i>k}\sigma_i^2}", 21, CORAL, anchor="lm")

    # Right panel: 4-line zero-skip Subspace-Intersection Proof (steps 2 & 3!)
    rx = 590
    label(draw, (rx, 224), "谱范数最优性 · 四行维度交集证明", 21, GOLD if step >= 2 else MUTED, role="sans_bold", anchor="lt")

    proof_lines = [
        ("① 挑战者 B 秩 ≤ k，由秩-零度定理：", r"\text{dim}(\text{ker}\,B) \ge p - k", BLUE, 2),
        ("② 取 X 的前 k+1 个右奇异向量张成空间：", r"W_{k+1} = \text{span}(v_1,\dots,v_{k+1}),\;\; \text{dim} = k + 1", MINT, 2),
        ("③ 维度之和超总维数 p，交集必有单位向量 z：", r"(p-k)+(k+1) = p+1 > p \;\Rightarrow\; \exists\, z \in \text{ker}(B) \text{ ∩ } W_{k+1}", GOLD, 3),
        ("④ 因 Bz = 0 且奇异值降序，四行锁死下界：", r"‖(X-B)z‖^2 = ‖Xz‖^2 = \sum_{i=1}^{k+1}\sigma_i^2 c_i^2 \ge \sigma_{k+1}^2", CORAL, 3),
    ]

    pys = [272, 354, 438, 526]
    for idx, (caption, eq, col_l, req_step) in enumerate(proof_lines):
        if step < req_step:
            continue
        a_l = p if step == req_step else 1.0
        y = pys[idx]
        draw.line((rx, y - 6, rx, y + 48), fill=color(col_l, a_l), width=3)
        label(draw, (rx + 14, y - 6), caption, 16, color(col_l, a_l), role="sans_bold", anchor="lt")
        formula(draw, (rx + 16, y + 32), eq, 21 if idx >= 2 else 22, color(WHITE, a_l), anchor="lm")

    if step == 1:
        # Preview teaser before proof enters at step 2
        label(draw, (rx, 326), "如何证明世界上不存在任何秩 k 矩阵 B", 21, WHITE, role="sans_bold", anchor="lt")
        label(draw, (rx, 360), "能比截断 SVD 更接近原矩阵 X ？", 21, WHITE, role="sans_bold", anchor="lt")
        label(draw, (rx, 412), "不需要微积分求导，只需要一句鸽巢原理级别的维度计数：", 18, MUTED, role="sans", anchor="lt")
        formula(draw, (rx, 466), r"\text{dim}(\text{ker}\,B) + \text{dim}(W_{k+1}) > p", 26, GOLD, anchor="lm")


# ---------------------------------------------------------------------------
# Scene 6: 72x72 Matrix Low-Rank Compression Gallery & Singular Cliff
# ---------------------------------------------------------------------------
def _paste_matrix_tile(draw, mat_2d, x0, y0, size_px, border_col=FAINT):
    canvas = getattr(draw, "_canvas", None)
    if canvas is None:
        return
    arr = np.asarray(mat_2d, dtype=np.float32)
    h, w = arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            rgb[r, c] = colormap_value(float(arr[r, c]))
    tile = Image.fromarray(rgb, mode="RGB").resize((size_px, size_px), Image.Resampling.NEAREST).convert("RGBA")
    if canvas.mode == "RGBA":
        canvas.alpha_composite(tile, (int(x0), int(y0)))
    else:
        canvas.paste(tile, (int(x0), int(y0)))
    draw.rectangle((x0 - 1, y0 - 1, x0 + size_px, y0 + size_px), outline=border_col, width=2)


def draw_rank_energy_spectrum(draw, step, elapsed, t):
    heading(draw, "低秩压缩与奇异值骤降实测", size=44)
    subheading(draw, "72 × 72 矩阵（5,184 个数值）：用少数几块秩一积木重建画面", "Empirical SVD Spectrum")

    p = progress(elapsed, 0.55)
    img_d = sim_data()["low_rank_image"]
    stats = img_d["stats"]

    # Top row: 4 visual matrix tiles side-by-side (lifted slightly so bottom chart has >= 40px clearance!)
    tile_sz = 152
    xs = [96, 314, 532, 750]
    y_tile = 224
    tile_specs = [
        ("original", "原矩阵 (满秩 72)", "100% 存储 · 含噪声", WHITE, 0),
        ("1", "秩 k = 1", f"能量 {stats['1']['energy_pct']}% · 存储 {stats['1']['storage_pct']}%", BLUE, 1),
        ("3", "秩 k = 3", f"能量 {stats['3']['energy_pct']}% · 存储 {stats['3']['storage_pct']}%", MINT, 1),
        ("6", "秩 k = 6（最佳甜点）", f"能量 {stats['6']['energy_pct']}% · 存储 {stats['6']['storage_pct']}%", GOLD, 2),
    ]

    for idx, (key, title_t, sub_t, col_t, req_s) in enumerate(tile_specs):
        x0 = xs[idx]
        if step < req_s:
            draw.rectangle((x0, y_tile, x0 + tile_sz, y_tile + tile_sz), outline=FAINT, width=1)
            label(draw, (x0 + tile_sz / 2, y_tile + tile_sz / 2), "?", 34, FAINT, role="math_bold", anchor="mm")
            continue
        mat = img_d["original"] if key == "original" else img_d["recons"][key]
        _paste_matrix_tile(draw, mat, x0, y_tile, tile_sz, border_col=col_t if idx == 3 or step == req_s else FAINT)
        label(draw, (x0 + tile_sz / 2, y_tile - 14), title_t, 17, col_t, role="sans_bold", anchor="mm")
        label(draw, (x0 + tile_sz / 2, y_tile + tile_sz + 16), sub_t, 14, MUTED if idx < 3 else GOLD, role="sans_bold" if idx == 3 else "sans", anchor="mm")

    # Right summary readout (x = 964..1190, y = 220..388 — clear of mascot!)
    if step >= 1:
        label(draw, (966, 220), "压缩比实测", 20, GOLD, role="sans_bold", anchor="lt")
        rows = [
            ("k = 1", f"{stats['1']['energy_pct']}%", f"{stats['1']['storage_pct']}%", BLUE, 1),
            ("k = 3", f"{stats['3']['energy_pct']}%", f"{stats['3']['storage_pct']}%", MINT, 1),
            ("k = 6", f"{stats['6']['energy_pct']}%", f"{stats['6']['storage_pct']}%", GOLD, 2),
            ("k = 12", f"{stats['12']['energy_pct']}%", f"{stats['12']['storage_pct']}%", VIOLET, 2),
        ]
        label(draw, (966, 254), "秩", 15, MUTED, anchor="lt")
        label(draw, (1038, 254), "保留能量", 15, MUTED, anchor="lt")
        label(draw, (1126, 254), "存储占比", 15, MUTED, anchor="lt")
        draw.line((964, 278, 1188, 278), fill=FAINT, width=1)
        for r_i, (rk, en, st_p, c_r, req_r) in enumerate(rows):
            if step < req_r:
                continue
            ry = 290 + r_i * 30
            label(draw, (966, ry), rk, 16, c_r, role="math_bold", anchor="lt")
            label(draw, (1038, ry), en, 16, WHITE if r_i != 2 else GOLD, role="sans_bold", anchor="lt")
            label(draw, (1126, ry), st_p, 16, MUTED if r_i != 2 else MINT, role="sans", anchor="lt")

    # Bottom wide chart (lifted to y=438..546 so x_label sits at y=590, 43px above subtitle line!)
    svs = img_d["singular_values"][:20]
    cum = img_d["cum_energy_pct"][:20]
    s_max = max(svs) * 1.12
    cbox = (118, 438, 1020, 546)
    cx0, cy0, cx1, cy1 = cbox
    draw_axis(
        draw,
        cbox,
        x_ticks=[(0.0, "1"), (0.25, "6"), (0.5, "11"), (0.75, "16"), (1.0, "20")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="奇异值序数 i",
        y_label="奇异值幅度 / 累计能量",
    )

    def _paint_scree(d, m, s):
        n_s = len(svs)
        bw = (cx1 - cx0) / n_s * 0.56
        for i, val in enumerate(svs):
            x_i = cx0 + (cx1 - cx0) * (i / (n_s - 1))
            bh = (cy1 - cy0) * (val / s_max)
            col_b = GOLD if i < 6 else FAINT
            d.rectangle((*m(x_i - bw * 0.45, cy1 - bh), *m(x_i + bw * 0.45, cy1)), fill=(*col_b, 195))
        # Cumulative energy curve
        epts = [m(cx0 + (cx1 - cx0) * (i / (n_s - 1)), cy1 - (cy1 - cy0) * (c_v / 100.0)) for i, c_v in enumerate(cum)]
        draw_glow_polyline_hi(d, epts, MINT, s, width=2.8, alpha=240, glow=True)
        # Highlight k=6 sweet spot
        if step >= 2:
            x6 = cx0 + (cx1 - cx0) * (5 / (n_s - 1))
            y6 = cy1 - (cy1 - cy0) * (cum[5] / 100.0)
            draw_dashed_line(d, m(x6, cy0), m(x6, cy1), (*GOLD, 210), width=max(1, int(1.8 * s)), dash=int(6 * s), gap=int(5 * s))
            d.ellipse((*m(x6 - 6, y6 - 6), *m(x6 + 6, y6 + 6)), fill=(*GOLD, 255))

    aa_overlay(draw, (cx0 - 12, cy0 - 12, cx1 + 12, cy1 + 12), _paint_scree)
    label(draw, (cx0 + 270, cy0 + 20), "累计能量曲线（绿）在 k=6 达 98.5%", 16, MINT, role="sans_bold", anchor="lt")
    label(draw, (cx0 + 610, cy0 + 66), "k > 6 后几乎全是微弱背景噪声", 15, MUTED, role="sans", anchor="lt")
