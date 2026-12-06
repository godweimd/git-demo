"""Act 1 & Act 2 animated scenes for S4E01 (Orange Peel through JL Lemma Proof)."""

import math

import numpy as np

from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    HERE,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_axis_rich,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_year_badge,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    rich_label,
    sim_data,
    subheading,
)

GAUSS_PORTRAIT = HERE.parent / "S3E03_regression_logistic_softmax" / "assets" / "gauss.jpg"


# ---------------------------------------------------------------------------
# Scene 1: orange_peel_paradox — 高维橘子几乎全是皮
# ---------------------------------------------------------------------------


def draw_orange_peel_paradox(draw, step, elapsed, t):
    heading(draw, "高维橘子几乎全是皮")
    subheading(draw, "同样 1% 厚度的果皮，为何在 1000 维里吃掉了 99.996% 的体积？", "第一幕 · 历史谜题")

    data = sim_data()["orange_peel"]
    curve = data["curve"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left stage: high-dimensional orange cross-section(s)
    if step <= 1:
        # Step 0: 3D orange; Step 1: morphing to 1000D orange where peel takes over
        morph = 0.0 if step == 0 else progress(elapsed, 1.4)
        cur_d = int(round(3.0 * ((1000.0 / 3.0) ** morph)))
        core_frac = (0.99 ** cur_d)
        peel_frac = 1.0 - core_frac
        cx, cy, R = 296, 392, 136

        def _paint_orange(d, m, s):
            # Subtle ambient ring
            d.ellipse((*m(cx - R - 10, cy - R - 10), *m(cx + R + 10, cy + R + 10)), outline=(*GOLD, int(55 * a0)), width=max(1, int(1.5 * s)))
            # Outer orange peel disk
            d.ellipse(
                (*m(cx - R, cy - R), *m(cx + R, cy + R)),
                fill=(*GOLD, int(115 * a0)),
                outline=(*GOLD, int(245 * a0)),
                width=max(2, int(3.0 * s)),
            )
            # Inner pulp represented by equivalent area radius R * sqrt(core_frac)
            r_in = max(2.2, R * math.sqrt(max(core_frac, 0.0)))
            d.ellipse(
                (*m(cx - r_in, cy - r_in), *m(cx + r_in, cy + r_in)),
                fill=(*MINT, int(130 * a0)),
                outline=(*MINT, int(245 * a0)),
                width=max(2, int(2.4 * s)),
            )
            # Radial peel callout arrow
            if step == 0:
                draw_arrow_hi(d, m(cx + R + 34, cy - 64), m(cx + R - 2, cy - 38), (*GOLD, int(230 * a0)), width=max(2, int(2.2 * s)), head_len=11 * s)
            else:
                # Pulse ring around tiny remaining core
                pulse = 10 + 5 * math.sin(t * 4.2)
                d.ellipse((*m(cx - pulse, cy - pulse), *m(cx + pulse, cy + pulse)), outline=(*CORAL, int(180 * a1)), width=max(2, int(2.0 * s)))

        aa_overlay(draw, (124, 232, 488, 554), _paint_orange)

        label(draw, (cx, 230), f"维度 d = {cur_d:,}", 24, color(BLUE if step == 0 else CORAL, a0), role="math_bold", anchor="mm")
        if step == 0:
            label(draw, (cx, cy - 8), "饱满果肉", 22, color(WHITE, a0), role="sans_bold", anchor="mm")
            label(draw, (cx, cy + 22), "97.0%", 28, color(MINT, a0), role="math_bold", anchor="mm")
            label(draw, (cx + R + 42, cy - 82), "皮厚 ε = 1%", 16, color(GOLD, a0), role="sans_bold", anchor="lm")
            label(draw, (cx, 554), "3D 橘子：皮 3.0% · 果肉 97.0%", 18, color(MUTED, a0), role="sans", anchor="mm")
        else:
            core_pct = core_frac * 100.0
            peel_pct = peel_frac * 100.0
            core_str = f"{core_pct:.4f}%" if core_pct < 0.1 else f"{core_pct:.1f}%"
            peel_str = f"{peel_pct:.3f}%" if peel_pct > 99.0 else f"{peel_pct:.1f}%"
            label(draw, (cx, cy - 52), f"果皮占 {peel_str}", 22, color(GOLD, a1), role="sans_bold", anchor="mm")
            label(draw, (cx, cy + 56), f"中心果肉仅 {core_str}", 19, color(CORAL, a1), role="sans_bold", anchor="mm")
            label(draw, (cx, 554), "等效体积面积示意（ε 始终保持 1%）", 16, color(MUTED, a1), role="sans", anchor="mm")
    else:
        # Step 2 & 3: Side-by-side 3D vs 1000D comparison discs on the left
        c1x, c2x, cy, R = 196, 404, 378, 86

        def _paint_pair(d, m, s):
            # 3D disc
            d.ellipse((*m(c1x - R, cy - R), *m(c1x + R, cy + R)), fill=(*GOLD, 110), outline=(*GOLD, 240), width=max(2, int(2.6 * s)))
            r3 = R * math.sqrt(0.9703)
            d.ellipse((*m(c1x - r3, cy - r3), *m(c1x + r3, cy + r3)), fill=(*MINT, 130), outline=(*MINT, 240), width=max(2, int(2.2 * s)))
            # 1000D disc
            d.ellipse((*m(c2x - R, cy - R), *m(c2x + R, cy + R)), fill=(*CORAL, 115), outline=(*GOLD, 245), width=max(2, int(2.8 * s)))
            d.ellipse((*m(c2x - 2.6, cy - 2.6), *m(c2x + 2.6, cy + 2.6)), fill=(*MINT, 255))
            # Arrow between them
            draw_arrow_hi(d, m(c1x + R + 12, cy), m(c2x - R - 12, cy), (*MUTED, 210), width=max(2, int(2.2 * s)), head_len=10 * s)

        aa_overlay(draw, (96, 276, 504, 480), _paint_pair)
        label(draw, (c1x, 266), "3 维橘子", 19, BLUE, role="sans_bold", anchor="mm")
        label(draw, (c1x, cy), "97.0%", 24, WHITE, role="math_bold", anchor="mm")
        label(draw, (c1x, 488), "果肉充盈", 16, MINT, role="sans_bold", anchor="mm")

        label(draw, (c2x, 266), "1000 维橘子", 19, CORAL, role="sans_bold", anchor="mm")
        label(draw, (c2x, cy - 26), "99.996%", 22, GOLD, role="math_bold", anchor="mm")
        label(draw, (c2x, cy + 28), "全是果皮", 17, WHITE, role="sans_bold", anchor="mm")
        label(draw, (c2x, 488), "果肉仅 0.0043%", 16, CORAL, role="sans_bold", anchor="mm")

        # Bottom summary note on left
        label(draw, (300, 540), "体积全部被离心力般甩向极薄外壳", 17, MUTED, role="sans", anchor="mm")

    # Right stage
    rx = 556
    if step <= 1:
        label(draw, (rx, 232), "第四季首播 · 直觉崩塌第一课", 18, BLUE, role="sans_bold")
        draw.line((rx, 264, 1158, 264), fill=FAINT, width=1)

        label(draw, (rx, 286), "3D 世界（皮厚 ε = 1%）", 20, color(MINT, a0), role="sans_bold")
        label(draw, (rx, 318), "果肉占 (0.99)³ = 97.0%，果皮仅 3.0%", 19, color(WHITE, a0), role="sans")

        if step >= 1:
            draw.line((rx, 362, 1158, 362), fill=FAINT, width=1)
            label(draw, (rx, 384), "1000D 世界（同样皮厚 ε = 1%）", 20, color(CORAL, a1), role="sans_bold")
            label(draw, (rx, 418), "果肉只剩 0.0043%，果皮高达 99.996%！", 21, color(GOLD, a1), role="sans_bold")
            formula(draw, (rx, 482), r"\frac{V_d(1-\varepsilon)}{V_d(1)} = (1-\varepsilon)^d \le e^{-\varepsilon d}", 26, color(WHITE, a1), anchor="lm")
            label(draw, (rx, 534), "常数系数完美抵消，维度 d 把中心推向指数归零", 17, color(MUTED, a1), role="sans")
    else:
        # Step 2: Exponential collapse curve (1 - 0.01)^d
        formula(draw, (rx, 224), r"\frac{V_d(1-\varepsilon)}{V_d(1)} = (1 - 0.01)^d \le e^{-0.01 d}", 21, WHITE, anchor="lm")

        box = (594, 304, 1100, 444)
        bx0, by0, bx1, by1 = box
        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "1"), (0.25, "250"), (0.5, "500"), (0.75, "750"), (1.0, "1000")],
            y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
            x_label="空间维度 d",
            y_label="果肉体积占比",
        )

        def _paint_curve_clean(d, m, s):
            n_pts = max(2, int(len(curve) * a2))
            raw_pts = [
                (bx0 + (bx1 - bx0) * (row["d"] / 1000.0), by1 - (by1 - by0) * row["core_frac"])
                for row in curve[:n_pts]
            ]
            pts = [m(px, py) for px, py in raw_pts]
            if len(pts) >= 2:
                poly = pts + [m(raw_pts[-1][0], by1), m(raw_pts[0][0], by1)]
                d.polygon(poly, fill=(*CORAL, 28))
                draw_glow_polyline_hi(d, pts, CORAL, s, width=3.2, alpha=245, glow=True)
            for md, col_m in ((3, MINT), (100, GOLD), (500, CORAL), (1000, CORAL)):
                if md <= curve[n_pts - 1]["d"]:
                    mf = 0.99 ** md
                    px = bx0 + (bx1 - bx0) * (md / 1000.0)
                    py = by1 - (by1 - by0) * mf
                    d.ellipse((*m(px - 5.5, py - 5.5), *m(px + 5.5, py + 5.5)), fill=(*col_m, 255))

        aa_overlay(draw, (bx0 - 12, by0 - 12, bx1 + 12, by1 + 12), _paint_curve_clean)
        if a2 > 0.35:
            label(draw, (bx0 + (bx1 - bx0) * 0.10 + 18, by1 - (by1 - by0) * 0.366 - 24), "d=100: 36.6%", 15, GOLD, role="sans_bold", anchor="lm")
        if a2 > 0.72:
            label(draw, (bx0 + (bx1 - bx0) * 0.50, by1 - 24), "d=500: 0.66%", 15, CORAL, role="sans_bold", anchor="mm")
            label(draw, (bx1 - 12, by1 - 44), "d=1000: 0.0043%", 15, CORAL, role="sans_bold", anchor="rm")

        if step == 3:
            # 1961 Richard Bellman badge positioned safely away from bottom-right mascot
            draw_year_badge(
                draw,
                cx=674,
                cy=524,
                year="1961",
                title="Richard Bellman",
                subtitle="",
                accent=GOLD,
                alpha=a3,
                width=192,
            )
            label(draw, (790, 496), "正式命名「维度灾难」", 20, color(GOLD, a3), role="sans_bold")
            label(draw, (790, 526), "Curse of Dimensionality", 16, color(MUTED, a3), role="math")
            label(draw, (790, 552), "但灾难背面，正藏着现代 AI 的奇迹", 17, color(MINT, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 2: sphere_cube_corner — 捅穿盒子的中心小球
# ---------------------------------------------------------------------------


def draw_sphere_cube_corner(draw, step, elapsed, t):
    heading(draw, "捅穿盒子的中心小球")
    subheading(draw, "超球体积在 5 维达峰后离奇归零；10 维中心小球竟刺穿外接正方体", "第一幕 · 几何悖论")

    sc = sim_data()["sphere_cube"]
    table = sc["table"]

    if step <= 1:
        a0 = progress(elapsed, 0.55) if step == 0 else 1.0
        a1 = 0.0 if step < 1 else progress(elapsed, 0.60)

        # Left chart: Unit ball volume V_d(1) (step 0) -> switches/overlays ball/cube ratio (step 1)
        box = (132, 266, 616, 514)
        bx0, by0, bx1, by1 = box

        if step == 0:
            draw_axis_rich(
                draw,
                box,
                x_ticks=[(0.0, "1"), (4 / 19, "5"), (9 / 19, "10"), (14 / 19, "15"), (1.0, "20")],
                y_ticks=[(0.0, "0"), (0.5, "3"), (1.0, "6")],
                x_label="空间维度 d",
                y_label="单位超球体积 V_d(1)",
            )
            rows = table[:20]

            def _paint_vol(d, m, s):
                n_show = max(2, int(len(rows) * a0))
                raw = [
                    (bx0 + (bx1 - bx0) * ((r["d"] - 1) / 19.0), by1 - (by1 - by0) * (r["unit_ball_vol"] / 6.0))
                    for r in rows[:n_show]
                ]
                pts = [m(px, py) for px, py in raw]
                d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*BLUE, 28))
                draw_glow_polyline_hi(d, pts, BLUE, s, width=3.2, alpha=245, glow=True)
                for r in rows[:n_show]:
                    px = bx0 + (bx1 - bx0) * ((r["d"] - 1) / 19.0)
                    py = by1 - (by1 - by0) * (r["unit_ball_vol"] / 6.0)
                    col_pt = GOLD if r["d"] == 5 else BLUE
                    rad = 6.5 if r["d"] == 5 else 3.6
                    d.ellipse((*m(px - rad, py - rad), *m(px + rad, py + rad)), fill=(*col_pt, 255))

            aa_overlay(draw, (bx0 - 12, by0 - 14, bx1 + 12, by1 + 12), _paint_vol)
            if a0 > 0.45:
                px5 = bx0 + (bx1 - bx0) * (4 / 19.0)
                py5 = by1 - (by1 - by0) * (5.264 / 6.0)
                label(draw, (px5 + 14, py5 - 8), "d = 5 峰值: 5.264", 18, GOLD, role="sans_bold", anchor="lm")
            if a0 > 0.85:
                label(draw, (bx1 - 10, by1 - 28), "d = 20: 0.026 → 0", 16, CORAL, role="sans_bold", anchor="rm")
        else:
            draw_axis_rich(
                draw,
                box,
                x_ticks=[(0.0, "2"), (0.28, "7"), (0.56, "12"), (1.0, "20")],
                y_ticks=[(0.0, "0%"), (0.5, "40%"), (1.0, "80%")],
                x_label="空间维度 d",
                y_label="球 / 盒体积比 V_d(1) / 2^d",
            )
            rows = table[1:20]  # d = 2..20

            def _paint_ratio(d, m, s):
                n_show = max(2, int(len(rows) * a1))
                raw = [
                    (bx0 + (bx1 - bx0) * ((r["d"] - 2) / 18.0), by1 - (by1 - by0) * (r["cube_ratio"] / 0.82))
                    for r in rows[:n_show]
                ]
                pts = [m(px, py) for px, py in raw]
                d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*CORAL, 30))
                draw_glow_polyline_hi(d, pts, CORAL, s, width=3.4, alpha=245, glow=True)
                for r in rows[:n_show]:
                    if r["d"] in (2, 3, 10, 20):
                        px = bx0 + (bx1 - bx0) * ((r["d"] - 2) / 18.0)
                        py = by1 - (by1 - by0) * (r["cube_ratio"] / 0.82)
                        col_r = GOLD if r["d"] <= 3 else CORAL
                        d.ellipse((*m(px - 5.5, py - 5.5), *m(px + 5.5, py + 5.5)), fill=(*col_r, 255))

            aa_overlay(draw, (bx0 - 12, by0 - 14, bx1 + 12, by1 + 12), _paint_ratio)
            label(draw, (bx0 + 18, by0 + 18), "d=2: 78.5%", 16, GOLD, role="sans_bold")
            label(draw, (bx0 + 52, by0 + 88), "d=3: 52.4%", 16, WHITE, role="sans_bold")
            if a1 > 0.55:
                label(draw, (bx0 + (bx1 - bx0) * (8 / 18.0), by1 - 36), "d=10: 0.25%", 16, CORAL, role="sans_bold", anchor="mm")
            if a1 > 0.85:
                rich_label(draw, (bx1 - 6, by1 - 34), "d=20: 2.5×10^{-8}", 16, CORAL, role="sans_bold", anchor="rm")

        # Right panel: formula + corner intuition
        rx = 668
        label(draw, (rx, 238), "d 维单位超球精确体积公式", 19, BLUE, role="sans_bold")
        formula(draw, (rx, 306), r"V_d(1) = \frac{\pi^{d/2}}{Γ(d/2 + 1)}", 30, WHITE, anchor="lm")
        rich_label(draw, (rx, 368), "分子 π^{d/2} 只是指数增长", 18, MUTED, role="sans", anchor="lt")
        rich_label(draw, (rx, 396), "分母 Γ(d/2 + 1) 是更恐怖的阶乘级增长！", 18, GOLD, role="sans_bold", anchor="lt")

        if step == 1:
            draw.line((rx, 434, 1146, 434), fill=FAINT, width=1)
            rich_label(draw, (rx, 452), "外接超立方体 [-1, 1]^d 体积 = 2^d", 19, color(WHITE, a1), role="sans_bold", anchor="lt")
            rich_label(draw, (rx, 484), "正方体共有 2^d 个尖角，半对角线长达 √d", 18, color(CORAL, a1), role="sans", anchor="lt")
            label(draw, (rx, 516), "高维盒子几乎全由细长尖角构成！", 18, color(GOLD, a1), role="sans_bold")
    else:
        # Step 2 & 3: Corner-Ball Paradox — Center sphere pokes OUTSIDE the box!
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        if step == 2:
            d_eff = 2.0
        else:
            # Smoothly animate d from 2 -> 4 -> 9 -> 10 across step 3
            u = progress(elapsed, 4.2)
            d_eff = 2.0 + 8.0 * u

        r_center = math.sqrt(d_eff) - 1.0
        protrudes = r_center > 2.0

        # Left stage: geometric projection of [-2, 2]^d box + corner balls + center ball
        cx, cy = 314, 396
        unit_px = 45.0  # half-side of box = 2 units = 90 px

        def _paint_corner_paradox(d, m, s):
            half_box = 2.0 * unit_px
            # Outer cube [-2, 2]^d
            d.rectangle(
                (*m(cx - half_box, cy - half_box), *m(cx + half_box, cy + half_box)),
                outline=(*WHITE, int(210 * a2)),
                width=max(2, int(2.6 * s)),
            )
            # Corner balls at (+-1, +-1) scaled visual hint of 2^d corners
            # In projected 2D slice along diagonal, corner center sits at distance sqrt(d) from origin
            # For clean visual clarity: draw the 4 corner circles of radius 1 at (+-1, +-1) when d<=4,
            # and smoothly slide corner centers outward along diagonals to radius = r_center + 1 so tangency holds!
            diag_dist = (r_center + 1.0) * unit_px / math.sqrt(2.0)
            r_corner_px = 1.0 * unit_px
            for sx in (-1, 1):
                for sy in (-1, 1):
                    bx = cx + sx * diag_dist
                    by = cy + sy * diag_dist
                    d.ellipse(
                        (*m(bx - r_corner_px, by - r_corner_px), *m(bx + r_corner_px, by + r_corner_px)),
                        fill=(*BLUE, int(34 * a2)),
                        outline=(*BLUE, int(205 * a2)),
                        width=max(2, int(2.2 * s)),
                    )
                    d.ellipse((*m(bx - 3.5, by - 3.5), *m(bx + 3.5, by + 3.5)), fill=(*BLUE, int(230 * a2)))

            # Center tangent sphere of radius r_center = sqrt(d) - 1
            rc_px = r_center * unit_px
            c_col = CORAL if protrudes else (GOLD if abs(r_center - 2.0) < 0.08 else VIOLET)
            d.ellipse(
                (*m(cx - rc_px, cy - rc_px), *m(cx + rc_px, cy + rc_px)),
                fill=(*c_col, int(68 if protrudes else 52)),
                outline=(*c_col, 250),
                width=max(3, int(3.4 * s)),
            )
            # Highlight diagonal line from origin to top-right corner center
            if step == 2:
                tx = cx + diag_dist
                ty = cy - diag_dist
                draw_dashed_line(d, m(cx, cy), m(tx, ty), (*GOLD, 225), width=max(2, int(2.0 * s)), dash=int(7 * s), gap=int(5 * s))
                d.ellipse((*m(cx - 4, cy - 4), *m(cx + 4, cy + 4)), fill=(*WHITE, 255))

        aa_overlay(draw, (112, 236, 516, 554), _paint_corner_paradox)

        d_disp = int(round(d_eff))
        rich_label(draw, (cx, 218), f"当前维度 d = {d_disp}   (角球数 2^{{{d_disp}}} = {2**d_disp:,})", 18, color(CORAL if protrudes else GOLD, a2), role="sans_bold", anchor="mm")
        status_txt = f"r = {r_center:.3f} > 2.0  捅穿外盒！" if protrudes else f"中心球半径 r = {r_center:.3f}  (外盒半边长 2.0)"
        label(draw, (cx, 574), status_txt, 18, color(CORAL if protrudes else WHITE, a2), role="sans_bold", anchor="mm")

        # Right panel: derivation + r_d = sqrt(d) - 1 vs box wall y = 2.0 curve
        rx = 582
        rich_label(draw, (rx, 224), "角球中心到原点距离 = √(1^2 + ⋯ + 1^2) = √d", 19, color(BLUE, a2), role="sans_bold", anchor="lt")
        formula(draw, (rx, 272), r"r_d = \sqrt{d} - 1 \quad\quad (\text{外盒壁位置 } = 2)", 24, color(GOLD, a2), anchor="lm")

        box = (610, 336, 1086, 494)
        bx0, by0, bx1, by1 = box
        draw_axis_rich(
            draw,
            box,
            x_ticks=[(0.0, "2"), (2 / 10, "4"), (7 / 10, "9"), (8 / 10, "10"), (1.0, "12")],
            y_ticks=[(0.0, "0"), (1.0 / 2.6, "1.0"), (2.0 / 2.6, "2.0")],
            x_label="空间维度 d",
            y_label="中心球半径 r_d",
        )

        def _paint_rd_curve(d, m, s):
            # Box half-side horizontal line y = 2.0
            y_wall = by1 - (by1 - by0) * (2.0 / 2.6)
            draw_dashed_line(d, m(bx0, y_wall), m(bx1, y_wall), (*CORAL, 215), width=max(2, int(2.2 * s)), dash=int(9 * s), gap=int(6 * s))
            # Curve r_d = sqrt(d) - 1 for d in [2, 12]
            ds = np.linspace(2.0, 12.0, 80)
            pts = [
                m(bx0 + (bx1 - bx0) * ((dv - 2.0) / 10.0), by1 - (by1 - by0) * ((math.sqrt(dv) - 1.0) / 2.6))
                for dv in ds
            ]
            draw_glow_polyline_hi(d, pts, VIOLET, s, width=3.0, alpha=240, glow=True)
            # Highlight milestone dots
            for md, col_m in ((2, BLUE), (4, BLUE), (9, GOLD), (10, CORAL)):
                if md <= d_eff + 0.35 or step == 3:
                    px = bx0 + (bx1 - bx0) * ((md - 2.0) / 10.0)
                    py = by1 - (by1 - by0) * ((math.sqrt(md) - 1.0) / 2.6)
                    rad = 6.5 if md in (9, 10) else 4.5
                    d.ellipse((*m(px - rad, py - rad), *m(px + rad, py + rad)), fill=(*col_m, 255))
            # Moving cursor dot
            pxc = bx0 + (bx1 - bx0) * ((d_eff - 2.0) / 10.0)
            pyc = by1 - (by1 - by0) * ((r_center) / 2.6)
            d.ellipse((*m(pxc - 8, pyc - 8), *m(pxc + 8, pyc + 8)), outline=(*WHITE, 240), width=max(2, int(2.2 * s)))

        aa_overlay(draw, (bx0 - 12, by0 - 12, bx1 + 12, by1 + 12), _paint_rd_curve)
        y_wall_lbl = by1 - (by1 - by0) * (2.0 / 2.6)
        label(draw, (bx0 + 10, y_wall_lbl - 18), "外盒壁 = 2.0", 15, CORAL, role="sans_bold")
        label(draw, (bx0 + (bx1 - bx0) * 0.70 - 6, y_wall_lbl + 18), "d=9 触壁", 15, GOLD, role="sans_bold", anchor="rm")
        label(draw, (bx1, y_wall_lbl - 44), "d=10: r = 2.162 捅穿！", 15, CORAL, role="sans_bold", anchor="rm")


# ---------------------------------------------------------------------------
# Scene 3: gaussian_soap_bubble — 高斯肥皂泡：密度最高处空无一物
# ---------------------------------------------------------------------------


def draw_gaussian_soap_bubble(draw, step, elapsed, t):
    heading(draw, "高斯肥皂泡：密度最高处空无一物")
    subheading(draw, "密度衰减与球壳表面积暴涨正面拔河，把样本全推上极薄球壳", "第二幕 · 测度集中")

    sb = sim_data()["soap_bubble"]
    u_grid = sb["u_grid"]
    dens = sb["densities"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.60)

    if step <= 1:
        # Left: 1D/2D familiar bell curve vs high-D density peak paradox
        box = (118, 274, 584, 514)
        bx0, by0, bx1, by1 = box
        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "-3"), (0.5, "0 (原点)"), (1.0, "+3")],
            y_ticks=[(0.0, "0"), (1.0, "峰值")],
            x_label="坐标 x",
            y_label="概率密度 p(x)",
        )

        def _paint_bell(d, m, s):
            xs = np.linspace(-3.2, 3.2, 160)
            ys = np.exp(-0.5 * xs * xs)
            raw = [
                (bx0 + (bx1 - bx0) * ((xv + 3.2) / 6.4), by1 - (by1 - by0) * (yv * 0.90))
                for xv, yv in zip(xs, ys)
            ]
            pts = [m(px, py) for px, py in raw]
            d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*BLUE, 34))
            draw_glow_polyline_hi(d, pts, BLUE, s, width=3.2, alpha=245, glow=True)
            # Peak vertical guide at origin
            cx0 = bx0 + (bx1 - bx0) * 0.5
            draw_dashed_line(d, m(cx0, by1), m(cx0, by0 + 18), (*GOLD, 210), width=max(2, int(2.0 * s)), dash=int(7 * s), gap=int(5 * s))
            d.ellipse((*m(cx0 - 6, by0 + 24 - 6), *m(cx0 + 6, by0 + 24 + 6)), fill=(*GOLD, 255))

        aa_overlay(draw, (bx0 - 10, by0 - 10, bx1 + 10, by1 + 10), _paint_bell)
        label(draw, (352, 250), "原点永远是密度绝对最高峰", 18, color(GOLD, a0), role="sans_bold", anchor="mm")

        # Right: Gauss portrait badge + formula & paradox
        if GAUSS_PORTRAIT.is_file():
            paste_portrait(draw, GAUSS_PORTRAIT, 1086, 294, width=106, height=126, alpha=a0 * 0.92, ring_color=GOLD)
            label(draw, (1086, 368), "高斯 · Gauss", 14, color(GOLD, a0), role="sans_bold", anchor="mm")

        rx = 626
        label(draw, (rx, 240), "标准 d 维高斯分布", 19, color(BLUE, a0), role="sans_bold")
        formula(draw, (rx, 292), r"p(x) = (2\pi)^{-d/2} e^{-‖x‖^2 / 2}", 24, color(WHITE, a0), anchor="lm")
        label(draw, (rx, 344), "x = 0 处密度严格最大；一维/二维样本挤满中心", 17, color(MUTED, a0), role="sans")

        if step == 1:
            draw.line((rx, 384, 1146, 384), fill=FAINT, width=1)
            label(draw, (rx, 404), "可一到高维：原点附近几乎抽不到任何样本！", 20, color(CORAL, a1), role="sans_bold")
            label(draw, (rx, 438), "为什么？请出第一季的老朋友卡方分布：", 18, color(WHITE, a1), role="sans")
            formula(draw, (rx, 488), r"‖x‖^2 = \sum_{i=1}^d x_i^2 \sim \chi^2_d", 25, color(VIOLET, a1), anchor="lm")
            rich_label(draw, (rx, 534), "期望 = d，方差 = 2d，相对涨落 √(2/d) → 0", 17, color(GOLD, a1), role="sans_bold", anchor="lt")
    else:
        # Step 2 & 3: Left radial density evolution p(r / sqrt(d)), Right derivation -> Glowing Soap Bubble
        box = (112, 274, 608, 514)
        bx0, by0, bx1, by1 = box
        draw_axis_rich(
            draw,
            box,
            x_ticks=[(0.0, "0"), (0.5 / 2.2, "0.5"), (1.0 / 2.2, "1.0"), (1.5 / 2.2, "1.5"), (2.0 / 2.2, "2.0")],
            y_ticks=[(0.0, "0")],
            x_label="归一化半径 r / √d",
            y_label="径向密度 p(r) ∝ r^{d-1} e^{-r²/2}",
        )

        # Normalize peak heights nicely so all 4 curves are readable while d=1000 dominates sharply
        curves_spec = [
            ("2", MUTED, 2.2, 0.30),
            ("10", BLUE, 2.5, 0.48),
            ("100", VIOLET, 2.8, 0.72),
            ("1000", GOLD, 3.6, 0.96),
        ]

        def _paint_radial(d, m, s):
            x_one = bx0 + (bx1 - bx0) * (1.0 / 2.2)
            draw_dashed_line(d, m(x_one, by1), m(x_one, by0 + 10), (*FAINT, 200), width=max(1, int(1.8 * s)), dash=int(7 * s), gap=int(5 * s))
            for key, col_rgb, lw, peak_scale in curves_spec:
                ys = np.asarray(dens[key], dtype=float)
                ym = float(np.max(ys)) or 1.0
                raw = [
                    (bx0 + (bx1 - bx0) * (uv / 2.2), by1 - (by1 - by0) * (yv / ym * peak_scale * a2))
                    for uv, yv in zip(u_grid, ys)
                ]
                pts = [m(px, py) for px, py in raw]
                if key == "1000":
                    d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*GOLD, int(42 * a2)))
                draw_glow_polyline_hi(d, pts, col_rgb, s, width=lw, alpha=int(245 * a2), glow=(key == "1000"))

        aa_overlay(draw, (bx0 - 10, by0 - 12, bx1 + 10, by1 + 12), _paint_radial)
        label(draw, (bx0 + 60, by1 - 88), "d=2", 15, MUTED, role="math_bold")
        label(draw, (bx0 + 150, by1 - 126), "d=10", 15, BLUE, role="math_bold")
        label(draw, (bx0 + 266, by1 - 178), "d=100", 15, VIOLET, role="math_bold")
        rich_label(draw, (bx0 + 266, by0 + 22), "d=1000 针尖紧锁在 √d", 17, GOLD, role="sans_bold", anchor="lm")

        if step == 2:
            rx = 656
            label(draw, (rx, 244), "卡方集中律：一步锁死半径", 20, BLUE, role="sans_bold")
            formula(draw, (rx, 302), r"\mathbb{E}[‖x‖^2] = d, \quad Var(‖x‖^2) = 2d", 22, WHITE, anchor="lm")
            formula(draw, (rx, 368), r"\frac{\text{SD}(‖x‖^2)}{\mathbb{E}[‖x‖^2]} = \sqrt{\frac{2}{d}} \to 0", 24, GOLD, anchor="lm")
            draw.line((rx, 418, 1148, 418), fill=FAINT, width=1)
            formula(draw, (rx, 464), r"‖x‖ \approx \sqrt{d} \pm O(1)", 28, VIOLET, anchor="lm")
            label(draw, (rx, 514), "壳体厚度不随维度长大，始终只是常数级！", 18, MINT, role="sans_bold")
        else:
            # Step 3: Glowing High-Dimensional Gaussian Soap Bubble on right stage
            cx, cy = 868, 360
            R_shell = 110.0
            band = 8.5

            rng_vis = np.random.default_rng(4013)
            angles = rng_vis.uniform(0.0, 2.0 * math.pi, size=140)
            rad_jitter = rng_vis.normal(0.0, 3.2, size=140)

            def _paint_bubble(d, m, s):
                # Outer glowing shell band
                d.ellipse(
                    (*m(cx - R_shell - band, cy - R_shell - band), *m(cx + R_shell + band, cy + R_shell + band)),
                    outline=(*VIOLET, int(65 * a3)),
                    width=max(6, int(band * 2.2 * s)),
                )
                d.ellipse(
                    (*m(cx - R_shell, cy - R_shell), *m(cx + R_shell, cy + R_shell)),
                    outline=(*GOLD, int(235 * a3)),
                    width=max(2, int(2.6 * s)),
                )
                # Samples sitting tightly on the soap-bubble shell
                for ang, rj in zip(angles, rad_jitter):
                    rr = R_shell + rj
                    px = cx + rr * math.cos(ang + t * 0.08)
                    py = cy + rr * math.sin(ang + t * 0.08)
                    d.ellipse((*m(px - 2.3, py - 2.3), *m(px + 2.3, py + 2.3)), fill=(*MINT, int(225 * a3)))
                # Hollow origin cross
                d.line((*m(cx - 7, cy), *m(cx + 7, cy)), fill=(*CORAL, int(230 * a3)), width=max(2, int(2.0 * s)))
                d.line((*m(cx, cy - 7), *m(cx, cy + 7)), fill=(*CORAL, int(230 * a3)), width=max(2, int(2.0 * s)))
                # Radius arrow
                draw_arrow_hi(d, m(cx + 10, cy - 6), m(cx + R_shell - 10, cy - 52), (*GOLD, int(220 * a3)), width=max(2, int(2.0 * s)), head_len=10 * s)

            aa_overlay(draw, (720, 220, 1020, 502), _paint_bubble)
            label(draw, (cx, cy + 22), "原点：密度最高", 16, color(CORAL, a3), role="sans_bold", anchor="mm")
            label(draw, (cx, cy + 42), "却空无一物", 15, color(MUTED, a3), role="sans", anchor="mm")
            label(draw, (cx + 26, cy - 62), "√d = 31.62", 16, color(GOLD, a3), role="math_bold", anchor="mm")
            rich_label(draw, (cx, 504), "d = 1000 实测：95.5% 样本落在 √d ± √2 极薄球壳", 17, color(MINT, a3), role="sans_bold", anchor="mm")
            label(draw, (cx, 532), "高维高斯不是实心球，而是空心肥皂泡", 16, color(WHITE, a3), role="sans", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 4: distance_collapse — 距离坍塌：最近邻和最远邻一样远
# ---------------------------------------------------------------------------


def draw_distance_collapse(draw, step, elapsed, t):
    heading(draw, "距离坍塌：最近邻和最远邻一样远")
    subheading(draw, "当所有点浮在同一层肥皂泡上，高维原始欧氏距离彻底失去分辨力", "第二幕 · 距离困境")

    dc = sim_data()["distance_collapse"]
    records = dc["records"]
    centers = dc["hist_centers"]
    hists = dc["histograms"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.60) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.60)

    # Top derivation banner (clean & spacious)
    if step <= 1:
        rx = 94
        rich_label(draw, (rx, 224), "任意两独立点 x, y ~ N(0, I_d) 的差向量距离：", 18, color(BLUE, a0), role="sans_bold", anchor="lt")
        formula(draw, (rx, 276), r"‖x - y‖^2 = \sum_{i=1}^d (x_i - y_i)^2 \sim 2\chi^2_d \quad \Rightarrow \quad ‖x - y‖ \approx \sqrt{2d}", 23, color(WHITE, a0), anchor="lm")

        if step == 1:
            draw.line((rx, 322, 578, 322), fill=FAINT, width=1)
            label(draw, (rx, 342), "1999 Beyer / 2001 Aggarwal 距离对比度定律", 19, color(GOLD, a1), role="sans_bold")
            formula(draw, (rx, 404), r"\frac{D_{\max} - D_{\min}}{D_{\min}} \to 0 \quad\quad (d \to \infty)", 25, color(CORAL, a1), anchor="lm")
            label(draw, (rx, 466), "不管谁是最近邻、谁是最远邻，", 18, color(WHITE, a1), role="sans")
            label(draw, (rx, 496), "它们与你的距离都挤在同一条 √(2d) 窄带里。", 18, color(MUTED, a1), role="sans")

    if step >= 1:
        # Right chart: D_max / D_min collapse curve across log(d)
        box = (646, 266, 1094, 476)
        bx0, by0, bx1, by1 = box
        log_min, log_max = math.log10(2.0), math.log10(3000.0)
        y_log_max = math.log10(100.0)  # plot log10(ratio) from 1x to 100x cleanly

        def _xmap(dv):
            return bx0 + (bx1 - bx0) * ((math.log10(dv) - log_min) / (log_max - log_min))

        def _ymap(rv):
            return by1 - (by1 - by0) * (math.log10(max(1.0, rv)) / y_log_max)

        draw_axis_rich(
            draw,
            box,
            x_ticks=[
                (0.0, "2"),
                ((math.log10(10) - log_min) / (log_max - log_min), "10"),
                ((math.log10(100) - log_min) / (log_max - log_min), "100"),
                ((math.log10(1000) - log_min) / (log_max - log_min), "1000"),
                (1.0, "3000"),
            ],
            y_ticks=[(0.0, "1×"), (0.5, "10×"), (1.0, "100×")],
            x_label="空间维度 d（对数刻度）",
            y_label="平均最远/最近比 D_{max} / D_{min}",
        )

        prog_c = a1 if step == 1 else 1.0

        def _paint_collapse(d, m, s):
            n_show = max(2, int(len(records) * prog_c))
            raw = [(_xmap(r["d"]), _ymap(r["mean_ratio_max_min"])) for r in records[:n_show]]
            pts = [m(px, py) for px, py in raw]
            draw_dashed_line(d, m(bx0, by1 - 2), m(bx1, by1 - 2), (*CORAL, 175), width=max(1, int(1.6 * s)), dash=int(8 * s), gap=int(5 * s))
            draw_glow_polyline_hi(d, pts, CORAL, s, width=3.4, alpha=245, glow=True)
            for r in records[:n_show]:
                px, py = _xmap(r["d"]), _ymap(r["mean_ratio_max_min"])
                col_pt = GOLD if r["d"] == 2 else CORAL
                d.ellipse((*m(px - 5.2, py - 5.2), *m(px + 5.2, py + 5.2)), fill=(*col_pt, 255))

        aa_overlay(draw, (bx0 - 12, by0 - 12, bx1 + 12, by1 + 12), _paint_collapse)
        label(draw, (_xmap(2) + 12, _ymap(77.32) - 4), "d=2: 77.3×", 16, GOLD, role="sans_bold")
        if prog_c > 0.45:
            label(draw, (_xmap(10) + 12, _ymap(3.59) - 24), "d=10: 3.59×", 15, WHITE, role="sans_bold")
        if prog_c > 0.78:
            label(draw, (_xmap(1000) - 6, _ymap(1.12) - 48), "d=1000: 1.12×", 15, CORAL, role="sans_bold", anchor="rm")
            label(draw, (_xmap(3000) - 4, _ymap(1.07) - 22), "d=3000: 1.07×", 16, CORAL, role="sans_bold", anchor="rm")

    if step == 2:
        # Left chart: Pairwise normalized distance histograms (d=2 vs d=30 vs d=1000)
        box_l = (112, 266, 580, 476)
        lx0, ly0, lx1, ly1 = box_l
        draw_axis_rich(
            draw,
            box_l,
            x_ticks=[(0.0, "0.2"), (0.444, "1.0"), (1.0, "2.0")],
            y_ticks=[(0.0, "0")],
            x_label="归一化成对距离 D / √(2d)",
            y_label="成对距离分布密度（N=400 实测）",
        )

        hist_specs = [("2", MUTED, 2.2, 0.28), ("30", VIOLET, 2.6, 0.56), ("1000", CORAL, 3.6, 0.94)]

        def _paint_hists(d, m, s):
            x_one = lx0 + (lx1 - lx0) * ((1.0 - 0.2) / 1.8)
            draw_dashed_line(d, m(x_one, ly1), m(x_one, ly0 + 10), (*FAINT, 190), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))
            for key, col_rgb, lw, pk in hist_specs:
                vals = np.asarray(hists[key], dtype=float)
                vm = float(np.max(vals)) or 1.0
                raw = [
                    (lx0 + (lx1 - lx0) * ((cv - 0.2) / 1.8), ly1 - (ly1 - ly0) * (vv / vm * pk * a2))
                    for cv, vv in zip(centers, vals)
                ]
                pts = [m(px, py) for px, py in raw]
                if key == "1000":
                    d.polygon(pts + [m(raw[-1][0], ly1), m(raw[0][0], ly1)], fill=(*CORAL, int(44 * a2)))
                draw_glow_polyline_hi(d, pts, col_rgb, s, width=lw, alpha=int(245 * a2), glow=(key == "1000"))

        aa_overlay(draw, (lx0 - 10, ly0 - 12, lx1 + 10, ly1 + 12), _paint_hists)
        label(draw, (lx0 + 62, ly1 - 92), "d=2 宽坦", 15, MUTED, role="sans_bold")
        label(draw, (lx0 + 258, ly1 - 120), "d=30 收窄", 15, VIOLET, role="sans_bold")
        label(draw, (lx0 + 240, ly0 + 18), "d=1000 挤成针尖", 17, CORAL, role="sans_bold")
        label(draw, (592, 562), "结论：最近邻与最远邻差不足 7% → 原始欧氏距离全面失明", 17, CORAL, role="sans_bold", anchor="mm")
    elif step == 0:
        # Step 0 visual: 2 points on a soap bubble chord approx sqrt(2d)
        cx, cy, R = 884, 412, 108

        def _paint_chord(d, m, s):
            d.ellipse((*m(cx - R, cy - R), *m(cx + R, cy + R)), outline=(*VIOLET, int(195 * a0)), width=max(2, int(2.6 * s)))
            p1 = (cx + R * math.cos(-0.4), cy + R * math.sin(-0.4))
            p2 = (cx + R * math.cos(1.17), cy + R * math.sin(1.17))
            d.line((*m(cx, cy), *m(*p1)), fill=(*BLUE, int(190 * a0)), width=max(2, int(2.0 * s)))
            d.line((*m(cx, cy), *m(*p2)), fill=(*BLUE, int(190 * a0)), width=max(2, int(2.0 * s)))
            d.line((*m(*p1), *m(*p2)), fill=(*CORAL, int(245 * a0)), width=max(3, int(3.0 * s)))
            for px, py in (p1, p2):
                d.ellipse((*m(px - 6, py - 6), *m(px + 6, py + 6)), fill=(*GOLD, int(255 * a0)))
            d.ellipse((*m(cx - 4, cy - 4), *m(cx + 4, cy + 4)), fill=(*WHITE, int(230 * a0)))

        aa_overlay(draw, (754, 286, 1018, 542), _paint_chord)
        label(draw, (cx + 114, cy - 50), "x", 20, color(GOLD, a0), role="math_bold")
        label(draw, (cx + 50, cy + 106), "y", 20, color(GOLD, a0), role="math_bold")
        label(draw, (cx + 92, cy + 40), "≈ √(2d)", 20, color(CORAL, a0), role="math_bold")
        label(draw, (cx, 548), "高维肥皂泡上任意两点距离近乎恒定", 17, color(MUTED, a0), role="sans", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: almost_orthogonal — 维度奇迹：随机向量几乎两两正交
# ---------------------------------------------------------------------------


def draw_almost_orthogonal(draw, step, elapsed, t):
    heading(draw, "维度奇迹：随机向量几乎两两正交")
    subheading(draw, "为什么现代大模型偏偏把语义放进 4096 维？答案藏在夹角集中律里", "第二幕 · 维度奇迹")

    ao = sim_data()["almost_orthogonal"]
    angles = ao["angle_grid"]
    pdfs = ao["angle_pdfs"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.60)

    if step <= 1:
        # Left: 3D axes vs high-D starburst of almost-orthogonal rays
        cx, cy = 286, 392

        def _paint_axes(d, m, s):
            if step == 0:
                # 3D orthogonal triad on left + glowing starburst hint
                R = 104
                for ang, col_rgb in ((-math.pi / 2, BLUE), (0.35, MINT), (2.75, GOLD)):
                    p1 = (cx + R * math.cos(ang), cy + R * math.sin(ang))
                    draw_arrow_hi(d, m(cx, cy), m(*p1), (*col_rgb, int(235 * a0)), width=max(2, int(2.8 * s)), head_len=12 * s)
                # Subtle extra starburst rays hinting 4096D
                for k in range(18):
                    ang = k * (2 * math.pi / 18) + t * 0.14
                    rr = 128 + 14 * math.sin(k * 1.7)
                    p1 = (cx + rr * math.cos(ang), cy + rr * math.sin(ang))
                    d.line((*m(cx, cy), *m(*p1)), fill=(*VIOLET, int(65 * a0)), width=max(1, int(1.5 * s)))
            else:
                # Unit circle showing fixed u = (1, 0, ..., 0) and random v projecting to v_1 = cos(theta)
                R = 114
                d.ellipse((*m(cx - R, cy - R), *m(cx + R, cy + R)), outline=(*FAINT, 210), width=max(2, int(2.0 * s)))
                # u along +x
                draw_arrow_hi(d, m(cx, cy), m(cx + R, cy), (*BLUE, 245), width=max(3, int(3.0 * s)), head_len=12 * s)
                # v oscillating gently around 90 deg
                th = math.radians(90.0 - 16.0 * math.cos(t * 1.4))
                vx, vy = cx + R * math.cos(th), cy - R * math.sin(th)
                draw_arrow_hi(d, m(cx, cy), m(vx, vy), (*GOLD, 245), width=max(3, int(3.0 * s)), head_len=12 * s)
                # Projection drop to x-axis
                draw_dashed_line(d, m(vx, vy), m(vx, cy), (*MINT, 220), width=max(2, int(1.8 * s)), dash=int(6 * s), gap=int(5 * s))
                d.line((*m(cx, cy), *m(vx, cy)), fill=(*MINT, 250), width=max(3, int(3.4 * s)))

        aa_overlay(draw, (112, 232, 466, 548), _paint_axes)
        if step == 0:
            label(draw, (cx, 548), "三维仅有 3 条正交轴 · 高维却藏着无尽空间", 17, color(MUTED, a0), role="sans", anchor="mm")
        else:
            label(draw, (cx + 124, cy), "u = (1, 0, …, 0)", 16, BLUE, role="math_bold", anchor="lm")
            label(draw, (cx + 34, cy - 122), "v", 20, GOLD, role="math_bold", anchor="mm")
            label(draw, (cx + 16, cy + 20), "v₁ = cos θ", 16, MINT, role="math_bold", anchor="lm")

        # Right: inversion question -> zero-skip variance proof
        rx = 548
        label(draw, (rx, 232), "剧情大反转：现代大模型为何拥抱 4096 维？", 21, color(MINT, a0), role="sans_bold")
        draw.line((rx, 268, 1146, 268), fill=FAINT, width=1)
        if step == 0:
            label(draw, (rx, 294), "三维里，空间逼仄，方向一多就彼此撞车。", 19, color(WHITE, a0), role="sans")
            label(draw, (rx, 330), "可到了高维，球面上随机抓两条单位向量：", 19, color(WHITE, a0), role="sans")
            label(draw, (rx, 376), "它们几乎天生就是 90° 互相垂直的！", 23, color(GOLD, a0), role="sans_bold")
            label(draw, (rx, 434), "灾难与奇迹，源自同一条测度集中律。", 18, color(MUTED, a0), role="sans")
        else:
            label(draw, (rx, 286), "旋转对称固定 u = (1, 0, …, 0)，内积即首分量：", 18, color(WHITE, a1), role="sans")
            formula(draw, (rx, 338), r"\cos\theta = u^T v = v_1, \quad\quad \sum_{i=1}^d v_i^2 = 1", 23, color(WHITE, a1), anchor="lm")
            label(draw, (rx, 386), "由 d 个坐标完全对称，立刻得到：", 18, color(MUTED, a1), role="sans")
            formula(draw, (rx, 442), r"\mathbb{E}[\cos\theta] = 0, \quad\quad Var(\cos\theta) = \frac{1}{d}", 25, color(GOLD, a1), anchor="lm")
            formula(draw, (rx, 506), r"\text{SD}(\cos\theta) = \frac{1}{\sqrt{d}} \;\to\; 0.0156 \;(0.89°)", 23, color(MINT, a1), anchor="lm")
    else:
        # Step 2 & 3: Left exact angle pdf evolution (d=3 -> 30 -> 300 -> 4096), Right empirical 4096D -> exponential capacity
        box = (108, 264, 608, 504)
        bx0, by0, bx1, by1 = box
        draw_axis_rich(
            draw,
            box,
            x_ticks=[(0.0, "0°"), (0.25, "45°"), (0.5, "90°"), (0.75, "135°"), (1.0, "180°")],
            y_ticks=[(0.0, "0")],
            x_label="随机单位向量夹角 θ",
            y_label="角度分布密度 p(θ) ∝ sin^{d-2} θ",
        )

        ang_specs = [
            ("3", MUTED, 2.2, 0.22),
            ("30", BLUE, 2.5, 0.44),
            ("300", VIOLET, 2.8, 0.70),
            ("4096", GOLD, 3.6, 0.96),
        ]

        def _paint_angle_pdfs(d, m, s):
            x90 = bx0 + (bx1 - bx0) * 0.5
            draw_dashed_line(d, m(x90, by1), m(x90, by0 + 8), (*FAINT, 195), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))
            for key, col_rgb, lw, pk in ang_specs:
                vals = np.asarray(pdfs[key], dtype=float)
                vm = float(np.max(vals)) or 1.0
                raw = [
                    (bx0 + (bx1 - bx0) * (ag / 180.0), by1 - (by1 - by0) * (vv / vm * pk * a2))
                    for ag, vv in zip(angles, vals)
                ]
                pts = [m(px, py) for px, py in raw]
                if key == "4096":
                    d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*GOLD, int(44 * a2)))
                draw_glow_polyline_hi(d, pts, col_rgb, s, width=lw, alpha=int(245 * a2), glow=(key == "4096"))

        aa_overlay(draw, (bx0 - 10, by0 - 12, bx1 + 10, by1 + 12), _paint_angle_pdfs)
        label(draw, (bx0 + 38, by1 - 86), "d=3 (SD 39.1°)", 14, MUTED, role="sans_bold")
        label(draw, (bx0 + 132, by1 - 118), "d=30 (10.7°)", 14, BLUE, role="sans_bold")
        label(draw, (bx0 + 286, by1 - 158), "d=300 (3.31°)", 14, VIOLET, role="sans_bold")
        label(draw, (bx0 + 280, by0 + 14), "d=4096 (0.89°!)", 16, GOLD, role="sans_bold")

        rx = 656
        if step == 2:
            label(draw, (rx, 240), "4096 维随机抽样硬核实测", 20, MINT, role="sans_bold")
            draw.line((rx, 274, 1146, 274), fill=FAINT, width=1)
            label(draw, (rx, 298), "随机抽取 2,000 条单位向量", 19, WHITE, role="sans_bold")
            label(draw, (rx, 330), "共计 1,999,000 对两两夹角：", 18, MUTED, role="sans")
            label(draw, (rx, 378), "最大 |cos θ| = 0.0827", 25, GOLD, role="math_bold")
            label(draw, (rx, 422), "最歪一对仅偏离直角 4.75°！", 21, MINT, role="sans_bold")
            label(draw, (rx, 474), "几乎每一对随机方向，都自动互不打扰。", 18, WHITE, role="sans")
        else:
            label(draw, (rx, 232), "指数级容量的数学引擎", 20, color(GOLD, a3), role="sans_bold")
            formula(draw, (rx, 286), r"P(|\cos\theta| \ge \varepsilon) \le 2 e^{-d\varepsilon^2 / 2}", 23, color(WHITE, a3), anchor="lm")
            formula(draw, (rx, 344), r"\text{联合界} \Rightarrow M \ge \exp(c\,\varepsilon^2 d)", 24, color(MINT, a3), anchor="lm")
            draw.line((rx, 386, 1146, 386), fill=FAINT, width=1)
            label(draw, (rx, 404), "严格 90° 正交上限：", 17, color(MUTED, a3), role="sans")
            label(draw, (rx + 200, 404), "仅 d = 4,096 条", 19, color(CORAL, a3), role="sans_bold")
            label(draw, (rx, 440), "允许 ±10° 几乎正交：", 17, color(MUTED, a3), role="sans")
            rich_label(draw, (rx + 200, 440), "> 10^{13} 条方向", 19, color(BLUE, a3), role="sans_bold", anchor="lt")
            label(draw, (rx, 476), "允许 ±30° 几乎正交：", 17, color(MUTED, a3), role="sans")
            rich_label(draw, (rx + 200, 476), "> 10^{111} 条（超宇宙原子数！）", 19, color(GOLD, a3), role="sans_bold", anchor="lt")
            label(draw, (rx, 514), "放宽一点点夹角容差，容量按维度指数爆发", 16, color(MINT, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 6: jl_lemma_statement — 1984 JL 引理：与原维度无关的奇迹
# ---------------------------------------------------------------------------


def draw_jl_lemma_statement(draw, step, elapsed, t):
    heading(draw, "1984 JL 引理：与原维度无关的奇迹")
    subheading(draw, "无需看数据分布，乘一个纯随机高斯矩阵即可保距降维", "第二幕 · 随机投影")

    jl = sim_data()["jl_experiment"]
    bounds = jl["jl_bound_eps20"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.60)

    if step <= 1:
        # Left visual: High-D cloud -> Random Matrix R -> Low-D cloud preserving pairwise distances
        def _paint_proj(d, m, s):
            # Left high-D cloud (20,000D)
            rng_p = np.random.default_rng(4016)
            pts_hi = [(186 + rng_p.normal(0, 48), 384 + rng_p.normal(0, 62)) for _ in range(28)]
            pts_lo = [(492 + (px - 186) * 0.72, 384 + (py - 384) * 0.72) for px, py in pts_hi]
            # Highlight pair distance in both clouds
            i_a, i_b = 3, 17
            d.line((*m(*pts_hi[i_a]), *m(*pts_hi[i_b])), fill=(*GOLD, int(235 * a0)), width=max(2, int(2.6 * s)))
            for idx, (px, py) in enumerate(pts_hi):
                col_pt = GOLD if idx in (i_a, i_b) else BLUE
                rr = 5.5 if idx in (i_a, i_b) else 3.2
                d.ellipse((*m(px - rr, py - rr), *m(px + rr, py + rr)), fill=(*col_pt, int(235 * a0)))

            # Random matrix R projection arrow
            draw_arrow_hi(d, m(274, 384), m(404, 384), (*MINT, int(240 * a0)), width=max(3, int(3.0 * s)), head_len=13 * s)

            # Projected low-D cloud
            d.line((*m(*pts_lo[i_a]), *m(*pts_lo[i_b])), fill=(*MINT, int(245 * a0)), width=max(2, int(2.6 * s)))
            for idx, (px, py) in enumerate(pts_lo):
                col_pt = GOLD if idx in (i_a, i_b) else MINT
                rr = 5.5 if idx in (i_a, i_b) else 3.2
                d.ellipse((*m(px - rr, py - rr), *m(px + rr, py + rr)), fill=(*col_pt, int(240 * a0)))

        aa_overlay(draw, (94, 260, 586, 514), _paint_proj)
        rich_label(draw, (186, 252), "原始高维空间 ℝ^d", 18, color(BLUE, a0), role="sans_bold", anchor="mm")
        label(draw, (186, 516), "d = 20,000 甚至 1,000,000", 15, color(MUTED, a0), role="sans", anchor="mm")
        label(draw, (338, 354), "随机矩阵 R", 17, color(MINT, a0), role="sans_bold", anchor="mm")
        rich_label(draw, (338, 412), "R ∈ ℝ^{k×d}", 15, color(WHITE, a0), role="sans", anchor="mm")
        rich_label(draw, (492, 252), "低维投影 ℝ^k", 18, color(MINT, a0), role="sans_bold", anchor="mm")
        label(draw, (492, 516), "任意两点距离几乎不变", 15, color(GOLD, a0), role="sans_bold", anchor="mm")

        # Right panel: question -> 1984 JL theorem
        rx = 620
        if step == 0:
            label(draw, (rx, 250), "数据科学的核心拷问：", 20, color(GOLD, a0), role="sans_bold")
            label(draw, (rx, 294), "面对两万维甚至百万维的 N 个数据点，", 19, color(WHITE, a0), role="sans")
            label(draw, (rx, 328), "能否把维度狠狠压扁，同时保住全部点对距离？", 19, color(WHITE, a0), role="sans")
            draw.line((rx, 378, 1146, 378), fill=FAINT, width=1)
            label(draw, (rx, 404), "直觉会说：必须先辛苦分析数据结构再降维……", 18, color(MUTED, a0), role="sans")
            label(draw, (rx, 440), "但高维几何给出了一个近乎魔法的答案！", 20, color(MINT, a0), role="sans_bold")
        else:
            draw_year_badge(
                draw,
                cx=748,
                cy=276,
                year="1984",
                title="Johnson & Lindenstrauss",
                subtitle="",
                accent=GOLD,
                alpha=a1,
                width=248,
            )
            label(draw, (894, 256), "随机投影保距定理", 20, color(GOLD, a1), role="sans_bold")
            label(draw, (894, 286), "Contemp. Math. 26", 15, color(MUTED, a1), role="math")
            formula(
                draw,
                (rx, 372),
                r"(1-\varepsilon)‖x_i-x_j‖^2 \le ‖Rx_i-Rx_j‖^2 \le (1+\varepsilon)‖x_i-x_j‖^2",
                19,
                color(WHITE, a1),
                anchor="lm",
            )
            formula(draw, (rx, 444), r"\text{只需目标维度 } k = O\left(\frac{\ln N}{\varepsilon^2}\right)", 25, color(MINT, a1), anchor="lm")
            rich_label(draw, (rx, 502), "纯随机高斯矩阵 R_{ij} ~ N(0, 1/k)，不看数据直接盲投！", 17, color(BLUE, a1), role="sans_bold", anchor="lt")
    else:
        # Step 2: Highlight independence of original dimension d + log(N) growth chart
        rx = 94
        label(draw, (rx, 240), "盯着这个公式看三秒：", 20, GOLD, role="sans_bold")
        formula(draw, (rx, 316), r"k = O\left(\frac{\ln N}{\varepsilon^2}\right)", 36, MINT, anchor="lm")

        # Minimalist accent bar (no heavy boxed card, pure 3B1B dark stage)
        draw.line((94, 386, 94, 464), fill=CORAL, width=4)
        label(draw, (114, 396), "公式里根本没有原始维度 d ！", 23, CORAL, role="sans_bold")
        label(draw, (114, 434), "d = 20,000 或 1,000,000，所需 k 完全相同", 17, WHITE, role="sans")
        label(draw, (rx, 500), "只取决于样本数 N 的自然对数与容差 ε：", 18, MUTED, role="sans")
        label(draw, (rx, 530), "N 翻 10 倍，目标维度 k 只增加一个常数！", 18, BLUE, role="sans_bold")

        # Right chart: JL theoretical k vs log10(N) at eps = 0.20
        box = (624, 266, 1094, 486)
        bx0, by0, bx1, by1 = box
        draw_axis_rich(
            draw,
            box,
            x_ticks=[(0.0, "100"), (0.2, "1K"), (0.4, "10K"), (0.6, "100K"), (0.8, "1M"), (1.0, "10M")],
            y_ticks=[(0.0, "0"), (0.5, "2000"), (1.0, "4000")],
            x_label="样本量 N（对数刻度）",
            y_label="理论保距维度 k（ε = 0.20）",
        )

        def _paint_jl_log(d, m, s):
            n_show = max(2, int(len(bounds) * a2))
            raw = []
            for row in bounds[:n_show]:
                lx = (math.log10(row["N"]) - 2.0) / 5.0
                ky = row["k_theory"] / 4000.0
                raw.append((bx0 + (bx1 - bx0) * lx, by1 - (by1 - by0) * ky))
            pts = [m(px, py) for px, py in raw]
            draw_glow_polyline_hi(d, pts, MINT, s, width=3.4, alpha=245, glow=True)
            for (px, py) in raw:
                d.ellipse((*m(px - 5.5, py - 5.5), *m(px + 5.5, py + 5.5)), fill=(*GOLD, 255))

        aa_overlay(draw, (bx0 - 12, by0 - 12, bx1 + 12, by1 + 12), _paint_jl_log)
        label(draw, (bx0 + 18, by1 - 24), "N=100 → k=1,063", 15, BLUE, role="sans_bold")
        if a2 > 0.75:
            # Place top-left and bottom-right in open negative space, >= 28px clear of green line & dots!
            label(draw, (bx0 + 24, by0 + 18), "N = 10M 时仅需 k = 3,721", 16, MINT, role="sans_bold")
            label(draw, (bx1 - 10, by1 - 54), "与原始维度 d = 1M 完全无关", 15, GOLD, role="sans_bold", anchor="rm")


# ---------------------------------------------------------------------------
# Scene 7: jl_lemma_proof — 零跳步证明 JL 引理：卡方尾界与联合界
# ---------------------------------------------------------------------------


def draw_jl_lemma_proof(draw, step, elapsed, t):
    heading(draw, "零跳步证明 JL 引理：三步封盘")
    subheading(draw, "旋转不变性消去 d → 卡方切尔诺夫界 → Union Bound 收尾（Dasgupta–Gupta 2003）", "第二幕 · 严密证明")

    jl = sim_data()["jl_experiment"]
    rcenters = jl["ratio_centers"]
    projs = jl["projections"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.65)

    # Left stage: 3-step progressive zero-skip derivation
    lx = 88
    label(draw, (lx, 214), "第 1 步 · 旋转不变性：原维度 d 瞬间消失", 18, color(BLUE, a0), role="sans_bold")
    formula(draw, (lx, 266), r"z = \frac{x_i - x_j}{‖x_i - x_j‖},\quad y_m = r_m^T z \sim N\left(0, \frac{‖z‖^2}{k}\right) = N\left(0, \frac{1}{k}\right)", 18, color(WHITE, a0), anchor="lm")

    if step >= 1:
        draw.line((lx, 310, 622, 310), fill=FAINT, width=1)
        label(draw, (lx, 322), "第 2 步 · 卡方分布 + 切尔诺夫指数尾界", 18, color(VIOLET, a1), role="sans_bold")
        formula(draw, (lx, 362), r"k‖Rz‖^2 = \sum_{m=1}^k (\sqrt{k}\,y_m)^2 \sim \chi^2_k", 19, color(WHITE, a1), anchor="lm")
        formula(draw, (lx, 412), r"P(\,|\,‖Rz‖^2 - 1\,| > \varepsilon) \le 2\exp\left(-k\left(\frac{\varepsilon^2}{4}-\frac{\varepsilon^3}{6}\right)\right)", 18, color(GOLD, a1), anchor="lm")

    if step >= 2:
        draw.line((lx, 456, 622, 456), fill=FAINT, width=1)
        label(draw, (lx, 468), "第 3 步 · 联合界封盘（呼应 S1E02）", 18, color(MINT, a2), role="sans_bold")
        formula(draw, (lx, 526), r"\frac{N(N-1)}{2}\cdot 2e^{-k(\varepsilon^2/4-\varepsilon^3/6)} < 1 \;\Rightarrow\; k > \frac{8\,\ln N}{\varepsilon^2 - \frac{2}{3}\varepsilon^3}", 18, color(MINT, a2), anchor="lm")
        label(draw, (lx, 578), "全程零跳步证毕：原始维度 d 从头到尾未出场！", 16, color(GOLD, a2), role="sans_bold")

    # Right stage: visual companion for steps 0..2, then empirical 20,000D -> k={50, 200, 800} histogram on step 3
    if step <= 2:
        box = (660, 266, 1094, 486)
        bx0, by0, bx1, by1 = box
        if step == 0:
            # Show inner product sum of d independent Gaussians collapsing to single N(0, 1/k)
            def _paint_rot(d, m, s):
                # Vector r_m bar and z bar
                d.rounded_rectangle((*m(672, 286), *m(936, 336)), radius=int(8 * s), fill=(*BLUE, 28), outline=(*BLUE, 220), width=max(2, int(2.2 * s)))
                d.rounded_rectangle((*m(672, 354), *m(936, 404)), radius=int(8 * s), fill=(*MINT, 28), outline=(*MINT, 220), width=max(2, int(2.2 * s)))
                draw_arrow_hi(d, m(948, 345), m(1002, 345), (*GOLD, 240), width=max(2, int(2.6 * s)), head_len=11 * s)
                d.ellipse((*m(1012, 302), *m(1100, 392)), fill=(*VIOLET, 40), outline=(*GOLD, 245), width=max(2, int(2.8 * s)))

            aa_overlay(draw, (660, 272, 1114, 424), _paint_rot)
            rich_label(draw, (804, 311), "r_m ∈ ℝ^d ~ N(0, I_d / k)", 16, BLUE, role="sans_bold", anchor="mm")
            rich_label(draw, (804, 379), "单位向量 z ∈ ℝ^d (‖z‖ = 1)", 16, MINT, role="sans_bold", anchor="mm")
            rich_label(draw, (1056, 347), "y_m", 22, GOLD, role="sans_bold", anchor="mm")
            rich_label(draw, (888, 444), "方差 = (1/k) Σ z_j^2 = 1/k", 20, GOLD, role="sans_bold", anchor="mm")
            label(draw, (888, 480), "高斯分布的旋转不变性把 d 直接抹平！", 17, WHITE, role="sans", anchor="mm")
        else:
            # Chi-square / k concentration curve with red tail outside [1-eps, 1+eps]
            draw_axis_rich(
                draw,
                box,
                x_ticks=[(0.18, "1-ε"), (0.50, "1.0"), (0.82, "1+ε")],
                y_ticks=[(0.0, "0")],
                x_label="投影长度平方 ‖Rz‖^2",
                y_label="χ^2_k / k 分布密度",
            )
            prog_chi = a1 if step == 1 else 1.0

            def _paint_chi_tail(d, m, s):
                xs = np.linspace(0.45, 1.55, 180)
                k_vis = 60.0 if step == 1 else 140.0
                ys = np.exp(-0.5 * k_vis * ((xs - 1.0) ** 2) * 0.55)
                raw = [
                    (bx0 + (bx1 - bx0) * ((xv - 0.45) / 1.10), by1 - (by1 - by0) * (yv * 0.88 * prog_chi))
                    for xv, yv in zip(xs, ys)
                ]
                pts = [m(px, py) for px, py in raw]
                # Red failure tails outside [0.65, 1.35] (mapped to 1-eps, 1+eps)
                left_tail = [m(px, py) for (px, py), xv in zip(raw, xs) if xv <= 0.65]
                right_tail = [m(px, py) for (px, py), xv in zip(raw, xs) if xv >= 1.35]
                if len(left_tail) >= 2:
                    x_cut = bx0 + (bx1 - bx0) * ((0.65 - 0.45) / 1.10)
                    d.polygon(left_tail + [m(x_cut, by1), m(bx0, by1)], fill=(*CORAL, 110))
                if len(right_tail) >= 2:
                    x_cut = bx0 + (bx1 - bx0) * ((1.35 - 0.45) / 1.10)
                    d.polygon(right_tail + [m(bx1, by1), m(x_cut, by1)], fill=(*CORAL, 110))
                # Safe green center band
                xl = bx0 + (bx1 - bx0) * ((0.65 - 0.45) / 1.10)
                xr = bx0 + (bx1 - bx0) * ((1.35 - 0.45) / 1.10)
                d.rectangle((*m(xl, by0 + 8), *m(xr, by1)), fill=(*MINT, 20))
                draw_dashed_line(d, m(xl, by1), m(xl, by0 + 8), (*MINT, 190), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))
                draw_dashed_line(d, m(xr, by1), m(xr, by0 + 8), (*MINT, 190), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))
                draw_glow_polyline_hi(d, pts, VIOLET if step == 1 else MINT, s, width=3.2, alpha=245, glow=True)

            aa_overlay(draw, (bx0 - 10, by0 - 10, bx1 + 10, by1 + 10), _paint_chi_tail)
            if step == 1:
                label(draw, (908, by0 + 18), "单对点双尾失守率按 k 指数暴跌", 16, GOLD, role="sans_bold", anchor="mm")
            else:
                label(draw, (908, by0 + 18), "全部 N(N-1)/2 对点同时锁进安全带！", 16, MINT, role="sans_bold", anchor="mm")
    else:
        # Step 3: Real 20,000D -> k = {50, 200, 800} empirical distance ratio histograms
        box = (660, 264, 1094, 486)
        bx0, by0, bx1, by1 = box
        draw_axis_rich(
            draw,
            box,
            x_ticks=[(0.0, "0.65"), (0.357, "0.90"), (0.50, "1.00"), (0.643, "1.10"), (1.0, "1.35")],
            y_ticks=[(0.0, "0")],
            x_label="投影后距离比 ‖Rx_i−Rx_j‖ / ‖x_i−x_j‖",
            y_label="20,000D 盲投实测（44,850 对）",
        )

        proj_specs = [("50", CORAL, 2.4, 0.36), ("200", BLUE, 2.8, 0.62), ("800", MINT, 3.6, 0.95)]

        def _paint_jl_emp(d, m, s):
            # +-10% mint safe band
            x90 = bx0 + (bx1 - bx0) * ((0.90 - 0.65) / 0.70)
            x110 = bx0 + (bx1 - bx0) * ((1.10 - 0.65) / 0.70)
            d.rectangle((*m(x90, by0 + 8), *m(x110, by1)), fill=(*MINT, int(30 * a3)))
            draw_dashed_line(d, m(x90, by1), m(x90, by0 + 8), (*MINT, 195), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))
            draw_dashed_line(d, m(x110, by1), m(x110, by0 + 8), (*MINT, 195), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))
            for key, col_rgb, lw, pk in proj_specs:
                vals = np.asarray(projs[key]["hist"], dtype=float)
                vm = float(np.max(vals)) or 1.0
                raw = [
                    (bx0 + (bx1 - bx0) * ((cv - 0.65) / 0.70), by1 - (by1 - by0) * (vv / vm * pk * a3))
                    for cv, vv in zip(rcenters, vals)
                ]
                pts = [m(px, py) for px, py in raw]
                if key == "800":
                    d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*MINT, int(44 * a3)))
                draw_glow_polyline_hi(d, pts, col_rgb, s, width=lw, alpha=int(245 * a3), glow=(key == "800"))

        aa_overlay(draw, (bx0 - 10, by0 - 10, bx1 + 10, by1 + 10), _paint_jl_emp)
        label(draw, (bx0 + 8, by0 + 14), "k=50: 87.4%", 14, CORAL, role="sans_bold")
        label(draw, (bx0 + 8, by0 + 36), "k=200: 99.8%", 14, BLUE, role="sans_bold")
        label(draw, (bx0 + 8, by0 + 58), "(误差 ≤ 15%)", 13, MUTED, role="sans")
        label(draw, (bx1 - 4, by0 + 14), "k=800: 100%", 15, MINT, role="sans_bold", anchor="rm")
        label(draw, (bx1 - 4, by0 + 36), "(全锁 ≤ 10%!)", 13, GOLD, role="sans_bold", anchor="rm")
