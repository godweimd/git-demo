"""Act 1 & Act 2 visual scenes (scenes 1–6) for S5E06: ANOVA & Multiple Comparisons."""

import math

import numpy as np

from cinekit.easing import clamp, smoothstep

from .sim_check import f_pdf
from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    CTRL_COLOR,
    FAINT,
    GOLD,
    HIGH_COLOR,
    LOW_COLOR,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_ci_bar_hi,
    draw_dashed_line,
    draw_dot_hi,
    draw_filled_curve_hi,
    draw_glow_polyline_hi,
    fisher_portrait,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: fisher_three_groups_hook (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_fisher_three_groups_hook(draw, step, elapsed, t):
    heading(draw, "总体 F 显著后，谁和谁不同？", size=44)
    subheading(draw, "数理统计专题《从样本到结论》第 6 集 · 第 10 章 方差分析", right_text="§10.1–10.3")

    # Left: Fisher archival portrait + Rothamsted 3x3 wheat block plot
    a_fish = progress(elapsed, 0.55) if step == 0 else 1.0
    paste_portrait(
        draw,
        fisher_portrait(166, 198),
        cx=180,
        cy=332,
        alpha=a_fish,
        ring_color=GOLD,
        ring_alpha=175,
    )
    label(draw, (180, 448), "R. A. Fisher (1890–1962)", 17, color(WHITE, a_fish), role="sans_bold", anchor="mm")
    label(draw, (180, 474), "1919 洛桑实验站 · 方差分析", 15, color(MUTED, a_fish), anchor="mm")

    if step >= 1:
        a_grid = progress(elapsed, 0.55) if step == 1 else 1.0
        gx0, gy0 = 310, 240
        cw, ch, gap = 64, 52, 10
        # 3x3 randomized Latin-square block schematic
        layout = [
            (0, 1, 2),
            (2, 0, 1),
            (1, 2, 0),
        ]
        cols = (CTRL_COLOR, LOW_COLOR, HIGH_COLOR)
        names = ("A", "B", "C")

        def _paint_blocks(d, m, s):
            for r in range(3):
                for c in range(3):
                    idx = layout[r][c]
                    col = cols[idx]
                    x0 = gx0 + c * (cw + gap)
                    y0 = gy0 + r * (ch + gap)
                    pulse = 0.88 + 0.12 * math.sin(t * 2.1 + r * 0.9 + c * 1.1)
                    p0, p1 = m(x0, y0), m(x0 + cw, y0 + ch)
                    d.rounded_rectangle(
                        (*p0, *p1),
                        radius=8 * s,
                        fill=(*col, int(44 * a_grid * pulse)),
                        outline=(*col, int(205 * a_grid)),
                        width=max(1, int(2.0 * s)),
                    )

        aa_overlay(draw, (gx0 - 6, gy0 - 6, gx0 + 3 * (cw + gap) + 6, gy0 + 3 * (ch + gap) + 6), _paint_blocks)
        for r in range(3):
            for c in range(3):
                idx = layout[r][c]
                cx = gx0 + c * (cw + gap) + cw * 0.5
                cy = gy0 + r * (ch + gap) + ch * 0.5
                label(draw, (cx, cy), f"处理 {names[idx]}", 16, color(cols[idx], a_grid), role="sans_bold", anchor="mm")
        label(draw, (gx0 + 106, gy0 - 20), "洛桑麦田区组随机试验示意", 16, color(MUTED, a_grid), anchor="mm")

    if step >= 2:
        a_sned = progress(elapsed, 0.5) if step == 2 else 1.0
        label(draw, (310, 432), "1934 Snedecor 命名 F 分布", 18, color(VIOLET, a_sned), role="sans_bold")
        formula(
            draw,
            (310, 496),
            r"F = \frac{\text{组间均方 } MSB}{\text{组内均方 } MSW}",
            21,
            color(WHITE, a_sned),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    # Vertical gentle divider
    draw.line((578, 224, 578, 520), fill=FAINT, width=1)

    # Right: Three dose groups from the 54-person 3-center trial + two core questions
    if step >= 3:
        a_tri = progress(elapsed, 0.6) if step == 3 else 1.0
        label(draw, (612, 222), "54 人三中心虚构试验 · 中心 1 三剂量组", 20, color(WHITE, a_tri), role="sans_bold")

        # Three clean distribution curves with means -3, +2, +4
        bx0, by0, bx1, by1 = 626, 260, 1138, 390
        x_lo, x_hi = -8.0, 11.0

        def px(v: float) -> float:
            return bx0 + (v - x_lo) / (x_hi - x_lo) * (bx1 - bx0)

        def _paint_tri(d, m, s):
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, int(225 * a_tri)), width=max(1, int(2 * s)))
            xs = np.linspace(x_lo, x_hi, 180)
            for mu, sd, col in ((-3.0, 2.1, CTRL_COLOR), (2.0, 2.5, LOW_COLOR), (4.0, 2.3, HIGH_COLOR)):
                ys = np.exp(-0.5 * ((xs - mu) / sd) ** 2)
                pts = [m(px(float(x)), by1 - float(y) * 96.0) for x, y in zip(xs, ys)]
                draw_filled_curve_hi(d, pts, m(bx0, by1)[1], col, s, fill_alpha=36, line_width=2.5, alpha=a_tri)
                mx = px(mu)
                draw_dashed_line(
                    d, m(mx, by1 - 102), m(mx, by1 + 4), (*col, int(190 * a_tri)), width=max(1, int(1.6 * s))
                )

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 12), _paint_tri)
        label(draw, (px(-3.0), by1 + 16), "对照 (-3)", 16, color(CTRL_COLOR, a_tri), role="sans_bold", anchor="mt")
        label(draw, (px(2.0) - 10, by1 + 16), "低剂量 (+2)", 16, color(LOW_COLOR, a_tri), role="sans_bold", anchor="mt")
        label(draw, (px(4.0) + 46, by1 + 16), "高剂量 (+4)", 16, color(HIGH_COLOR, a_tri), role="sans_bold", anchor="mt")

    if step >= 4:
        a_q1 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (612, 438), "追问 1", 18, color(GOLD, a_q1), role="sans_bold")
        label(draw, (690, 438), "总体 F 显著以后，到底哪几组有差异？", 22, color(WHITE, a_q1), role="sans_bold")

    if step >= 5:
        a_q2 = progress(elapsed, 0.5) if step == 5 else 1.0
        label(draw, (612, 486), "追问 2", 18, color(MINT, a_q2), role="sans_bold")
        label(draw, (690, 486), "如果还有第二个因素，结论会怎么变？", 22, color(WHITE, a_q2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 2: three_dose_data_setup (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_three_dose_data_setup(draw, step, elapsed, t):
    data = sim_data()
    parts = data["participants"]
    heading(draw, "补齐高剂量组：中心 1 三组 18 人", size=44)
    subheading(draw, "个人变化 X = 随访 − 基线 · 延续 S5E01/S5E04 编号与配色", right_text="教学虚构试验 · N = 18")

    # Left: 3-row strip dotplot from -7 to +10
    x0, y0, x1, y1 = 156, 228, 768, 520
    v_min, v_max = -7.5, 10.5

    def px(v: float) -> float:
        return x0 + (v - v_min) / (v_max - v_min) * (x1 - x0)

    rows = [
        ("对照组", "C1-C01~C06", [p["change"] for p in parts["control"]], -3.0, 24, CTRL_COLOR, 1),
        ("低剂量", "C1-L01~L06", [p["change"] for p in parts["low"]], 2.0, 70, LOW_COLOR, 2),
        ("高剂量", "C1-H01~H06", [p["change"] for p in parts["high"]], 4.0, 56, HIGH_COLOR, 3),
    ]
    row_ys = (276.0, 368.0, 460.0)

    # Axis ticks
    draw_axis(
        draw,
        (x0, y0, x1, y1),
        x_ticks=[((v - v_min) / (v_max - v_min), f"{v:+d}" if v != 0 else "0") for v in (-6, -3, 0, 3, 6, 9)],
        y_ticks=(),
        x_label="个人变化量 (随访 − 基线)",
        show_y=False,
    )

    def _paint_rows(d, m, s):
        # Zero subtle guide
        draw_dashed_line(d, m(px(0.0), y0 + 8), m(px(0.0), y1), (*FAINT, 150), width=max(1, int(1.4 * s)))

        # Grand mean line at +1 when step >= 4
        if step >= 4:
            a_gm = progress(elapsed, 0.55) if step == 4 else 1.0
            gx = px(1.0)
            draw_dashed_line(
                d, m(gx, y0 + 4), m(gx, y1), (*VIOLET, int(230 * a_gm)), width=max(2, int(2.4 * s)), dash=8 * s, gap=6 * s
            )

        for r_idx, (_, _, vals, mu, _, col, min_step) in enumerate(rows):
            ry = row_ys[r_idx]
            # Faint row track
            d.line((*m(x0, ry), *m(x1, ry)), fill=(*FAINT, 110), width=max(1, int(1.4 * s)))
            if step < min_step:
                continue
            a_r = progress(elapsed, 0.65) if step == min_step else 1.0
            # Group mean diamond/vertical marker
            mx = px(mu)
            d.line((*m(mx, ry - 26), *m(mx, ry + 26)), fill=(*col, int(230 * a_r)), width=max(2, int(2.6 * s)))
            # Draw each dot (jitter duplicates slightly vertically)
            seen = {}
            for i_pt, val in enumerate(vals):
                cnt = seen.get(val, 0)
                seen[val] = cnt + 1
                dy = (cnt - 0.5) * 16.0 if vals.count(val) > 1 else 0.0
                p_pt = smoothstep(i_pt * 0.14, i_pt * 0.14 + 0.35, elapsed) if step == min_step else 1.0
                if p_pt <= 0.01:
                    continue
                bx = px(val)
                # Connect dot to its group mean
                d.line((*m(mx, ry + dy), *m(bx, ry + dy)), fill=(*col, int(85 * p_pt)), width=max(1, int(1.5 * s)))
                draw_dot_hi(d, m(bx, ry + dy), 6.8, col, s, alpha=p_pt, glow=True)

    aa_overlay(draw, (x0 - 16, y0 - 10, x1 + 16, y1 + 10), _paint_rows)

    for r_idx, (title, code, vals, mu, ss, col, min_step) in enumerate(rows):
        ry = row_ys[r_idx]
        active = step >= min_step
        a_lbl = (progress(elapsed, 0.5) if step == min_step else 1.0) if active else 0.35
        label(draw, (84, ry - 12), title, 20, color(col, a_lbl), role="sans_bold", anchor="lm")
        label(draw, (84, ry + 14), code, 14, color(MUTED, a_lbl), role="math", anchor="lm")
        if active:
            label(draw, (px(mu), ry - 34), f"均值 {mu:+.0f}", 16, color(col, a_lbl), role="sans_bold", anchor="ms")

    if step >= 4:
        a_gm = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (px(1.0), y0 - 8), "总均值 = +1", 17, color(VIOLET, a_gm), role="sans_bold", anchor="ms")

    # Right side: group summaries + classical model
    rx = 812
    label(draw, (rx, 224), "三组统计摘要（每组 n = 6）", 20, WHITE, role="sans_bold")
    draw.line((rx, 256, 1172, 256), fill=FAINT, width=1)

    summary_rows = [
        ("对照", "(-6, -4, -4, -3, -1, 0)", "均值 -3", "SS = 24", CTRL_COLOR, 1),
        ("低剂量", "(-3, -1, 1, 3, 5, 7)", "均值 +2", "SS = 70", LOW_COLOR, 2),
        ("高剂量", "(0, 1, 3, 5, 6, 9)", "均值 +4", "SS = 56", HIGH_COLOR, 3),
    ]
    for idx, (nm, vec, mu_s, ss_s, col, min_step) in enumerate(summary_rows):
        if step < min_step:
            continue
        a_s = progress(elapsed, 0.5) if step == min_step else 1.0
        yy = 276 + idx * 54
        label(draw, (rx, yy), nm, 18, color(col, a_s), role="sans_bold")
        label(draw, (rx + 74, yy), vec, 16, color((192, 206, 226), a_s), role="math")
        label(draw, (rx + 74, yy + 24), f"{mu_s}   ·   {ss_s}", 16, color(WHITE, a_s), role="sans")

    if step >= 5:
        a_mod = progress(elapsed, 0.55) if step == 5 else 1.0
        draw.line((rx, 442, 1172, 442), fill=FAINT, width=1)
        label(draw, (rx, 456), "经典单因素模型与零假设", 18, color(VIOLET, a_mod), role="sans_bold")
        formula(
            draw,
            (rx, 494),
            r"X_{ij} = \mu_i + \varepsilon_{ij}, \quad \varepsilon_{ij} \sim N(0, \sigma^2)",
            20,
            color(WHITE, a_mod),
            anchor="lm",
            color_map=COLOR_MAP,
        )
        formula(
            draw,
            (rx, 534),
            r"H_0: \mu_1 = \mu_2 = \mu_3",
            21,
            color(GOLD, a_mod),
            anchor="lm",
            color_map=COLOR_MAP,
        )


# ---------------------------------------------------------------------------
# Scene 3: ss_decomposition_proof (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_ss_decomposition_proof(draw, step, elapsed, t):
    data = sim_data()
    parts = data["participants"]
    heading(draw, "平方和分解：SST = SSB + SSW", size=44)
    subheading(draw, "§10.1 单因素方差分析核心恒等式 · 零跳步推导", right_text="总变异 = 组间 + 组内")

    # Left: geometric deviation decomposition on 3 vertical columns
    box = (114, 228, 560, 526)
    x0, y0, x1, y1 = box
    v_min, v_max = -7.5, 10.5

    def py(v: float) -> float:
        return y1 - (v - v_min) / (v_max - v_min) * (y1 - y0)

    col_xs = (x0 + 82.0, x0 + 224.0, x0 + 366.0)
    groups = (
        ("对照", [p["change"] for p in parts["control"]], -3.0, CTRL_COLOR),
        ("低剂量", [p["change"] for p in parts["low"]], 2.0, LOW_COLOR),
        ("高剂量", [p["change"] for p in parts["high"]], 4.0, HIGH_COLOR),
    )

    draw_axis(
        draw,
        box,
        x_ticks=[((cx - x0) / (x1 - x0), g[0]) for cx, g in zip(col_xs, groups)],
        y_ticks=[((v - v_min) / (v_max - v_min), f"{v:+d}" if v != 0 else "0") for v in (-6, -2, 1, 4, 8)],
        y_label="变化量",
    )

    def _paint_geom(d, m, s):
        # Grand mean line at +1
        gy = py(1.0)
        draw_dashed_line(d, m(x0, gy), m(x1, gy), (*VIOLET, 225), width=max(2, int(2.2 * s)), dash=8 * s, gap=6 * s)

        # Draw all group points & group means
        for gx, (_, vals, mu, col) in zip(col_xs, groups):
            my = py(mu)
            # Between-group bar from grand mean to group mean (step >= 1)
            if step >= 1:
                a_b = progress(elapsed, 0.5) if step == 1 else 1.0
                bw = 2.6 if step < 5 else 4.2
                d.line((*m(gx - 22, gy), *m(gx - 22, my)), fill=(*GOLD, int(215 * a_b)), width=max(2, int(bw * s)))
            # Group mean tick
            d.line((*m(gx - 30, my), *m(gx + 30, my)), fill=(*col, 235), width=max(2, int(3.0 * s)))
            # Dots & within-group residuals
            for j, v in enumerate(vals):
                dx = (j - 2.5) * 6.5
                vy = py(v)
                if step >= 1:
                    a_w = progress(elapsed, 0.5) if step == 1 else 1.0
                    d.line((*m(gx + dx, my), *m(gx + dx, vy)), fill=(*CORAL, int(140 * a_w)), width=max(1, int(1.6 * s)))
                draw_dot_hi(d, m(gx + dx, vy), 5.0, col, s, alpha=0.92, glow=False)

        # Highlight focal point C1-H06 = +9 on right column
        hx = col_xs[2] + 2.5 * 6.5
        y_gm, y_mu, y_pt = py(1.0), py(4.0), py(9.0)
        draw_dot_hi(d, m(hx, y_pt), 7.6, HIGH_COLOR, s, alpha=1.0, glow=True)
        # Inner colored arrows for within/between deviations; outer white arrow for total deviation
        if step >= 1:
            a_seg = progress(elapsed, 0.55) if step == 1 else 1.0
            draw_arrow_hi(
                d, m(hx + 12, y_gm), m(hx + 12, y_mu), (*GOLD, int(240 * a_seg)), width=max(2, int(2.6 * s)), head_len=9 * s
            )
            draw_arrow_hi(
                d, m(hx + 12, y_mu), m(hx + 12, y_pt), (*CORAL, int(240 * a_seg)), width=max(2, int(2.6 * s)), head_len=9 * s
            )
        draw_arrow_hi(d, m(hx + 58, y_gm), m(hx + 58, y_pt), (*WHITE, 225), width=max(2, int(2.4 * s)), head_len=10 * s)

    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 78, y1 + 12), _paint_geom)
    label(draw, (x0 + 10, py(1.0) - 22), "总均值 +1", 15, VIOLET, role="sans_bold")
    if step >= 1:
        a_seg = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (col_xs[2] + 35, py(6.6)), "组内", 14, color(CORAL, a_seg), role="sans_bold")
        label(draw, (col_xs[2] + 35, py(2.5)), "组间", 14, color(GOLD, a_seg), role="sans_bold")
    label(draw, (col_xs[2] + 82, py(5.2)), "总离差", 14, WHITE, role="sans_bold")

    # Right: zero-skip 4-step derivation + energy bar breakdown
    rx = 626
    if step >= 0:
        a0 = progress(elapsed, 0.5) if step == 0 else 1.0
        label(draw, (rx, 218), "1. 单点总离差一分为二", 18, color(MUTED, a0), role="sans_bold")
        formula(
            draw,
            (rx, 256),
            r"x_{ij} - \bar{x} = (x_{ij} - \bar{x}_i) + (\bar{x}_i - \bar{x})",
            22,
            color(WHITE, a0),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (rx, 294), "2. 平方并对全部 18 个观测求和", 18, color(MUTED, a2), role="sans_bold")
        formula(
            draw,
            (rx, 332),
            r"SST = SSW + SSB + 2\sum_i (\bar{x}_i - \bar{x}) \;\sum_j (x_{ij} - \bar{x}_i)",
            20,
            color(WHITE, a2),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        col_zero = MINT if step >= 4 else GOLD
        label(draw, (rx, 370), "3. 每组内残差正负严格抵消", 18, color(col_zero, a3), role="sans_bold")
        formula(
            draw,
            (rx, 408),
            r"\sum_{j=1}^{n_i} (x_{ij} - \bar{x}_i) = 0 \;\Rightarrow\; \text{交叉项} \equiv 0",
            21,
            color(col_zero, a3),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        label(draw, (rx, 448), "4. 代入中心 1 三组 18 人", 18, color(WHITE, a5), role="sans_bold")
        # Stacked horizontal proportion bar: SSB 156 (51.0%) + SSW 150 (49.0%) = SST 306
        bar_x0, bar_y0, bar_w, bar_h = rx, 480, 480.0, 28.0
        p_ssb = 156.0 / 306.0
        w_ssb = bar_w * p_ssb * (progress(elapsed, 0.65) if step == 5 else 1.0)
        w_ssw = bar_w * (1.0 - p_ssb) * (progress(elapsed, 0.65) if step == 6 else (1.0 if step > 6 else 0.0))

        def _paint_bar(d, m, s):
            if w_ssb > 1:
                d.rounded_rectangle(
                    (*m(bar_x0, bar_y0), *m(bar_x0 + w_ssb, bar_y0 + bar_h)),
                    radius=5 * s,
                    fill=(*GOLD, 215),
                )
            if w_ssw > 1:
                d.rounded_rectangle(
                    (*m(bar_x0 + bar_w * p_ssb + 3, bar_y0), *m(bar_x0 + bar_w * p_ssb + 3 + w_ssw, bar_y0 + bar_h)),
                    radius=5 * s,
                    fill=(*CORAL, 215),
                )

        aa_overlay(draw, (bar_x0 - 4, bar_y0 - 4, bar_x0 + bar_w + 10, bar_y0 + bar_h + 6), _paint_bar)
        label(draw, (bar_x0 + 8, bar_y0 + 36), "SSB = 156 (51.0%)", 17, color(GOLD, a5), role="sans_bold")
        if step >= 6:
            a6 = progress(elapsed, 0.5) if step == 6 else 1.0
            label(draw, (bar_x0 + bar_w * p_ssb + 10, bar_y0 + 36), "SSW = 150 (49.0%)", 17, color(CORAL, a6), role="sans_bold")
            label(draw, (bar_x0, bar_y0 + 62), "总计 SST = 156 + 150 = 306", 17, color(WHITE, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 4: anova_table_and_f_test (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_anova_table_and_f_test(draw, step, elapsed, t):
    heading(draw, "单因素方差表与 F 分布右尾", size=44)
    subheading(draw, "自由度归一化为均方 · 构造信号噪声比 F = MSB / MSW", right_text="df = (2, 15) · α = 0.05")

    # Left: academic horizontal-rule ANOVA table
    tx0, ty0 = 84, 224
    col_xs = (tx0, tx0 + 112, tx0 + 226, tx0 + 324, tx0 + 428)
    headers = ("变异来源", "平方和 SS", "自由度 df", "均方 MS", "F 统计量")
    draw.line((tx0, ty0, tx0 + 528, ty0), fill=WHITE, width=2)
    for cx, h in zip(col_xs, headers):
        label(draw, (cx, ty0 + 12), h, 17, MUTED, role="sans_bold")
    draw.line((tx0, ty0 + 42, tx0 + 528, ty0 + 42), fill=FAINT, width=1)

    # Row 1: Between groups (step >= 1)
    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        ry = ty0 + 68
        vals = ("组间 (处理)", "156", "2", "78.0", "7.80" if step >= 5 else "–")
        cols = (GOLD, WHITE, BLUE, GOLD, VIOLET if step >= 5 else MUTED)
        for cx, v, c in zip(col_xs, vals, cols):
            label(draw, (cx, ry), v, 19, color(c, a1), role="sans_bold", anchor="lm")

    # Row 2: Within groups (step >= 2)
    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        ry = ty0 + 114
        vals = ("组内 (误差)", "150", "15", "10.0", "–")
        cols = (CORAL, WHITE, BLUE, CORAL, MUTED)
        for cx, v, c in zip(col_xs, vals, cols):
            label(draw, (cx, ry), v, 19, color(c, a2), role="sans_bold", anchor="lm")

    # Row 3: Total
    draw.line((tx0, ty0 + 144, tx0 + 528, ty0 + 144), fill=FAINT, width=1)
    ry = ty0 + 170
    for cx, v in zip(col_xs, ("总计", "306", "17", "–", "–")):
        label(draw, (cx, ry), v, 18, MUTED, role="sans", anchor="lm")
    draw.line((tx0, ty0 + 194, tx0 + 528, ty0 + 194), fill=WHITE, width=2)

    # Formula & intuition below table
    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        formula(
            draw,
            (tx0, 464),
            r"F = \frac{MSB}{MSW} = \frac{78.0}{10.0} = 7.80" if step >= 5 else r"F = \frac{MSB}{MSW} \;\sim\; F_{k-1,\,N-k}",
            25,
            color(WHITE, a3),
            anchor="lm",
            color_map=COLOR_MAP,
        )
    if step >= 3 and step < 5:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        msg = "零假设成立时：MSB 与 MSW 均估计 σ²，F ≈ 1" if step == 3 else "真实组间差异只放大 MSB → 把 F 推向右尾"
        label(draw, (tx0, 514), msg, 18, color(GOLD if step == 4 else BLUE, a3), role="sans_bold")
    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        label(draw, (tx0, 514), "η² = 156 / 306 = 51.0%（组间解释一半总变异）", 17, color(MINT, a5), role="sans_bold")

    # Right: F(2, 15) density curve with rejection tail & F = 7.80 marker
    box = (668, 224, 1138, 464)
    bx0, by0, bx1, by1 = box
    x_max = 9.2
    y_max = 1.05

    def px(v: float) -> float:
        return bx0 + (v / x_max) * (bx1 - bx0)

    def py(v: float) -> float:
        return by1 - (v / y_max) * (by1 - by0)

    draw_axis(
        draw,
        box,
        x_ticks=[(v / x_max, str(v)) for v in (0, 2, 4, 6, 8)],
        y_ticks=(),
        x_label="F 统计量",
        y_label="F(2, 15) 密度",
    )

    f_crit = 3.682
    f_obs = 7.80

    def _paint_f(d, m, s):
        xs = np.linspace(0.02, x_max, 240)
        ys = [f_pdf(float(x), 2.0, 15.0) for x in xs]
        pts = [m(px(float(x)), py(y)) for x, y in zip(xs, ys)]
        draw_filled_curve_hi(d, pts, m(bx0, by1)[1], BLUE, s, fill_alpha=34, line_width=2.6, alpha=0.95)

        # Shade alpha = 0.05 right tail when step >= 4
        if step >= 4:
            a_tail = progress(elapsed, 0.55) if step == 4 else 1.0
            txs = np.linspace(f_crit, x_max, 120)
            tpts = [m(px(float(x)), py(f_pdf(float(x), 2.0, 15.0))) for x in txs]
            draw_filled_curve_hi(d, tpts, m(bx0, by1)[1], CORAL, s, fill_alpha=88, line_width=2.2, alpha=a_tail)
            cx = px(f_crit)
            draw_dashed_line(d, m(cx, by0 + 28), m(cx, by1), (*CORAL, int(225 * a_tail)), width=max(2, int(2.0 * s)))

        # Glide observed F = 7.80 marker when step >= 5
        if step >= 5:
            p_obs = progress(elapsed, 0.75) if step == 5 else 1.0
            cur_f = 1.0 + (f_obs - 1.0) * p_obs
            ox = px(cur_f)
            d.line((*m(ox, by0 + 96), *m(ox, by1)), fill=(*VIOLET, 240), width=max(2, int(3.0 * s)))
            draw_dot_hi(d, m(ox, by1 - 4), 7.4, VIOLET, s, alpha=1.0, glow=True)

    aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 10), _paint_f)

    if step >= 4:
        a_tail = progress(elapsed, 0.55) if step == 4 else 1.0
        label(draw, (px(f_crit) + 6, by0 + 24), "临界值 3.682", 16, color(CORAL, a_tail), role="sans_bold")
        label(draw, (px(f_crit) + 6, by0 + 46), "右尾 α = 0.05", 15, color(MUTED, a_tail))

    if step >= 5:
        a_obs = progress(elapsed, 0.55) if step == 5 else 1.0
        label(draw, (px(f_obs), by0 + 54), "实测 F = 7.80", 18, color(VIOLET, a_obs), role="sans_bold", anchor="ms")
        label(draw, (px(f_obs), by0 + 78), "p = 0.0048", 16, color(GOLD, a_obs), role="math_bold", anchor="ms")

    if step >= 6:
        a6 = progress(elapsed, 0.5) if step == 6 else 1.0
        label(draw, (608, 554), "结论边界：总体 F 仅拒绝“全相等”，未指明哪几对不同", 18, color(GOLD, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 5: fwer_inflation_trap (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_fwer_inflation_trap(draw, step, elapsed, t):
    data = sim_data()
    fwer_rows = data["fwer_sim"]["rows"]  # k=3, 4, 6
    heading(draw, "为什么不能连做一堆两两 t 检验？", size=44)
    subheading(draw, "组合数爆炸叠加假阳性 · 10,000 轮零假设模拟实测", right_text="呼应 S3E02 多重检验")

    # Left: Pairwise comparison network graphs for k=3, k=4, k=6
    net_specs = [
        (3, 3, 184.0, 314.0, 52.0, BLUE),
        (4, 6, 366.0, 314.0, 56.0, GOLD),
        (6, 15, 275.0, 476.0, 62.0, CORAL),
    ]
    show_nets = 1 if step == 0 else 3

    def _paint_nets(d, m, s):
        for idx, (k, m_pairs, cx, cy, rad, col) in enumerate(net_specs[:show_nets]):
            if step == 1:
                a = smoothstep(idx * 0.25, idx * 0.25 + 0.45, elapsed)
            else:
                a = 1.0
            if a <= 0.01:
                continue
            pts = []
            for j in range(k):
                ang = -math.pi / 2.0 + 2.0 * math.pi * j / k + 0.08 * math.sin(t * 0.8 + idx)
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            # Chords
            for i in range(k):
                for j in range(i + 1, k):
                    d.line((*m(*pts[i]), *m(*pts[j])), fill=(*col, int(118 * a)), width=max(1, int(1.8 * s)))
            # Nodes
            for pt in pts:
                draw_dot_hi(d, m(*pt), 6.2, col, s, alpha=a, glow=True)

    aa_overlay(draw, (90, 224, 490, 564), _paint_nets)
    for idx, (k, m_pairs, cx, cy, rad, col) in enumerate(net_specs[:show_nets]):
        a = smoothstep(idx * 0.25, idx * 0.25 + 0.45, elapsed) if step == 1 else 1.0
        if a <= 0.05:
            continue
        label(draw, (cx, cy - rad - 22), f"k = {k} 组 → {m_pairs} 对", 18, color(col, a), role="sans_bold", anchor="ms")

    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        formula(
            draw,
            (88, 568),
            r"m = \frac{k(k-1)}{2}, \quad \text{FWER} = P(\text{至少一次假阳性})",
            19,
            color(WHITE, a2),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    # Right: 10,000-trial global-H0 FWER bar chart (unadjusted t vs Tukey HSD)
    box = (608, 250, 1106, 492)
    bx0, by0, bx1, by1 = box
    y_max = 0.42

    def py(v: float) -> float:
        return by1 - (v / y_max) * (by1 - by0)

    if step >= 3:
        draw_axis(
            draw,
            box,
            x_ticks=[((i + 0.5) / 3.0, f"k = {r['k']} ({r['m_pairs']}对)") for i, r in enumerate(fwer_rows)],
            y_ticks=[(v / y_max, f"{int(v * 100)}%") for v in (0.0, 0.05, 0.15, 0.25, 0.35)],
            y_label="整族假阳性率 FWER",
        )

        def _paint_bars(d, m, s):
            # Target alpha = 5% dashed line
            y5 = py(0.05)
            draw_dashed_line(d, m(bx0, y5), m(bx1, y5), (*MINT, 215), width=max(2, int(2.0 * s)), dash=8 * s, gap=6 * s)

            bar_w = 46.0
            for i, row in enumerate(fwer_rows):
                cx = bx0 + (bx1 - bx0) * (i + 0.5) / 3.0
                # Unadjusted pairwise t bar (step >= 4)
                if step >= 4:
                    p_u = smoothstep(i * 0.22, i * 0.22 + 0.55, elapsed) if step == 4 else 1.0
                    vh = row["fwer_unadj"] * p_u
                    p0, p1 = m(cx - bar_w - 4, py(vh)), m(cx - 4, by1)
                    d.rounded_rectangle((*p0, *p1), radius=5 * s, fill=(*CORAL, 220))
                # Tukey HSD bar (step >= 5)
                if step >= 5:
                    p_t = smoothstep(i * 0.18, i * 0.18 + 0.5, elapsed) if step == 5 else 1.0
                    vh = row["fwer_tukey"] * p_t
                    p0, p1 = m(cx + 4, py(vh)), m(cx + bar_w + 4, by1)
                    d.rounded_rectangle((*p0, *p1), radius=5 * s, fill=(*MINT, 225))

        aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_bars)

        # Value annotations
        for i, row in enumerate(fwer_rows):
            cx = bx0 + (bx1 - bx0) * (i + 0.5) / 3.0
            if step >= 4:
                p_u = smoothstep(i * 0.22, i * 0.22 + 0.55, elapsed) if step == 4 else 1.0
                if p_u > 0.25:
                    label(
                        draw,
                        (cx - 27, py(row["fwer_unadj"]) - 10),
                        f"{row['fwer_unadj']*100:.1f}%",
                        17,
                        color(CORAL, p_u),
                        role="math_bold",
                        anchor="ms",
                    )
            if step >= 5:
                p_t = smoothstep(i * 0.18, i * 0.18 + 0.5, elapsed) if step == 5 else 1.0
                if p_t > 0.25:
                    label(
                        draw,
                        (cx + 27, py(row["fwer_tukey"]) - 10),
                        f"{row['fwer_tukey']*100:.1f}%",
                        16,
                        color(MINT, p_t),
                        role="math_bold",
                        anchor="ms",
                    )

        # Compact legend neatly aligned above chart (clear of 33.8% bar)
        label(draw, (bx0 + 172, by0 - 12), "■ 未校正两两 t 检验", 15, CORAL, role="sans_bold", anchor="lb")
        if step >= 5:
            label(draw, (bx0 + 340, by0 - 12), "■ 同时校正 (Tukey HSD)", 15, MINT, role="sans_bold", anchor="lb")
        label(draw, (1084, by1 + 52), "模拟设定：全局零假设成立，每组 n = 6，M = 10,000 轮", 15, MUTED, anchor="rt")


# ---------------------------------------------------------------------------
# Scene 6: tukey_simultaneous_ci (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_tukey_simultaneous_ci(draw, step, elapsed, t):
    data = sim_data()
    ta = data["trial_anova"]
    pairs = ta["pairs"]
    heading(draw, "多重比较：Tukey 同时置信区间", size=44)
    subheading(draw, "§10.2 用学生化极差管住最大与最小组之差 · 95% 联合覆盖", right_text="MSW = 10 · df = 15")

    # Left top: Studentized range formula
    lx = 84
    if step >= 0:
        a0 = progress(elapsed, 0.5) if step == 0 else 1.0
        label(draw, (lx, 210), "1949 Tukey HSD · 学生化极差分布", 19, color(GOLD, a0), role="sans_bold")
        formula(
            draw,
            (lx, 272),
            r"q = \frac{\bar{X}_{\max} - \bar{X}_{\min}}{\sqrt{MSW / n}} \;\sim\; q_{k, \;\nu}",
            22,
            color(WHITE, a0),
            anchor="lm",
            color_map=COLOR_MAP,
        )
    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        formula(
            draw,
            (lx, 340),
            r"(\bar{x}_j - \bar{x}_i) \;\pm\; q_{0.05, \;3, \;15} \;\sqrt{\frac{MSW}{n}}",
            21,
            color(GOLD, a2),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    # Left bottom: Half-width ruler comparison (LSD 3.89 vs Tukey 4.74 vs Bonferroni 4.92)
    if step >= 3:
        label(draw, (lx, 394), "同一数据的 95% 区间半宽对比（SE 差 = 1.826）", 17, MUTED, role="sans_bold")
        rulers = [
            ("未校正 LSD", ta["hw_lsd"], "t = 2.131", CORAL, 3),
            ("Tukey HSD", ta["hw_tukey"], "q = 3.673", GOLD, 4),
            ("Bonferroni", ta["hw_bonf"], "t = 2.694", BLUE, 4),
        ]
        max_hw = 5.4
        rx0, rw = lx + 126, 265.0

        def _paint_rulers(d, m, s):
            for idx, (_, hw, _, col, mstep) in enumerate(rulers):
                if step < mstep:
                    continue
                p_r = progress(elapsed, 0.55) if step == mstep else 1.0
                yy = 434 + idx * 42
                d.rounded_rectangle(
                    (*m(rx0, yy - 10), *m(rx0 + (hw / max_hw) * rw * p_r, yy + 10)),
                    radius=4 * s,
                    fill=(*col, 215),
                )

        aa_overlay(draw, (rx0 - 4, 418, rx0 + rw + 10, 536), _paint_rulers)
        for idx, (nm, hw, crit_s, col, mstep) in enumerate(rulers):
            if step < mstep:
                continue
            p_r = progress(elapsed, 0.55) if step == mstep else 1.0
            yy = 434 + idx * 42
            label(draw, (lx, yy), nm, 17, color(col, p_r), role="sans_bold", anchor="lm")
            label(
                draw,
                (rx0 + (hw / max_hw) * rw + 12, yy),
                f"±{hw:.2f} ({crit_s})",
                15,
                color(WHITE, p_r),
                role="math",
                anchor="lm",
            )

    # Right: Simultaneous 95% Tukey CI forest plot for the 3 dose pairs
    # Order: High - Control (+7), Low - Control (+5), High - Low (+2)
    ordered = [
        ("高剂量 − 对照", pairs[1], HIGH_COLOR, 5),
        ("低剂量 − 对照", pairs[0], LOW_COLOR, 5),
        ("高剂量 − 低剂量", pairs[2], CORAL, 6),
    ]
    fx0, fy0, fx1, fy1 = 636, 236, 1096, 484
    v_min, v_max = -4.0, 13.0

    def px(v: float) -> float:
        return fx0 + (v - v_min) / (v_max - v_min) * (fx1 - fx0)

    draw_axis(
        draw,
        (fx0, fy0, fx1, fy1),
        x_ticks=[((v - v_min) / (v_max - v_min), f"{v:+d}" if v != 0 else "0") for v in (-3, 0, 3, 6, 9, 12)],
        y_ticks=(),
        x_label="两组平均变化之差（Tukey 95% 同时置信区间）",
        show_y=False,
    )

    bar_ys = (292.0, 372.0, 452.0)

    def _paint_forest(d, m, s):
        zx = px(0.0)
        # Draw zero line in segments so it never cuts behind left pair labels
        draw_dashed_line(d, m(zx, fy0 + 6), m(zx, bar_ys[0] - 32), (*WHITE, 195), width=max(2, int(2.0 * s)), dash=8 * s, gap=6 * s)
        for idx in range(len(bar_ys)):
            seg_top = bar_ys[idx] - 6
            seg_bot = (bar_ys[idx + 1] - 32) if idx + 1 < len(bar_ys) else fy1
            draw_dashed_line(d, m(zx, seg_top), m(zx, seg_bot), (*WHITE, 195), width=max(2, int(2.0 * s)), dash=8 * s, gap=6 * s)
        for idx, (_, pr, col, mstep) in enumerate(ordered):
            if step < mstep:
                continue
            p_b = smoothstep(idx * 0.18, idx * 0.18 + 0.55, elapsed) if step == mstep else 1.0
            lo, hi = pr["ci_tukey"]
            est = pr["diff"]
            cur_lo = est - (est - lo) * p_b
            cur_hi = est + (hi - est) * p_b
            draw_ci_bar_hi(d, m, s, px(cur_lo), px(est), px(cur_hi), bar_ys[idx], col, alpha=p_b)

    aa_overlay(draw, (fx0 - 10, fy0 - 10, fx1 + 10, fy1 + 10), _paint_forest)
    label(draw, (px(0.0), fy0 - 6), "无差异线 0", 15, MUTED, anchor="ms")

    for idx, (nm, pr, col, mstep) in enumerate(ordered):
        if step < mstep:
            continue
        p_b = smoothstep(idx * 0.18, idx * 0.18 + 0.55, elapsed) if step == mstep else 1.0
        lo, hi = pr["ci_tukey"]
        est = pr["diff"]
        verdict = "显著" if pr["sig_tukey"] else "跨零 · 不显著"
        label(draw, (fx0 + 6, bar_ys[idx] - 28), f"{nm}  ({est:+.1f})", 18, color(col, p_b), role="sans_bold")
        label(
            draw,
            (fx1 - 4, bar_ys[idx] - 28),
            f"[{lo:+.2f}, {hi:+.2f}] · {verdict}",
            16,
            color(WHITE if pr["sig_tukey"] else CORAL, p_b),
            role="sans",
            anchor="rt",
        )
