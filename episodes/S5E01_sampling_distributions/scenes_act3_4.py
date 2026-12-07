"""Act 3 & Act 4 visual scenes (scenes 7–10) for S5E01: Sampling Distributions."""

import math

import numpy as np

from cinekit.easing import clamp, smoothstep

from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    FAINT,
    GOLD,
    INK,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_dot_hi,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


def _norm_pdf(x: float, mu: float = 0.0, sd: float = 1.0) -> float:
    z = (x - mu) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


# ---------------------------------------------------------------------------
# Scene 7: ai_benchmark_comparison (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_ai_benchmark_comparison(draw, step, elapsed, t):
    ai = sim_data()["ai_sim"]
    mu = ai["mu"]         # 1.5
    sigma = ai["sigma"]   # 8.0
    items = ai["items_100"]

    heading(draw, "AI 对照：单题分差 vs 平均分差", size=44)
    subheading(draw, "教学模拟评测 · 真实优势 μ = +1.5 分，单题 σ = 8.0 分", right_text="两张分布，绝不能混为一谈")

    # Left panel: Single-item score differences (wide, invariant to n)
    lbox = (96, 250, 540, 502)
    lx0, ly0, lx1, ly1 = lbox
    lmin, lmax = -24.0, 26.0

    def lx(v: float) -> float:
        return lx0 + (clamp(v, lmin, lmax) - lmin) / (lmax - lmin) * (lx1 - lx0)

    draw_axis(
        draw,
        lbox,
        x_ticks=[((v - lmin) / (lmax - lmin), f"{v:+d}" if v != 0 else "0") for v in (-16, -8, 0, 8, 16)],
        show_y=False,
        x_label="单题分差 d",
    )
    label(draw, (lx0, ly0 - 14), "左图：单题分差分布（个体层面）", 20, BLUE, role="sans_bold", anchor="lb")

    # Right panel: Sampling distribution of mean score gap (shrinks with 1/sqrt(n))
    rbox = (618, 250, 1084, 502)
    rx0, ry0, rx1, ry1 = rbox
    rmin, rmax = -4.0, 6.0

    def rx(v: float) -> float:
        return rx0 + (clamp(v, rmin, rmax) - rmin) / (rmax - rmin) * (rx1 - rx0)

    draw_axis(
        draw,
        rbox,
        x_ticks=[((v - rmin) / (rmax - rmin), "+1.5" if v == 1.5 else (f"{int(v):+d}" if v != 0 else "0")) for v in (-3, 0, 1.5, 3, 5)],
        show_y=False,
        x_label="平均分差",
    )
    label(draw, (rx0, ry0 - 14), "右图：平均分差抽样分布（均值层面）", 20, GOLD, role="sans_bold", anchor="lb")

    bins = np.linspace(lmin, lmax, 26)
    hist_items, _ = np.histogram(items, bins=bins, density=True)
    l_ymax = max(float(hist_items.max()), _norm_pdf(mu, mu, sigma)) * 1.18
    r_ymax = _norm_pdf(mu, mu, 0.40) * 1.38

    def _paint_panels(d, m, s):
        # Left zero & mu lines (start cleanly below the 2-line annotation band!)
        l_plot_h = (ly1 - ly0) * 0.64
        l_top_line = ly0 + 74
        draw_dashed_line(d, m(lx(0.0), l_top_line), m(lx(0.0), ly1), (*CORAL, 120), width=max(1, int(1.5 * s)), dash=6 * s, gap=5 * s)
        draw_dashed_line(d, m(lx(mu), l_top_line), m(lx(mu), ly1), (*GOLD, 165), width=max(1, int(1.6 * s)), dash=6 * s, gap=5 * s)

        if step >= 1:
            a1 = progress(elapsed, 0.6) if step == 1 else 1.0
            # Left histogram of 100 individual items
            if step >= 2:
                a2 = progress(elapsed, 0.6) if step == 2 else 1.0
                for bi, hv in enumerate(hist_items):
                    if hv <= 1e-5:
                        continue
                    bx0, bx1 = lx(float(bins[bi])), lx(float(bins[bi + 1]))
                    bh = l_plot_h * (hv / l_ymax) * a2
                    d.rectangle((*m(bx0 + 1, ly1 - bh), *m(bx1 - 1, ly1)), fill=(*BLUE, int(62 * a2)), outline=(*BLUE, int(140 * a2)), width=max(1, s))
            # Smooth theoretical item PDF N(1.5, 8^2)
            pts_l = []
            for i in range(150):
                xv = lmin + (lmax - lmin) * i / 149.0
                bh = l_plot_h * (_norm_pdf(xv, mu, sigma) / l_ymax) * a1
                pts_l.append(m(lx(xv), ly1 - bh))
            draw_glow_polyline_hi(d, pts_l, BLUE, s, width=2.4, alpha=a1)

        # Right panel: 0 line and mu=+1.5 line both start cleanly below the 3-line legend!
        draw_dashed_line(d, m(rx(0.0), ry0 + 88), m(rx(0.0), ry1), (*CORAL, 185), width=max(2, int(1.8 * s)), dash=6 * s, gap=5 * s)
        draw_dashed_line(d, m(rx(mu), ry0 + 68), m(rx(mu), ry1), (*GOLD, 150), width=max(1, int(1.6 * s)), dash=6 * s, gap=5 * s)

        # n = 25 curve (step >= 4)
        if step >= 4:
            a4 = progress(elapsed, 0.6) if step == 4 else 1.0
            se25 = 1.60
            # Scale dynamically so n=25 is clear in step 4, then scales gracefully as n=100, 400 appear
            cur_ymax = _norm_pdf(mu, mu, 1.60) * 1.25 if step == 4 else (_norm_pdf(mu, mu, 0.80) * 1.18 if step == 5 else r_ymax)
            # Shaded negative tail for n = 25
            tail_pts = [m(rx(rmin), ry1)]
            for i in range(60):
                xv = rmin + (0.0 - rmin) * i / 59.0
                bh = (ry1 - ry0 - 14) * (_norm_pdf(xv, mu, se25) / cur_ymax) * a4
                tail_pts.append(m(rx(xv), ry1 - bh))
            tail_pts.append(m(rx(0.0), ry1))
            d.polygon(tail_pts, fill=(*CORAL, int(78 * a4)))
            pts25 = []
            for i in range(160):
                xv = rmin + (rmax - rmin) * i / 159.0
                bh = (ry1 - ry0 - 14) * (_norm_pdf(xv, mu, se25) / cur_ymax) * a4
                pts25.append(m(rx(xv), ry1 - bh))
            draw_glow_polyline_hi(d, pts25, CORAL, s, width=2.4, alpha=a4)

        # n = 100 curve (step >= 5)
        if step >= 5:
            a5 = progress(elapsed, 0.6) if step == 5 else 1.0
            se100 = 0.80
            cur_ymax = _norm_pdf(mu, mu, 0.80) * 1.18 if step == 5 else r_ymax
            pts100 = []
            for i in range(160):
                xv = rmin + (rmax - rmin) * i / 159.0
                bh = (ry1 - ry0 - 14) * (_norm_pdf(xv, mu, se100) / cur_ymax) * a5
                pts100.append(m(rx(xv), ry1 - bh))
            draw_glow_polyline_hi(d, pts100, GOLD, s, width=2.5, alpha=a5)

        # n = 400 curve (step >= 6)
        if step >= 6:
            a6 = progress(elapsed, 0.6)
            se400 = 0.40
            pts400 = []
            for i in range(180):
                xv = rmin + (rmax - rmin) * i / 179.0
                bh = (ry1 - ry0 - 14) * (_norm_pdf(xv, mu, se400) / r_ymax) * a6
                pts400.append(m(rx(xv), ry1 - bh))
            draw_glow_polyline_hi(d, pts400, MINT, s, width=2.8, alpha=a6)

    aa_overlay(draw, (86, 240, 1094, 512), _paint_panels)

    # Annotations on left panel
    if step >= 2:
        label(draw, (lx0 + 12, ly0 + 18), f"100 题样本 SD ≈ {ai['emp_item_sd']:.1f}", 17, BLUE, role="sans_bold")
    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        label(draw, (lx0 + 12, ly0 + 46), "扩到 400 / 1000 题：单题散布仍约 8 分", 16, color(WHITE, a3))

    # Legend on right panel (compact top-left, completely clear of the lowered mu=+1.5 peak)
    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (rx0, ry0 + 6), "n=25: SE 1.60 (翻车 17.4%)", 15, color(CORAL, a4), role="sans_bold")
    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        label(draw, (rx0, ry0 + 30), "n=100: SE 0.80 (翻车 3.0%)", 15, color(GOLD, a5), role="sans_bold")
    if step >= 6:
        a6 = progress(elapsed, 0.5)
        label(draw, (rx0, ry0 + 54), "n=400: SE 0.40 (翻车 0.01%)", 15, color(MINT, a6), role="sans_bold")

    # Clean bottom summary line (left of Little Sigma)
    if step >= 4:
        label(draw, (96, 578), "单题散布反映题库异质性（σ 不变）；榜单排名稳定性由均值标准误 σ/√n 决定", 18, MUTED)


# ---------------------------------------------------------------------------
# Scene 8: biostat_trial_design (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_biostat_trial_design(draw, step, elapsed, t):
    heading(draw, "贯穿全系列的 54 人三中心试验", size=44)
    subheading(draw, "虚构教学随机对照试验（S5E01–S5E08 统一数据锚点）", right_text="3 中心 × 3 组 × 6 人 = 54 人")

    # 3x3 matrix layout on left-center: x in [175..715], y in [268..532]
    col_names = [("对照组", BLUE), ("低剂量组", GOLD), ("高剂量组", MINT)]
    row_names = ["中心 1 (C1)", "中心 2 (C2)", "中心 3 (C3)"]

    cell_w, cell_h = 166, 78
    gx0, gy0 = 216, 272

    # Column headers (staggered reveal in step 0 -> highlighted in step 2)
    for ci, (cname, ccol) in enumerate(zip([c[0] for c in col_names], [c[1] for c in col_names])):
        cx = gx0 + ci * cell_w + cell_w * 0.5
        a_col = smoothstep(ci * 0.35, ci * 0.35 + 0.55, elapsed) if step == 0 else (progress(elapsed, 0.5) if step == 2 else 1.0)
        label(draw, (cx, 240), cname, 20, color(ccol, a_col), role="sans_bold", anchor="mm")

    # Row headers (staggered row-by-row entrance in step 0)
    for ri, rname in enumerate(row_names):
        cy = gy0 + ri * cell_h + cell_h * 0.5
        a_row = smoothstep(0.6 + ri * 0.45, 1.15 + ri * 0.45, elapsed) if step == 0 else 1.0
        label(draw, (198, cy), rname, 18, color(WHITE if step == 1 else MUTED, a_row), role="sans_bold", anchor="rm")

    # Draw 54 participants as clean dots in 3x3 grid (progressive alive reveal across steps 0..6)
    def _paint_grid(d, m, s):
        for ri in range(3):
            row_in = smoothstep(0.8 + ri * 0.55, 1.45 + ri * 0.55, elapsed) if step == 0 else 1.0
            if row_in <= 0.02:
                continue
            for ci in range(3):
                _, ccol = col_names[ci]
                cx0 = gx0 + ci * cell_w + 8
                cy0 = gy0 + ri * cell_h + 6
                cx1 = gx0 + (ci + 1) * cell_w - 8
                cy1 = gy0 + (ri + 1) * cell_h - 6

                is_target = (ri == 0 and ci == 1)
                dim = 0.28 if (step >= 6 and not is_target) else 1.0

                # Progressive column highlight in step 2 (blue -> gold -> mint in sync with voiceover)
                col_lit = smoothstep(ci * 1.15, ci * 1.15 + 0.55, elapsed) if step == 2 else (1.0 if step > 2 else 0.0)
                if step == 0:
                    fill_a = int(10 * row_in)
                    out_col = FAINT
                    out_alpha = int(85 * row_in)
                    lw = max(1, s)
                elif step == 1:
                    row_wave = 0.5 + 0.5 * math.sin(t * 2.8 - ri * 1.1)
                    fill_a = int(20 * row_wave)
                    out_col = BLUE
                    out_alpha = int(85 + 55 * row_wave)
                    lw = max(1, int(1.5 * s))
                elif step == 2:
                    fill_a = int(30 * col_lit)
                    out_col = ccol if col_lit > 0.1 else FAINT
                    out_alpha = int(75 + 125 * col_lit)
                    lw = max(1, int((1.2 + 0.9 * col_lit) * s))
                elif step >= 6 and is_target:
                    a6_t = progress(elapsed, 0.5) if step == 6 else 1.0
                    fill_a = int(24 * a6_t)
                    out_col = GOLD
                    out_alpha = int(230 * a6_t)
                    lw = max(2, int(2.6 * s))
                else:
                    fill_a = 0
                    out_col = FAINT
                    out_alpha = 78
                    lw = max(1, s)

                if fill_a > 0:
                    d.rounded_rectangle((*m(cx0, cy0), *m(cx1, cy1)), radius=10 * s, fill=(*ccol, fill_a), outline=(*out_col, out_alpha), width=lw)
                else:
                    d.rounded_rectangle((*m(cx0, cy0), *m(cx1, cy1)), radius=10 * s, outline=(*out_col, out_alpha), width=lw)

                # Staggered ghost dots in step 0 (from 2.2s onward), alive scan in step 1, column light-up in step 2, full 54 dots in step 3+
                if step >= 3:
                    a3 = smoothstep((ri * 3 + ci) * 0.08, (ri * 3 + ci) * 0.08 + 0.45, elapsed) if step == 3 else 1.0
                    dot_alpha = a3 * dim
                    dot_r = 6.0 if (step >= 6 and is_target) else 5.2
                    dot_glow = (step >= 6 and is_target)
                elif step == 2:
                    dot_alpha = 0.22 + 0.58 * col_lit
                    dot_r = 4.8
                    dot_glow = col_lit > 0.5
                elif step == 1:
                    row_wave = 0.5 + 0.5 * math.sin(t * 2.8 - ri * 1.1)
                    dot_alpha = 0.22 + 0.28 * row_wave
                    dot_r = 4.4
                    dot_glow = False
                else:
                    dot_alpha = 0.24 * smoothstep(2.2 + ri * 0.75, 3.0 + ri * 0.75, elapsed)
                    dot_r = 4.2
                    dot_glow = False

                if dot_alpha > 0.02:
                    for pi in range(6):
                        px = cx0 + 36 + (pi % 3) * 39
                        py = cy0 + 23 + (pi // 3) * 24
                        draw_dot_hi(d, m(px, py), dot_r, ccol, s, alpha=dot_alpha, glow=dot_glow)

    aa_overlay(draw, (gx0 - 10, gy0 - 10, gx0 + 3 * cell_w + 10, gy0 + 3 * cell_h + 10), _paint_grid)

    # Bottom total caption under grid
    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        label(draw, (gx0 + 1.5 * cell_w, 536), "每格 6 位独立参与者 · 全表固定 54 位编号（蓝 / 金 / 绿配色全系列统一）", 17, color(MUTED, a3), anchor="mm")

    # Right side: Progressive declaration + series chain in steps 0..1, then analysis unit in steps 4..6
    rx = 762
    a_decl_title = smoothstep(0.4, 1.2, elapsed) if step == 0 else 1.0
    a_decl_1 = smoothstep(2.6, 3.6, elapsed) if step == 0 else 1.0
    a_decl_2 = smoothstep(0.3, 1.3, elapsed) if step == 1 else (0.0 if step == 0 else 1.0)
    label(draw, (rx, 240), "试验设计声明", 21, color(WHITE, a_decl_title), role="sans_bold")
    if a_decl_1 > 0.02:
        label(draw, (rx, 274), "• 虚构教学随机对照试验", 18, color(GOLD if step <= 1 else MUTED, a_decl_1), role="sans_bold" if step == 1 else "sans")
    if a_decl_2 > 0.02:
        label(draw, (rx, 304), "• 贯穿 S5E01 至 S5E08 同一张表", 18, color(WHITE if step == 1 else MUTED, a_decl_2))
    # During steps 1..2, display live 8-episode series progression strip so right column stays alive
    if step in (1, 2):
        a_strip = smoothstep(1.8, 2.8, elapsed) if step == 1 else 1.0
        if a_strip > 0.02:
            draw.line((rx, 340, 1132, 340), fill=color(FAINT, a_strip), width=1)
            label(draw, (rx, 356), "一张表串起全专题八集：", 17, color(BLUE, a_strip), role="sans_bold")
            stages = ["E01 抽样", "E02 点估计", "E03 区间", "E04 检验", "E05 非参", "E06 方差分析", "E07 回归", "E08 设计"]
            for idx_s, st_txt in enumerate(stages):
                st_a = smoothstep(2.0 + idx_s * 0.45, 2.5 + idx_s * 0.45, elapsed) if step == 1 else 1.0
                if st_a <= 0.02:
                    continue
                col_s = GOLD if idx_s == 0 else MUTED
                sx = rx + (idx_s % 2) * 186
                sy = 388 + (idx_s // 2) * 30
                label(draw, (sx, sy), f"• {st_txt}", 16, color(col_s, st_a), role="sans_bold" if idx_s == 0 else "sans")

    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        draw.line((rx, 338, 1132, 338), fill=FAINT, width=1)
        label(draw, (rx, 354), "随机分配与分析单位：参与者本人", 19, color(WHITE, a4), role="sans_bold")
        label(draw, (rx, 384), "每人记录同一连续生理指标：", 17, color(MUTED, a4))
        label(draw, (rx + 12, 412), "基线测量  →  随访测量", 19, color(BLUE, a4), role="sans_bold")

    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        formula(draw, (rx, 464), r"X_i = Y_{\text{follow}, i} - Y_{\text{base}, i}", 24, color(GOLD, a5), anchor="lm", color_map=COLOR_MAP)

    if step >= 6:
        a6 = progress(elapsed, 0.55)
        label(draw, (rx, 504), "本集聚焦：C1-L01 至 C1-L06（6 人）", 18, color(GOLD, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: low_dose_six_numbers (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_low_dose_six_numbers(draw, step, elapsed, t):
    low = sim_data()["c1_low"]
    rows = low["participants"]

    heading(draw, "手算六人变化：SD 与 SE 的边界", size=44)
    subheading(draw, "中心 1 低剂量组（C1-L01 至 C1-L06 · 虚构示意数据）", right_text="n = 6 · 个人变化 = 随访 − 基线")

    # Left: Clean tabular readout (no box borders, just header underline)
    tx0, ty0 = 92, 224
    col_x = [tx0, tx0 + 106, tx0 + 196, tx0 + 286, tx0 + 372]
    headers = ["编号", "基线", "随访", "变化 X", "离差"]
    for cx, h in zip(col_x, headers):
        label(draw, (cx, ty0), h, 17, MUTED, role="sans_bold", anchor="lt")
    draw.line((tx0, ty0 + 28, tx0 + 448, ty0 + 28), fill=FAINT, width=1)

    for idx, p in enumerate(rows):
        ry = ty0 + 42 + idx * 42
        a_row = smoothstep(idx * 0.12, idx * 0.12 + 0.35, elapsed) if step == 0 else 1.0
        dev = p["change"] - 2
        label(draw, (col_x[0], ry), p["id"], 18, color(WHITE, a_row), role="math_bold")
        label(draw, (col_x[1], ry), str(p["baseline"]), 18, color(MUTED, a_row), role="math")
        label(draw, (col_x[2], ry), str(p["followup"]), 18, color(MUTED, a_row), role="math")
        ch_str = f"{p['change']:+d}"
        label(draw, (col_x[3], ry), ch_str, 19, color(GOLD, a_row), role="math_bold")
        if step >= 2:
            a2 = progress(elapsed, 0.5) if step == 2 else 1.0
            d_col = CORAL if dev < 0 else MINT
            label(draw, (col_x[4], ry), f"{dev:+d}", 19, color(d_col, a2), role="math_bold")

    # Right top: Number line [-4, +8] showing 6 points + mean + deviation bars
    nx0, ny_axis, nx1 = 602, 306, 1110
    vmin, vmax = -4.0, 8.0

    def nx(v: float) -> float:
        return nx0 + (v - vmin) / (vmax - vmin) * (nx1 - nx0)

    def _paint_line(d, m, s):
        d.line((*m(nx0, ny_axis), *m(nx1, ny_axis)), fill=(*FAINT, 220), width=max(2, int(2.0 * s)))
        # Ticks -3, -1, 1, 2, 3, 5, 7
        for tv in (-3, -1, 1, 2, 3, 5, 7):
            tx = nx(tv)
            d.line((*m(tx, ny_axis - 5), *m(tx, ny_axis + 5)), fill=(*FAINT, 220), width=max(1, int(1.5 * s)))
        # Mean vertical marker at 2 (step >= 1)
        if step >= 1:
            a1 = progress(elapsed, 0.5) if step == 1 else 1.0
            mx = nx(2.0)
            draw_dashed_line(d, m(mx, 222), m(mx, 336), (*WHITE, int(225 * a1)), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)
        # Deviation bars (step >= 2), cleanly raised above the dot axis so they never crowd the ticks
        if step >= 2:
            a2 = progress(elapsed, 0.6) if step == 2 else 1.0
            mx = nx(2.0)
            for idx, p in enumerate(rows):
                yv = 228 + idx * 10
                col = CORAL if p["change"] < 2 else MINT
                p_start = m(mx, yv)
                p_end = m(nx(p["change"]), yv)
                d.line((*p_start, *p_end), fill=(*col, int(215 * a2)), width=max(2, int(2.2 * s)))
        # 6 data points
        for p in rows:
            draw_dot_hi(d, m(nx(p["change"]), ny_axis), 6.2, GOLD, s, alpha=1.0, glow=True)

    aa_overlay(draw, (nx0 - 12, 214, nx1 + 14, 344), _paint_line)
    for tv in (-3, -1, 1, 3, 5, 7):
        label(draw, (nx(tv), ny_axis + 22), f"{tv:+d}", 15, GOLD, role="math", anchor="mm")
    if step >= 1:
        formula(draw, (nx(2.0), 210), r"\bar{x} = 2", 21, WHITE, anchor="mm", color_map=COLOR_MAP)

    # Right middle: Step-by-step exact hand calculation (generous vertical spacing)
    cx = 602
    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        formula(draw, (cx, 372), r"\bar{x} = \frac{-3-1+1+3+5+7}{6} = \frac{12}{6} = 2", 22, color(WHITE, a1), anchor="lm", color_map=COLOR_MAP)

    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        formula(draw, (cx, 430), r"\sum (x_i - \bar{x})^2 = 70,\quad s^2 = \frac{70}{6-1} = 14", 22, color(WHITE, a3), anchor="lm", color_map=COLOR_MAP)

    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        formula(draw, (cx, 488), r"s = \sqrt{14} \approx 3.742,\quad \text{SE} = \frac{s}{\sqrt{6}} \approx 1.528", 22, color(GOLD, a4), anchor="lm", color_map=COLOR_MAP)

    # Step 5+: Visual span comparison SD vs SE (left column bottom, y=506..556)
    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        def _bars(d, m, s):
            bx0 = 92.0
            # SD = 3.742 -> 240 px; SE = 1.528 -> 98 px
            w_sd = 240.0 * a5
            w_se = (1.528 / 3.742) * 240.0 * a5
            d.rounded_rectangle((*m(bx0, 504), *m(bx0 + w_sd, 520)), radius=4 * s, fill=(*BLUE, int(215 * a5)))
            d.rounded_rectangle((*m(bx0, 530), *m(bx0 + w_se, 546)), radius=4 * s, fill=(*GOLD, int(235 * a5)))
        aa_overlay(draw, (88, 500, 360, 554), _bars)
        label(draw, (346, 512), "SD = 3.742（患者个体差异）", 17, color(BLUE, a5), role="sans_bold", anchor="lm")
        label(draw, (346, 538), "SE = 1.528（组均值晃动幅度）", 17, color(GOLD, a5), role="sans_bold", anchor="lm")

    # Step 6..7: Explicit scope boundary line (x=92..1035, y=584)
    if step >= 6:
        a6 = progress(elapsed, 0.5) if step == 6 else 1.0
        draw.line((92, 566, 1030, 566), fill=color(CORAL, a6), width=1)
        msg = (
            "统计边界：均值 2 仅描述低剂量组自身平均变化；相对对照组的平均变化差留待 S5E04"
            if step >= 7
            else "统计边界：均值 2 与 SE = 1.528 只回答“低剂量组自身平均变了多少”"
        )
        label(draw, (92, 592), msg, 18, color(CORAL if step >= 7 else WHITE, a6), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 10: outro_bridge (5 steps: 0..4)
# ---------------------------------------------------------------------------


def draw_outro_bridge(draw, step, elapsed, t):
    if step == 4:
        # Minimalist pure-black full-screen closing quote
        a = progress(elapsed, 0.7)
        label(draw, (640, 290), "“单次样本只是一张随机快照；", 36, color(WHITE, a), role="serif_heavy", anchor="mm")
        label(draw, (640, 356), "抽样分布，才让我们真正看见样本背后晃动的尺度。”", 36, color(GOLD, a), role="serif_heavy", anchor="mm")
        label(draw, (640, 444), "钟形之外 · 数理统计专题《从样本到结论》S5E01", 19, color(MUTED, a), anchor="mm")
        return

    heading(draw, "全集收束与下集预告", size=44)
    subheading(draw, "从第 6 章抽样分布，走向第 7 章点估计与估计量评价", right_text="下一集：S5E02")

    # Left: Four pillars of S5E01
    pillars = [
        (BLUE, "① 参数 vs 统计量", "总体参数 (μ, σ²) 固定未知；统计量随每次抽样随机波动"),
        (GOLD, "② 平方根律", "样本均值无偏，标准误 SE = σ/√n；个体差异 σ 不随 n 变小"),
        (CORAL, "③ 正交几何", "均值轴 1 维 + 残差 (n−1) 维超平面 ⇒ 正态下均值与方差独立"),
        (MINT, "④ 三大分布同源", "独立标准正态派生 χ²（方差）、t（均值）、F（方差比）"),
    ]
    a_p = progress(elapsed, 0.55) if step == 0 else (0.55 if step >= 2 else 1.0)
    for idx, (col, title, desc) in enumerate(pillars):
        py = 232 + idx * 80
        draw.rectangle((92, py + 2, 98, py + 52), fill=color(col, a_p))
        label(draw, (114, py + 4), title, 21, color(col, a_p), role="sans_bold")
        label(draw, (114, py + 34), desc, 17, color(WHITE, a_p))

    # Right: S5E02 preview teaser (steps 1..3)
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        rx = 656
        draw.line((628, 224, 628, 540), fill=FAINT, width=1)
        label(draw, (rx, 232), "下集预告 · S5E02（第 7 章）", 21, color(GOLD, a1), role="sans_bold")
        label(draw, (rx, 266), "同一批数据，为什么能估出三个不同答案？", 20, color(WHITE, a1), role="sans_bold")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        # Mini number line showing U(0, theta) sample (2, 4, 5, 7) and 3 estimates (7, 8.75, 9)
        lx0, lx1, ly = 668, 1110, 392
        def tx(v: float) -> float:
            return lx0 + (v / 10.0) * (lx1 - lx0)

        def _teaser(d, m, s):
            d.line((*m(lx0, ly), *m(lx1, ly)), fill=(*FAINT, int(220 * a2)), width=max(2, int(2.0 * s)))
            for sv in (2, 4, 5, 7):
                draw_dot_hi(d, m(tx(sv), ly), 5.5, BLUE, s, alpha=a2, glow=True)
            # Three estimator markers (compact radius so 8.75 & 9 stay crisp and distinct)
            ests = [(7.0, CORAL), (8.75, MINT), (9.0, GOLD)]
            for ev, col in ests:
                ex = tx(ev)
                d.line((*m(ex, ly - 30), *m(ex, ly - 8)), fill=(*col, int(230 * a2)), width=max(2, int(2.2 * s)))
                draw_dot_hi(d, m(ex, ly - 34), 4.0, col, s, alpha=a2, glow=True)

        aa_overlay(draw, (lx0 - 12, ly - 52, lx1 + 16, ly + 20), _teaser)
        label(draw, (668, 314), "均匀分布样本 (2, 4, 5, 7) 估上界 θ：", 18, color(MUTED, a2))
        label(draw, (tx(7.0) - 24, 336), "MLE=7", 15, color(CORAL, a2), role="math_bold", anchor="mm")
        label(draw, (tx(8.75) - 18, 424), "无偏=8.75", 15, color(MINT, a2), role="math_bold", anchor="mm")
        label(draw, (tx(9.0) + 28, 334), "矩估计=9", 15, color(GOLD, a2), role="math_bold", anchor="mm")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (668, 468), "用三条对齐的抽样分布，直接比出：", 18, color(WHITE, a3))
        label(draw, (668, 502), "偏差（Bias） · 方差（Var） · 均方误差（MSE）", 19, color(MINT, a3), role="sans_bold")
