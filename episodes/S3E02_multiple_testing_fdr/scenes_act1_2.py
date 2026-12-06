"""Act 1 & Act 2 animated scenes for S3E02 (Dead Salmon through Leave-One-Out BH Proof)."""

import math

import numpy as np

import cinekit as ck

from .sim_check import (
    bh_monte_carlo_check,
    bh_worked_example,
    bonferroni_power_collapse,
    fwer_explosion_stats,
    norm_cdf,
    norm_ppf,
)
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
    draw_axis,
    draw_dashed_line,
    draw_salmon_fmri_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: salmon_hook (2009/2010 Dead Salmon fMRI -> 1936/1961 Bonferroni -> 1995 BH)
# ---------------------------------------------------------------------------


def draw_salmon_hook(draw, step, elapsed, t):
    heading(draw, "死三文鱼的“显著情绪”")
    subheading(draw, "从 2012 搞笑诺贝尔奖实验，到多重检验的百年破局", "第一幕 · 历史谜题")

    line_y = 468
    xs = [258, 610, 960]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 3:
        p1 = progress(elapsed, 0.70)
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=GOLD, width=3)
        p2 = progress(max(0.0, elapsed - 0.35), 0.70)
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=MINT, width=3)

    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    if step == 0:
        hot = 0.25 * progress(elapsed, 0.9)
    elif step == 1:
        hot = progress(elapsed, 0.55)
    elif step == 2:
        hot = 1.0 - progress(elapsed, 0.65)
    else:
        hot = 0.0

    def _paint_salmon_node(d, m, s):
        draw_salmon_fmri_hi(d, xs[0], 314, 172, 202, m, s, alpha=int(246 * a0), hot_intensity=hot, scan_phase=t)
        p0 = m(xs[0] - 7, line_y - 7)
        p1 = m(xs[0] + 7, line_y + 7)
        dot_col = CORAL if step == 1 else (MINT if step == 2 else BLUE)
        d.ellipse((*p0, *p1), fill=(*dot_col, int(255 * a0)))

    aa_overlay(draw, (148, 204, 368, 484), _paint_salmon_node)
    label(draw, (xs[0], 492), "2009 / 2012", 22, color(CORAL if step == 1 else BLUE, a0), role="math_bold", anchor="mt")
    label(draw, (xs[0], 522), "死三文鱼 fMRI", 21, color(WHITE, a0), role="sans_bold", anchor="mt")
    if step == 0:
        label(draw, (xs[0], 550), "Bennett 等：8,064 体素情绪测试", 15, color(MUTED, a0), role="sans", anchor="mt")
    elif step == 1:
        label(draw, (xs[0], 550), "未校正 p < 0.001 → 16 个活跃体素", 15, color(CORAL, 1.0), role="sans_bold", anchor="mt")
    else:
        label(draw, (xs[0], 550), "多重校正后：0 个显著体素", 15, color(MINT, 1.0), role="sans_bold", anchor="mt")

    if step <= 2:
        rx = 512
        label(draw, (rx, 240), "Bennett et al. (2009 / 2010) · 2012 搞笑诺贝尔神经科学奖", 18, MUTED, role="sans")
        draw.line((rx, 272, 1136, 272), fill=FAINT, width=1)

        a_s1 = progress(elapsed, 0.5) if step == 1 else (1.0 if step > 1 else 0.35)
        label(draw, (rx, 296), "扫描区域体素总数", 18, color(MUTED, a_s1), role="sans")
        label(draw, (rx + 250, 294), "m = 8,064", 24, color(GOLD, a_s1), role="math_bold")

        label(draw, (rx, 342), "未校正门槛 p < 0.001", 18, color(MUTED, a_s1), role="sans")
        label(draw, (rx + 250, 340), "纯随机期望 8.06 个假阳性", 20, color(CORAL if step >= 1 else MUTED, a_s1), role="sans_bold")

        if step >= 1:
            a_hit = progress(elapsed, 0.55) if step == 1 else 1.0
            label(draw, (rx, 392), "死鱼大脑与脊柱实测", 18, color(WHITE, a_hit), role="sans")
            if step == 1:
                label(draw, (rx + 250, 388), "16 个“显著活跃”体素！", 25, color(CORAL, a_hit), role="sans_bold")
            else:
                a_fix = progress(elapsed, 0.6)
                label(draw, (rx + 250, 388), "16 → 0 个（校正后归零）", 25, color(MINT, a_fix), role="sans_bold")
                label(
                    draw,
                    (rx, 444),
                    "结论：不是死鱼产生了共情，而是 8,064 次检验把噪声推过了红线。",
                    18,
                    color(WHITE, a_fix),
                    role="sans",
                )
    else:
        a1 = progress(elapsed, 0.65)
        paste_portrait(
            draw,
            "bonferroni",
            xs[1],
            314,
            width=172,
            height=202,
            alpha=a1,
            ring_color=GOLD,
            ring_alpha=175,
        )

        def _dot1(d, m, s):
            p0 = m(xs[1] - 7, line_y - 7)
            p1 = m(xs[1] + 7, line_y + 7)
            d.ellipse((*p0, *p1), fill=(*GOLD, int(255 * a1)))

        aa_overlay(draw, (xs[1] - 12, line_y - 12, xs[1] + 12, line_y + 12), _dot1)
        label(draw, (xs[1], 492), "1936 / 1961", 22, color(GOLD, a1), role="math_bold", anchor="mt")
        label(draw, (xs[1], 522), "邦弗朗尼 · 邓恩", 21, color(WHITE, a1), role="sans_bold", anchor="mt")
        label(draw, (xs[1], 550), "严防一错：α' = α / m", 15, color(MUTED, a1), role="sans", anchor="mt")

        a2 = progress(max(0.0, elapsed - 0.35), 0.65)
        paste_portrait(
            draw,
            "benjamini",
            xs[2],
            314,
            width=172,
            height=202,
            alpha=a2,
            ring_color=MINT,
            ring_alpha=185,
        )

        def _dot2(d, m, s):
            p0 = m(xs[2] - 7, line_y - 7)
            p1 = m(xs[2] + 7, line_y + 7)
            d.ellipse((*p0, *p1), fill=(*MINT, int(255 * a2)))

        aa_overlay(draw, (xs[2] - 12, line_y - 12, xs[2] + 12, line_y + 12), _dot2)
        label(draw, (xs[2], 492), "1995", 22, color(MINT, a2), role="math_bold", anchor="mt")
        label(draw, (xs[2], 522), "本杰明尼 · 霍赫伯格", 21, color(WHITE, a2), role="sans_bold", anchor="mt")
        label(draw, (xs[2], 550), "假发现率 FDR 与阶梯斜线", 15, color(MUTED, a2), role="sans", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 2: fwer_explosion (FWER = 1 - (1 - alpha)^m + 10x10 null grid + 20,000 genes)
# ---------------------------------------------------------------------------


def draw_fwer_explosion(draw, step, elapsed, t):
    heading(draw, "多重检验的假阳性爆炸")
    subheading(draw, "单次 α = 5% 看似安全，重复 m 次就会雪崩", "第一幕 · 直觉冲突")

    _ = fwer_explosion_stats()
    box = (112, 272, 654, 542)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.2, "20"), (0.5, "50"), (1.0, "100")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="同时检验数 m",
        y_label="FWER（至少 1 次假阳性）",
    )

    x0, y0, x1, y1 = box
    a_f = progress(elapsed, 0.5) if step == 1 else (1.0 if step >= 1 else 0.55)
    formula(draw, (112, 224), "FWER = 1 - (1 - α)^m", 30, fill=color(WHITE, a_f), anchor="lm")
    label(draw, (482, 224), "(α = 0.05)", 20, color(CORAL, a_f), role="math", anchor="lm")

    if step == 0:
        m_max = 1.0 + 4.0 * progress(elapsed, 0.8)
    elif step == 1:
        m_max = 5.0 + 15.0 * progress(elapsed, 0.9)
    elif step == 2:
        m_max = 20.0 + 80.0 * progress(elapsed, 1.4)
    else:
        m_max = 100.0

    def _paint_fwer_curve(d, m_fn, s):
        y_05 = y1 - 0.05 * (y1 - y0)
        draw_dashed_line(d, m_fn(x0, y_05), m_fn(x1, y_05), (*BLUE, 130), width=max(1, int(1.5 * s)), dash=8 * s, gap=6 * s)

        n_pts = 160
        ms = np.linspace(0.0, m_max, n_pts)
        pts = []
        for mv in ms:
            fv = 1.0 - (1.0 - 0.05) ** mv
            px = x0 + (mv / 100.0) * (x1 - x0)
            py = y1 - fv * (y1 - y0)
            pts.append(m_fn(px, py))

        if len(pts) >= 2:
            poly = pts + [m_fn(x0 + (m_max / 100.0) * (x1 - x0), y1), m_fn(x0, y1)]
            d.polygon(poly, fill=(*CORAL, 36))
            d.line(pts, fill=(*CORAL, 245), width=max(2, int(3.2 * s)), joint="curve")

        milestones = [(1, 0.050), (20, 0.6415), (50, 0.9231), (100, 0.9941)]
        for mv, fv in milestones:
            if m_max >= mv - 0.1:
                px = x0 + (mv / 100.0) * (x1 - x0)
                py = y1 - fv * (y1 - y0)
                r = 5.5
                d.ellipse((*m_fn(px - r, py - r), *m_fn(px + r, py + r)), fill=(*GOLD, 255), outline=(*INK, 255), width=max(1, int(1.5 * s)))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 12, y1 + 8), _paint_fwer_curve)

    if m_max >= 19.5:
        px20 = x0 + 0.20 * (x1 - x0)
        py20 = y1 - 0.6415 * (y1 - y0)
        label(draw, (px20 + 12, py20 + 4), "m=20: 64.2%", 17, GOLD, role="math_bold", anchor="lm")
    if m_max >= 49.5:
        px50 = x0 + 0.50 * (x1 - x0)
        py50 = y1 - 0.9231 * (y1 - y0)
        label(draw, (px50 + 6, py50 + 22), "m=50: 92.3%", 17, GOLD, role="math_bold", anchor="lm")
    if m_max >= 99.0:
        px100 = x0 + 1.00 * (x1 - x0)
        py100 = y1 - 0.9941 * (y1 - y0)
        label(draw, (px100 - 10, py100 + 26), "m=100: 99.4%", 17, CORAL, role="math_bold", anchor="rm")

    # Right panel: compact 10x10 null hypothesis matrix kept well clear of Little Sigma (x <= 1085)
    rx0, ry0 = 732, 224
    label(draw, (rx0, ry0 - 6), "100 个纯噪声零假设（真实效应 = 0）", 18, WHITE, role="sans_bold")

    fp_cells = {7, 24, 48, 71, 89}
    cell_size = 21
    gap = 5
    grid_x0, grid_y0 = rx0, ry0 + 28
    visible_cells = 1 if step == 0 else (20 if step == 1 else 100)

    def _paint_grid(d, m_fn, s):
        for idx in range(100):
            r, c = divmod(idx, 10)
            cx = grid_x0 + c * (cell_size + gap)
            cy = grid_y0 + r * (cell_size + gap)
            if idx < visible_cells:
                if idx in fp_cells and step >= 1:
                    fill_col = (*CORAL, 235)
                    out_col = (*WHITE, 190)
                else:
                    fill_col = (*BLUE, 96)
                    out_col = (*BLUE, 185)
            else:
                fill_col = (*FAINT, 24)
                out_col = (*FAINT, 70)
            p0 = m_fn(cx, cy)
            p1 = m_fn(cx + cell_size, cy + cell_size)
            d.rounded_rectangle((*p0, *p1), radius=4 * s, fill=fill_col, outline=out_col, width=max(1, int(1.2 * s)))

    aa_overlay(draw, (grid_x0 - 4, grid_y0 - 4, grid_x0 + 268, grid_y0 + 268), _paint_grid)

    if step >= 2:
        label(draw, (grid_x0 + 278, grid_y0 + 36), "■ 假阳性", 16, CORAL, role="sans_bold")
        label(draw, (grid_x0 + 278, grid_y0 + 68), "■ 正确保留", 16, BLUE, role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx0, 528, 1082, 528), fill=FAINT, width=1)
        label(draw, (rx0, 540), "m = 20,000 个纯噪声基因（α = 5%）", 17, color(MUTED, a3), role="sans")
        label(draw, (rx0, 568), "→ 期望平白蹦出 1,000 个假阳性！", 20, color(CORAL, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: bonferroni_proof (Union Bound 1-line proof + Power Collapse curve)
# ---------------------------------------------------------------------------


def draw_bonferroni_proof(draw, step, elapsed, t):
    heading(draw, "Bonferroni 校正与保守代价")
    subheading(draw, "并集界一步锁死 FWER，却让高通量检验效能雪崩", "第二幕 · 严格推导")

    # Left column: 3-line Union Bound derivation (kept strictly x <= 645)
    lx = 88
    label(draw, (lx, 212), "1936 邦弗朗尼 / 1961 邓恩 · 并集界证明", 19, GOLD, role="sans_bold")
    draw.line((lx, 242, 622, 242), fill=FAINT, width=1)

    a0 = progress(elapsed, 0.5) if step == 0 else 1.0
    label(draw, (lx, 260), "目标：把单次门槛压到 α'，控制至少一次错：", 18, color(MUTED, a0), role="sans")
    formula(draw, (lx, 308), "FWER = P( ∪_{i∈H_0} { p_i ≤ α' } )", 25, fill=color(WHITE, a0), anchor="lm")

    if step >= 1:
        a1 = progress(elapsed, 0.6) if step == 1 else 1.0
        label(draw, (lx, 354), "由概率并集界（无需假设各检验独立！）：", 17, color(BLUE, a1), role="sans")
        formula(draw, (lx + 12, 400), "≤ ∑_{i∈H_0} P(p_i ≤ α') = m_0 · α' ≤ m · α'", 23, fill=color(WHITE, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.6) if step == 2 else 1.0
        draw.line((lx, 444, 622, 444), fill=color(GOLD, a2 * 0.7), width=1)
        label(draw, (lx, 462), "只需令单个检验门槛除以总数 m：", 18, color(GOLD, a2), role="sans_bold")
        formula(draw, (lx, 512), "α' = α / m   →   FWER ≤ m · (α / m) = α", 25, fill=color(MINT, a2), anchor="lm")
        label(draw, (lx, 558), "零依赖假设：无论基因正相关还是负相关，永远安全。", 17, color(MUTED, a2), role="sans")

    # Right column: Bonferroni Power Collapse (log10(m) from 0 to 6)
    bp = bonferroni_power_collapse()
    rows = bp["rows"]
    box = (728, 276, 1138, 496)
    a_r = 1.0 if step >= 3 else (0.55 if step == 2 else 0.22)
    label(draw, (716, 206), "保守代价：真实信号 Z ~ N(3.5, 1) 的检验效能", 18, color(CORAL if step >= 3 else MUTED, a_r), role="sans_bold")
    draw_axis(
        draw,
        box,
        x_ticks=[],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="",
        y_label="检验效能 Power",
    )
    # Render logarithmic X ticks via Cambria Math formula() so 10^6 has crisp true superscript (zero tofu!)
    for ratio, expr in ((0.0, "1"), (1.0 / 3.0, "10^2"), (2.0 / 3.0, "10^4"), (1.0, "10^6")):
        tx = box[0] + (box[2] - box[0]) * ratio
        draw.line((tx, box[3], tx, box[3] + 6), fill=FAINT, width=2)
        formula(draw, (tx, box[3] + 22), expr, 16, fill=MUTED, anchor="mm")
    label(draw, ((box[0] + box[2]) / 2, box[3] + 46), "检验总数 m（对数刻度）", 16, MUTED, role="sans", anchor="mt")

    x0, y0, x1, y1 = box
    sweep = progress(elapsed, 1.35) if step == 3 else (0.0 if step < 3 else 1.0)
    lm20k = math.log10(20000)
    px20k = x0 + (lm20k / 6.0) * (x1 - x0)
    py20k = y1 - 0.113 * (y1 - y0)
    px1m = x1
    py1m = y1 - 0.026 * (y1 - y0)

    def _paint_power_curve(d, m_fn, s):
        if a_r < 0.25:
            return
        max_logm = 6.0 * (sweep if step == 3 else (0.35 if step == 2 else 0.1))
        ms_log = np.linspace(0.0, max(0.05, max_logm), 140)

        pts = []
        for lm in ms_log:
            mv = 10.0 ** lm
            zc = norm_ppf(1.0 - (0.05 / mv) / 2.0)
            pw = (1.0 - norm_cdf(zc - 3.5)) + norm_cdf(-zc - 3.5)
            px = x0 + (lm / 6.0) * (x1 - x0)
            py = y1 - pw * (y1 - y0)
            pts.append(m_fn(px, py))

        if len(pts) >= 2:
            poly = pts + [m_fn(x0 + (max_logm / 6.0) * (x1 - x0), y1), m_fn(x0, y1)]
            d.polygon(poly, fill=(*CORAL, int(36 * a_r)))
            d.line(pts, fill=(*CORAL, int(245 * a_r)), width=max(2, int(3.2 * s)), joint="curve")

        # Leader lines terminate cleanly 8px below each callout's second text line (zero line-through-text!)
        if step >= 3 and max_logm >= lm20k - 0.02:
            d.line((*m_fn(px20k, py20k - 7), *m_fn(px20k - 14, py20k - 106)), fill=(*CORAL, 185), width=max(1, int(1.5 * s)))
        if step >= 3 and max_logm >= 5.95:
            d.line((*m_fn(px1m, py1m - 7), *m_fn(px1m - 18, py1m - 54)), fill=(*GOLD, 185), width=max(1, int(1.5 * s)))

        for row in (rows[0], rows[5], rows[6]):
            lm = math.log10(row["m"])
            if max_logm >= lm - 0.02:
                px = x0 + (lm / 6.0) * (x1 - x0)
                py = y1 - row["power"] * (y1 - y0)
                r = 5.5
                d.ellipse((*m_fn(px - r, py - r), *m_fn(px + r, py + r)), fill=(*GOLD, int(255 * a_r)), outline=(*INK, 255), width=max(1, int(1.5 * s)))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 12, y1 + 8), _paint_power_curve)

    if step >= 3:
        px1 = x0
        py1 = y1 - 0.938 * (y1 - y0)
        label(draw, (px1 + 14, py1 - 4), "m=1: 93.8%", 16, MINT, role="math_bold", anchor="lm")

        if sweep >= lm20k / 6.0 - 0.02:
            label(draw, (px20k - 14, py20k - 144), "2万基因: 11.3%", 16, CORAL, role="sans_bold", anchor="mm")
            formula(draw, (px20k - 14, py20k - 122), "α' = 2.5×10^{-6}", 15, fill=MUTED, anchor="mm")

        if sweep >= 0.98:
            label(draw, (px1m - 6, py1m - 92), "百万位点: 2.6%", 16, GOLD, role="sans_bold", anchor="rm")
            formula(draw, (px1m - 6, py1m - 70), "α' = 5×10^{-8}", 15, fill=MUTED, anchor="rm")


# ---------------------------------------------------------------------------
# Scene 4: fwer_vs_fdr (2x2 Benjamini-Hochberg table + FWER vs FDR side-by-side)
# ---------------------------------------------------------------------------


def draw_fwer_vs_fdr(draw, step, elapsed, t):
    heading(draw, "范式革命：从 FWER 到 FDR")
    subheading(draw, "1995 年 Benjamini & Hochberg 改写了“犯错”的定义", "第二幕 · 核心思想")

    tx0, ty0 = 128, 202
    col_x = [tx0, tx0 + 250, tx0 + 490, tx0 + 730, tx0 + 910]
    row_y = [ty0, ty0 + 40, ty0 + 102, ty0 + 164, ty0 + 206]

    a_tbl = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.45)

    draw.line((col_x[0], row_y[0], col_x[4], row_y[0]), fill=color(MUTED, a_tbl), width=2)
    draw.line((col_x[0], row_y[1], col_x[4], row_y[1]), fill=color(FAINT, a_tbl), width=1)
    draw.line((col_x[0], row_y[3], col_x[4], row_y[3]), fill=color(FAINT, a_tbl), width=1)
    draw.line((col_x[0], row_y[4], col_x[4], row_y[4]), fill=color(MUTED, a_tbl), width=2)

    label(draw, ((col_x[0] + col_x[1]) / 2, row_y[0] + 22), "真实状态 \\ 检验结论", 17, color(MUTED, a_tbl), anchor="mm")
    label(draw, ((col_x[1] + col_x[2]) / 2, row_y[0] + 22), "保留（不显著）", 18, color(MUTED, a_tbl), role="sans_bold", anchor="mm")
    label(draw, ((col_x[2] + col_x[3]) / 2, row_y[0] + 22), "拒绝（宣布发现）", 18, color(WHITE, a_tbl), role="sans_bold", anchor="mm")
    label(draw, ((col_x[3] + col_x[4]) / 2, row_y[0] + 22), "合计", 18, color(GOLD, a_tbl), role="sans_bold", anchor="mm")

    # Row 1: H0 true (use formula for crisp H_0, zero tofu boxes)
    formula(draw, ((col_x[0] + col_x[1]) / 2, row_y[1] + 32), "H_0 为真（纯噪声）", 19, fill=color(BLUE, a_tbl), anchor="mm")
    label(draw, ((col_x[1] + col_x[2]) / 2, row_y[1] + 32), "U（正确保留）", 18, color(MUTED, a_tbl), anchor="mm")
    label(draw, ((col_x[2] + col_x[3]) / 2, row_y[1] + 22), "V", 28, color(CORAL, a_tbl), role="math_bold", anchor="mm")
    label(draw, ((col_x[2] + col_x[3]) / 2, row_y[1] + 49), "假发现（假阳性）", 15, color(CORAL, a_tbl), anchor="mm")
    formula(draw, ((col_x[3] + col_x[4]) / 2, row_y[1] + 32), "m_0", 24, fill=color(BLUE, a_tbl), anchor="mm")

    # Row 2: H1 true
    formula(draw, ((col_x[0] + col_x[1]) / 2, row_y[2] + 32), "H_1 为真（真实信号）", 19, fill=color(MINT, a_tbl), anchor="mm")
    label(draw, ((col_x[1] + col_x[2]) / 2, row_y[2] + 32), "T（漏检 / 假阴性）", 18, color(MUTED, a_tbl), anchor="mm")
    label(draw, ((col_x[2] + col_x[3]) / 2, row_y[2] + 22), "S", 28, color(MINT, a_tbl), role="math_bold", anchor="mm")
    label(draw, ((col_x[2] + col_x[3]) / 2, row_y[2] + 49), "真发现（真阳性）", 15, color(MINT, a_tbl), anchor="mm")
    formula(draw, ((col_x[3] + col_x[4]) / 2, row_y[2] + 32), "m_1", 24, fill=color(MINT, a_tbl), anchor="mm")

    # Total row
    label(draw, ((col_x[0] + col_x[1]) / 2, row_y[3] + 22), "合计", 18, color(WHITE, a_tbl), role="sans_bold", anchor="mm")
    formula(draw, ((col_x[1] + col_x[2]) / 2, row_y[3] + 22), "m - R", 20, fill=color(MUTED, a_tbl), anchor="mm")
    formula(draw, ((col_x[2] + col_x[3]) / 2, row_y[3] + 22), "R = V + S", 24, fill=color(WHITE, a_tbl), anchor="mm")
    formula(draw, ((col_x[3] + col_x[4]) / 2, row_y[3] + 22), "m", 24, fill=color(GOLD, a_tbl), anchor="mm")

    # Bottom: Contrast FWER vs FDR (generous vertical breathing room between heading and fraction numerator V)
    y_bot = 434
    a_left = 1.0
    label(draw, (118, y_bot), "传统目标 · 族错误率（FWER）", 20, color(CORAL, a_left), role="sans_bold")
    formula(draw, (118, y_bot + 72), "FWER = P( V ≥ 1 )", 31, fill=color(WHITE, a_left), anchor="lm")
    label(draw, (118, y_bot + 124), "零容忍：整批名单里混入 1 个假货就算失败", 17, color(MUTED, a_left), role="sans")

    draw.line((584, y_bot - 4, 584, y_bot + 144), fill=FAINT, width=1)

    if step >= 2:
        a_right = progress(elapsed, 0.65)
        rx = 616
        label(draw, (rx, y_bot), "1995 新目标 · 假发现率（FDR）", 20, color(MINT, a_right), role="sans_bold")
        label(draw, (rx, y_bot + 72), "FDR = E", 31, color(WHITE, a_right), role="math_bold", anchor="lm")
        label(draw, (rx + 122, y_bot + 72), "[", 35, color(MUTED, a_right), role="math", anchor="lm")
        ck.draw_fraction(
            draw,
            rx + 198,
            y_bot + 72,
            lambda cx, cy: label(draw, (cx, cy), "V", 26, color(CORAL, a_right), role="math_bold", anchor="mm"),
            lambda cx, cy: formula(draw, (cx, cy), "max(R, 1)", 21, fill=color(MINT, a_right), anchor="mm"),
            bar_half_w=52,
            bar_color=(*WHITE, int(235 * a_right)),
            num_dy=-20,
            den_dy=20,
            bar_width=2,
        )
        label(draw, (rx + 256, y_bot + 72), "]", 35, color(MUTED, a_right), role="math", anchor="lm")
        formula(draw, (rx + 280, y_bot + 72), "≤ q", 31, fill=color(GOLD, a_right), anchor="lm")
        label(draw, (rx, y_bot + 124), "高通量思维：控制名单里假货的平均占比 ≤ q", 17, color(MINT, a_right), role="sans")


# ---------------------------------------------------------------------------
# Scene 5: bh_stepup (Worked m=10, q=0.10 example showing k=4 miss & k*=5 rescue)
# ---------------------------------------------------------------------------


def draw_bh_stepup(draw, step, elapsed, t):
    heading(draw, "BH 阶梯排序法与最大 k*")
    subheading(draw, "教学算例：m = 10 个检验，容忍上限 q = 0.10", "第二幕 · 算法机制")

    ex = bh_worked_example()
    ps = ex["p_sorted"]
    q_vals = ex["q_vals"]
    y_max = 0.16
    box = (114, 248, 744, 536)
    x0, y0, x1, y1 = box

    draw_axis(
        draw,
        box,
        x_ticks=[(k / 10.0, str(k)) for k in range(1, 11)],
        y_ticks=[(0.0, "0"), (0.25, "0.04"), (0.50, "0.08"), (0.75, "0.12"), (1.0, "0.16")],
        x_label="排序下标 k（按 p 值升序排列）",
        y_label="",
    )
    formula(draw, (x0, y0 - 16), "排序后的 p_{(k)}", 18, fill=MUTED, anchor="lb")

    def pt_xy(k_idx, p_val):
        px = x0 + (k_idx / 10.0) * (x1 - x0)
        py = y1 - min(p_val, y_max) / y_max * (y1 - y0)
        return px, py

    def _paint_bh_chart(d, m_fn, s):
        # Step >= 3: Draw ultra-soft borderless mint band UNDER the diagonal line so BH line stays full brightness
        if step >= 3:
            a3 = progress(elapsed, 0.65)
            kx5, _ = pt_xy(5, 0.0)
            r0 = m_fn(x0 + 14, y0 + 8)
            r1 = m_fn(kx5 + 20, y1 - 2)
            d.rectangle((*r0, *r1), fill=(*MINT, int(20 * a3)))
            draw_dashed_line(
                d,
                m_fn(kx5 + 20, y0 + 8),
                m_fn(kx5 + 20, y1 - 2),
                (*MINT, int(110 * a3)),
                width=max(1, int(1.4 * s)),
                dash=6 * s,
                gap=6 * s,
            )

        if step >= 1:
            a1 = progress(elapsed, 0.6) if step == 1 else 1.0
            y_bonf = y1 - (0.010 / y_max) * (y1 - y0)
            draw_dashed_line(
                d,
                m_fn(x0, y_bonf),
                m_fn(x1, y_bonf),
                (*GOLD, int(195 * a1)),
                width=max(2, int(2.0 * s)),
                dash=9 * s,
                gap=6 * s,
            )
            p_diag0 = m_fn(x0, y1)
            p_diag1 = m_fn(x1, y1 - (0.10 / y_max) * (y1 - y0))
            d.line((*p_diag0, *p_diag1), fill=(*MINT, int(255 * a1)), width=max(2, int(3.2 * s)))

        reveal_n = int(round(10 * progress(elapsed, 0.85))) if step == 0 else 10
        for idx in range(reveal_n):
            k = idx + 1
            pv = float(ps[idx])
            px, py = pt_xy(k, pv)
            if pv <= y_max:
                if step >= 3 and k <= 5:
                    col = MINT
                elif step == 2 and k == 4:
                    col = CORAL
                elif step == 2 and k == 5:
                    col = MINT
                elif step == 1 and k <= 2:
                    col = GOLD
                else:
                    col = BLUE if k <= 5 else MUTED

                if step >= 2 and k in (4, 5):
                    th_y = y1 - ((k / 10.0) * 0.10 / y_max) * (y1 - y0)
                    d.line((*m_fn(px, py), *m_fn(px, th_y)), fill=(*col, 225), width=max(1, int(2.0 * s)))

                rad = 7.2 if (step >= 2 and k in (4, 5)) else 5.8
                d.ellipse(
                    (*m_fn(px - rad, py - rad), *m_fn(px + rad, py + rad)),
                    fill=(*col, 250),
                    outline=(*INK, 255),
                    width=max(1, int(1.6 * s)),
                )
            else:
                # Upward triangle marker clearly indicating p > 0.16 out-of-range (never misleading flat dots!)
                tri = [m_fn(px, y0 + 2), m_fn(px - 6, y0 + 13), m_fn(px + 6, y0 + 13)]
                d.polygon(tri, fill=(*MUTED, 175))

        # Crisp short pointer lines for k=4 and k*=5 callouts
        if step >= 2:
            px4, py4 = pt_xy(4, 0.042)
            px5, py5 = pt_xy(5, 0.048)
            d.line((*m_fn(px4 - 10, py4 - 16), *m_fn(px4 - 3, py4 - 5)), fill=(*(CORAL if step == 2 else MUTED), 200), width=max(1, int(1.5 * s)))
            d.line((*m_fn(px5 + 24, py5 + 4), *m_fn(px5 + 9, py5 + 1)), fill=(*MINT, 220), width=max(1, int(1.6 * s)))

    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 24, y1 + 12), _paint_bh_chart)

    # Clear annotation for the 3 out-of-range triangles (k = 8, 9, 10)
    label(draw, (x1 - 2, y0 + 20), "▲ k=8..10 超出视野 (p > 0.16)", 13, MUTED, role="sans", anchor="rt")

    if step >= 1:
        y_bonf = y1 - (0.010 / y_max) * (y1 - y0)
        label(draw, (x1 - 4, y_bonf - 16), "Bonferroni = 0.010（仅 2 个）", 15, GOLD, role="sans", anchor="rm")
        y_bh10 = y1 - (0.10 / y_max) * (y1 - y0)
        label(draw, (x1 - 4, y_bh10 - 18), "BH 斜线 y = (k/m)·q", 16, MINT, role="sans_bold", anchor="rm")

    if step >= 2:
        px4, py4 = pt_xy(4, 0.042)
        px5, py5 = pt_xy(5, 0.048)
        label(draw, (px4 - 10, py4 - 22), "k=4 略超", 15, CORAL if step == 2 else MUTED, role="sans_bold", anchor="rm")
        label(draw, (px5 + 26, py5 + 4), "k*=5 落回线下！", 16, MINT, role="sans_bold", anchor="lm")

    # Right panel: Compact ranked table (k = 1..6) + q-value formula
    rx = 788
    label(draw, (rx, 212), "前 6 个排序结果（q = 0.10）", 19, WHITE, role="sans_bold")
    draw.line((rx, 242, 1172, 242), fill=FAINT, width=1)
    headers = [("k", rx + 12), ("p(k)", rx + 74), ("(k/m)q", rx + 162), ("q 值", rx + 258), ("BH", rx + 332)]
    for htxt, hx in headers:
        label(draw, (hx, 256), htxt, 16, MUTED, role="sans_bold", anchor="mm")
    draw.line((rx, 272, 1172, 272), fill=FAINT, width=1)

    for idx in range(6):
        k = idx + 1
        ry = 294 + idx * 34
        pv = float(ps[idx])
        th = (k / 10.0) * 0.10
        qv = float(q_vals[idx])
        is_rej = k <= 5
        row_col = MINT if (step >= 3 and is_rej) else (CORAL if (step == 2 and k == 4) else WHITE)
        if k == 6:
            row_col = MUTED
        label(draw, (rx + 12, ry), str(k), 17, row_col, role="math_bold", anchor="mm")
        label(draw, (rx + 74, ry), f"{pv:.3f}", 17, row_col, role="math", anchor="mm")
        label(draw, (rx + 162, ry), f"{th:.3f}", 17, GOLD if step >= 1 else FAINT, role="math", anchor="mm")
        label(draw, (rx + 258, ry), f"{qv:.3f}" if step >= 3 else "—", 17, VIOLET if (step >= 3 and is_rej) else MUTED, role="math", anchor="mm")
        verdict = "拒绝" if (step >= 3 and is_rej) else ("略超" if (step == 2 and k == 4) else ("过关" if (step >= 2 and k <= 5) else "—"))
        label(draw, (rx + 332, ry), verdict, 16, MINT if verdict in ("拒绝", "过关") else (CORAL if verdict == "略超" else MUTED), role="sans_bold", anchor="mm")

    if step >= 3:
        a3 = progress(elapsed, 0.6)
        draw.line((rx, 502, 1106, 502), fill=FAINT, width=1)
        label(draw, (rx, 514), "BH 校正 q 值（右向左取最小）：", 16, color(VIOLET, a3), role="sans_bold")
        formula(draw, (rx, 550), "q_{(k)} = min_{j≥k} (m/j)·p_{(j)}", 22, fill=color(WHITE, a3), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 6: bh_intuition (p-value histogram -> mt / R(t) <= q -> BH line)
# ---------------------------------------------------------------------------


def draw_bh_intuition(draw, step, elapsed, t):
    heading(draw, "为什么恰好是这条斜线？")
    subheading(draw, "从 p 值混合分布直方图，一眼看穿 BH 门槛的几何来源", "第二幕 · 几何直觉")

    box = (112, 260, 622, 534)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.2, "0.2"), (0.5, "0.5"), (1.0, "1.0")],
        y_ticks=[(0.0, "0"), (1.0, "频数")],
        x_label="观测到的 p 值",
        y_label="检验个数分布",
    )

    n_bins = 20
    null_h = 0.28
    sig_extra = [0.64, 0.28, 0.11, 0.04, 0.015] + [0.0] * 15
    t_cut = 0.20 if step >= 1 else 0.12

    def _paint_hist(d, m_fn, s):
        bw = (x1 - x0) / n_bins
        for i in range(n_bins):
            bx0 = x0 + i * bw + 2
            bx1 = x0 + (i + 1) * bw - 2
            left_of_t = ((i + 0.5) / n_bins) <= t_cut

            y_null_top = y1 - null_h * (y1 - y0)
            n_fill = (*CORAL, 155) if (left_of_t and step >= 1) else (*BLUE, 118)
            n_out = (*CORAL, 235) if (left_of_t and step >= 1) else (*BLUE, 200)
            d.rectangle((*m_fn(bx0, y_null_top), *m_fn(bx1, y1)), fill=n_fill, outline=n_out, width=max(1, int(1.2 * s)))

            if sig_extra[i] > 0.001:
                y_sig_top = y_null_top - sig_extra[i] * (y1 - y0)
                s_fill = (*MINT, 175) if left_of_t else (*MINT, 85)
                d.rectangle((*m_fn(bx0, y_sig_top), *m_fn(bx1, y_null_top)), fill=s_fill, outline=(*MINT, 230), width=max(1, int(1.2 * s)))

        if step >= 1:
            tx = x0 + t_cut * (x1 - x0)
            draw_dashed_line(d, m_fn(tx, y0 - 4), m_fn(tx, y1), (*GOLD, 240), width=max(2, int(2.4 * s)), dash=8 * s, gap=5 * s)

    aa_overlay(draw, (x0 - 8, y0 - 12, x1 + 8, y1 + 8), _paint_hist)

    label(draw, (372, 286), "■ 真实信号（扎堆 p ≈ 0）", 16, MINT, role="sans_bold")
    formula(draw, (372, 322), "■ 纯噪声 H_0 ~ U(0, 1)", 17, fill=BLUE, anchor="lm")
    if step >= 1:
        formula(draw, (372, 354), "■ 门槛 t 左假阳性 ≈ m_0·t", 17, fill=CORAL, anchor="lm")
        tx = x0 + t_cut * (x1 - x0)
        label(draw, (tx + 8, 250), "门槛 t", 18, GOLD, role="sans_bold", anchor="lt")

    rx = 678
    label(draw, (rx, 224), "三行推出 BH 斜线", 21, GOLD, role="sans_bold")
    draw.line((rx, 256, 1146, 256), fill=FAINT, width=1)

    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)
    formula(draw, (rx, 284), "1. 门槛 t 下，左侧假阳性期望约 m_0·t ≤ m·t：", 18, fill=color(MUTED, a1), anchor="lm")
    label(draw, (rx, 342), "FDP(t) ≈", 25, color(WHITE, a1), role="math_bold", anchor="lm")
    ck.draw_fraction(
        draw,
        rx + 174,
        342,
        lambda cx, cy: formula(draw, (cx, cy), "m_0 · t", 23, fill=color(CORAL, a1), anchor="mm"),
        lambda cx, cy: formula(draw, (cx, cy), "R(t)", 23, fill=color(MINT, a1), anchor="mm"),
        bar_half_w=46,
        bar_color=(*WHITE, int(230 * a1)),
        num_dy=-19,
        den_dy=19,
        bar_width=2,
    )
    label(draw, (rx + 238, 342), "≤", 27, color(WHITE, a1), role="math", anchor="lm")
    ck.draw_fraction(
        draw,
        rx + 318,
        342,
        lambda cx, cy: formula(draw, (cx, cy), "m · t", 23, fill=color(GOLD, a1), anchor="mm"),
        lambda cx, cy: formula(draw, (cx, cy), "R(t)", 23, fill=color(MINT, a1), anchor="mm"),
        bar_half_w=42,
        bar_color=(*WHITE, int(230 * a1)),
        num_dy=-19,
        den_dy=19,
        bar_width=2,
    )

    if step >= 2:
        a2 = progress(elapsed, 0.65)
        label(draw, (rx, 396), "2. 要求这批假货比例不超过上限 q，移项：", 18, color(MUTED, a2), role="sans")
        formula(draw, (rx, 444), "m · t / R(t) ≤ q   →   t ≤ (R(t) / m) · q", 25, fill=color(WHITE, a2), anchor="lm")

        draw.line((rx, 480, 1106, 480), fill=color(MINT, a2 * 0.7), width=1)
        formula(draw, (rx, 504), "3. 取 t = p_{(k)} 时，恰好 R = k：", 19, fill=color(MINT, a2), anchor="lm")
        formula(draw, (rx, 548), "p_{(k)} ≤ (k / m) · q", 33, fill=color(MINT, a2), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 7: bh_proof (4-line Leave-One-Out zero-skip proof + 5,000-rep MC check)
# ---------------------------------------------------------------------------


def draw_bh_proof(draw, step, elapsed, t):
    heading(draw, "留一法四行零跳步证明")
    formula(draw, (86, 174), "独立情形下精确证明 BH 过程满足 FDR = (m_0 / m) · q ≤ q", 20, fill=MUTED, anchor="lm")
    label(draw, (1192, 167), "第二幕 · 绝杀推导", 18, MUTED, role="sans", anchor="rt")

    lx = 90
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.40)
    label(draw, (lx, 206), "① 拆解：把 V 写成所有真零假设被拒示性函数之和", 17, color(BLUE if step == 1 else MUTED, a1), role="sans_bold")
    label(draw, (lx, 254), "FDR =", 25, color(WHITE, a1), role="math_bold", anchor="lm")
    formula(draw, (lx + 90, 254), "∑_{i∈H_0} E", 24, fill=color(WHITE, a1), anchor="lm")
    label(draw, (lx + 186, 254), "[", 32, color(MUTED, a1), role="math", anchor="lm")
    ck.draw_fraction(
        draw,
        lx + 276,
        254,
        lambda cx, cy: formula(draw, (cx, cy), "1(p_i 被拒绝)", 21, fill=color(CORAL, a1), anchor="mm"),
        lambda cx, cy: formula(draw, (cx, cy), "max(R, 1)", 20, fill=color(MINT, a1), anchor="mm"),
        bar_half_w=76,
        bar_color=(*WHITE, int(230 * a1)),
        num_dy=-18,
        den_dy=18,
        bar_width=2,
    )
    label(draw, (lx + 358, 254), "]", 32, color(MUTED, a1), role="math", anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(draw, (lx, 308), "② 留一：冻住其余 p_{-i}，定义 p_i 置 0 时的拒绝数 R^{(-i)}", 18, fill=color(VIOLET if step == 2 else MUTED, a2), anchor="lm")
        formula(draw, (lx + 16, 338), "关键性质：R^{(-i)} 只取决于 p_{-i}，与 p_i ~ U(0, 1) 完全独立！", 17, fill=color(WHITE, a2), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (lx, 368), "③ 等价引理（由 BH 最大 k* 单调性立即得证）：", 17, color(GOLD if step == 3 else MUTED, a3), role="sans_bold")
        formula(draw, (lx + 16, 408), "p_i 被拒   ↔   p_i ≤ (R^{(-i)} / m) · q   且此时   R = R^{(-i)}", 22, fill=color(GOLD, a3), anchor="lm")

    if step >= 4:
        a4 = progress(elapsed, 0.60) if step == 4 else 1.0
        draw.line((lx, 440, 744, 440), fill=color(MINT, a4 * 0.7), width=1)
        formula(draw, (lx, 460), "④ 绝杀：对 p_i ~ U(0,1) 取条件期望，上下 R^{(-i)} 完美消去！", 18, fill=color(MINT, a4), anchor="lm")

        y_eq = 520
        ck.draw_fraction(
            draw,
            lx + 42,
            y_eq,
            lambda cx, cy: label(draw, (cx, cy), "1", 23, color(WHITE, a4), role="math", anchor="mm"),
            lambda cx, cy: formula(draw, (cx, cy), "R^{(-i)}", 22, fill=color(VIOLET, a4), anchor="mm"),
            bar_half_w=34,
            bar_color=(*WHITE, int(230 * a4)),
            num_dy=-19,
            den_dy=19,
            bar_width=2,
        )
        label(draw, (lx + 88, y_eq), "·", 28, color(WHITE, a4), role="math_bold", anchor="mm")
        ck.draw_fraction(
            draw,
            lx + 158,
            y_eq,
            lambda cx, cy: formula(draw, (cx, cy), "R^{(-i)} · q", 22, fill=color(VIOLET, a4), anchor="mm"),
            lambda cx, cy: formula(draw, (cx, cy), "m", 23, fill=color(GOLD, a4), anchor="mm"),
            bar_half_w=52,
            bar_color=(*WHITE, int(230 * a4)),
            num_dy=-19,
            den_dy=19,
            bar_width=2,
        )

        slash_p = progress(max(0.0, elapsed - 0.35), 0.55) if step == 4 else 1.0
        if slash_p > 0.02:
            def _paint_slashes(d, m_fn, s):
                sx0, sy0 = lx + 14, y_eq + 31
                sx1, sy1 = lx + 70, y_eq + 7
                d.line(
                    (*m_fn(sx0, sy0), *m_fn(sx0 + (sx1 - sx0) * slash_p, sy0 + (sy1 - sy0) * slash_p)),
                    fill=(*MINT, 245),
                    width=max(2, int(2.6 * s)),
                )
                tx0, ty0 = lx + 110, y_eq - 7
                tx1, ty1 = lx + 166, y_eq - 31
                d.line(
                    (*m_fn(tx0, ty0), *m_fn(tx0 + (tx1 - tx0) * slash_p, ty0 + (ty1 - ty0) * slash_p)),
                    fill=(*MINT, 245),
                    width=max(2, int(2.6 * s)),
                )

            aa_overlay(draw, (lx, y_eq - 44, lx + 224, y_eq + 44), _paint_slashes)

        label(draw, (lx + 226, y_eq), "=", 26, color(WHITE, a4), role="math_bold", anchor="lm")
        ck.draw_fraction(
            draw,
            lx + 276,
            y_eq,
            lambda cx, cy: formula(draw, (cx, cy), "q", 23, fill=color(GOLD, a4), anchor="mm"),
            lambda cx, cy: formula(draw, (cx, cy), "m", 23, fill=color(GOLD, a4), anchor="mm"),
            bar_half_w=20,
            bar_color=(*WHITE, int(230 * a4)),
            num_dy=-19,
            den_dy=19,
            bar_width=2,
        )
        label(draw, (lx + 312, y_eq), "→ 求和：", 21, color(MUTED, a4), role="sans", anchor="lm")
        label(draw, (lx + 408, y_eq), "FDR =", 25, color(MINT, a4), role="math_bold", anchor="lm")
        ck.draw_fraction(
            draw,
            lx + 516,
            y_eq,
            lambda cx, cy: formula(draw, (cx, cy), "m_0", 23, fill=color(BLUE, a4), anchor="mm"),
            lambda cx, cy: formula(draw, (cx, cy), "m", 23, fill=color(GOLD, a4), anchor="mm"),
            bar_half_w=22,
            bar_color=(*MINT, int(240 * a4)),
            num_dy=-19,
            den_dy=19,
            bar_width=2,
        )
        formula(draw, (lx + 548, y_eq), "· q ≤ q", 26, fill=color(MINT, a4), anchor="lm")

    # Right column
    rx = 794
    draw.line((766, 206, 766, 566), fill=FAINT, width=1)
    if step <= 4:
        a_s = progress(elapsed, 0.5) if step == 2 else (1.0 if step >= 2 else 0.30)
        label(draw, (rx, 208), "留一法几何直觉", 19, color(VIOLET, a_s), role="sans_bold")
        formula(draw, (rx, 248), "把 p_i 放入 [0, 1] 均匀尺：", 17, fill=color(MUTED, a_s), anchor="lm")

        bar_x0, bar_x1, bar_y = rx + 8, 1142, 316
        cut_x = bar_x0 + (bar_x1 - bar_x0) * 0.36

        def _paint_u01(d, m_fn, s):
            d.rectangle((*m_fn(bar_x0, bar_y - 16), *m_fn(bar_x1, bar_y + 16)), fill=(*BLUE, int(35 * a_s)), outline=(*BLUE, int(150 * a_s)), width=max(1, int(1.6 * s)))
            d.rectangle((*m_fn(bar_x0, bar_y - 16), *m_fn(cut_x, bar_y + 16)), fill=(*MINT, int(90 * a_s)), outline=(*MINT, int(230 * a_s)), width=max(1, int(2.0 * s)))
            d.line((*m_fn(cut_x, bar_y - 26), *m_fn(cut_x, bar_y + 26)), fill=(*GOLD, int(245 * a_s)), width=max(2, int(2.4 * s)))

        aa_overlay(draw, (bar_x0 - 8, bar_y - 36, bar_x1 + 8, bar_y + 36), _paint_u01)
        label(draw, (bar_x0, bar_y + 34), "0", 16, color(MUTED, a_s), role="math", anchor="mt")
        label(draw, (bar_x1, bar_y + 34), "1", 16, color(MUTED, a_s), role="math", anchor="mt")
        formula(draw, (cut_x, bar_y - 36), "(R^{(-i)}/m)·q", 18, fill=color(GOLD, a_s), anchor="mb")

        label(draw, (rx, 386), "落入绿区概率 = 区间长度", 17, color(WHITE, a_s), role="sans_bold")
        formula(draw, (rx, 424), "= (R^{(-i)} / m) · q", 22, fill=color(MINT, a_s), anchor="lm")
        label(draw, (rx, 464), "落入绿区时，恰好每人分摊：", 16, color(MUTED, a_s), role="sans")
        formula(draw, (rx, 498), "1 / R = 1 / R^{(-i)}", 22, fill=color(VIOLET, a_s), anchor="lm")
    else:
        mc = bh_monte_carlo_check()
        a5 = progress(elapsed, 0.6)
        label(draw, (rx, 206), "5,000 次蒙特卡洛验算", 20, color(MINT, a5), role="sans_bold")
        label(draw, (rx, 234), "m=100（80 噪声 + 20 信号）, q=5%", 15, color(MUTED, a5), role="sans")

        bars = [
            ("理论 (m_0/m)·q", mc["theoretical_bh_fdr"], GOLD, "4.00%"),
            ("BH 实测 FDR", mc["empirical_bh_fdr"], MINT, f"{mc['empirical_bh_fdr']*100:.2f}%"),
            ("未校正 FDR", mc["empirical_raw_fdr"], CORAL, f"{mc['empirical_raw_fdr']*100:.1f}%"),
        ]
        bx0, bw_max = rx, 246
        for i, (name, val, col, txt) in enumerate(bars):
            by = 280 + i * 52
            formula(draw, (bx0, by - 10), name, 16, fill=color(WHITE, a5), anchor="lm")
            w = max(8, bw_max * min(val / 0.22, 1.0) * a5)
            draw.rectangle((bx0, by + 6, bx0 + w, by + 22), fill=(*col, 220))
            label(draw, (bx0 + w + 10, by + 14), txt, 16, color(col, a5), role="math_bold", anchor="lm")

        draw.line((rx, 434, 1136, 434), fill=FAINT, width=1)
        label(draw, (rx, 448), f"真发现召回：BH {mc['empirical_bh_tpr']*100:.1f}% vs Bonf {mc['empirical_bonf_tpr']*100:.1f}%", 16, color(MINT, a5), role="sans_bold")
        label(draw, (rx, 478), "BY (2001)：正相关（PRDS）仍成立", 15, color(BLUE, a5), role="sans")
        formula(draw, (rx, 508), "任意未知相关：除以调和数 H_m ≈ ln m", 15, fill=color(MUTED, a5), anchor="lm")
