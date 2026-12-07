"""Act 1 & Act 2 visual scenes (scenes 1–6) for S5E03: Confidence Intervals."""

import math

from cinekit.easing import clamp, smoothstep

from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_check_badge,
    draw_ci_bar_hi,
    draw_cross_badge,
    draw_dashed_line,
    draw_dot_hi,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    paste_portrait,
    portrait_gosset,
    portrait_neyman,
    progress,
    sim_data,
    subheading,
)


def _norm_pdf(x: float, mu: float = 0.0, sd: float = 1.0) -> float:
    z = (x - mu) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


# ---------------------------------------------------------------------------
# Scene 1: point_to_interval_hook (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_point_to_interval_hook(draw, step, elapsed, t):
    heading(draw, "点估计之后：这个数字有多准？", size=44)
    subheading(draw, "数理统计专题《从样本到结论》第 3 集 · 第 7 章 §7.3–§7.4", right_text="承接 S5E02 点估计")

    # Left stage: Number line [-4, +8] showing isolated point x_bar = 2 expanding into an interval
    nx0, nx1, ny = 96.0, 668.0, 392.0
    vmin, vmax = -4.0, 8.0

    def nx(v: float) -> float:
        return nx0 + (v - vmin) / (vmax - vmin) * (nx1 - nx0)

    def _paint_hook(d, m, s):
        # Clean horizontal number line
        d.line((*m(nx0, ny), *m(nx1, ny)), fill=(*FAINT, 220), width=max(2, int(2.0 * s)))
        for tv in (-4, -2, 0, 2, 4, 6, 8):
            tx = nx(tv)
            d.line((*m(tx, ny - 6), *m(tx, ny + 6)), fill=(*FAINT, 220), width=max(1, int(1.6 * s)))

        # Step 2: Ghost jumping sample means (-1.1, +4.8, +0.6, +3.7) oscillating around 2
        if step == 2:
            a2 = progress(elapsed, 0.5)
            for idx, gv in enumerate((-1.1, 0.7, 3.6, 5.1)):
                p_i = smoothstep(idx * 0.25, idx * 0.25 + 0.45, elapsed)
                if p_i > 0.01:
                    draw_dot_hi(d, m(nx(gv), ny - 54), 5.6, BLUE, s, alpha=0.72 * p_i * a2, glow=True)
                    draw_dashed_line(d, m(nx(gv), ny - 46), m(nx(gv), ny - 6), (*BLUE, int(115 * p_i)), width=max(1, s), dash=5 * s, gap=4 * s)

        # Step 3+: Expand from point 2 into glowing golden interval [-1.927, 5.927]
        if step >= 3:
            p_exp = progress(elapsed, 0.85) if step == 3 else 1.0
            lo_cur = 2.0 - 3.927 * p_exp
            hi_cur = 2.0 + 3.927 * p_exp
            # Soft translucent band
            d.rounded_rectangle((*m(nx(lo_cur), ny - 16), *m(nx(hi_cur), ny + 16)), radius=8 * s, fill=(*GOLD, int(44 * p_exp)))
            draw_ci_bar_hi(d, m, s, nx(lo_cur), nx(hi_cur), nx(2.0), ny, GOLD, alpha=p_exp, cap_h=14.0, line_w=3.4, dot_r=7.0)
        else:
            # Isolated single glowing dot at x_bar = 2
            pulse = 1.0 + 0.14 * math.sin(t * 3.0)
            draw_dot_hi(d, m(nx(2.0), ny), 7.8 * pulse, GOLD, s, alpha=1.0, glow=True)

    aa_overlay(draw, (84, 290, 684, 460), _paint_hook)

    for tv in (-4, -2, 0, 2, 4, 6, 8):
        label(draw, (nx(tv), ny + 26), f"{tv:+d}" if tv > 0 else str(tv), 16, MUTED, role="math", anchor="mm")

    label(draw, (96, 224), "中心 1 低剂量组 6 位参与者（虚构教学试验）", 19, MUTED)
    formula(draw, (96, 266), r"\bar{x} = 2, \quad s^2 = 14, \quad \text{SE} \approx 1.528", 24, WHITE, anchor="lm", color_map=COLOR_MAP)

    if step <= 1:
        label(draw, (nx(2.0), ny - 46), "单个点估计 = 2", 20, GOLD, role="sans_bold", anchor="mm")
        if step >= 1:
            a1 = progress(elapsed, 0.5)
            label(draw, (nx(2.0), ny + 64), "它离总体真值 μ 到底有多远？", 20, color(CORAL, a1), role="sans_bold", anchor="mm")
    elif step == 2:
        label(draw, (nx(2.0), ny - 86), "重新抽 6 人，样本均值可能跳到不同位置", 18, BLUE, role="sans_bold", anchor="mm")
    elif step >= 3:
        a3 = progress(elapsed, 0.6) if step == 3 else 1.0
        label(draw, (nx(2.0), ny - 48), "从 1 个数字 → 1 段带置信度的区间", 20, color(GOLD, a3), role="sans_bold", anchor="mm")
        label(draw, (nx(-1.927), ny + 56), "-1.927", 17, color(GOLD, a3), role="math_bold", anchor="mm")
        label(draw, (nx(5.927), ny + 56), "+5.927", 17, color(GOLD, a3), role="math_bold", anchor="mm")

    # Right stage: Steps 0..3 thesis card; Steps 4..5 Gosset + Neyman dual archival portraits
    if step <= 3:
        rx = 740
        draw.line((712, 224, 712, 500), fill=FAINT, width=1)
        label(draw, (rx, 240), "本集主线（第 7 章后半）", 21, GOLD, role="sans_bold")
        label(draw, (rx, 286), "• §7.3 单总体均值区间估计", 19, WHITE)
        label(draw, (rx, 324), "• 100 轮重复抽样直读 95%", 19, WHITE)
        label(draw, (rx, 362), "• §7.4 总体率区间短算例", 19, WHITE)
        label(draw, (rx, 412), "承接 S5E01 / S5E02 / S1E04", 17, MUTED)
    else:
        a4 = progress(elapsed, 0.65) if step == 4 else 1.0
        paste_portrait(draw, portrait_gosset(148, 176), 818, 326, alpha=a4, ring_color=GOLD, ring_alpha=150)
        label(draw, (818, 434), "W. S. Gosset", 18, color(WHITE, a4), role="sans_bold", anchor="mm")
        label(draw, (818, 460), "1908 · 小样本 t 分布", 16, color(GOLD, a4), anchor="mm")

        paste_portrait(draw, portrait_neyman(148, 176), 1026, 326, alpha=a4, ring_color=MINT, ring_alpha=150)
        label(draw, (1026, 434), "Jerzy Neyman", 18, color(WHITE, a4), role="sans_bold", anchor="mm")
        label(draw, (1026, 460), "1937 · 置信区间定义", 16, color(MINT, a4), anchor="mm")

    if step >= 5:
        a5 = progress(elapsed, 0.55)
        draw.line((96, 526, 1035, 526), fill=FAINT, width=1)
        label(
            draw,
            (565, 566),
            "核心问题：95% 置信区间的 “95%”，究竟从哪来？",
            25,
            color(GOLD, a5),
            role="sans_bold",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 2: pivot_idea_z_to_t (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_pivot_idea_z_to_t(draw, step, elapsed, t):
    curves = sim_data()["curves"]
    heading(draw, "枢轴量法：从已知 σ 到未知 σ", size=44)
    subheading(draw, "§7.3 独立同分布、正态差值模型下的区间构造入口", right_text="含未知 μ，分布完全已知")

    # Left half: Pivot anatomy & Z -> t upgrade
    lx = 92
    label(draw, (lx, 218), "什么是枢轴量（Pivotal Quantity）？", 21, WHITE, role="sans_bold")
    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        label(draw, (lx + 10, 252), "① 同时含样本与待估参数 μ", 18, color(GOLD, a1))
        label(draw, (lx + 10, 282), "② 抽样分布完全已知，不含任何未知参数", 18, color(MINT, a1), role="sans_bold")

    # Case A: Known sigma (warm-up)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else (0.52 if step >= 5 else 1.0)
        draw.line((lx, 318, 595, 318), fill=FAINT, width=1)
        label(draw, (lx, 332), "热身：若总体方差 σ² 已知", 19, color(BLUE, a2), role="sans_bold")
        formula(draw, (lx + 12, 384), r"Z = \frac{\bar{X} - \mu}{\sigma / \sqrt{n}} \;\sim\; N(0, 1)", 26, color(WHITE, a2), anchor="lm", color_map=COLOR_MAP)
        if step >= 3:
            a3 = progress(elapsed, 0.5) if step == 3 else a2
            label(draw, (lx + 12, 430), "查标准正态：±1.96 之间锁住 95% 面积", 17, color(BLUE, a3))

    # Case B: Unknown sigma -> Student's t pivot
    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        draw.line((lx, 464, 595, 464), fill=color(GOLD, a4), width=2)
        label(draw, (lx, 478), "现实：σ 未知，用无偏样本标准差 S 替代", 19, color(CORAL if step == 4 else GOLD, a4), role="sans_bold")
    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        formula(draw, (lx + 12, 538), r"T = \frac{\bar{X} - \mu}{S / \sqrt{n}} \;\sim\; t_{n-1}", 29, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)
        if step >= 6:
            a6 = progress(elapsed, 0.5)
            label(draw, (lx + 382, 538), "自由度仅依赖 n", 18, color(MINT, a6), role="sans_bold", anchor="lm")

    # Right half: Z vs t_5 density curves with 95% shaded center & tails (box well clear of Little Sigma)
    box = (646, 234, 1112, 456)
    x0, y0, x1, y1 = box
    xmin, xmax = -4.5, 4.5

    def px(v: float) -> float:
        return x0 + (clamp(v, xmin, xmax) - xmin) / (xmax - xmin) * (x1 - x0)

    draw_axis(
        draw,
        box,
        x_ticks=[((v - xmin) / (xmax - xmin), f"{v:+d}" if v != 0 else "0") for v in (-4, -2, 0, 2, 4)],
        show_y=False,
        x_label="枢轴量取值",
    )

    xs = curves["x"]
    yz = curves["z_pdf"]
    yt = curves["t5_pdf"]
    ymax = max(yz) * 1.12

    def _curves(d, m, s):
        # Shaded middle 95% of Z in steps 3..4, or t_5 in steps 5..6
        if step >= 3:
            use_t = step >= 5
            crit = 2.5706 if use_t else 1.96
            ys = yt if use_t else yz
            col_fill = GOLD if use_t else BLUE
            a_f = progress(elapsed, 0.6) if step in (3, 5) else 1.0
            poly = [m(px(-crit), y1)]
            for xv, yv in zip(xs, ys):
                if -crit <= xv <= crit:
                    poly.append(m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)))
            poly.append(m(px(crit), y1))
            d.polygon(poly, fill=(*col_fill, int(48 * a_f)))
            # Vertical critical lines (capped cleanly below legend area)
            for c_val in (-crit, crit):
                draw_dashed_line(d, m(px(c_val), y0 + 78), m(px(c_val), y1), (*col_fill, int(210 * a_f)), width=max(1, int(1.8 * s)), dash=6 * s, gap=4 * s)

        # Standard normal Z curve
        if step >= 2:
            a_z = 0.45 if step >= 5 else (progress(elapsed, 0.55) if step == 2 else 1.0)
            pts_z = [m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)) for xv, yv in zip(xs, yz)]
            draw_glow_polyline_hi(d, pts_z, BLUE, s, width=2.4 if step < 5 else 1.8, alpha=a_z)

        # Student t_5 curve
        if step >= 5:
            a_t = progress(elapsed, 0.6) if step == 5 else 1.0
            pts_t = [m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)) for xv, yv in zip(xs, yt)]
            draw_glow_polyline_hi(d, pts_t, GOLD, s, width=2.8, alpha=a_t)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 10), _curves)

    if step >= 2:
        label(draw, (x1 - 8, y0 + 14), "N(0, 1)  临界 ±1.96", 16, BLUE if step < 5 else MUTED, role="sans_bold", anchor="rt")
    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        label(draw, (x1 - 8, y0 + 40), "t(5) (df=5) 临界 ±2.571", 16, color(GOLD, a5), role="sans_bold", anchor="rt")
        label(draw, ((x0 + x1) * 0.5, y1 - 54), "中间 95%", 19, color(GOLD, a5), role="sans_bold", anchor="mm")
    elif step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        label(draw, ((x0 + x1) * 0.5, y1 - 54), "中间 95%", 19, color(BLUE, a3), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 3: t_pivot_inversion (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_t_pivot_inversion(draw, step, elapsed, t):
    heading(draw, "四行零跳步移项：构造均值区间", size=44)
    subheading(draw, "从 t 枢轴量概率式出发，等价变形把未知参数 μ 留在中间", right_text="正态 · 未知方差")

    # Left column: 4 zero-skip algebraic lines
    lx = 88
    rows = [
        (1, "① 写下 t 枢轴量的 1 − α 中心概率", r"\mathbb{P}\left(-t_{\alpha/2,\,n-1} \le \frac{\bar{X}-\mu}{S/\sqrt{n}} \le t_{\alpha/2,\,n-1}\right) = 1-\alpha"),
        (2, "② 三边同乘正数 S/√n（不等号方向不变）", r"-t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}} \le \bar{X} - \mu \le t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}"),
        (3, "③ 三边同减样本均值，孤立 −μ", r"-\bar{X} - t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}} \le -\mu \le -\bar{X} + t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}"),
        (4, "④ 同乘 −1 翻转不等号并重排", r"\mathbb{P}\left(\bar{X} - t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}} \le \mu \le \bar{X} + t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}\right) = 1-\alpha"),
    ]

    if step == 0:
        label(draw, (lx, 232), "起点：已知自由度 n − 1 的 t 枢轴量", 20, MUTED)
        formula(draw, (lx + 16, 292), r"T = \frac{\bar{X} - \mu}{S / \sqrt{n}} \;\sim\; t_{n-1}", 32, WHITE, anchor="lm", color_map=COLOR_MAP)
        label(draw, (lx + 16, 356), "目标：通过等价移项，把 μ 夹在两个可由样本算出的端点之间", 19, GOLD, role="sans_bold")

    y_pos = [204, 308, 412, 514]
    for idx, (min_s, caption, expr) in enumerate(rows):
        if step < min_s:
            continue
        a = progress(elapsed, 0.55) if step == min_s else (0.58 if step >= 5 and idx < 3 else 1.0)
        ry = y_pos[idx]
        c_cap = GOLD if (step == min_s or (step >= 5 and idx == 3)) else MUTED
        label(draw, (lx, ry), caption, 16, color(c_cap, a), role="sans_bold" if step == min_s else "sans")
        formula(draw, (lx + 12, ry + 56), expr, 19 if idx in (0, 3) else 20, color(WHITE, a), anchor="lm", color_map=COLOR_MAP)

    # Step 5+: Boxed/highlighted final formula on right top
    rx = 748
    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        draw.line((722, 224, 722, 504), fill=FAINT, width=1)
        label(draw, (rx, 222), "1 − α 置信区间公式", 21, color(GOLD, a5), role="sans_bold")
        formula(draw, (rx, 302), r"\bar{X} \;\pm\; t_{\alpha/2,\,n-1}\frac{S}{\sqrt{n}}", 31, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)
        label(draw, (rx, 356), "中心 = 样本均值（随机）", 17, color(GOLD, a5))
        label(draw, (rx, 384), "半宽 = 临界值 × 估计标准误（随机）", 17, color(CORAL, a5))

    # Step 6: Live dancing random bracket around stationary true mu!
    if step >= 6:
        a6 = progress(elapsed, 0.55)
        bx0, bx1, by = 748.0, 1136.0, 464.0
        cx_mu = (bx0 + bx1) * 0.5
        # Smooth oscillating random center and width
        shift = 42.0 * math.sin(t * 1.45)
        half = 68.0 + 18.0 * math.cos(t * 2.05)

        def _dance(d, m, s):
            d.line((*m(bx0, by), *m(bx1, by)), fill=(*FAINT, int(200 * a6)), width=max(1, int(1.6 * s)))
            # Fixed true mu vertical golden pin
            draw_dashed_line(d, m(cx_mu, by - 40), m(cx_mu, by + 30), (*GOLD, int(235 * a6)), width=max(2, int(2.2 * s)), dash=6 * s, gap=4 * s)
            draw_dot_hi(d, m(cx_mu, by - 40), 5.0, GOLD, s, alpha=a6, glow=True)
            # Dancing random CI bar
            lo_p = cx_mu + shift - half
            hi_p = cx_mu + shift + half
            hit = lo_p <= cx_mu <= hi_p
            col_b = MINT if hit else CORAL
            draw_ci_bar_hi(d, m, s, lo_p, hi_p, cx_mu + shift, by, col_b, alpha=a6, cap_h=12.0, line_w=3.0, dot_r=5.2)

        aa_overlay(draw, (740, 412, 1146, 510), _dance)
        label(draw, (cx_mu + 12, 424), "固定真值 μ", 16, color(GOLD, a6), role="sans_bold", anchor="lm")
        label(draw, (942, 510), "真值不动，左右晃动伸缩的是区间", 17, color(MINT, a6), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 4: t5_critical_and_calc (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_t5_critical_and_calc(draw, step, elapsed, t):
    data = sim_data()
    low = data["c1_low"]
    curves = data["curves"]

    heading(draw, "手算低剂量六人：[-1.927, 5.927]", size=44)
    subheading(draw, "中心 1 低剂量组（C1-L01 至 C1-L06 · 虚构示意数据）", right_text="n = 6 · 自由度 df = 5")

    # Top-left: The 6 values & summary stats (y=218..330)
    lx = 92
    label(draw, (lx, 216), "6 位参与者个人变化值（随访 − 基线）：", 18, MUTED)
    label(draw, (lx + 332, 216), "-3,  -1,  +1,  +3,  +5,  +7", 20, GOLD, role="math_bold")

    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        formula(draw, (lx, 256), r"n = 6, \quad \bar{x} = 2, \quad s = \sqrt{14} \approx 3.742", 22, color(WHITE, a1), anchor="lm", color_map=COLOR_MAP)
    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        formula(draw, (lx, 314), r"\text{SE}(\bar{X}) = \frac{s}{\sqrt{6}} = \sqrt{\frac{14}{6}} \approx 1.528", 22, color(GOLD, a2), anchor="lm", color_map=COLOR_MAP)

    # Bottom-left: Step-by-step arithmetic (steps 5..7)
    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        draw.line((lx, 360, 596, 360), fill=FAINT, width=1)
        label(draw, (lx, 374), "① 误差半宽（临界值 × 估计标准误）", 18, color(MUTED, a5), role="sans_bold")
        formula(draw, (lx + 12, 416), r"t_{0.025,\,5} \times \text{SE} = 2.571 \times 1.528 \approx 3.927", 23, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)

    if step >= 6:
        a6 = progress(elapsed, 0.55) if step == 6 else 1.0
        label(draw, (lx, 456), "② 95% 置信区间（t(5) 精确构造）", 18, color(MINT, a6), role="sans_bold")
        formula(draw, (lx + 12, 498), r"2 \pm 3.927 \;\Rightarrow\; [-1.927,\; 5.927]", 27, color(GOLD, a6), anchor="lm", color_map=COLOR_MAP)

    if step >= 7:
        a7 = progress(elapsed, 0.55)
        label(draw, (lx, 548), "误套正态 z = 1.96 → [-0.994, 4.994]（宽度缩窄 24%！）", 18, color(CORAL, a7), role="sans_bold")

    # Right stage: t_5 vs N(0,1) curve with shaded 2.5% tails (x=636..1132, y=228..430)
    box = (636, 228, 1132, 430)
    x0, y0, x1, y1 = box
    xmin, xmax = -4.5, 4.5

    def px(v: float) -> float:
        return x0 + (clamp(v, xmin, xmax) - xmin) / (xmax - xmin) * (x1 - x0)

    draw_axis(
        draw,
        box,
        x_ticks=[((-2.571 - xmin) / 9.0, "-2.571"), ((0.0 - xmin) / 9.0, "0"), ((2.571 - xmin) / 9.0, "+2.571")],
        show_y=False,
        x_label="",
    )

    xs = curves["x"]
    yz = curves["z_pdf"]
    yt = curves["t5_pdf"]
    ymax = max(yz) * 1.12

    def _paint_t5(d, m, s):
        if step >= 3:
            a3 = progress(elapsed, 0.6) if step == 3 else 1.0
            # Shade left & right 2.5% tails of t_5 in CORAL
            for side in (-1, 1):
                poly = []
                for xv, yv in zip(xs, yt):
                    if (side == -1 and xv <= -2.5706) or (side == 1 and xv >= 2.5706):
                        poly.append(m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)))
                if poly:
                    bx_start = px(xmin) if side == -1 else px(2.5706)
                    bx_end = px(-2.5706) if side == -1 else px(xmax)
                    full_poly = [m(bx_start, y1)] + poly + [m(bx_end, y1)]
                    d.polygon(full_poly, fill=(*CORAL, int(115 * a3)))
            # Center 95% subtle gold fill
            mid_poly = [m(px(-2.5706), y1)]
            for xv, yv in zip(xs, yt):
                if -2.5706 <= xv <= 2.5706:
                    mid_poly.append(m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)))
            mid_poly.append(m(px(2.5706), y1))
            d.polygon(mid_poly, fill=(*GOLD, int(36 * a3)))

            # Dashed N(0,1) comparison curve & +/-1.96 markers (step >= 4, capped below legend)
            if step >= 4:
                a4 = progress(elapsed, 0.5) if step == 4 else 1.0
                pts_z = [m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)) for xv, yv in zip(xs, yz)]
                d.line(pts_z, fill=(*BLUE, int(145 * a4)), width=max(1, int(1.8 * s)))
                for zv in (-1.96, 1.96):
                    draw_dashed_line(d, m(px(zv), y0 + 74), m(px(zv), y1), (*BLUE, int(175 * a4)), width=max(1, int(1.6 * s)), dash=5 * s, gap=4 * s)

            # Vertical critical lines at +/-2.571 (capped cleanly below legend)
            for tv in (-2.5706, 2.5706):
                draw_dashed_line(d, m(px(tv), y0 + 74), m(px(tv), y1), (*GOLD, int(230 * a3)), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)

            # Main glowing t_5 curve
            pts_t = [m(px(xv), y1 - (y1 - y0 - 16) * (yv / ymax)) for xv, yv in zip(xs, yt)]
            draw_glow_polyline_hi(d, pts_t, GOLD, s, width=2.8, alpha=a3)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 10), _paint_t5)

    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        label(draw, ((x0 + x1) * 0.5, y1 - 56), "中间 95%", 19, color(GOLD, a3), role="sans_bold", anchor="mm")
        label(draw, (px(-3.45), y1 - 36), "2.5%", 15, color(CORAL, a3), role="math_bold", anchor="mm")
        label(draw, (px(3.45), y1 - 36), "2.5%", 15, color(CORAL, a3), role="math_bold", anchor="mm")
    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (x1 - 6, y0 + 12), "实线 t(5)：±2.571（厚尾）", 16, color(GOLD, a4), role="sans_bold", anchor="rt")
        label(draw, (x1 - 6, y0 + 36), "蓝线 N(0,1)：±1.960", 16, color(BLUE, a4), anchor="rt")

    # Bottom right mini interval bar preview (above Little Sigma, y=496..534)
    if step >= 6:
        a6 = progress(elapsed, 0.55) if step == 6 else 1.0
        bx0, bx1, by = 648.0, 1046.0, 514.0
        def bpx(v: float) -> float:
            return bx0 + (v - (-4.0)) / 12.0 * (bx1 - bx0)

        def _mini_bar(d, m, s):
            d.line((*m(bx0, by), *m(bx1, by)), fill=(*FAINT, int(200 * a6)), width=max(1, int(1.5 * s)))
            draw_dashed_line(d, m(bpx(0.0), by - 16), m(bpx(0.0), by + 16), (*WHITE, int(150 * a6)), width=max(1, s), dash=4 * s, gap=3 * s)
            if step >= 7:
                draw_ci_bar_hi(d, m, s, bpx(-0.994), bpx(4.994), bpx(2.0), by - 14, CORAL, alpha=0.85, cap_h=5.0, line_w=2.0, dot_r=3.2)
            draw_ci_bar_hi(d, m, s, bpx(-1.927), bpx(5.927), bpx(2.0), by + 4, GOLD, alpha=a6, cap_h=8.0, line_w=2.8, dot_r=4.6)

        aa_overlay(draw, (640, 488, 1056, 540), _mini_bar)
        label(draw, (bpx(0.0), by + 26), "0", 15, MUTED, role="math", anchor="mm")
        formula(draw, (bpx(2.0), by + 26), r"\bar{x} = 2", 16, GOLD, anchor="mm", color_map=COLOR_MAP)


# ---------------------------------------------------------------------------
# Scene 5: coverage_100_sim (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_coverage_100_sim(draw, step, elapsed, t):
    cov = sim_data()["coverage_sim"]
    intervals = cov["intervals_100"]
    mu = cov["mu"]  # 2.0

    heading(draw, "模拟 100 条区间：95% 的真实含义", size=44)
    subheading(draw, "模拟重复试验 · 固定总体 N(μ = 2, σ = 4)，每轮独立抽 n = 6", right_text="绿 = 覆盖真值 · 红 = 漏掉真值")

    # Left main canvas: 100 horizontal intervals stacked in 2 clean columns of 50!
    # Wait: 100 bars in 2 columns of 50 (each 6.4 px apart = 320 px tall) is ULTRA legible!
    col_boxes = [(96, 224, 412, 544), (446, 224, 762, 544)]
    xmin, xmax = -7.0, 11.0

    def x_in(box, v: float) -> float:
        bx0, _, bx1, _ = box
        return bx0 + (clamp(v, xmin, xmax) - xmin) / (xmax - xmin) * (bx1 - bx0)

    # Determine how many intervals are revealed at this step
    if step <= 1:
        n_show = 0
    elif step == 2:
        n_show = 1
    elif step == 3:
        n_show = min(10, 2 + int(elapsed * 2.2))
    elif step == 4:
        n_show = min(100, 10 + int(progress(elapsed, 3.2) * 90))
    else:
        n_show = 100

    covered_so_far = sum(1 for item in intervals[:n_show] if item["covered"])
    missed_so_far = n_show - covered_so_far

    def _paint_100(d, m, s):
        for ci, box in enumerate(col_boxes):
            bx0, by0, bx1, by1 = box
            # Column baseline & true mu = 2 golden line
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 190), width=max(1, int(1.4 * s)))
            mx = x_in(box, mu)
            draw_dashed_line(d, m(mx, by0 - 4), m(mx, by1), (*GOLD, 220), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)

        # Draw revealed intervals
        for idx in range(n_show):
            item = intervals[idx]
            ci = 0 if idx < 50 else 1
            row = idx if idx < 50 else idx - 50
            box = col_boxes[ci]
            _, by0, _, by1 = box
            # In steps 2..3, space the first 10 intervals generously in col 0, then pack to 50/col from step 4
            if step in (2, 3):
                ry = by0 + 18 + row * 28
                lw = 3.0
                dr = 4.2
                ch = 6.0
            else:
                ry = by0 + 5 + row * ((by1 - by0 - 12) / 49.0)
                lw = 2.0 if item["covered"] else 2.6
                dr = 2.1 if item["covered"] else 2.8
                ch = 2.2 if item["covered"] else 3.2

            col_b = MINT if item["covered"] else CORAL
            alpha_b = 0.86 if item["covered"] else 1.0
            x_l = x_in(box, item["lo"])
            x_h = x_in(box, item["hi"])
            x_m = x_in(box, item["mean"])
            draw_ci_bar_hi(d, m, s, x_l, x_h, x_m, ry, col_b, alpha=alpha_b, cap_h=ch, line_w=lw, dot_r=dr)

    aa_overlay(draw, (86, 212, 774, 558), _paint_100)

    # Column header labels for true mu = 2
    for ci, box in enumerate(col_boxes):
        mx = x_in(box, mu)
        label(draw, (mx, 208), "μ = 2", 16, GOLD, role="math_bold", anchor="mm")
        label(draw, (box[0], 560), f"第 {1 if ci == 0 else 51}–{50 if ci == 0 else 100} 轮", 15, MUTED, anchor="lt")

    # Right live scorecard (x=800..1148, kept cleanly above y=500)
    rx = 802
    label(draw, (rx, 218), "实时覆盖计数", 21, WHITE, role="sans_bold")
    label(draw, (rx, 250), "真值 μ = 2（固定不动）", 17, GOLD)
    label(draw, (rx, 276), "每轮抽 n = 6，造 95% t(5) 区间", 17, MUTED)

    if n_show > 0:
        draw.line((rx, 308, 1142, 308), fill=FAINT, width=1)
        label(draw, (rx, 326), f"已模拟：{n_show} / 100 轮", 20, WHITE, role="sans_bold")
        label(draw, (rx, 362), f"覆盖命中：{covered_so_far} 条", 22, MINT, role="sans_bold")
        label(draw, (rx, 396), f"未覆盖漏掉：{missed_so_far} 条", 20, CORAL, role="sans_bold")

    if step >= 6:
        a6 = progress(elapsed, 0.55) if step == 6 else 1.0
        draw.line((rx, 430, 1142, 430), fill=FAINT, width=1)
        label(draw, (rx, 444), "放大到 10,000 轮长期验证：", 18, color(WHITE, a6), role="sans_bold")
        draw_check_badge(draw, rx + 9, 484, MINT, alpha=a6, r=7.5)
        label(draw, (rx + 26, 474), f"正确 t(5) 区间：{cov['cov_t_10k_pct']:.2f}%", 20, color(MINT, a6), role="sans_bold")

    if step >= 7:
        a7 = progress(elapsed, 0.55)
        draw_cross_badge(draw, rx + 9, 514, CORAL, alpha=a7, r=6.8)
        label(draw, (rx + 26, 504), f"误套 z=1.96：{cov['cov_z_10k_pct']:.2f}%", 20, color(CORAL, a7), role="sans_bold")
        label(draw, (96, 594), "理论对照：6 人小样本误用 1.96，真实覆盖率仅 89.27%（实测 89.14%）", 18, color(CORAL, a7), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 6: misconception_and_knobs (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_misconception_and_knobs(draw, step, elapsed, t):
    low = sim_data()["c1_low"]
    heading(draw, "破除头号误解与区间宽度三旋钮", size=44)
    subheading(draw, "95% 属于造区间的方法，而非已落地的单条区间", right_text="可靠度 vs 精确度")

    # Left half: Debunking the #1 misconception (x=92..576)
    lx = 92
    label(draw, (lx, 220), "头号高频误解 vs 频率学派正解", 21, WHITE, role="sans_bold")

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        draw.rectangle((lx, 264, lx + 6, 344), fill=color(CORAL, a1))
        draw_cross_badge(draw, lx + 28, 276, CORAL, alpha=a1, r=6.8)
        label(draw, (lx + 44, 266), "常见误解：", 19, color(CORAL, a1), role="sans_bold")
        label(draw, (lx + 20, 296), "“真值 μ 有 95% 概率落在", 18, color(WHITE, a1))
        label(draw, (lx + 20, 322), "  [-1.927, 5.927] 这个固定区间里。”", 18, color(WHITE, a1))

    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        label(draw, (lx + 20, 362), "原因：区间一旦落地，两端与真值均已固定，", 17, color(MUTED, a2))
        label(draw, (lx + 20, 388), "真值要么在内（1）、要么在外（0），不再随机。", 17, color(CORAL, a2), role="sans_bold")

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        draw.rectangle((lx, 430, lx + 6, 520), fill=color(MINT, a3))
        draw_check_badge(draw, lx + 28, 442, MINT, alpha=a3, r=7.5)
        label(draw, (lx + 44, 432), "奈曼正解（1937）：", 19, color(MINT, a3), role="sans_bold")
        label(draw, (lx + 20, 464), "95% 属于这套“抽样并构造区间”的方法——", 18, color(WHITE, a3))
        label(draw, (lx + 20, 492), "重复做许多次，约 95% 的随机区间会罩住真值。", 18, color(MINT, a3), role="sans_bold")

    # Vertical separator
    draw.line((602, 222, 602, 536), fill=FAINT, width=1)

    # Right half: 3 width knobs + 90% / 95% / 99% visual comparison (x=632..1136)
    rx = 632
    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (rx, 218), "决定区间半宽的三把旋钮", 21, color(GOLD, a4), role="sans_bold")
        formula(draw, (rx, 290), r"\text{半宽} = t_{\alpha/2,\,n-1} \cdot \frac{S}{\sqrt{n}}", 25, color(WHITE, a4), anchor="lm", color_map=COLOR_MAP)
        label(draw, (rx, 338), "① 置信度 1−α 越高 → 临界值越大（更宽）", 17, color(GOLD, a4))
        label(draw, (rx, 364), "② 样本量 n 越大 → 按 1/√n 收窄（×4 缩一半）", 17, color(BLUE, a4))
        label(draw, (rx, 390), "③ 个体波动 S 越小 → 区间越紧", 17, color(CORAL, a4))

    if step >= 5:
        a5 = progress(elapsed, 0.6) if step == 5 else 1.0
        bx0, bx1 = 696.0, 966.0
        vmin, vmax = -5.0, 9.0

        def bpx(v: float) -> float:
            return bx0 + (v - vmin) / (vmax - vmin) * (bx1 - bx0)

        bars = [
            ("90%", low["ci90"], BLUE, 434),
            ("95%", low["ci95"], GOLD, 468),
            ("99%", low["ci99"], CORAL, 502),
        ]

        def _ci_levels(d, m, s):
            draw_dashed_line(d, m(bpx(2.0), 418), m(bpx(2.0), 518), (*WHITE, int(130 * a5)), width=max(1, s), dash=5 * s, gap=4 * s)
            for _, (lo, hi), col, by in bars:
                draw_ci_bar_hi(d, m, s, bpx(lo), bpx(hi), bpx(2.0), by, col, alpha=a5, cap_h=7.0, line_w=2.6, dot_r=4.0)

        aa_overlay(draw, (686, 414, 976, 524), _ci_levels)
        for tag, (lo, hi), col, by in bars:
            label(draw, (682, by), tag, 16, color(col, a5), role="math_bold", anchor="rm")
            label(draw, (982, by), f"[{lo:.2f}, {hi:.2f}]", 15, color(col, a5), role="math", anchor="lm")

    if step >= 6:
        a6 = progress(elapsed, 0.55)
        label(draw, (92, 574), "稳且窄唯有扩充 n；若小样本且分布严重偏态，可衔接 S3E05 用 Bootstrap 构造区间", 18, color(BLUE, a6), role="sans_bold")
