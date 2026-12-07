"""Act 1 & Act 2 visual scenes (scenes 1–6) for S5E01: Sampling Distributions."""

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
    VIOLET,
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
    paste_portrait,
    portrait_fisher,
    portrait_gosset,
    portrait_pearson,
    progress,
    sim_data,
    subheading,
)


def _norm_pdf(x: float, mu: float = 0.0, sd: float = 1.0) -> float:
    z = (x - mu) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


# ---------------------------------------------------------------------------
# Scene 1: benchmark_hook (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_benchmark_hook(draw, step, elapsed, t):
    data = sim_data()
    rounds = data["ai_sim"]["hook_rounds"]  # [+1.17, +2.64, +3.59, +1.72, -2.82, +1.61]

    heading(draw, "换一套题，均值怎么变了？", size=44)
    subheading(draw, "数理统计专题《从样本到结论》第 1 集 · 第 6 章 抽样分布", right_text="教学模拟 · 每轮 n = 25 题")

    # Left panel: 6 repeated 25-question benchmark draws
    box = (112, 232, 650, 502)
    x0, y0, x1, y1 = box
    y_min, y_max = -4.0, 5.0

    def y_of(v: float) -> float:
        return y1 - (v - y_min) / (y_max - y_min) * (y1 - y0)

    def x_of(idx: int) -> float:
        return x0 + (x1 - x0) * (idx + 0.65) / 6.3

    if step >= 1:
        a_axis = progress(elapsed, 0.5) if step == 1 else 1.0
        draw_axis(
            draw,
            box,
            x_ticks=[((i + 0.65) / 6.3, f"第{i+1}轮") for i in range(6)],
            y_ticks=[((v - y_min) / (y_max - y_min), f"{v:+d}" if v != 0 else "0") for v in (-3, 0, 3)],
            x_label="",
            y_label="平均分差 (A − B)",
        )
        # Zero baseline & true mu = +1.5 line
        def _lines(d, m, s):
            z0, z1 = m(x0, y_of(0.0)), m(x1, y_of(0.0))
            d.line((*z0, *z1), fill=(*FAINT, int(220 * a_axis)), width=max(1, int(1.6 * s)))
            mu0, mu1 = m(x0, y_of(1.5)), m(x1, y_of(1.5))
            draw_dashed_line(d, mu0, mu1, (*GOLD, int(215 * a_axis)), width=max(2, int(2.0 * s)), dash=9 * s, gap=6 * s)

        aa_overlay(draw, (x0 - 4, y0 - 8, x1 + 4, y1 + 8), _lines)
        label(draw, (x1 + 8, y_of(1.5)), "真实均值 +1.5", 17, color(GOLD, a_axis), anchor="lm")

    # Animate bars/lollipops across steps 2..5
    show_count = 0
    if step == 2:
        show_count = 4
    elif step >= 3:
        show_count = 6

    if show_count > 0:
        def _lollipops(d, m, s):
            y_zero = y_of(0.0)
            for i in range(show_count):
                val = rounds[i]
                if step == 2:
                    p = smoothstep(i * 0.45, i * 0.45 + 0.55, elapsed)
                elif step == 3 and i >= 4:
                    p = smoothstep((i - 4) * 0.65, (i - 4) * 0.65 + 0.55, elapsed)
                else:
                    p = 1.0
                if p <= 0.01:
                    continue
                cur_v = val * p
                col = CORAL if val < 0 else BLUE
                if i == 4 and step >= 3:
                    col = CORAL
                px = x_of(i)
                p0 = m(px, y_zero)
                p1 = m(px, y_of(cur_v))
                d.line((*p0, *p1), fill=(*col, int(220 * p)), width=max(2, int(3.2 * s)))
                draw_dot_hi(d, p1, 7.2, col, s, alpha=p, glow=True)

        aa_overlay(draw, (x0 - 14, y0 - 14, x1 + 14, y1 + 14), _lollipops)
        for i in range(show_count):
            val = rounds[i]
            if step == 2:
                p = smoothstep(i * 0.45, i * 0.45 + 0.55, elapsed)
            elif step == 3 and i >= 4:
                p = smoothstep((i - 4) * 0.65, (i - 4) * 0.65 + 0.55, elapsed)
            else:
                p = 1.0
            if p <= 0.2:
                continue
            col = CORAL if val < 0 else WHITE
            if i == 0:
                label(draw, (x_of(i) - 16, y_of(val) + 14), f"{val:+.2f}", 17, color(col, p), role="math_bold", anchor="rt")
            else:
                dy = 22 if val < 0 else -20
                label(draw, (x_of(i), y_of(val) + dy), f"{val:+.2f}", 17, color(col, p), role="math_bold", anchor="mm")

        if step >= 3:
            p_rev = progress(elapsed, 0.7) if step == 3 else 1.0
            label(draw, (x_of(4) + 14, y_of(-2.82) - 10), "排序反转！", 17, color(CORAL, p_rev), role="sans_bold", anchor="lm")

    # Step 0 gentle welcome emblem on right before Gosset enters
    if step <= 3:
        a_intro = 1.0 if step == 0 else (0.85 if step == 1 else 0.55)
        label(draw, (810, 278), "核心追问", 20, color(GOLD, a_intro), role="sans_bold", anchor="lt")
        label(draw, (810, 316), "同一总体、同一评测方法，", 24, color(WHITE, a_intro), role="sans", anchor="lt")
        label(draw, (810, 354), "为什么每次抽样算出的均值", 24, color(WHITE, a_intro), role="sans", anchor="lt")
        label(draw, (810, 392), "都在剧烈跳动？", 24, color(GOLD, a_intro), role="sans_bold", anchor="lt")
        if step == 0:
            label(draw, (112, 290), "《从样本到结论》", 40, GOLD, role="serif_heavy", anchor="lt")
            label(draw, (112, 352), "教材第 6 章 · 总体、样本、统计量与三大抽样分布", 22, WHITE, anchor="lt")
            label(draw, (112, 396), "承接 S1E01 / S1E03–E05  ·  开启系统数理统计主线", 19, MUTED, anchor="lt")

    # Step 4+: Gosset portrait on right
    if step >= 4:
        p_g = progress(elapsed, 0.65) if step == 4 else 1.0
        paste_portrait(draw, portrait_gosset(170, 202), 925, 326, alpha=p_g, ring_color=GOLD, ring_alpha=155)
        label(draw, (925, 448), "W. S. Gosset（笔名 Student）", 19, color(WHITE, p_g), role="sans_bold", anchor="mm")
        label(draw, (925, 476), "1908 · 都柏林吉尼斯酒厂", 17, color(GOLD, p_g), anchor="mm")
        label(draw, (925, 502), "每批仅测少数麦芽样本的均值困境", 16, color(MUTED, p_g), anchor="mm")

    # Step 5: Bottom bridge question
    if step >= 5:
        p5 = progress(elapsed, 0.55)
        label(
            draw,
            (545, 568),
            "样本均值本身也是随机变量 —— 它的波动遵循什么精确规律？",
            22,
            color(GOLD, p5),
            role="sans_bold",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 2: population_vs_statistic (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_population_vs_statistic(draw, step, elapsed, t):
    heading(draw, "总体参数 vs 样本统计量", size=44)
    subheading(draw, "§6.1 数理统计的第一道分水岭", right_text="固定常数 vs 随机变量")

    # Subtle vertical divider
    draw.line((555, 212, 555, 495), fill=FAINT, width=1)

    # Left: Unknown Population F with fixed (mu, sigma^2)
    a_pop = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (100, 218), "总体（Population）", 23, color(BLUE, a_pop), role="sans_bold")
    label(draw, (100, 248), "全部研究对象，分布 F 未知", 17, color(MUTED, a_pop))

    # Draw population curve on left
    px0, py0, px1, py1 = 100, 286, 488, 412
    def _pop_curve(d, m, s):
        pts = []
        for i in range(120):
            u = -3.4 + 6.8 * i / 119.0
            y = _norm_pdf(u, 0.0, 1.0) / 0.40
            px = px0 + (px1 - px0) * (u + 3.4) / 6.8
            py = py1 - (py1 - py0) * y * 0.88
            pts.append(m(px, py))
        d.line((*m(px0, py1), *m(px1, py1)), fill=(*FAINT, int(200 * a_pop)), width=max(1, int(1.6 * s)))
        draw_glow_polyline_hi(d, pts, BLUE, s, width=2.6, alpha=a_pop)
        if step >= 1:
            a1 = progress(elapsed, 0.5) if step == 1 else 1.0
            cx = (px0 + px1) * 0.5
            draw_dashed_line(d, m(cx, py0 + 8), m(cx, py1), (*GOLD, int(220 * a1)), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
            # Breathing golden anchor ring on mu in step 2 (shows parameter stays fixed)
            if step == 2:
                pulse = 0.5 + 0.5 * math.sin(t * 4.5)
                mp = m(cx, py1)
                rr = (8.0 + 4.0 * pulse) * s
                d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), outline=(*GOLD, int(190 * (1.0 - 0.35 * pulse))), width=max(2, int(2.0 * s)))
                draw_dot_hi(d, mp, 5.2, GOLD, s, alpha=1.0, glow=True)
            # sigma span arrow
            sy = py1 - (py1 - py0) * 0.52
            sx1 = cx + (px1 - px0) * (1.0 / 6.8)
            draw_arrow_hi(d, m(cx, sy), m(sx1, sy), (*CORAL, int(225 * a1)), width=max(2, int(2.0 * s)), head_len=9 * s)

    aa_overlay(draw, (px0 - 8, py0 - 8, px1 + 8, py1 + 10), _pop_curve)

    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        formula(draw, (294, 444), r"\mu,\; \sigma^2", 30, color(WHITE, a1), anchor="mm", color_map=COLOR_MAP)
        label(draw, (294, 480), "总体参数：未知但固定不变的常数", 18, color(GOLD if step >= 2 else MUTED, a1), role="sans_bold" if step >= 2 else "sans", anchor="mm")

    # Gentle right-side anticipation cues during steps 1..2 so the right half is never dead blank
    if step in (1, 2):
        a_ant = progress(elapsed, 0.6) if step == 1 else 1.0
        label(draw, (618, 256), "参数 vs 统计量的核心区别", 22, color(MUTED, a_ant), role="sans_bold")
        label(draw, (618, 304), "• 总体参数 μ、σ²：客观锚定，不随抽样改变", 19, color(GOLD if step == 2 else WHITE, a_ant))
        if step == 2:
            a2 = progress(elapsed, 0.55)
            label(draw, (618, 346), "• 即将抽取：n 个独立同分布随机样本", 19, color(BLUE, a2))
            label(draw, (618, 388), "• 由样本构造的函数，才会随抽样跳动", 19, color(MUTED, a2))

    # Arrows from Population to Sample (step >= 3)
    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        def _arrows(d, m, s):
            for dy in (-22, 0, 22):
                draw_arrow_hi(d, m(498, 355 + dy), m(596, 355 + dy), (*BLUE, int(185 * a3)), width=max(2, int(2.0 * s)), head_len=10 * s)
        aa_overlay(draw, (490, 315, 608, 395), _arrows)
        label(draw, (548, 304), "i.i.d. 抽样", 16, color(BLUE, a3), anchor="mm")

    # Right: Simple random sample & Statistics
    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (618, 218), "简单随机样本与统计量", 23, color(GOLD, a3), role="sans_bold")
        formula(draw, (618, 268), r"X_1, X_2, \dots, X_n \sim F\text{ (i.i.d.)}", 24, color(WHITE, a3), anchor="lm", color_map=COLOR_MAP)

    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        label(draw, (618, 322), "抽样前：随机变量", 18, color(BLUE, a4), role="sans_bold", anchor="lm")
        label(draw, (782, 322), "→", 20, color(MUTED, a4), anchor="lm")
        label(draw, (814, 322), "落地后：具体观测值", 18, color(WHITE, a4), anchor="lm")
        formula(draw, (988, 322), r"x_1, \dots, x_n", 20, color(WHITE, a4), anchor="lm")

    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        formula(draw, (618, 376), r"\bar{X} = \frac{1}{n}\sum_{i=1}^n X_i", 26, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)
        formula(draw, (618, 434), r"S^2 = \frac{1}{n-1}\sum_{i=1}^n (X_i - \bar{X})^2", 25, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)
        label(draw, (618, 480), "统计量：只由样本构成、不含任何未知参数", 18, color(MINT, a5), role="sans_bold")

    # Step 6: Bottom discrimination row (well left of Little Sigma)
    if step >= 6:
        a6 = progress(elapsed, 0.55)
        draw.line((100, 514, 1030, 514), fill=FAINT, width=1)
        label(draw, (100, 548), "✓ 是统计量：", 20, color(MINT, a6), role="sans_bold", anchor="lm")
        formula(draw, (238, 548), r"\bar{X},\; S^2,\; \max_i X_i", 24, color(WHITE, a6), anchor="lm", color_map=COLOR_MAP)

        label(draw, (545, 548), "× 不是统计量：", 20, color(CORAL, a6), role="sans_bold", anchor="lm")
        formula(draw, (704, 548), r"\bar{X} - \mu,\;\; \frac{\bar{X}-\mu}{\sigma}", 23, color(MUTED, a6), anchor="lm", color_map=COLOR_MAP)
        label(draw, (545, 588), "（含有未知参数 μ 或 σ，无法直接由数据算出）", 16, color(CORAL, a6), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 3: sampling_dist_simulation (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_sampling_dist_simulation(draw, step, elapsed, t):
    data = sim_data()["pop_sim"]
    mu = data["mu"]          # 2.0
    sigma = data["sigma"]    # 4.0
    showcase = data["showcase_rounds_n6"]
    means_n6 = data["means_n6"]
    means_n24 = data["means_n24"]

    heading(draw, "把每轮均值落成一点：抽样分布", size=44)
    subheading(draw, "模拟重复试验 · 正态总体 N(μ = 2, σ = 4)", right_text="每次抽样生成 1 个样本均值")

    # Shared x-range [-8, 12] across top (population) and bottom (sampling distribution)
    x_min, x_max = -8.0, 12.0
    x0, x1 = 104, 792
    top_y0, top_y1 = 234, 328
    bot_y0, bot_y1 = 398, 558

    def x_of(val: float) -> float:
        return x0 + (clamp(val, x_min, x_max) - x_min) / (x_max - x_min) * (x1 - x0)

    # Top panel: Population N(2, 4^2) (progressive reveal across steps 0..1)
    a_top_axis = progress(elapsed, 0.7) if step == 0 else 1.0
    a_bot_axis = smoothstep(1.8, 3.0, elapsed) if step == 0 else 1.0
    draw_axis(
        draw,
        (x0, top_y0, x1, top_y1),
        x_ticks=(),
        show_y=False,
    )
    label(draw, (x0, top_y0 - 8), "总体分布  N(2, 4²)   个体标准差 σ = 4", 18, color(BLUE, a_top_axis), role="sans_bold", anchor="lb")

    # Bottom panel: Sampling distribution of X-bar
    if a_bot_axis > 0.05:
        draw_axis(
            draw,
            (x0, bot_y0, x1, bot_y1),
            x_ticks=[((v - x_min) / (x_max - x_min), str(v)) for v in (-6, -2, 2, 6, 10)],
            show_y=False,
        )
        label(draw, (x0, bot_y0 - 10), "样本均值抽样分布（每轮均值的落点）", 18, color(GOLD, a_bot_axis), role="sans_bold", anchor="lb")

    # Precompute histograms for steps >= 4
    bins = np.linspace(x_min, x_max, 49)
    hist6, _ = np.histogram(means_n6, bins=bins, density=True)
    hist24, _ = np.histogram(means_n24, bins=bins, density=True)
    max_dens = max(_norm_pdf(mu, mu, data["se_theo_n24"]), float(hist24.max())) * 1.08

    # Active round animation index for steps 2 & 3
    if step == 2:
        active_rounds = 1
        active_idx = 0
        drop_p = smoothstep(0.4, 1.8, elapsed)
    elif step == 3:
        r_float = clamp(elapsed / 0.52, 0.0, 7.0)
        active_idx = min(7, int(r_float) + 1)
        active_rounds = active_idx + 1
        drop_p = 1.0
    else:
        active_rounds = 0
        active_idx = -1
        drop_p = 1.0

    def _paint_sim(d, m, s):
        # Vertical true mu = 2 dashed guide (appears cleanly in step 1+)
        mx = x_of(mu)
        a_mu = smoothstep(0.2, 1.2, elapsed) if step == 1 else (0.0 if step == 0 else 1.0)
        if a_mu > 0.02:
            draw_dashed_line(d, m(mx, top_y0 + 4), m(mx, bot_y1), (*WHITE, int(115 * a_mu)), width=max(1, int(1.6 * s)), dash=8 * s, gap=6 * s)
            if step == 1:
                draw_dot_hi(d, m(mx, top_y1), 5.5, GOLD, s, alpha=a_mu, glow=True)

        # Population PDF curve (draws smoothly left-to-right in step 0)
        pop_max = _norm_pdf(mu, mu, sigma)
        draw_frac = smoothstep(0.1, 2.2, elapsed) if step == 0 else 1.0
        n_pts = max(2, int(160 * draw_frac))
        pts_pop = []
        for i in range(n_pts):
            xv = x_min + (x_max - x_min) * i / 159.0
            yv = _norm_pdf(xv, mu, sigma) / pop_max
            pts_pop.append(m(x_of(xv), top_y1 - (top_y1 - top_y0 - 12) * yv))
        draw_glow_polyline_hi(d, pts_pop, BLUE, s, width=2.4, alpha=0.95)

        # Highlight sigma = 4 width arrow in step 1 (intro) and step 7 (constancy takeaway)
        if step == 1:
            a_sig = smoothstep(1.4, 2.6, elapsed)
            if a_sig > 0.02:
                by = top_y1 - (top_y1 - top_y0) * 0.54
                p_l, p_r = m(x_of(mu), by), m(x_of(mu + sigma * a_sig), by)
                draw_arrow_hi(d, p_l, p_r, (*CORAL, int(235 * a_sig)), width=max(2, int(2.4 * s)), head_len=9 * s)
        elif step >= 7:
            a7 = progress(elapsed, 0.5)
            by = top_y1 - (top_y1 - top_y0) * 0.56
            p_l, p_r = m(x_of(mu), by), m(x_of(mu + sigma), by)
            draw_arrow_hi(d, p_l, p_r, (*BLUE, int(245 * a7)), width=max(2, int(2.6 * s)), head_len=10 * s)

        # Step 5: Dynamic ±SE = 1.633 span bracket on n=6 curve so step 5 has clear visual motion
        if step == 5:
            a5_span = smoothstep(0.3, 1.4, elapsed)
            if a5_span > 0.02:
                se6 = data["se_theo_n6"]
                by_se = bot_y1 - (bot_y1 - bot_y0) * 0.54
                p_l = m(x_of(mu - se6 * a5_span), by_se)
                p_r = m(x_of(mu + se6 * a5_span), by_se)
                d.line((*p_l, *p_r), fill=(*GOLD, int(235 * a5_span)), width=max(2, int(2.6 * s)))
                draw_dot_hi(d, p_l, 4.5, GOLD, s, alpha=a5_span, glow=True)
                draw_dot_hi(d, p_r, 4.5, GOLD, s, alpha=a5_span, glow=True)

        # Steps 2..3: Showcase single draws dropping down to gold dots
        if active_rounds > 0:
            cur = showcase[active_idx]
            for v in cur["points"]:
                draw_dot_hi(d, m(x_of(v), top_y1 - 8), 5.0, BLUE, s, alpha=0.92, glow=True)
            # Vertical drop arrow for current round mean
            cm_x = x_of(cur["mean"])
            drop_y = top_y1 + (bot_y1 - 12 - top_y1) * drop_p
            draw_dashed_line(d, m(cm_x, top_y1), m(cm_x, drop_y), (*GOLD, 185), width=max(1, int(1.8 * s)), dash=6 * s, gap=5 * s)
            # Accumulated gold dots on bottom axis
            for r_i in range(active_rounds):
                mv = showcase[r_i]["mean"]
                if r_i == active_idx and drop_p < 0.92:
                    draw_dot_hi(d, m(cm_x, drop_y), 6.2, GOLD, s, alpha=0.95, glow=True)
                else:
                    draw_dot_hi(d, m(x_of(mv), bot_y1 - 10 - (r_i % 3) * 11), 6.0, GOLD, s, alpha=0.95, glow=True)

        # Steps >= 4: Full 2000-round histogram + theoretical curve for n = 6
        if step >= 4:
            a4 = progress(elapsed, 0.7) if step == 4 else 1.0
            scale_h = (bot_y1 - bot_y0 - 12) / (max_dens if step >= 6 else (_norm_pdf(mu, mu, data["se_theo_n6"]) * 1.15))
            # Gold histogram bars (n = 6)
            for b_i, h_val in enumerate(hist6):
                if h_val <= 1e-4:
                    continue
                bx0 = x_of(float(bins[b_i]))
                bx1 = x_of(float(bins[b_i + 1]))
                bh = h_val * scale_h * a4
                p0 = m(bx0 + 1.0, bot_y1 - bh)
                p1 = m(bx1 - 1.0, bot_y1)
                d.rectangle((*p0, *p1), fill=(*GOLD, int(72 * a4)), outline=(*GOLD, int(145 * a4)), width=max(1, s))
            pts6 = []
            se6 = data["se_theo_n6"]
            for i in range(180):
                xv = x_min + (x_max - x_min) * i / 179.0
                bh = _norm_pdf(xv, mu, se6) * scale_h * a4
                pts6.append(m(x_of(xv), bot_y1 - bh))
            draw_glow_polyline_hi(d, pts6, GOLD, s, width=2.6, alpha=a4)

        # Steps >= 6: Overlay n = 24 histogram + theoretical curve in MINT
        if step >= 6:
            a6 = progress(elapsed, 0.7) if step == 6 else 1.0
            scale_h = (bot_y1 - bot_y0 - 12) / max_dens
            for b_i, h_val in enumerate(hist24):
                if h_val <= 1e-4:
                    continue
                bx0 = x_of(float(bins[b_i]))
                bx1 = x_of(float(bins[b_i + 1]))
                bh = h_val * scale_h * a6
                p0 = m(bx0 + 1.0, bot_y1 - bh)
                p1 = m(bx1 - 1.0, bot_y1)
                d.rectangle((*p0, *p1), fill=(*MINT, int(68 * a6)), outline=(*MINT, int(155 * a6)), width=max(1, s))
            pts24 = []
            se24 = data["se_theo_n24"]
            for i in range(180):
                xv = x_min + (x_max - x_min) * i / 179.0
                bh = _norm_pdf(xv, mu, se24) * scale_h * a6
                pts24.append(m(x_of(xv), bot_y1 - bh))
            draw_glow_polyline_hi(d, pts24, MINT, s, width=2.8, alpha=a6)

    aa_overlay(draw, (x0 - 10, top_y0 - 10, x1 + 10, bot_y1 + 10), _paint_sim)
    if step >= 1:
        a_mu_lbl = smoothstep(0.2, 1.0, elapsed) if step == 1 else 1.0
        label(draw, (x_of(mu), top_y0 - 8), "μ = 2", 16, color(WHITE, a_mu_lbl), role="math_bold", anchor="mb")
    if step == 1:
        a_sig_lbl = smoothstep(1.6, 2.5, elapsed)
        if a_sig_lbl > 0.05:
            label(draw, (x_of(mu + sigma * 0.5), top_y1 - (top_y1 - top_y0) * 0.54 - 16), "σ = 4", 16, color(CORAL, a_sig_lbl), role="math_bold", anchor="mm")
    if step == 5:
        a5_lbl = smoothstep(0.5, 1.4, elapsed)
        label(draw, (x_of(mu + data["se_theo_n6"]) + 10, bot_y1 - (bot_y1 - bot_y0) * 0.54), "± SE = 1.633", 16, color(GOLD, a5_lbl), role="sans_bold", anchor="lm")

    # Right summary column (progressive reveal from step 1 so step 0->1 has crisp motion)
    rx = 835
    if step == 0:
        a0_r = smoothstep(2.4, 3.6, elapsed)
        label(draw, (rx, 240), "什么是抽样分布？", 21, color(GOLD, a0_r), role="sans_bold")
        label(draw, (rx, 280), "统计量本身是随机变量，", 18, color(WHITE, a0_r))
        label(draw, (rx, 310), "反复抽样后它的取值", 18, color(WHITE, a0_r))
        label(draw, (rx, 340), "会形成自己的概率分布。", 18, color(BLUE, a0_r))
    else:
        a_cfg = smoothstep(2.2, 3.3, elapsed) if step == 1 else 1.0
        label(draw, (rx, 218), "模拟设置（2000 轮）", 20, color(WHITE, a_cfg), role="sans_bold")
        formula(draw, (rx, 256), r"X_i \sim N(2,\; 4^2)", 22, color(BLUE, a_cfg), anchor="lm", color_map=COLOR_MAP)
        label(draw, (rx, 286), "个体标准差 σ = 4.000", 17, color(MUTED, a_cfg))

    if step in (2, 3):
        cur = showcase[active_idx]
        label(draw, (rx, 336), f"当前第 {active_idx + 1} 轮（n = 6）", 19, GOLD, role="sans_bold")
        label(draw, (rx, 368), f"本轮样本均值 = {cur['mean']:+.2f}", 21, WHITE, role="math_bold")

    if step >= 4:
        a5 = progress(elapsed, 0.5) if step == 4 else 1.0
        draw.line((rx, 326, 1145, 326), fill=FAINT, width=1)
        if step == 5:
            # Pulsing accent bar highlighting theory vs empirical verification
            pulse5 = 0.65 + 0.35 * math.sin(t * 4.0)
            draw.rectangle((rx - 14, 342, rx - 10, 412), fill=color(GOLD, pulse5))
        label(draw, (rx, 342), "n = 6（金色曲线）", 19, color(GOLD, a5), role="sans_bold")
        label(draw, (rx, 370), "理论 SE = 4 / √6 = 1.633", 17, color(GOLD if step == 5 else WHITE, a5), role="sans_bold" if step == 5 else "sans")
        label(draw, (rx, 394), f"2000 轮实测 SD = {data['emp_se_n6']:.3f}", 17, color(WHITE if step == 5 else MUTED, a5))

    if step >= 6:
        a6 = progress(elapsed, 0.5) if step == 6 else 1.0
        draw.line((rx, 424, 1145, 424), fill=FAINT, width=1)
        label(draw, (rx, 438), "n = 24（4 倍样本 · 绿色）", 19, color(MINT, a6), role="sans_bold")
        label(draw, (rx, 466), "理论 SE = 4 / √24 = 0.816", 17, color(WHITE, a6))
        label(draw, (rx, 490), f"2000 轮实测 SD = {data['emp_se_n24']:.3f}", 17, color(MUTED, a6))

    if step >= 7:
        a7 = progress(elapsed, 0.5)
        label(draw, (x0, 594), "结论：增大 n 不缩小个体差异 σ = 4，只把均值波动 SE 压缩为原来的一半", 19, color(MINT, a7), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 4: mean_var_derivation (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_mean_var_derivation(draw, step, elapsed, t):
    heading(draw, "零跳步推导：均值与方差公式", size=44)
    subheading(draw, "四行代数揭示平方根律：为什么 4 倍样本才换来一半标准误", right_text="i.i.d. 样本假设")

    # Left column: 4-line zero-skip derivation
    lx = 92
    formula(draw, (lx, 226), r"X_1,\dots,X_n \text{ i.i.d.},\quad \mathbb{E}[X_i]=\mu,\quad \text{Var}(X_i)=\sigma^2", 21, MUTED, anchor="lm", color_map=COLOR_MAP)

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 266), "① 期望（线性性）", 18, color(GOLD, a1), role="sans_bold")
        formula(draw, (lx + 14, 306), r"\mathbb{E}[\bar{X}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = \frac{1}{n}(n\mu) = \mu", 24, color(WHITE, a1), anchor="lm", color_map=COLOR_MAP)

    if step >= 2:
        a2 = progress(elapsed, 0.45) if step == 2 else 1.0
        label(draw, (lx + 14, 338), "→ 抽样分布的重心无偏对准总体真值 μ", 17, color(GOLD, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (lx, 372), "② 方差（常数平方 + 独立消去交叉项）", 18, color(BLUE, a3), role="sans_bold")
        formula(draw, (lx + 14, 416), r"\text{Var}(\bar{X}) = \text{Var}\left(\frac{1}{n}\sum_{i=1}^n X_i\right) = \frac{1}{n^2}\text{Var}\left(\sum_{i=1}^n X_i\right)", 23, color(WHITE, a3), anchor="lm", color_map=COLOR_MAP)

    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        formula(draw, (lx + 96, 474), r"= \frac{1}{n^2}\sum_{i=1}^n \text{Var}(X_i) = \frac{n\sigma^2}{n^2}", 24, color(WHITE, a4), anchor="lm", color_map=COLOR_MAP)
        label(draw, (lx + 465, 474), "独立 ⇒ Cov = 0", 16, color(MINT, a4), role="sans_bold", anchor="lm")

    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        draw.line((lx, 510, 645, 510), fill=color(GOLD, a5), width=2)
        formula(draw, (lx + 14, 566), r"\text{Var}(\bar{X}) = \frac{\sigma^2}{n}, \quad \text{SE}(\bar{X}) = \frac{\sigma}{\sqrt{n}}", 28, color(WHITE, a5), anchor="lm", color_map=COLOR_MAP)

    # Right column: 1 / sqrt(n) curve for sigma = 4 (shifted slightly left/up for generous mascot clearance)
    box = (712, 246, 1106, 464)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(6 / 100, "6"), (24 / 100, "24"), (50 / 100, "50"), (96 / 100, "96")],
        y_ticks=[(0.25, "0.5"), (0.5, "1.0"), (0.75, "1.5"), (1.0, "2.0")],
        x_label="样本量 n",
        y_label="标准误 SE (σ = 4)",
    )

    def px(n_val: float) -> float:
        return x0 + (x1 - x0) * (n_val / 100.0)

    def py(se_val: float) -> float:
        return y1 - (y1 - y0) * clamp(se_val / 2.0, 0.0, 1.05)

    def _curve(d, m, s):
        # Main i.i.d. curve sigma / sqrt(n)
        pts = []
        max_n = 100.0 if step >= 5 else (30.0 if step >= 3 else 12.0)
        for i in range(140):
            nv = 4.0 + (max_n - 4.0) * i / 139.0
            pts.append(m(px(nv), py(4.0 / math.sqrt(nv))))
        draw_glow_polyline_hi(d, pts, GOLD, s, width=2.8, alpha=0.95)

        # Highlight landmarks: n=6, 24, 96
        marks = [(6, 4.0 / math.sqrt(6), BLUE), (24, 4.0 / math.sqrt(24), GOLD), (96, 4.0 / math.sqrt(96), MINT)]
        for idx, (nv, sev, col) in enumerate(marks):
            if step < 5 and idx > 0:
                continue
            pt = m(px(nv), py(sev))
            draw_dashed_line(d, m(px(nv), y1), pt, (*col, 130), width=max(1, s), dash=5 * s, gap=4 * s)
            draw_dot_hi(d, pt, 6.2, col, s, alpha=1.0, glow=True)

        # Step 6: Positive correlation curve rho = 0.2 -> SE = sigma * sqrt((1 + (n-1)*rho) / n)
        if step >= 6:
            a6 = progress(elapsed, 0.65)
            pts_corr = []
            rho = 0.16
            for i in range(120):
                nv = 4.0 + 96.0 * i / 119.0
                se_c = 4.0 * math.sqrt((1.0 + (nv - 1.0) * rho) / nv)
                if se_c <= 2.05:
                    pts_corr.append(m(px(nv), py(se_c)))
            if len(pts_corr) >= 2:
                draw_glow_polyline_hi(d, pts_corr, CORAL, s, width=2.2, alpha=0.88 * a6)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 12, y1 + 10), _curve)

    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        label(draw, (px(6) + 14, py(1.633) + 14), "1.63", 16, color(BLUE, a5), role="math_bold", anchor="lt")
        label(draw, (px(24) + 12, py(0.816) - 10), "0.82", 16, color(GOLD, a5), role="math_bold", anchor="lb")
        label(draw, (px(96) - 6, py(0.408) - 16), "0.41", 16, color(MINT, a5), role="math_bold", anchor="rb")
        label(draw, (910, 344), "×4 样本 ⇒ ÷2 误差", 17, color(GOLD, a5), role="sans_bold", anchor="mm")

    if step >= 6:
        a6 = progress(elapsed, 0.55)
        label(draw, (945, 240), "正相关样本（收敛受阻）", 16, color(CORAL, a6), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: normal_geometry_dof (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_normal_geometry_dof(draw, step, elapsed, t):
    heading(draw, "正态样本几何：独立性与 n−1 自由度", size=44)
    subheading(draw, "§6.2 把 n = 3 个样本看作三维空间里的一个向量", right_text="正交分解 + 球对称性")

    # Isometric 3D projection helper on left side (center around 340, 415)
    ox, oy = 328.0, 428.0
    scale3d = 46.0
    # Slight gentle breathing rotation for 3D depth
    ang = 0.04 * math.sin(t * 0.45)

    def proj(x1: float, x2: float, x3: float):
        # Rotate slightly around vertical axis x3
        rx = x1 * math.cos(ang) - x2 * math.sin(ang)
        ry = x1 * math.sin(ang) + x2 * math.cos(ang)
        sx = ox + (ry * 0.88 - rx * 0.72) * scale3d
        sy = oy + (rx * 0.38 + ry * 0.30 - x3 * 0.92) * scale3d
        return (sx, sy)

    x_vec = (0.5, 4.2, 2.8)
    m_val = 2.5
    xbar_vec = (m_val, m_val, m_val)
    # Orthogonal plane spanning vectors perpendicular to (1,1,1)
    u2 = (1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0)
    u3 = (1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0))

    def _paint_3d(d, m, s):
        p_o = m(*proj(0, 0, 0))
        # 3D axes
        ax_len = 4.3
        for vec, col in (((ax_len, 0, 0), FAINT), ((0, ax_len, 0), FAINT), ((0, 0, ax_len), FAINT)):
            draw_arrow_hi(d, p_o, m(*proj(*vec)), (*col, 210), width=max(1, int(1.8 * s)), head_len=9 * s)

        # Step 4+: Orthogonal (n-1)-dim hyperplane passing through xbar_vec
        if step >= 4:
            a4 = progress(elapsed, 0.65) if step == 4 else 1.0
            rad = 2.55
            corners = []
            for s2, s3 in ((-rad, -rad), (rad, -rad), (rad, rad), (-rad, rad)):
                pt = (
                    xbar_vec[0] + s2 * u2[0] + s3 * u3[0],
                    xbar_vec[1] + s2 * u2[1] + s3 * u3[1],
                    xbar_vec[2] + s2 * u2[2] + s3 * u3[2],
                )
                corners.append(m(*proj(*pt)))
            d.polygon(corners, fill=(*CORAL, int(34 * a4)), outline=(*CORAL, int(155 * a4)))

        # Step 5+: Spherical symmetry contour rings around origin
        if step >= 5:
            a5 = progress(elapsed, 0.65) if step == 5 else 1.0
            for rr, aa in ((1.6, 55), (2.7, 42), (3.8, 30)):
                r_px = rr * scale3d * 0.85
                c_o = proj(0, 0, 0)
                p0 = m(c_o[0] - r_px, c_o[1] - r_px)
                p1 = m(c_o[0] + r_px, c_o[1] + r_px)
                d.ellipse((*p0, *p1), outline=(*BLUE, int(aa * 2.2 * a5)), width=max(1, int(1.4 * s)))

        # Step 2+: All-ones line (1,1,1) and projection vector xbar_vec
        if step >= 2:
            a2 = progress(elapsed, 0.55) if step == 2 else 1.0
            p_ones_neg = m(*proj(-0.6, -0.6, -0.6))
            p_ones_pos = m(*proj(3.9, 3.9, 3.9))
            draw_dashed_line(d, p_ones_neg, p_ones_pos, (*GOLD, int(145 * a2)), width=max(1, int(1.6 * s)), dash=7 * s, gap=5 * s)
            p_xb = m(*proj(*xbar_vec))
            draw_arrow_hi(d, p_o, p_xb, (*GOLD, int(245 * a2)), width=max(2, int(3.0 * s)), head_len=12 * s)

        # Step 1+: Sample vector x
        if step >= 1:
            a1 = progress(elapsed, 0.55) if step == 1 else 1.0
            p_x = m(*proj(*x_vec))
            draw_arrow_hi(d, p_o, p_x, (*BLUE, int(245 * a1)), width=max(2, int(3.2 * s)), head_len=13 * s)
            draw_dot_hi(d, p_x, 5.2, WHITE, s, alpha=a1, glow=True)

        # Step 3+: Residual vector e = x - xbar_vec + 90-deg marker
        if step >= 3:
            a3 = progress(elapsed, 0.55) if step == 3 else 1.0
            p_xb = m(*proj(*xbar_vec))
            p_x = m(*proj(*x_vec))
            draw_arrow_hi(d, p_xb, p_x, (*CORAL, int(245 * a3)), width=max(2, int(3.0 * s)), head_len=12 * s)
            # Crisp 90-degree corner marker at xbar_vec
            e_dir = tuple((x_vec[k] - xbar_vec[k]) for k in range(3))
            e_norm = math.sqrt(sum(v * v for v in e_dir))
            ones_u = (1.0 / math.sqrt(3.0),) * 3
            e_u = tuple(v / e_norm for v in e_dir)
            sq = 0.42
            q1 = tuple(xbar_vec[k] - sq * ones_u[k] for k in range(3))
            q2 = tuple(q1[k] + sq * e_u[k] for k in range(3))
            q3 = tuple(xbar_vec[k] + sq * e_u[k] for k in range(3))
            d.line([m(*proj(*q1)), m(*proj(*q2)), m(*proj(*q3))], fill=(*MINT, int(235 * a3)), width=max(1, int(2.0 * s)))

    aa_overlay(draw, (82, 200, 628, 590), _paint_3d)

    # Axis & vector labels
    label(draw, proj(4.5, 0, 0), "x₁", 17, MUTED, role="math_it", anchor="mm")
    label(draw, proj(0, 4.5, 0), "x₂", 17, MUTED, role="math_it", anchor="mm")
    label(draw, proj(0, 0, 4.55), "x₃", 17, MUTED, role="math_it", anchor="mm")
    if step >= 1:
        px_lbl = proj(*x_vec)
        label(draw, (px_lbl[0] + 18, px_lbl[1] - 18), "样本向量 x", 18, BLUE, role="sans_bold", anchor="lm")
    if step >= 2:
        p1_lbl = proj(2.2, 2.2, 2.2)
        label(draw, (p1_lbl[0] - 18, p1_lbl[1] - 34), "全一轴 (1,1,1)", 17, GOLD, role="sans_bold", anchor="rb")
    if step >= 3:
        mid_e = proj(*(0.5 * (x_vec[k] + xbar_vec[k]) for k in range(3)))
        label(draw, (mid_e[0] + 22, mid_e[1] + 28), "残差 e ⊥ 1", 17, CORAL, role="sans_bold", anchor="lm")

    # Right column: Geometric-to-algebraic bridge (x=655..1145, y=220..520)
    rx = 656
    if step >= 0:
        label(draw, (rx, 220), "正交分解（n 维空间）", 21, WHITE, role="sans_bold")
        formula(draw, (rx, 264), r"x = \bar{X}\cdot 1 + e", 28, WHITE, anchor="lm", color_map=COLOR_MAP)

    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        label(draw, (rx, 308), "• 均值方向 1：只沿一条直线伸缩 → 1 维", 18, color(GOLD, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        label(draw, (rx, 342), "• 残差向量 e：所有离差之和 = 0 → 与均值轴正交", 18, color(CORAL, a3))

    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (rx, 376), "• 被锁在 (n−1) 维超平面 → 自由度 = n − 1", 18, color(MINT, a4), role="sans_bold")

    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        draw.line((rx, 408, 1130, 408), fill=FAINT, width=1)
        formula(draw, (rx, 444), r"\sum_{i=1}^n X_i^2 = n\bar{X}^2 + \sum_{i=1}^n (X_i-\bar{X})^2", 22, color(BLUE, a5), anchor="lm", color_map=COLOR_MAP)

    if step >= 6:
        a6 = progress(elapsed, 0.5) if step == 6 else 1.0
        label(draw, (rx, 484), "正态球对称旋转 → 正交方向坐标彼此独立", 18, color(WHITE, a6), role="sans_bold")

    if step >= 7:
        a7 = progress(elapsed, 0.55)
        formula(draw, (rx, 536), r"\bar{X} \;⊥\; S^2,\quad \frac{(n-1)S^2}{\sigma^2} \sim \chi^2_{n-1}", 25, color(GOLD, a7), anchor="lm", color_map=COLOR_MAP)


# ---------------------------------------------------------------------------
# Scene 6: three_distributions_map (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_three_distributions_map(draw, step, elapsed, t):
    curves = sim_data()["curves"]
    heading(draw, "一张图连起三大抽样分布", size=44)
    subheading(draw, "§6.2 共同源头：独立同分布的标准正态变量", right_text="衔接 S1E04 / S1E05")

    # Source node at top center (cx=585, y=208)
    src_x, src_y = 585, 208
    a_src = progress(elapsed, 0.5) if step <= 1 else 1.0
    formula(draw, (src_x, src_y), r"Z_1, Z_2, \dots, Z_n \;\sim\; N(0, 1)\text{  (i.i.d.)}", 24, color(BLUE, a_src), anchor="mm", color_map=COLOR_MAP)

    # Three branch column centers (kept safely left of Little Sigma!)
    cols = [
        {"cx": 235, "col": CORAL, "name": "χ² 分布（卡方）", "who": "Pearson · 1900", "expr": r"\chi^2_{n-1} = \frac{(n-1)S^2}{\sigma^2}", "note": "刻画样本方差的波动", "min_step": 2},
        {"cx": 585, "col": GOLD, "name": "t 分布（学生 t）", "who": "Gosset · 1908", "expr": r"t_{n-1} = \frac{\bar{X}-\mu}{S\,/\,\sqrt{n}}", "note": "未知 σ 下的均值推断", "min_step": 4},
        {"cx": 935, "col": MINT, "name": "F 分布（方差比）", "who": "Fisher / Snedecor", "expr": r"F = \frac{S_1^2/\sigma_1^2}{S_2^2/\sigma_2^2}", "note": "两独立样本方差比较", "min_step": 6},
    ]

    # Branch connectors + mini PDF curves (plus live source N(0,1) bell during steps 0..1)
    def _branches_and_curves(d, m, s):
        if step <= 1:
            a01 = progress(elapsed, 0.65) if step == 0 else 1.0
            # Central living N(0,1) mother bell & preview guide rays before the 3 branches appear
            bx0, by0, bx1, by1 = 415, 292, 755, 422
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, int(200 * a01)), width=max(1, int(1.6 * s)))
            xs_z, yz = curves["t_x"], curves["z_pdf"]
            ymax_z = max(yz) * 1.08
            pts_z = [m(bx0 + (bx1 - bx0) * ((xv + 4.5) / 9.0), by1 - (by1 - by0) * (yv / ymax_z)) for xv, yv in zip(xs_z, yz)]
            draw_glow_polyline_hi(d, pts_z, BLUE, s, width=2.8, alpha=a01)
            if step == 1:
                for k in range(5):
                    xv = -2.2 + 1.1 * k + 0.18 * math.sin(t * 2.4 + k * 1.3)
                    yv = _norm_pdf(xv, 0.0, 1.0)
                    px_dot = bx0 + (bx1 - bx0) * ((xv + 4.5) / 9.0)
                    py_dot = by1 - (by1 - by0) * (yv / ymax_z)
                    draw_dot_hi(d, m(px_dot, py_dot), 5.0, GOLD, s, alpha=0.92, glow=True)
                for c in cols:
                    draw_dashed_line(d, m(src_x, 434), m(c["cx"], 494), (*c["col"], 95), width=max(1, int(1.6 * s)), dash=7 * s, gap=6 * s)
        for idx, c in enumerate(cols):
            if step < c["min_step"]:
                continue
            a = progress(elapsed, 0.55) if step == c["min_step"] else 1.0
            cx = c["cx"]
            # Branch arrow from source to column header
            p_start = m(src_x + (idx - 1) * 70, src_y + 18)
            p_end = m(cx, 256)
            draw_arrow_hi(d, p_start, p_end, (*c["col"], int(195 * a)), width=max(2, int(2.0 * s)), head_len=9 * s)

            # Mini curve axis box: width 240, y in [448, 520] (generous air below formula!)
            bx0, by0, bx1, by1 = cx - 120, 448, cx + 120, 520
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, int(200 * a)), width=max(1, int(1.5 * s)))

            if idx == 0:
                xs, ys = curves["chi2_x"], curves["chi2_df5"]
                ymax = max(ys) * 1.1
                pts = [m(bx0 + (bx1 - bx0) * (xv / 18.0), by1 - (by1 - by0) * (yv / ymax)) for xv, yv in zip(xs, ys)]
                if step >= 3:
                    a_fill = smoothstep(0.0, 1.0, elapsed) if step == 3 else 1.0
                    poly = [m(bx0, by1)] + pts + [m(bx1, by1)]
                    d.polygon(poly, fill=(*CORAL, int(46 * a_fill)))
                draw_glow_polyline_hi(d, pts, CORAL, s, width=2.4, alpha=a)
                if step == 3:
                    # Live sweeping glow dot illustrating positive right-skewed tail
                    tail_u = 0.28 + 0.56 * (0.5 + 0.5 * math.sin(t * 2.2 - 1.2))
                    ti = min(len(pts) - 1, int(tail_u * (len(pts) - 1)))
                    draw_dot_hi(d, pts[ti], 5.2, CORAL, s, alpha=0.95, glow=True)
            elif idx == 1:
                xs = curves["t_x"]
                yz = curves["z_pdf"]
                # Use df=2 for visual clarity alongside N(0,1) so shorter peak & heavier tails pop clearly
                yt = [math.pow(1.0 + (xv * xv) / 2.0, -1.5) / (2.0 * math.sqrt(2.0)) for xv in xs]
                ymax = max(yz) * 1.06
                # Crisp high-contrast dashed N(0,1) reference curve
                pts_z = [m(bx0 + (bx1 - bx0) * ((xv + 4.5) / 9.0), by1 - (by1 - by0) * (yv / ymax)) for xv, yv in zip(xs, yz)]
                for k in range(0, len(pts_z) - 3, 5):
                    d.line(pts_z[k : k + 3], fill=(176, 214, 255, int(215 * a)), width=max(2, int(2.0 * s)))
                pts_t = [m(bx0 + (bx1 - bx0) * ((xv + 4.5) / 9.0), by1 - (by1 - by0) * (yv / ymax)) for xv, yv in zip(xs, yt)]
                if step >= 5:
                    a_tf = smoothstep(0.0, 1.0, elapsed) if step == 5 else 1.0
                    poly_t = [m(bx0, by1)] + pts_t + [m(bx1, by1)]
                    d.polygon(poly_t, fill=(*GOLD, int(36 * a_tf)))
                draw_glow_polyline_hi(d, pts_t, GOLD, s, width=2.6, alpha=a)
            else:
                xs, yf = curves["f_x"], curves["f_5_10"]
                ymax = max(yf) * 1.1
                pts_f = [m(bx0 + (bx1 - bx0) * (xv / 5.5), by1 - (by1 - by0) * (yv / ymax)) for xv, yv in zip(xs, yf)]
                poly_f = [m(bx0, by1)] + pts_f + [m(bx1, by1)]
                d.polygon(poly_f, fill=(*MINT, int(38 * a)))
                draw_glow_polyline_hi(d, pts_f, MINT, s, width=2.4, alpha=a)

    aa_overlay(draw, (86, 218, 1085, 534), _branches_and_curves)

    # Portraits, titles, formulas, notes for each column
    portraits = [portrait_pearson(72, 84), portrait_gosset(72, 84), portrait_fisher(72, 84)]
    for idx, c in enumerate(cols):
        if step < c["min_step"]:
            continue
        a = progress(elapsed, 0.55) if step == c["min_step"] else 1.0
        cx = c["cx"]
        paste_portrait(draw, portraits[idx], cx - 78, 300, alpha=a, ring_color=c["col"], ring_alpha=140)
        label(draw, (cx - 26, 282), c["name"], 20, color(c["col"], a), role="sans_bold", anchor="lm")
        label(draw, (cx - 26, 308), c["who"], 15, color(MUTED, a), anchor="lm")
        formula(draw, (cx, 370), c["expr"], 22, color(WHITE, a), anchor="mm", color_map=COLOR_MAP)
        label(draw, (cx, 538), c["note"], 17, color(c["col"], a), role="sans_bold", anchor="mm")

    if step == 1:
        a1 = progress(elapsed, 0.55)
        for c in cols:
            label(draw, (c["cx"], 514), c["name"], 18, color(c["col"], 0.62 * a1), role="sans_bold", anchor="mm")

    if step >= 3:
        a3_chi = smoothstep(0.0, 0.8, elapsed) if step == 3 else 1.0
        label(draw, (235, 434), "非负右偏 · 自由度越大越对称", 14, color(CORAL if step == 3 else MUTED, a3_chi), anchor="mm")

    if step >= 5:
        label(draw, (585, 434), "浅蓝虚线=N(0,1) · 金实线=t(厚尾)", 14, MUTED, anchor="mm")

    # Step 7: Unified bottom takeaway line
    if step >= 7:
        a7 = progress(elapsed, 0.55)
        draw.line((100, 562, 1040, 562), fill=FAINT, width=1)
        label(draw, (570, 588), "方差波动看 χ²    ·    未知方差均值看 t    ·    两组方差比看 F", 21, color(WHITE, a7), role="sans_bold", anchor="mm")
