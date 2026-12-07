"""Act 3 & Act 4 visual scenes (scenes 7–10) for S5E03: Confidence Intervals."""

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
    draw_ci_bar_hi,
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


# ---------------------------------------------------------------------------
# Scene 7: ai_benchmark_ci (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_ai_benchmark_ci(draw, step, elapsed, t):
    ai = sim_data()["ai_sim"]
    cases = ai["cases"]  # n=25, 100, 400
    mu_true = ai["mu"]   # +1.5

    heading(draw, "AI 对照：逐题配对分差与区间", size=44)
    subheading(draw, "教学模拟评测 · 真实优势 μ = +1.5 分，单题 σ = 8.0 分", right_text="同一批题：模型 A − 模型 B")

    # Main forest-plot axis for the three 95% CIs (x in [210..816], y in [236..494])
    box = (212, 236, 816, 494)
    x0, y0, x1, y1 = box
    xmin, xmax = -3.0, 6.5

    def px(v: float) -> float:
        return x0 + (clamp(v, xmin, xmax) - xmin) / (xmax - xmin) * (x1 - x0)

    draw_axis(
        draw,
        box,
        x_ticks=[((v - xmin) / (xmax - xmin), f"{v:+d}" if v != 0 else "0") for v in (-2, 0, 2, 4, 6)],
        show_y=False,
        x_label="平均配对分差及 95% 置信区间（分）",
    )

    row_ys = [292, 372, 452]
    row_cols = [CORAL, GOLD, MINT]
    min_steps = [2, 4, 5]

    def _paint_forest(d, m, s):
        # Vertical zero line (no difference) in CORAL and true advantage +1.5 in GOLD
        zx = px(0.0)
        draw_dashed_line(d, m(zx, y0), m(zx, y1), (*CORAL, 200), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
        tx = px(mu_true)
        draw_dashed_line(d, m(tx, y0), m(tx, y1), (*GOLD, 160), width=max(1, int(1.6 * s)), dash=6 * s, gap=5 * s)

        for idx, c in enumerate(cases):
            if step < min_steps[idx]:
                continue
            a = progress(elapsed, 0.6) if step == min_steps[idx] else 1.0
            ry = row_ys[idx]
            col = row_cols[idx]
            # Animate bar expanding from center mean
            lo_cur = c["mean"] - (c["mean"] - c["lo"]) * a
            hi_cur = c["mean"] + (c["hi"] - c["mean"]) * a
            d.rounded_rectangle((*m(px(lo_cur), ry - 11), *m(px(hi_cur), ry + 11)), radius=5 * s, fill=(*col, int(36 * a)))
            draw_ci_bar_hi(d, m, s, px(lo_cur), px(hi_cur), px(c["mean"]), ry, col, alpha=a, cap_h=12.0, line_w=3.2, dot_r=6.0)

    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 12, y1 + 12), _paint_forest)

    label(draw, (px(0.0), y0 - 10), "0（无差异线）", 15, CORAL, role="sans_bold", anchor="mb")
    label(draw, (px(mu_true), y0 - 10), "真实 +1.5", 15, GOLD, role="sans_bold", anchor="mb")

    # Left row labels & right numeric readouts (kept above y=500)
    for idx, c in enumerate(cases):
        if step < min_steps[idx]:
            continue
        a = progress(elapsed, 0.55) if step == min_steps[idx] else 1.0
        ry = row_ys[idx]
        col = row_cols[idx]
        label(draw, (194, ry - 10), f"n = {c['n']} 题", 20, color(col, a), role="sans_bold", anchor="rm")
        label(draw, (194, ry + 14), f"SE = {c['se']:.2f}", 15, color(MUTED, a), role="math", anchor="rm")

        rx = 842
        status = "跨过 0（未稳）" if c["crosses_zero"] else "脱离 0（显著领先）"
        label(draw, (rx, ry - 12), f"均差 {c['mean']:+.2f}   [{c['lo']:+.2f}, {c['hi']:+.2f}]", 18, color(WHITE, a), role="math_bold", anchor="lm")
        label(draw, (rx, ry + 14), status, 16, color(col, a), role="sans_bold", anchor="lm")

    # Step 3 highlight on n=25
    if step == 3:
        a3 = progress(elapsed, 0.5)
        label(draw, (212, 566), "n = 25 题：半宽 ±3.71 远大于真实优势 +1.5，宣布 A 领先为时过早", 19, color(CORAL, a3), role="sans_bold")
    elif step >= 6:
        a6 = progress(elapsed, 0.5)
        label(draw, (212, 566), "准则：任何模型榜单都应报告“配对均差 + 95% 置信区间”，而非孤立分数", 19, color(MINT, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: biostat_mean_ci_revisit (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_biostat_mean_ci_revisit(draw, step, elapsed, t):
    low = sim_data()["c1_low"]
    rows = low["participants"]

    heading(draw, "生统落地：解读小样本均值区间", size=44)
    subheading(draw, "贯穿全系列的 54 人三中心虚构随机试验 · 中心 1 低剂量组", right_text="组色统一：金 = 低剂量组")

    # Left top: Mini 3x3 trial badge reminding viewers where these 6 people sit
    gx0, gy0 = 92, 234
    cw, ch = 92, 34
    col_cols = [BLUE, GOLD, MINT]
    col_lbls = ["对照", "低剂量", "高剂量"]
    for ci, (lbl, cc) in enumerate(zip(col_lbls, col_cols)):
        label(draw, (gx0 + ci * cw + cw * 0.5, gy0 - 14), lbl, 15, cc, role="sans_bold", anchor="mm")

    def _mini_grid(d, m, s):
        for ri in range(3):
            for ci in range(3):
                x0 = gx0 + ci * cw + 3
                y0 = gy0 + ri * ch + 3
                x1 = gx0 + (ci + 1) * cw - 3
                y1 = gy0 + (ri + 1) * ch - 3
                is_hi = (ri == 0 and ci == 1)
                oc = GOLD if is_hi else FAINT
                oa = 235 if is_hi else 95
                d.rounded_rectangle((*m(x0, y0), *m(x1, y1)), radius=5 * s, outline=(*oc, oa), width=max(2, int(2.2 * s)) if is_hi else max(1, s))
                for k in range(6):
                    px = x0 + 14 + (k % 3) * 28
                    py = y0 + 9 + (k // 3) * 11
                    draw_dot_hi(d, m(px, py), 3.0 if is_hi else 2.3, col_cols[ci], s, alpha=1.0 if is_hi else 0.35, glow=False)

    aa_overlay(draw, (gx0 - 6, gy0 - 6, gx0 + 3 * cw + 6, gy0 + 3 * ch + 6), _mini_grid)
    label(draw, (gx0 + 1.5 * cw, gy0 + 3 * ch + 18), "C1-L01 ~ C1-L06（n = 6）", 16, GOLD, role="sans_bold", anchor="mm")

    # Right top + center: Clinical interpretation number line [-4, +8]
    nx0, nx1, ny = 428.0, 1110.0, 314.0
    vmin, vmax = -4.0, 8.0

    def nx(v: float) -> float:
        return nx0 + (v - vmin) / (vmax - vmin) * (nx1 - nx0)

    def _clinical_axis(d, m, s):
        d.line((*m(nx0, ny), *m(nx1, ny)), fill=(*FAINT, 220), width=max(2, int(2.0 * s)))
        for tv in (-4, -2, 0, 2, 4, 6, 8):
            tx = nx(tv)
            d.line((*m(tx, ny - 6), *m(tx, ny + 6)), fill=(*FAINT, 220), width=max(1, int(1.6 * s)))
        # Zero change vertical line (starts cleanly below labels and stops cleanly above tick '0')
        draw_dashed_line(d, m(nx(0.0), 266), m(nx(0.0), ny + 8), (*CORAL, 210), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
        # Individual 6 participant dots lightly plotted above line
        for p in rows:
            draw_dot_hi(d, m(nx(p["change"]), ny - 34), 4.6, BLUE, s, alpha=0.78, glow=False)
        # 95% CI bar in GOLD
        a1 = progress(elapsed, 0.6) if step == 1 else 1.0
        d.rounded_rectangle((*m(nx(-1.927), ny - 14), *m(nx(5.927), ny + 14)), radius=7 * s, fill=(*GOLD, int(44 * a1)))
        draw_ci_bar_hi(d, m, s, nx(-1.927), nx(5.927), nx(2.0), ny, GOLD, alpha=a1, cap_h=14.0, line_w=3.4, dot_r=6.8)

    aa_overlay(draw, (416, 224, 1124, 378), _clinical_axis)
    for tv in (-4, -2, 0, 2, 4, 6, 8):
        label(draw, (nx(tv), ny + 26), f"{tv:+d}" if tv > 0 else str(tv), 16, MUTED, role="math", anchor="mm")
    label(draw, (nx(2.0), 222), "6 位个体变化（蓝点）与组均值 95% 区间（金棒）", 16, MUTED, anchor="mm")
    label(draw, (nx(0.0), 252), "0（无变化）", 16, CORAL, role="sans_bold", anchor="mm")
    label(draw, (nx(-1.927), ny + 54), "-1.927（轻微下降）", 16, CORAL, role="sans_bold", anchor="mm")
    label(draw, (nx(5.927), ny + 54), "+5.927（明显上升）", 16, MINT, role="sans_bold", anchor="mm")

    # Bottom structured clinical takeaways (kept safely left of Little Sigma)
    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        draw.line((92, 408, 1055, 408), fill=FAINT, width=1)
        label(draw, (92, 426), "① 小样本现实读数：", 19, color(GOLD, a2), role="sans_bold")
        label(draw, (284, 426), "区间 [-1.927, 5.927] 横跨零变化线，仅 6 人不足以断言均值必大于 0", 19, color(WHITE, a2))

    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        draw.rectangle((92, 470, 98, 534), fill=color(CORAL, a4))
        label(draw, (114, 472), "② 临床统计口径红线：", 19, color(CORAL, a4), role="sans_bold")
        label(draw, (114, 504), "[-1.927, 5.927] 估计的是“低剂量组自身的平均变化”，不是“相对对照组的净疗效差”", 19, color(WHITE, a4))

    if step >= 5:
        a5 = progress(elapsed, 0.5)
        label(draw, (114, 560), "→ 把对照组（蓝色）正式请上台比较组间平均变化差，见下集 S5E04", 18, color(BLUE, a5), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: proportion_ci_example (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_proportion_ci_example(draw, step, elapsed, t):
    prop = sim_data()["proportion"]
    heading(draw, "§7.4 总体率区间：20/100 短算例", size=44)
    subheading(draw, "从连续指标切换到二分类阳性计数，对照两类区间的标准误来源", right_text="n = 100 · 阳性 k = 20")

    # Left top: 10x10 icon grid showing 20 MINT positive dots out of 100 observations!
    gx0, gy0 = 96, 228
    gap = 24
    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        def _grid100(d, m, s):
            for idx in range(100):
                r, c = divmod(idx, 10)
                px = gx0 + c * gap + 10
                py = gy0 + r * gap + 10
                is_pos = idx < 20
                col = MINT if is_pos else FAINT
                draw_dot_hi(d, m(px, py), 6.2 if is_pos else 4.6, col, s, alpha=a1 if is_pos else 0.72 * a1, glow=is_pos)
        aa_overlay(draw, (gx0 - 4, gy0 - 4, gx0 + 10 * gap + 4, gy0 + 10 * gap + 4), _grid100)
        label(draw, (gx0 + 120, gy0 + 10 * gap + 16), "100 次独立观测：20 阳性（绿）/ 80 阴性", 16, color(MINT, a1), role="sans_bold", anchor="mm")

    # Right top: Step-by-step calculation (x=392..1130, y=220..440)
    rx = 408
    if step >= 1:
        a1 = progress(elapsed, 0.5) if step == 1 else 1.0
        formula(draw, (rx, 238), r"\hat{p} = \frac{20}{100} = 0.20, \quad n = 100", 25, color(MINT, a1), anchor="lm", color_map=COLOR_MAP)

    if step == 2:
        a2 = progress(elapsed, 0.5)
        formula(draw, (rx, 298), r"\text{SE}(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}", 23, color(WHITE, a2), anchor="lm", color_map=COLOR_MAP)
    elif step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        formula(draw, (rx, 298), r"\text{SE}(\hat{p}) = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}} = \sqrt{\frac{0.20 \times 0.80}{100}} = 0.040", 21, color(GOLD, a3), anchor="lm", color_map=COLOR_MAP)

    if step >= 4:
        a4 = progress(elapsed, 0.5) if step == 4 else 1.0
        label(draw, (rx, 354), "大样本条件：", 17, color(BLUE, a4), anchor="lm")
        formula(draw, (rx + 104, 354), r"n\hat{p} = 20 \ge 5,\; n(1-\hat{p}) = 80 \ge 5 \;\Rightarrow\; z = 1.96", 19, color(BLUE, a4), anchor="lm", color_map=COLOR_MAP)
        formula(draw, (rx, 396), r"0.20 \pm 1.96 \times 0.040 = 0.20 \pm 0.0784", 24, color(WHITE, a4), anchor="lm", color_map=COLOR_MAP)

    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        label(draw, (rx, 444), "近似 95% 区间：", 22, color(MINT, a5), role="sans_bold", anchor="lm")
        formula(draw, (rx + 174, 444), r"[0.122,\; 0.278]", 26, color(MINT, a5), anchor="lm", color_map=COLOR_MAP)
        # Mini proportion bar on far right
        bx0, bx1, by = 842.0, 1110.0, 444.0
        def bpx(v: float) -> float:
            return bx0 + (v / 0.40) * (bx1 - bx0)
        def _pbar(d, m, s):
            d.line((*m(bx0, by), *m(bx1, by)), fill=(*FAINT, int(200 * a5)), width=max(1, int(1.5 * s)))
            draw_ci_bar_hi(d, m, s, bpx(0.122), bpx(0.278), bpx(0.20), by, MINT, alpha=a5, cap_h=8.0, line_w=3.0, dot_r=4.8)
        aa_overlay(draw, (834, 424, 1120, 464), _pbar)
        label(draw, (bpx(0.122), by + 22), "12.2%", 14, color(MINT, a5), role="math", anchor="mm")
        label(draw, (bpx(0.278), by + 22), "27.8%", 14, color(MINT, a5), role="math", anchor="mm")

    if step == 6:
        a6 = progress(elapsed, 0.5)
        label(draw, (rx, 492), f"注：10,000 轮二项模拟 Wald 覆盖 {prop['cov_10k_pct']:.2f}%（近似法；小样本/极端率改用精确或 Wilson 区间）", 15, color(CORAL, a6), role="sans_bold")

    # Step 7: Crisp side-by-side comparison strip at bottom (kept clear of Little Sigma!)
    if step >= 7:
        a7 = progress(elapsed, 0.55)
        draw.line((96, 510, 1046, 510), fill=FAINT, width=1)
        label(draw, (96, 526), "连续均值区间（§7.3）：", 18, color(GOLD, a7), role="sans_bold")
        label(draw, (306, 526), "σ² 独立未知 → 用 S 估计标准误 S/√n → 查自由度 n−1 的 t 分布", 18, color(WHITE, a7))
        label(draw, (96, 560), "总体率区间（§7.4）：", 18, color(MINT, a7), role="sans_bold")
        label(draw, (306, 560), "方差 p(1−p) 绑定在 p 自身 → 标准误 √[p(1−p)/n] → 大样本用 Z 近似", 18, color(WHITE, a7))


# ---------------------------------------------------------------------------
# Scene 10: outro_bridge (5 steps: 0..4)
# ---------------------------------------------------------------------------


def draw_outro_bridge(draw, step, elapsed, t):
    if step == 4:
        a = progress(elapsed, 0.7)
        label(draw, (640, 286), "“点估计给出最可能的落点，置信区间诚实丈量误差疆界；", 34, color(WHITE, a), role="serif_heavy", anchor="mm")
        label(draw, (640, 354), "95% 的底气，藏在每一次重复抽样的长期秩序里。”", 34, color(GOLD, a), role="serif_heavy", anchor="mm")
        label(draw, (640, 444), "钟形之外 · 数理统计专题《从样本到结论》S5E03", 19, color(MUTED, a), anchor="mm")
        return

    heading(draw, "全集收束与下集预告", size=44)
    subheading(draw, "第 7 章参数估计收官，下一集迈入第 8 章参数假设检验", right_text="下一集：S5E04")

    # Left: Four core pillars of S5E03
    pillars = [
        (BLUE, "① 枢轴量构造", "从分布已知的 t 枢轴量四行移项，反解出均值置信区间"),
        (GOLD, "② 小样本守住 t", "n=6 自由度 5：t 临界 2.571，误套 1.96 覆盖跌至 89%"),
        (MINT, "③ 95% 属于方法", "真值固定不动，95% 是重复抽样构造区间的长期命中率"),
        (CORAL, "④ 均值 vs 比例", "连续均值用 S 与 t；二分类总体率由 p(1−p) 与大样本 Z 近似"),
    ]
    a_p = progress(elapsed, 0.55) if step == 0 else (0.55 if step >= 2 else 1.0)
    for idx, (col, title, desc) in enumerate(pillars):
        py = 232 + idx * 80
        draw.rectangle((92, py + 2, 98, py + 52), fill=color(col, a_p))
        label(draw, (114, py + 4), title, 21, color(col, a_p), role="sans_bold")
        label(draw, (114, py + 34), desc, 17, color(WHITE, a_p))

    # Right: S5E04 duality teaser (steps 1..3)
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        rx = 656
        draw.line((628, 224, 628, 540), fill=FAINT, width=1)
        label(draw, (rx, 232), "下集预告 · S5E04（第 8 章假设检验）", 21, color(GOLD, a1), role="sans_bold")
        label(draw, (rx, 268), "区间跨过 0，与双侧检验严格等价：", 19, color(WHITE, a1), role="sans_bold")

        # Mini CI bar showing [-1.927, 5.927] straddling 0
        bx0, bx1, by = 668.0, 1090.0, 354.0
        def tx(v: float) -> float:
            return bx0 + (v - (-4.0)) / 12.0 * (bx1 - bx0)
        def _duality(d, m, s):
            d.line((*m(bx0, by), *m(bx1, by)), fill=(*FAINT, int(200 * a1)), width=max(1, int(1.6 * s)))
            draw_dashed_line(d, m(tx(0.0), by - 24), m(tx(0.0), by + 24), (*CORAL, int(220 * a1)), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)
            draw_ci_bar_hi(d, m, s, tx(-1.927), tx(5.927), tx(2.0), by, GOLD, alpha=a1, cap_h=10.0, line_w=3.0, dot_r=5.2)
        aa_overlay(draw, (658, 322, 1102, 386), _duality)
        label(draw, (tx(0.0), by - 36), "0 在区间内", 15, color(CORAL, a1), role="sans_bold", anchor="mm")
        label(draw, (tx(-1.927), by + 26), "-1.927", 14, color(GOLD, a1), role="math", anchor="mm")
        label(draw, (tx(5.927), by + 26), "+5.927", 14, color(GOLD, a1), role="math", anchor="mm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(draw, (656, 428), r"H_0: \mu = 0 \;\Rightarrow\; t = 1.309,\quad p = 0.2474 > 0.05", 21, color(MINT, a2), anchor="lm", color_map=COLOR_MAP)

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (656, 476), "并首次请上独立对照组（蓝色），回答：", 18, color(WHITE, a3))
        label(draw, (656, 510), "“低剂量组比对照组，到底多变了多少？”", 19, color(BLUE, a3), role="sans_bold")
