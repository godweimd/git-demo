"""Act 3 & Act 4 scenes for S5E02: Point Estimation & Estimator Evaluation.

Scenes:
  6. evaluation_criteria       -- §7.2 Unbiasedness, Efficiency (1/n vs 1/n^2), Consistency + MSE = Var + Bias^2
  7. ai_bounded_latency        -- AI synthetic bounded queueing latency U(0, 80 ms), n=8, 4000-round RMSE & SLA risk
  8. biostat_variance_n_vs_n1  -- Shared 54-participant trial C1-L01..L06: SS=70, /6 vs /5 + 3-line algebraic proof
  9. biostat_variance_tradeoff -- N(2, 16), n=6, 5000-round scaled chi2 curves: Bias vs MSE vs 95% t-CI coverage
 10. outro_bridge              -- 4-pillar recap, S5E03 confidence-interval bridge, pure-black closing epigram
"""

import math

from cinekit.easing import clamp, ease_out_cubic

from .styles import (
    ARM_CTRL,
    ARM_HIGH,
    ARM_LOW,
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_curve_fill_hi,
    draw_dashed_line,
    draw_dot_hi,
    draw_estimation_emblem_hi,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 6: §7.2 Evaluation Criteria (Unbiased, Efficient, Consistent) & MSE
# ---------------------------------------------------------------------------


def draw_evaluation_criteria(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    data = sim_data()["uniform_race"]
    mse_by_n = data["mse_by_n"]

    heading(draw, "好估计量的三把尺子与均方误差（MSE）", size=40)
    subheading(draw, "§7.2 估计量的评价标准", "衔接 S1E06 偏差-方差 · S2E02 信息下界")

    # Left column: 3 classical criteria (steps 0-2) or MSE decomposition formula (steps 3-4)
    lx = 86
    if step <= 2:
        items = [
            (
                "1. 无偏性（Unbiasedness）",
                r"\mathbb{E}[\hat{\theta}] = \theta",
                "反复抽样的平均落点，恰好对准真值",
                GOLD,
                0,
            ),
            (
                "2. 有效性（Efficiency）",
                r"\text{Var}(\hat{\theta}_{\text{UB}}) = \frac{\theta^2}{n(n+2)} \;\ll\; \frac{\theta^2}{3n}",
                "同为无偏，方差越小越精准（1/n² 胜 1/n）",
                MINT,
                1,
            ),
            (
                "3. 相合性 / 一致性（Consistency）",
                r"\hat{\theta}_n \;\to\; \theta \quad (\text{依概率, } n \to \infty)",
                "样本量趋近无穷时，估计量依概率收敛到真值",
                BLUE,
                2,
            ),
        ]
        for idx, (title, expr, desc, col, s_req) in enumerate(items):
            if step < s_req:
                continue
            lp = 1.0 if step > s_req else p
            y_base = 224 + idx * 124
            dim = 1.0 if step == s_req else 0.72
            draw.line((lx, y_base + 4, lx, y_base + 92), fill=color(col, dim * lp), width=3)
            label(draw, (lx + 18, y_base + 2), title, 21, color(col, dim * lp), role="sans_bold")
            formula(draw, (lx + 18, y_base + 48), expr, 22, color(WHITE, dim * lp), anchor="lm")
            label(draw, (lx + 18, y_base + 82), desc, 16, color(MUTED, dim * lp), role="sans")

        # Right side (steps 0-2): MSE vs sample size n log-aligned decay plot (exact log ticks + sigma clearance)
        draw.line((658, 212, 658, 550), fill=FAINT, width=1)
        ax = (712, 238, 1138, 444)

        def _log_u(nv):
            return clamp((math.log(nv) - math.log(2.0)) / (math.log(40.0) - math.log(2.0)), 0.0, 1.0)

        log_ticks = [(_log_u(nv), str(nv)) for nv in (2, 4, 8, 16, 40)]
        draw_axis(
            draw,
            ax,
            x_ticks=log_ticks,
            y_ticks=[(0.0, "0"), (0.5, "10"), (1.0, "20")],
            x_label="",
            y_label="MSE (θ=10)",
        )
        ax0, ay0, ax1, ay1 = ax

        def nx(nv):
            return ax0 + (ax1 - ax0) * _log_u(nv)

        def ny(mv):
            return ay1 - (ay1 - ay0) * clamp(mv / 20.0, 0.0, 1.0)

        def _paint_decay(d, m, s):
            for key, col, show_from in (("mom", BLUE, 0), ("mle", CORAL, 1), ("ub", MINT, 1)):
                if step < show_from:
                    continue
                pts = [m(nx(row["n"]), ny(row[key])) for row in mse_by_n]
                draw_glow_polyline_hi(d, pts, col, s, width=2.8)
                for row in mse_by_n:
                    if row["n"] in (4, 8, 16, 40):
                        draw_dot_hi(d, m(nx(row["n"]), ny(row[key])), 4.2, col, s, glow=False)
            # Highlight vertical slice at n = 4 (now lands pixel-exact on tick 4!)
            x4 = nx(4)
            draw_dashed_line(d, m(x4, ay0 + 6), m(x4, ay1), (*GOLD, 195), width=max(1, int(1.8 * s)), dash=5 * s, gap=4 * s)

        aa_overlay(draw, (ax0 - 12, ay0 - 12, ax1 + 14, ay1 + 14), _paint_decay)
        label(draw, (nx(4), ay0 - 4), "n = 4", 15, GOLD, role="sans_bold", anchor="ms")
        # Clean upper-right legend in open black sky (zero overlap with curves!)
        leg_x = 954
        draw.line((leg_x, 260, leg_x + 24, 260), fill=BLUE, width=3)
        label(draw, (leg_x + 32, 260), "矩估计 ~ 1/n", 16, BLUE, role="sans_bold", anchor="lm")
        if step >= 1:
            draw.line((leg_x, 288, leg_x + 24, 288), fill=CORAL, width=3)
            label(draw, (leg_x + 32, 288), "最大似然 ~ 1/n²", 16, CORAL, role="sans_bold", anchor="lm")
            draw.line((leg_x, 316, leg_x + 24, 316), fill=MINT, width=3)
            label(draw, (leg_x + 32, 316), "无偏校正 ~ 1/n²", 16, MINT, role="sans_bold", anchor="lm")
        # Centered x-axis caption well above and left of Little sigma
        label(draw, ((ax0 + ax1) * 0.5, ay1 + 48), "样本量 n（对数刻度）", 16, MUTED, role="sans", anchor="ms")
        if step == 2:
            label(draw, (868, 526), "n 增大 → 三条误差均趋向 0（相合性）", 17, GOLD, role="sans_bold", anchor="mm")

    else:
        # Steps 3 & 4: MSE = Var + Bias^2 Decomposition + Stacked Horizontal Bar Showdown (n=4, theta=10)
        label(draw, (lx, 226), "有偏与无偏如何同场比高下？", 23, WHITE, role="serif_heavy")
        formula(
            draw,
            (lx, 294),
            r"\text{MSE}(\hat{\theta}) = \mathbb{E}\left[(\hat{\theta} - \theta)^2\right]",
            26,
            WHITE,
            anchor="lm",
        )
        formula(
            draw,
            (lx, 366),
            r"\text{MSE}(\hat{\theta}) = \text{Var}(\hat{\theta}) + \text{Bias}(\hat{\theta})^2",
            27,
            GOLD,
            anchor="lm",
        )
        label(draw, (lx, 424), "方差（波动散布）+ 偏差平方（系统跑偏）", 20, MUTED, role="sans")
        label(draw, (lx, 464), "对应 S1E06 偏差-方差分解的核心恒等式", 18, BLUE, role="sans_bold")

        if step == 4:
            draw.line((lx, 502, 576, 502), fill=color(VIOLET, 0.55 * p), width=1)
            label(draw, (lx, 520), "彩蛋：最优缩放 c* = 6/5 = 1.20", 19, color(VIOLET, p), role="sans_bold")
            label(draw, (lx, 550), "容忍 −0.40 轻微偏差，可把 MSE 再压到 4.00", 17, color(MUTED, p), role="sans")

        # Right side: Stacked Horizontal Bar Chart for n=4, theta=10 (ample header clearance + crisp math labels)
        draw.line((616, 212, 616, 560), fill=FAINT, width=1)
        bx0, bx1 = 652, 1020
        bar_max = 9.0

        def bw(val):
            return (bx1 - bx0) * (val / bar_max)

        bars = [
            ("矩估计", r"2\bar{X}", 8.33, 0.0, BLUE, "8.33 = 8.33 + 0", 296),
            ("最大似然", r"X_{(4)}", 2.67, 4.00, CORAL, "6.67 = 2.67 + 4.00", 384),
            ("无偏校正", r"(5/4)X_{(4)}", 4.17, 0.0, MINT, "4.17 = 4.17 + 0", 472),
        ]
        grow = ease_out_cubic(p) if step == 4 else (0.35 + 0.05 * math.sin(t * 2.0))

        def _paint_bars(d, m, s):
            # Baseline
            d.line((*m(bx0, 266), *m(bx0, 514)), fill=(*FAINT, 240), width=max(2, int(2.0 * s)))
            for _, _, v_var, v_bias2, col, _, by in bars:
                w_var = bw(v_var) * grow
                w_b2 = bw(v_bias2) * grow
                bh = 32
                # Variance segment
                d.rectangle((*m(bx0, by), *m(bx0 + w_var, by + bh)), fill=(*col, 195))
                # Bias^2 segment (gold block)
                if w_b2 > 1.0:
                    d.rectangle((*m(bx0 + w_var, by), *m(bx0 + w_var + w_b2, by + bh)), fill=(*GOLD, 215))
                # Outline glow
                d.rectangle(
                    (*m(bx0, by), *m(bx0 + w_var + w_b2, by + bh)),
                    outline=(*WHITE, 90),
                    width=max(1, int(1.2 * s)),
                )

        aa_overlay(draw, (bx0 - 10, 258, bx1 + 20, 522), _paint_bars)

        label(draw, (bx0, 212), "MSE 账本（θ = 10，n = 4）", 21, WHITE, role="serif_heavy")
        # Legend cleanly aligned on header row
        draw.rectangle((936, 217, 952, 231), fill=BLUE)
        label(draw, (960, 224), "Var", 16, MUTED, anchor="lm")
        draw.rectangle((1008, 217, 1024, 231), fill=GOLD)
        label(draw, (1032, 224), "Bias²", 16, GOLD, anchor="lm")

        for name, expr, v_var, v_bias2, col, txt, by in bars:
            label(draw, (bx0 + 4, by - 16), name, 18, col, role="sans_bold", anchor="lm")
            formula(draw, (bx0 + 88, by - 16), expr, 18, col, anchor="lm", color_map={})
            tot_w = bw(v_var + v_bias2) * grow
            if step == 4:
                label(draw, (bx0 + tot_w + 10, by + 16), txt, 16, WHITE, role="sans_bold", anchor="lm")

        if step == 4:
            label(draw, (bx0, 528), "无偏校正将 MSE 砍半；有偏 MLE 亦反超矩估计！", 18, MINT, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: AI Bounded Latency — Synthetic U(0, 80 ms), n=8 Upper-Bound Demo
# ---------------------------------------------------------------------------


def draw_ai_bounded_latency(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    ai = sim_data()["ai_latency"]
    batch = ai["batch"]

    heading(draw, "AI 对照：合成有界延迟的上界估计", size=40)
    subheading(
        draw,
        "合成仿真：边缘大模型批处理排队延迟 D ~ U(0, 80 ms)，n = 8 次探针",
        "估准周期上限 θ = 80 ms 以设定超时 SLA",
    )

    # Top strip: Single batch of n = 8 probe latencies on [0, 105 ms]
    tx0, tx1 = 106, 1146
    ty = 266

    def lx(ms):
        return tx0 + (tx1 - tx0) * (ms / 105.0)

    def _paint_batch(d, m, s):
        # True bounded interval [0, 80 ms]
        d.rectangle((*m(lx(0), ty - 24), *m(lx(80), ty)), fill=(*GOLD, 20))
        d.line((*m(tx0, ty), *m(tx1, ty)), fill=(*FAINT, 240), width=max(2, int(2.0 * s)))
        # True ceiling 80 ms dashed
        draw_dashed_line(d, m(lx(80), ty - 48), m(lx(80), ty + 10), (*GOLD, 230), width=max(2, int(2.2 * s)), dash=6 * s, gap=4 * s)

        # 8 probe dots
        for idx, v in enumerate(batch):
            pulse = 5.6 + 0.55 * math.sin(t * 2.4 + idx * 0.7)
            draw_dot_hi(d, m(lx(v), ty), pulse, BLUE, s)

        # Single-batch estimates (compact stems cleanly below the 80 ms header!)
        if step >= 1:
            ep = 1.0 if step > 1 else p
            for val, col, stem in (
                (ai["batch_mle"], CORAL, -26),
                (ai["batch_mom"], BLUE, -38),
                (ai["batch_ub"], MINT, -26),
            ):
                draw_dashed_line(d, m(lx(val), ty + stem), m(lx(val), ty - 4), (*col, int(225 * ep)), width=max(2, int(2.0 * s)), dash=5 * s, gap=3 * s)
                draw_dot_hi(d, m(lx(val), ty + stem), 4.6, col, s, alpha=int(245 * ep))

    aa_overlay(draw, (tx0 - 16, ty - 66, tx1 + 16, ty + 20), _paint_batch)

    for tick in (0, 20, 40, 60, 80, 100):
        tcol = GOLD if tick == 80 else MUTED
        label(draw, (lx(tick), ty + 20), f"{tick}", 15, tcol, role="sans_bold" if tick == 80 else "sans", anchor="ms")
    label(draw, (tx1, ty + 20), "ms", 15, MUTED, anchor="ms")
    label(draw, (lx(80) + 12, ty - 54), "真实周期上限 80 ms", 17, GOLD, role="sans_bold", anchor="ms")

    if step >= 1:
        label(draw, (tx0, ty - 44), "单批 8 次探针（最慢 74.5 ms）", 17, BLUE, role="sans_bold", anchor="ls")
        label(
            draw,
            (106, 304),
            f"单次结果：矩估计 {ai['batch_mom']:.1f}   ·   MLE {ai['batch_mle']:.1f}   ·   无偏校正 {ai['batch_ub']:.1f} ms"
            + ("   ← 警惕：单次运气会骗人！" if step == 1 else ""),
            18,
            GOLD if step == 1 else MUTED,
            role="sans_bold" if step == 1 else "sans",
        )

    # Bottom area (steps 2 & 3): 4000-round dot-strip distributions + RMSE & SLA underestimation table
    if step >= 2:
        p2 = 1.0 if step > 2 else p
        sx0, sx1 = 290, 864
        s_min, s_max = 35.0, 125.0

        def sx(ms):
            return sx0 + (sx1 - sx0) * clamp((ms - s_min) / (s_max - s_min), 0.0, 1.0)

        rows = [
            ("矩估计", r"2\bar{D}", "mom", BLUE, 392, f"RMSE {ai['theo']['mom']['rmse']:.1f} ms", f"低估率 {ai['emp']['mom']['under_pct']:.0f}%"),
            ("最大似然", r"D_{(8)}", "mle", CORAL, 456, f"RMSE {ai['theo']['mle']['rmse']:.1f} ms", "低估率 100% !"),
            ("无偏校正", r"\frac{9}{8}D_{(8)}", "ub", MINT, 520, f"RMSE {ai['theo']['ub']['rmse']:.1f} ms", f"低估率 {ai['emp']['ub']['under_pct']:.1f}%"),
        ]

        def _paint_sim_dots(d, m, s):
            # Shared 80 ms true ceiling line
            x80 = sx(80.0)
            draw_dashed_line(d, m(x80, 360), m(x80, 554), (*GOLD, 230), width=max(2, int(2.2 * s)), dash=7 * s, gap=4 * s)

            # Danger zone left of 80 ms for MLE
            d.rectangle((*m(sx0, 432), *m(x80, 480)), fill=(*CORAL, 18))

            for r_idx, (_, _, key, col, ry, _, _) in enumerate(rows):
                dim = 1.0 if (step == 3 and r_idx == 2) or (step == 2 and r_idx <= 1) else 0.56
                # Center track line
                d.line((*m(sx0, ry), *m(sx1, ry)), fill=(*FAINT, 175), width=max(1, int(1.4 * s)))
                dots = ai["emp"][key]["sample_dots"]
                n_show = max(8, int(len(dots) * (1.0 if step > 2 else ease_out_cubic(p2))))
                for j, val in enumerate(dots[:n_show]):
                    # Deterministic gentle jitter vertically
                    jy = math.sin(j * 12.9898 + r_idx * 3.1) * 13.0
                    px = sx(val)
                    draw_dot_hi(d, m(px, ry + jy), 2.5, col, s, alpha=int(185 * dim), glow=False)

                # Mean marker
                mean_v = ai["emp"][key]["mean"]
                draw_dot_hi(d, m(sx(mean_v), ry), 5.6, WHITE, s, alpha=int(240 * dim))

        aa_overlay(draw, (sx0 - 12, 354, sx1 + 12, 560), _paint_sim_dots)

        for tick in (40, 60, 80, 100, 120):
            tcol = GOLD if tick == 80 else MUTED
            label(draw, (sx(tick), 574), f"{tick}", 15, tcol, role="sans_bold" if tick == 80 else "sans", anchor="ms")
        label(draw, (sx(80), 354), "真实上限 80 ms（4000 轮）", 16, GOLD, role="sans_bold", anchor="ms")

        for r_idx, (name, expr, key, col, ry, rmse_txt, under_txt) in enumerate(rows):
            dim = 1.0 if (step == 3 and r_idx == 2) or (step == 2 and r_idx <= 1) else 0.64
            label(draw, (86, ry), name, 19, color(col, dim), role="sans_bold", anchor="lm")
            formula(draw, (176, ry), expr, 19, color(col, dim), anchor="lm", color_map={})
            # Keep bottom-row right text cleanly at x=888..1068, well left of Little sigma!
            label(draw, (888, ry - 11), rmse_txt, 18, color(WHITE, dim), role="sans_bold", anchor="lm")
            ucol = CORAL if key == "mle" else (MINT if key == "ub" else MUTED)
            label(draw, (888, ry + 13), under_txt, 16, color(ucol, dim), role="sans_bold" if key != "mom" else "sans", anchor="lm")

    elif step == 0:
        label(draw, (106, 372), "批处理轮询模型：请求随机抵达，排队等待时间 D ~ U(0, θ)", 22, WHITE, role="sans")
        label(draw, (106, 418), "工程目标：仅靠 n = 8 次探针，估准周期上限 θ = 80 ms 以设定超时阈值 SLA", 21, GOLD, role="sans_bold")
        label(draw, (106, 464), "低估上限 → 频繁误杀超时；波动过大 → 资源浪费或漏检", 19, MUTED, role="sans")


# ---------------------------------------------------------------------------
# Scene 8: Biostatistics — Shared 54-Participant Trial, Variance /n vs /(n-1)
# ---------------------------------------------------------------------------


def draw_biostat_variance_n_vs_n1(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    bv = sim_data()["biostat_var"]
    parts = bv["participants"]

    heading(draw, "生统落地：方差估计为什么除以 n−1？", size=40)
    subheading(
        draw,
        "贯穿全系列的 54 人虚构三中心试验（与 S5E01 同一张表）",
        "聚焦中心 1 低剂量组 6 位参与者",
    )

    # Left side: Compact participant table (C1-L01..L06) + deviation sticks around xbar = 2
    lx = 86
    # 3-arm mini legend pill strip raised cleanly above chart header
    label(draw, (lx, 206), "三中心 × 三组 = 54 人：", 16, MUTED, role="sans")
    label(draw, (282, 206), "■ 对照", 16, ARM_CTRL, role="sans_bold")
    label(draw, (356, 206), "■ 低剂量（本集聚焦）", 16, ARM_LOW, role="sans_bold")
    label(draw, (538, 206), "■ 高剂量", 16, ARM_HIGH, role="sans_bold")

    # Deviation sticks plot for C1-L01..L06 around xbar = 2 (pushed down for >= 24px gap below legend)
    px0, px1 = 192, 594
    py0 = 282
    row_h = 43

    def dx(val):
        return px0 + (px1 - px0) * ((val + 5.0) / 14.0)

    x_bar = dx(2.0)
    # Slightly drifting unknown true mu illustration in step 3/4
    mu_demo = 3.15 + 0.15 * math.sin(t * 1.6)
    x_mu = dx(mu_demo)

    def _paint_devs(d, m, s):
        # Sample mean vertical line xbar = 2
        draw_dashed_line(d, m(x_bar, py0 - 10), m(x_bar, py0 + 6 * row_h - 6), (*ARM_LOW, 230), width=max(2, int(2.2 * s)), dash=6 * s, gap=4 * s)

        # In step >= 3, show true population mu slightly offset from xbar
        if step >= 3:
            mp = 1.0 if step > 3 else p
            draw_dashed_line(d, m(x_mu, py0 - 10), m(x_mu, py0 + 6 * row_h - 6), (*CORAL, int(215 * mp)), width=max(2, int(2.0 * s)), dash=4 * s, gap=4 * s)

        for idx, pt in enumerate(parts):
            ry = py0 + idx * row_h + 14
            xv = pt["change"]
            px = dx(xv)
            # Deviation bar from xbar to x_i
            d.line((*m(x_bar, ry), *m(px, ry)), fill=(*BLUE, 185), width=max(2, int(3.0 * s)))
            draw_dot_hi(d, m(px, ry), 5.6, ARM_LOW, s)

    aa_overlay(draw, (px0 - 14, py0 - 18, px1 + 14, py0 + 6 * row_h + 8), _paint_devs)

    label(draw, (x_bar - 8, py0 - 16), "均值 = 2", 16, ARM_LOW, role="sans_bold", anchor="rs")
    if step >= 3:
        label(draw, (x_mu + 8, py0 - 16), "真值 μ", 16, CORAL, role="sans_bold", anchor="ls")

    for idx, pt in enumerate(parts):
        ry = py0 + idx * row_h + 14
        xv = pt["change"]
        dev = xv - 2
        label(draw, (lx, ry), pt["id"], 16, ARM_LOW, role="math_bold", anchor="lm")
        sign = "+" if xv > 0 else ""
        label(draw, (158, ry), f"{sign}{xv}", 16, WHITE, role="math_bold", anchor="lm")
        d_sign = "+" if dev > 0 else ""
        off_x = dx(xv) + (14 if dev >= 0 else -14)
        anc = "lm" if dev >= 0 else "rm"
        label(draw, (off_x, ry), f"{d_sign}{dev}", 15, MUTED, role="sans", anchor=anc)

    label(draw, (lx, 558), "离差平方和  SS = (−5)²+(−3)²+(−1)²+1²+3²+5² = 70", 17, WHITE, role="sans_bold")

    # Right column: /6 vs /5 comparison + 3-line zero-skip algebraic proof
    draw.line((634, 212, 634, 560), fill=FAINT, width=1)
    rx = 666

    if step <= 2:
        label(draw, (rx, 224), "同一个 SS = 70，两种方差估计", 23, WHITE, role="serif_heavy")
        formula(
            draw,
            (rx, 294),
            r"\hat{\sigma}_{\text{MLE}}^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2 = \frac{70}{6} \approx 11.67",
            23,
            CORAL,
            anchor="lm",
        )
        label(draw, (rx, 336), "最大似然（除以 6）：标准差 3.42，标准误 1.394", 17, MUTED, role="sans")

        if step >= 1:
            p1 = 1.0 if step > 1 else p
            formula(
                draw,
                (rx, 408),
                r"S^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2 = \frac{70}{5} = 14.00",
                23,
                color(MINT, p1),
                anchor="lm",
            )
            label(draw, (rx, 450), "无偏样本方差（除以 5）：标准差 3.74，标准误 1.528", 17, color(MINT, p1), role="sans_bold")

        if step == 2:
            label(draw, (rx, 508), "相差整整 20%！为什么除以 n 会系统偏小？", 20, color(GOLD, p), role="sans_bold")
    else:
        # Zero-skip 3-line proof of E[SS] = (n-1) sigma^2
        label(draw, (rx, 222), "零跳步证明：丢失的那 1 份 σ² 去哪了？", 22, WHITE, role="serif_heavy")
        formula(
            draw,
            (rx, 282),
            r"\sum_{i=1}^n (X_i - \mu)^2 = \sum_{i=1}^n (X_i - \bar{X})^2 + n(\bar{X} - \mu)^2",
            21,
            WHITE,
            anchor="lm",
        )
        label(draw, (rx, 322), "展开后交叉项之和精确抵消为零！", 17, BLUE, role="sans_bold")

        if step == 4:
            formula(
                draw,
                (rx, 382),
                r"n\,\sigma^2 = \mathbb{E}[\text{SS}] + n \cdot \frac{\sigma^2}{n} = \mathbb{E}[\text{SS}] + \sigma^2",
                23,
                color(GOLD, p),
                anchor="lm",
            )
            formula(
                draw,
                (rx, 450),
                r"\mathbb{E}[\text{SS}] = (n-1)\sigma^2 \;\Rightarrow\; \mathbb{E}[S^2] = \sigma^2",
                23,
                color(MINT, p),
                anchor="lm",
            )
            label(draw, (rx, 504), "样本均值总贴着样本站，吃掉了 1/n = 16.7% 波动！", 18, color(CORAL, p), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: Biostatistics Tradeoff — Unbiased vs MSE vs 95% t-CI Coverage
# ---------------------------------------------------------------------------


def draw_biostat_variance_tradeoff(draw, step, elapsed, t):
    p = progress(elapsed, 0.65)
    bv = sim_data()["biostat_var"]
    vg = bv["v_grid"]
    pdf_mle = bv["pdf_var_mle"]
    pdf_ub = bv["pdf_var_ub"]

    heading(draw, "小样本的代价：无偏、MSE 与置信口径", size=40)
    subheading(
        draw,
        "模拟重复试验：正态总体 N(2, σ²=16)，n = 6，M = 5000 轮",
        "为何临床小样本依然坚持除以 n−1？",
    )

    # Left plot: Scaled chi2_5 densities for sigma_hat_MLE^2 vs S^2
    ax = (104, 244, 650, 502)
    draw_axis(
        draw,
        ax,
        x_ticks=[(0.0, "0"), (16.0 / 48.0, "16"), (32.0 / 48.0, "32"), (1.0, "48")],
        y_ticks=[],
        x_label="方差估计值",
        y_label="抽样密度",
    )
    x0, y0, x1, y1 = ax

    def vx(v):
        return x0 + (x1 - x0) * (v / 48.0)

    pdf_max = 0.068

    def vy(d_val):
        return y1 - (y1 - y0) * 0.90 * min(1.0, d_val / pdf_max)

    def _paint_var_pdfs(d, m, s):
        # MLE curve (coral)
        pts_mle = [m(vx(v), vy(yv)) for v, yv in zip(vg, pdf_mle)]
        draw_curve_fill_hi(d, pts_mle, m(0, y1)[1], CORAL, 34)
        draw_glow_polyline_hi(d, pts_mle, CORAL, s, width=2.8)

        # Unbiased S^2 curve (mint)
        pts_ub = [m(vx(v), vy(yv)) for v, yv in zip(vg, pdf_ub)]
        draw_curve_fill_hi(d, pts_ub, m(0, y1)[1], MINT, 28)
        draw_glow_polyline_hi(d, pts_ub, MINT, s, width=2.8)

        # True sigma^2 = 16 vertical gold line
        x16 = vx(16.0)
        draw_dashed_line(d, m(x16, y0 + 4), m(x16, y1), (*GOLD, 235), width=max(2, int(2.4 * s)), dash=7 * s, gap=4 * s)

        # MLE mean at 13.33
        x_mle_m = vx(13.333)
        draw_dashed_line(d, m(x_mle_m, y0 + 34), m(x_mle_m, y1), (*CORAL, 215), width=max(2, int(2.0 * s)), dash=5 * s, gap=4 * s)
        draw_dot_hi(d, m(x_mle_m, y1), 4.8, CORAL, s)
        draw_dot_hi(d, m(x16, y1), 5.2, GOLD, s)

    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 12, y1 + 14), _paint_var_pdfs)

    label(draw, (vx(16.0), y0 - 2), "真值 σ² = 16", 17, GOLD, role="sans_bold", anchor="ms")
    label(draw, (vx(13.33) - 8, y0 + 26), "MLE 均值 13.33", 15, CORAL, role="sans_bold", anchor="rm")
    # Clean upper-right curve legend in pure black sky (zero overlap with curves or y-axis!)
    draw.line((vx(27.5), y0 + 54, vx(30.5), y0 + 54), fill=CORAL, width=3)
    label(draw, (vx(31.5), y0 + 54), "MLE 方差（除以 n）", 16, CORAL, role="sans_bold", anchor="lm")
    draw.line((vx(27.5), y0 + 84, vx(30.5), y0 + 84), fill=MINT, width=3)
    label(draw, (vx(31.5), y0 + 84), "无偏 S²（除以 n−1）", 16, MINT, role="sans_bold", anchor="lm")
    label(draw, (104, 558), "除以 n 平均偏低 1/6 = 16.7%；除以 n−1 均值稳稳命中 16", 17, MUTED, role="sans")

    # Right column: Scoreboard comparison (Bias -> MSE surprise -> 95% t-CI coverage -> Boundary note)
    draw.line((680, 212, 680, 560), fill=FAINT, width=1)
    rx = 710

    label(draw, (rx, 222), "三维度体检（n = 6，σ² = 16）", 22, WHITE, role="serif_heavy")

    # Clean borderless 3-column table header
    label(draw, (rx, 270), "指标", 17, MUTED, role="sans_bold")
    label(draw, (rx + 180, 270), "除以 n（MLE）", 17, CORAL, role="sans_bold")
    label(draw, (rx + 332, 270), "除以 n−1（S²）", 17, MINT, role="sans_bold")
    draw.line((rx, 296, 1170, 296), fill=FAINT, width=1)

    t_rows = [
        ("平均落点", "13.33 (−16.7%)", "16.00（无偏）", 0),
        ("理论 MSE", "78.2（更低!）", "102.4", 1),
        ("95% t(5) 覆盖", "93.5%（偏窄）", "95.0%（精确）", 2),
    ]
    for idx, (k_txt, v_mle, v_ub, req_step) in enumerate(t_rows):
        if step < req_step:
            continue
        rp = 1.0 if step > req_step else p
        ry = 320 + idx * 54
        label(draw, (rx, ry), k_txt, 18, color(WHITE, rp), role="sans_bold")
        c_mle = GOLD if idx == 1 else CORAL
        label(draw, (rx + 180, ry), v_mle, 18, color(c_mle, rp), role="sans_bold")
        label(draw, (rx + 332, ry), v_ub, 18, color(MINT, rp), role="sans_bold")

    if step == 2:
        label(draw, (rx, 488), "关键原因：S² 保住精确 t(5) 分布与 95% 覆盖！", 18, color(MINT, p), role="sans_bold")
    elif step == 3:
        draw.line((rx, 470, 1100, 470), fill=color(GOLD, 0.55 * p), width=1)
        label(draw, (rx, 486), "口径边界声明", 19, color(GOLD, p), role="sans_bold")
        label(draw, (rx, 514), "均值 2 与 s² = 14 估计的是低剂量组自身变化", 17, color(WHITE, p), role="sans")
        label(draw, (rx, 540), "组间相对对照的疗效差留待 S5E04", 16, color(MUTED, p), role="sans")


# ---------------------------------------------------------------------------
# Scene 10: Outro Recap, S5E03 Bridge, and Pure-Black Closing Epigram
# ---------------------------------------------------------------------------


def draw_outro_bridge(draw, step, elapsed, t):
    p = progress(elapsed, 0.7)

    if step == 0:
        heading(draw, "全集复盘：从点估计到估计量评价", size=40)
        subheading(draw, "第 7 章 · §7.1 点估计与 §7.2 估计量评价", "钟形之外 · S5E02")

        pillars = [
            ("01 · 两种构造", "矩估计对齐均值，边界型最大似然直抵极值", BLUE, 232),
            ("02 · 无偏校正", "最大值分布算出 E[X_(n)]=nθ/(n+1)，补齐 1 段空隙", VIOLET, 314),
            ("03 · 三把尺子", "无偏性、有效性（1/n² 胜 1/n）、相合性与 MSE 分解", GOLD, 396),
            ("04 · 真实落地", "有界延迟防低估超时；临床小样本用 n−1 护住覆盖率", MINT, 478),
        ]
        for idx, (tag, desc, col, py) in enumerate(pillars):
            lp = clamp((p - idx * 0.12) / 0.45, 0.0, 1.0)
            if lp > 0.02:
                draw.line((104, py + 4, 104, py + 44), fill=color(col, lp), width=4)
                label(draw, (124, py + 2), tag, 22, color(col, lp), role="sans_bold")
                label(draw, (124, py + 32), desc, 19, color(WHITE, lp), role="sans")

        # Right side luminous emblem
        def _paint_emb(d, m, s):
            draw_estimation_emblem_hi(d, m, s, 964, 366, half_w=138, half_h=96, phase=t * 1.1, alpha=p)

        aa_overlay(draw, (790, 220, 1140, 510), _paint_emb)

    elif step == 1:
        heading(draw, "下集预告 · S5E03：把一个点扩成区间", size=40)
        subheading(draw, "第 7 章 · §7.3 正态总体区间估计 & §7.4 总体率区间", "95% 置信区间的 95% 从哪来？")

        # Visual transition: point estimate xbar = 2 expanding into 95% CI [-1.927, 5.927]
        x0, x1 = 156, 1060
        yc = 362

        def vx(v):
            return x0 + (x1 - x0) * ((v + 4.0) / 12.0)

        ext = ease_out_cubic(p)
        lo = 2.0 - 3.927 * ext
        hi = 2.0 + 3.927 * ext

        def _paint_ci(d, m, s):
            d.line((*m(x0, yc), *m(x1, yc)), fill=(*FAINT, 240), width=max(2, int(2.0 * s)))
            # Expanding glowing confidence interval bar
            d.line((*m(vx(lo), yc), *m(vx(hi), yc)), fill=(*MINT, 240), width=max(4, int(5.0 * s)))
            # End caps
            for ep in (lo, hi):
                d.line((*m(vx(ep), yc - 16), *m(vx(ep), yc + 16)), fill=(*MINT, 245), width=max(2, int(3.0 * s)))
            # Center point estimate xbar = 2
            draw_dot_hi(d, m(vx(2.0), yc), 8.2, GOLD, s)

        aa_overlay(draw, (x0 - 20, yc - 34, x1 + 20, yc + 34), _paint_ci)

        for tick in (-4, -2, 0, 2, 4, 6, 8):
            label(draw, (vx(tick), yc + 32), str(tick), 17, GOLD if tick == 2 else MUTED, role="sans_bold" if tick == 2 else "sans", anchor="ms")

        label(draw, (vx(2.0), yc - 44), "点估计：均值 = 2（S5E02）", 21, GOLD, role="sans_bold", anchor="ms")
        if p > 0.35:
            label(draw, (vx(-1.927), yc - 30), "−1.927", 19, MINT, role="math_bold", anchor="ms")
            label(draw, (vx(5.927), yc - 30), "+5.927", 19, MINT, role="math_bold", anchor="ms")
            label(draw, (608, 466), "手握均值 2 与 s² = 14，下一集由 t(5) 枢轴量扩出 95% 置信区间！", 22, WHITE, role="sans_bold", anchor="mm")
            label(draw, (608, 508), "再用 100 条模拟区间亲眼数出：95% 究竟修饰区间，还是真值？", 19, MUTED, role="sans", anchor="mm")

    else:
        # Pure-black minimalist closing epigram + luminous emblem
        def _paint_final(d, m, s):
            draw_estimation_emblem_hi(d, m, s, 640, 252, half_w=132, half_h=72, phase=t * 0.9, alpha=p)

        aa_overlay(draw, (480, 150, 800, 355), _paint_final)

        label(
            draw,
            (640, 412),
            "单次样本只是随机世界投下的一道影子；",
            31,
            color(WHITE, p),
            role="serif_heavy",
            anchor="mm",
        )
        label(
            draw,
            (640, 468),
            "评判一个估计量，永远要看它在重复抽样里画出的形状。",
            31,
            color(GOLD, p),
            role="serif_heavy",
            anchor="mm",
        )
        label(
            draw,
            (640, 540),
            "钟形之外  BeyondTheBell  ·  S5E02",
            19,
            color(MUTED, p),
            role="sans",
            anchor="mm",
        )
