"""Act I & Act II scene drawers for S4E07: Conformal Prediction (Series Finale).

Scenes:
  1. overconfident_hook    — Modern neural net overconfidence (96.4% vs 75.5%), Kolmogorov portrait & CP timeline
  2. exchangeability_idea  — Permutation symmetry animation + nested hierarchy (Gaussian c Param c i.i.d. c Exch.)
  3. nonconformity_split   — Split conformal pipeline + concrete n=19 sorted score spectrum & q_hat = 0.480 cut
  4. finite_sample_proof   — Zero-skip 4-line rank-uniform proof + 20,000-trial non-Gaussian Monte Carlo verification
  5. adaptive_sets_aps_cqr — APS easy (|C|=1) vs ambiguous (|C|=3) + CQR heteroscedastic ribbon vs fixed-width
  6. shift_and_limits      — Covariate shift breakdown + Weighted CP recovery + online ACI feedback tracking
"""

import math
from .styles import (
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
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_star_hi,
    formula,
    heading,
    kolmogorov_portrait,
    label,
    paste_portrait,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: Overconfident AI Hook & Conformal Prediction Historical Lineage
# ---------------------------------------------------------------------------
def draw_overconfident_hook(draw, step, elapsed, t):
    if step < 3:
        heading(draw, "“99% 自信”为何频频翻车？", size=44)
        subheading(draw, "现代深度网络的 Softmax 输出，远不是经过校准的真实概率", "过度自信 · Calibration Failure")
    else:
        heading(draw, "1998 · 分布无关的有限样本护栏", size=44)
        subheading(draw, "从柯尔莫哥洛夫算法随机性，到沃夫克与现代共形预测", "1931 → 1960s → 1998 → 2002 → 2024")

    p = progress(elapsed, 0.55)
    cal = sim_data()["calibration"]
    bins = cal["bins"]

    if step <= 2:
        # Left: Reliability diagram (Guo et al. 2017 concept, deterministic simulation)
        box = (118, 246, 560, 520)
        x0, y0, x1, y1 = box
        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")],
            y_ticks=[(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")],
            x_label="模型自报置信度 (Softmax)",
            y_label="实测正确率",
        )

        def _to_px(u_val, v_val):
            u = max(0.0, min(1.0, u_val))
            v = max(0.0, min(1.0, v_val))
            return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

        bar_anim = p if step == 2 else (0.55 if step == 1 else 0.28)
        bw = (x1 - x0) * 0.082

        def _paint_rel(d, m, s):
            # Ideal calibration diagonal y = x
            draw_dashed_line(d, m(*_to_px(0.0, 0.0)), m(*_to_px(1.00, 1.00)), (*GOLD, 215), width=max(2, int(2.2 * s)), dash=7 * s, gap=5 * s)
            for idx, b in enumerate(bins):
                cx = _to_px(b["center"], 0.0)[0]
                bx0 = cx - bw * 0.5
                bx1 = cx + bw * 0.5
                y_acc = _to_px(b["center"], b["mean_acc"])[1]
                y_conf = _to_px(b["center"], b["mean_conf"])[1]
                y_bot = y1
                # Actual accuracy bar (blue)
                y_cur = min(y_bot - 1, y_bot - (y_bot - y_acc) * bar_anim)
                d.rectangle((*m(bx0, y_cur), *m(bx1, y_bot)), fill=(*BLUE, int(86 * bar_anim + 20)), outline=(*BLUE, 225), width=max(1, int(1.6 * s)))
                # Overconfidence gap (coral) above actual accuracy up to predicted confidence
                if step >= 1 and b["mean_conf"] > b["mean_acc"]:
                    gap_a = p if step == 1 else 1.0
                    y_gap_top = min(y_acc - 1, y_acc - (y_acc - y_conf) * gap_a)
                    d.rectangle((*m(bx0, y_gap_top), *m(bx1, y_acc)), fill=(*CORAL, int(74 * gap_a)), outline=(*CORAL, int(225 * gap_a)), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), _paint_rel)

        label(draw, (140, 264), "理想校准线 y = x", 15, GOLD, role="sans_bold")
        if step >= 1:
            label(draw, (140, 288), "珊瑚红区 = 过度自信缺口", 15, color(CORAL, p if step == 1 else 1.0), role="sans_bold")

        # Right panel: Concrete failure examples + exact simulation stats
        rx = 616
        label(draw, (rx, 232), "当代 AI 最隐蔽的失控：过度自信", 23, CORAL, role="sans_bold")
        label(draw, (rx, 274), "• 大模型编造不存在的论文，语气却斩钉截铁", 18, WHITE)
        label(draw, (rx, 308), "• 影像模型把模糊肿瘤标成“99.2% 良性”", 18, WHITE)

        if step >= 1:
            draw.line((rx, 348, 1136, 348), fill=FAINT, width=1)
            a1 = p if step == 1 else 1.0
            label(draw, (rx, 366), "为什么 Softmax 不是真实概率？", 20, color(GOLD, a1), role="sans_bold")
            label(draw, (rx, 400), "深层网络为压低训练交叉熵，会不断放大 logits 锐度", 17, color(MUTED, a1))
            label(draw, (rx, 428), "（Guo et al., ICML 2017：深度越深，校准越差）", 16, color(MUTED, a1))

        if step >= 2:
            draw.line((rx, 462, 1136, 462), fill=FAINT, width=1)
            label(draw, (rx, 480), f"最高置信箱：自报 {cal['high_conf_pred']:.1f}%  →  实测仅 {cal['high_conf_acc']:.1f}%", 20, color(CORAL, p), role="sans_bold")
            label(draw, (rx, 514), f"期望校准误差 ECE = {cal['ece']:.3f}（4,000 样本仿真）", 17, color(BLUE, p))
    else:
        # Step 3: Kolmogorov archival portrait + Conformal Prediction historical timeline
        port = kolmogorov_portrait(152, 184)
        paste_portrait(draw, port, 194, 330, alpha=p, ring_color=GOLD)
        label(draw, (194, 440), "柯尔莫哥洛夫", 19, color(WHITE, p), role="sans_bold", anchor="mm")
        label(draw, (194, 466), "算法随机性奠基人（Vovk 导师）", 15, color(GOLD, p), role="sans", anchor="mm")
        label(draw, (194, 492), "Konrad Jacobs · MFO · CC BY-SA 2.0", 13, color(MUTED, p), role="sans", anchor="mm")

        tx0, tx1, ty = 356, 1142, 338
        draw.line((tx0, ty, tx0 + (tx1 - tx0) * p, ty), fill=FAINT, width=3)
        milestones = [
            (0.05, "1931", "de Finetti", "提出可交换性", BLUE),
            (0.28, "1960s", "柯尔莫哥洛夫", "算法随机性哲学", GOLD),
            (0.54, "1998", "Vovk 等", "创立共形预测", VIOLET),
            (0.77, "2002", "切分共形", "五分钟套任意黑盒", MINT),
            (0.96, "2024", "大模型安全", "幻觉与医疗护栏", CORAL),
        ]
        for idx, (u, yr, ttl, dsc, col) in enumerate(milestones):
            mp_i = progress(elapsed - idx * 0.12, 0.42)
            mx = tx0 + (tx1 - tx0) * u
            if mp_i > 0.02:
                r_dot = 7
                draw.ellipse((mx - r_dot, ty - r_dot, mx + r_dot, ty + r_dot), fill=color(col, mp_i))
                label(draw, (mx, ty - 34), yr, 21, color(col, mp_i), role="math_bold", anchor="mm")
                label(draw, (mx, ty + 32), ttl, 18, color(WHITE, mp_i), role="sans_bold", anchor="mm")
                label(draw, (mx, ty + 58), dsc, 14, color(MUTED, mp_i), role="sans", anchor="mm")

        label(draw, (748, 462), "核心目标：不猜唯一点，而是输出带严格概率保证的预测集合", 19, color(MUTED, p), role="sans", anchor="mm")
        formula(
            draw,
            (748, 514),
            r"\mathbb{P}\left(Y_{n+1} \in C(X_{n+1})\right) \;\ge\; 1 - \alpha",
            34,
            color(WHITE, p),
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 2: The Only Assumption — Exchangeability
# ---------------------------------------------------------------------------
def draw_exchangeability_idea(draw, step, elapsed, t):
    heading(draw, "唯一假设：可交换性（Exchangeability）", size=44)
    subheading(draw, "甩掉正态钟形、甩掉大样本渐近，只保留一条最朴素的对称性", "Distribution-Free · 分布无关")

    p = progress(elapsed, 0.55)

    # Left: Animated permutation ring of n+1 samples Z_1..Z_5 + Z_{n+1}
    cx, cy, rad = 328, 366, 114
    n_balls = 6
    # Smoothly swap positions during step >= 1 to visualize permutation symmetry
    swap_phase = (t * 0.65) % (2.0 * math.pi)
    shift_angle = 0.0 if step == 0 else (math.sin(swap_phase) * 0.55)

    def _paint_perm(d, m, s):
        # Soft orbit ring
        p0, p1 = m(cx - rad, cy - rad), m(cx + rad, cy + rad)
        d.ellipse((*p0, *p1), outline=(*FAINT, 195), width=max(2, int(2.0 * s)))
        # Subtle symmetry arrows along arc
        for k in range(n_balls):
            a0 = -math.pi / 2.0 + k * (2.0 * math.pi / n_balls) + shift_angle
            bx = cx + rad * math.cos(a0)
            by = cy + rad * math.sin(a0)
            is_test = (k == n_balls - 1)
            col = GOLD if is_test else BLUE
            mp = m(bx, by)
            rr = 24 * s
            d.ellipse((mp[0] - rr * 1.28, mp[1] - rr * 1.28, mp[0] + rr * 1.28, mp[1] + rr * 1.28), fill=(*col, 42))
            d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), fill=(*col, 72), outline=(*col, 240), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (cx - rad - 44, cy - rad - 44, cx + rad + 44, cy + rad + 44), _paint_perm)

    # Labels inside each sample circle
    tags = ["Z₁", "Z₂", "Z₃", "Z₄", "Zₙ", "Zₙ₊₁"]
    for k in range(n_balls):
        a0 = -math.pi / 2.0 + k * (2.0 * math.pi / n_balls) + shift_angle
        bx = cx + rad * math.cos(a0)
        by = cy + rad * math.sin(a0)
        is_test = (k == n_balls - 1)
        label(draw, (bx, by), tags[k], 17, GOLD if is_test else WHITE, role="math_bold", anchor="mm")

    label(draw, (cx, cy - 10), "任意洗牌 π", 18, GOLD, role="sans_bold", anchor="mm")
    label(draw, (cx, cy + 16), "联合分布不变", 16, MUTED, role="sans", anchor="mm")

    # Exchangeability equation underneath the ring
    formula(
        draw,
        (328, 534),
        r"P(Z_1,\dots,Z_{n+1}) \;=\; P(Z_{\pi(1)},\dots,Z_{\pi(n+1)})",
        22,
        color(WHITE, 1.0 if step >= 1 else 0.55),
        anchor="mm",
    )

    draw.line((586, 224, 586, 548), fill=FAINT, width=1)

    # Right: Nested assumptions hierarchy (Gaussian c Param c i.i.d. c Exchangeability)
    rx = 626
    if step <= 1:
        label(draw, (rx, 232), "共形预测甩掉了哪三座大山？", 22, GOLD, role="sans_bold")
        items = [
            ("1. 无需正态分布假设", "哪怕极端重尾、偏态、多峰，保证依然成立", MINT),
            ("2. 无需大样本渐近", "不用等 n → ∞，小样本下定理一步精准锁死", BLUE),
            ("3. 无需限定模型结构", "线性回归、随机森林、千亿大模型全当黑盒", VIOLET),
        ]
        for idx, (t_it, d_it, col) in enumerate(items):
            a_i = progress(elapsed - idx * 0.14, 0.45) if step == 0 else 1.0
            yy = 286 + idx * 78
            label(draw, (rx, yy), t_it, 20, color(col, a_i), role="sans_bold")
            label(draw, (rx + 18, yy + 30), d_it, 17, color(MUTED, a_i))
        if step >= 1:
            label(draw, (rx, 520), "唯一要求：校准样本与新测试点“地位完全对称”", 19, color(GOLD, p), role="sans_bold")
    else:
        label(draw, (rx, 224), "假设越弱，适用世界越辽阔", 22, GOLD, role="sans_bold")
        # Draw nested rounded ellipses/rings cleanly centered in right half
        # Bottom-nested ellipses so every top annulus band has generous headroom & chord width
        ncx = 860
        rings = [
            (392, 232, 136, GOLD, "可交换性 Exchangeability", 284),
            (412, 182, 104, MINT, "独立同分布 i.i.d.", 332),
            (428, 132, 74, BLUE, "参数分布族", 378),
            (444, 80, 42, CORAL, "高斯钟形", 444),
        ]

        def _paint_nest(d, m, s):
            for idx, (rcy, rrx, rry, col, _, _) in enumerate(rings):
                ap = progress(elapsed - (3 - idx) * 0.10, 0.45)
                p0 = m(ncx - rrx, rcy - rry)
                p1 = m(ncx + rrx, rcy + rry)
                d.ellipse((*p0, *p1), fill=(*col, int(24 * ap)), outline=(*col, int(225 * ap)), width=max(2, int(2.0 * s)))

        aa_overlay(draw, (ncx - 242, 248, ncx + 242, 536), _paint_nest)

        for idx, (_, _, _, col, txt, y_lbl) in enumerate(rings):
            ap = progress(elapsed - (3 - idx) * 0.10, 0.45)
            label(draw, (ncx, y_lbl), txt, 15 if idx < 3 else 17, color(col, ap), role="sans_bold", anchor="mm")

        label(draw, (844, 548), "这正是《钟形之外》的终极回答：不靠钟形，照样守住概率！", 16, color(WHITE, p), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 3: Split Conformal Prediction & Nonconformity Score Spectrum
# ---------------------------------------------------------------------------
def draw_nonconformity_split(draw, step, elapsed, t):
    heading(draw, "切分校准与非一致性分数", size=44)
    subheading(draw, "2002 切分共形预测：任意黑盒模型三步套上有限样本护栏", "Split Conformal · n = 19 手算示例")

    p = progress(elapsed, 0.55)
    sp = sim_data()["split_mc"]
    scores = sp["toy_scores"]
    k_toy = sp["toy_k"]
    q_hat = sp["toy_q_hat"]

    # Left: 3-stage split pipeline + nonconformity formulas
    lx = 88
    # Data split bar (Train 75% | Cal 25%)
    by0, bh = 234, 42
    w_tr, w_cal = 310, 148

    def _paint_split_bar(d, m, s):
        d.rectangle((*m(lx, by0), *m(lx + w_tr, by0 + bh)), fill=(*BLUE, 66), outline=(*BLUE, 230), width=max(2, int(2.0 * s)))
        d.rectangle((*m(lx + w_tr + 8, by0), *m(lx + w_tr + 8 + w_cal, by0 + bh)), fill=(*GOLD, 66), outline=(*GOLD, 235), width=max(2, int(2.0 * s)))
        # Downward arrows to black-box and scores
        draw_arrow_hi(d, m(lx + w_tr * 0.5, by0 + bh + 6), m(lx + w_tr * 0.5, by0 + bh + 34), (*BLUE, 215), width=max(2, int(2.0 * s)), head_len=9 * s)
        if step >= 1:
            draw_arrow_hi(d, m(lx + w_tr + 8 + w_cal * 0.5, by0 + bh + 6), m(lx + w_tr + 8 + w_cal * 0.5, by0 + bh + 34), (*GOLD, 225), width=max(2, int(2.0 * s)), head_len=9 * s)

    aa_overlay(draw, (lx - 4, by0 - 4, lx + w_tr + w_cal + 20, by0 + bh + 44), _paint_split_bar)

    label(draw, (lx + w_tr * 0.5, by0 + bh * 0.5), "训练集 → 训练任意黑盒 f(x)", 16, WHITE, role="sans_bold", anchor="mm")
    label(draw, (lx + w_tr + 8 + w_cal * 0.5, by0 + bh * 0.5), "独立校准集 (n)", 16, GOLD, role="sans_bold", anchor="mm")

    label(draw, (lx, 326), "Step 1 · 固定黑盒，永不偷看校准集", 18, BLUE, role="sans_bold")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (lx, 362), "Step 2 · 计算“奇怪分数” s(x, y)", 18, color(VIOLET, a1), role="sans_bold")
        label(draw, (lx + 10, 392), "分数越大，说明模型在这个真标签上越离谱", 16, color(MUTED, a1))

    if step >= 2:
        a2 = p if step == 2 else 1.0
        label(draw, (lx + 10, 428), "分类：", 17, color(WHITE, a2), role="sans_bold", anchor="lm")
        formula(draw, (lx + 68, 428), r"s(x,y) = 1 - \hat{p}(y \mid x)", 22, color(WHITE, a2), anchor="lm")
        label(draw, (lx + 10, 466), "回归：", 17, color(WHITE, a2), role="sans_bold", anchor="lm")
        formula(draw, (lx + 68, 466), r"s(x,y) = |y - \hat{f}(x)|", 22, color(WHITE, a2), anchor="lm")

    if step >= 3:
        draw.line((lx, 496, 558, 496), fill=FAINT, width=1)
        label(draw, (lx, 514), "Step 3 · 新样本输出所有合格候选：", 18, color(MINT, p), role="sans_bold")
        formula(draw, (lx + 10, 552), r"C(X_{n+1}) = \{ y : s(X_{n+1}, y) \le \hat{q} \}", 23, color(WHITE, p), anchor="lm")

    draw.line((584, 224, 584, 560), fill=FAINT, width=1)

    # Right: Concrete n=19 sorted calibration scores bar spectrum
    box = (644, 286, 1094, 490)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.03, "1"), (0.26, "5"), (0.50, "10"), (0.74, "15"), (0.89, "18"), (0.97, "19")],
        y_ticks=[(0.0, "0.0"), (0.5, "0.4"), (1.0, "0.8")],
        x_label="排序后的校准样本（n = 19, α = 0.10）",
        y_label="非一致性分数 s",
    )

    n_bars = len(scores)
    bar_step = (x1 - x0 - 16) / n_bars
    bar_w = bar_step * 0.66
    y_q = y1 - (y1 - y0) * (q_hat / 0.85)
    show_bars = p if step == 2 else (1.0 if step >= 3 else 0.35)

    def _paint_scores(d, m, s):
        for i, sc in enumerate(scores):
            bx0 = x0 + 10 + i * bar_step
            bx1 = bx0 + bar_w
            h_frac = min(1.0, sc / 0.85) * show_bars
            yt = y1 - (y1 - y0) * h_frac
            if step >= 3:
                if i + 1 < k_toy:
                    col = MINT
                elif i + 1 == k_toy:
                    col = GOLD
                else:
                    col = CORAL
            else:
                col = VIOLET
            fill_a = 165 if (step >= 3 and i + 1 == k_toy) else 92
            d.rectangle((*m(bx0, yt), *m(bx1, y1)), fill=(*col, fill_a), outline=(*col, 235), width=max(1, int(1.6 * s)))

        if step >= 3:
            # Threshold horizontal line q_hat = 0.480
            q_end_x = x0 + (x1 - x0) * p
            draw_dashed_line(d, m(x0, y_q), m(q_end_x, y_q), (*GOLD, 245), width=max(2, int(2.4 * s)), dash=8 * s, gap=5 * s)
            # Highlight 18th bar top with star
            bx18 = x0 + 10 + (k_toy - 1) * bar_step + bar_w * 0.5
            draw_star_hi(d, *m(bx18, y_q), 9.0 * s, GOLD, s, alpha=int(250 * p))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_scores)

    if step >= 3:
        formula(draw, (644, 232), r"k = ⌈(19+1)(1-0.10)⌉ = 18", 21, color(GOLD, p), anchor="lm")
        formula(draw, (956, 232), r"\hat{q} = s_{(18)} = 0.480", 21, color(GOLD, p), anchor="lm")
        label(draw, (658, y_q - 24), "门槛线 q = 0.480（前 18 个合格）", 15, color(GOLD, p), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 4: Zero-Skip Proof of Finite-Sample Coverage Theorem + MC Check
# ---------------------------------------------------------------------------
def draw_finite_sample_proof(draw, step, elapsed, t):
    heading(draw, "零跳步证明：有限样本覆盖定理", size=44)
    subheading(draw, "不需要微积分、不需要中心极限定理，四行排列计数直接封神", "1 − α ≤ P(Y ∈ C) < 1 − α + 1/(n+1)")

    p = progress(elapsed, 0.55)
    sp = sim_data()["split_mc"]

    # Left: 4-step zero-skip derivation
    lx = 86
    s1_a = p if step == 1 else (1.0 if step > 1 else 0.42)
    label(draw, (lx, 224), "① 可交换性继承到非一致性分数", 18, color(BLUE, s1_a), role="sans_bold")
    formula(draw, (lx + 14, 260), r"(s_1,\,\dots,\,s_n,\,s_{n+1}) \text{ 等概率排列} \;\Rightarrow\; \text{rank}(s_{n+1}) \sim \text{Unif}\{1,\dots,n+1\}", 18, color(WHITE, s1_a), anchor="lm")

    if step >= 2:
        s2_a = p if step == 2 else 1.0
        label(draw, (lx, 298), "② 定义第 k 小分位数门槛", 18, color(GOLD, s2_a), role="sans_bold")
        formula(draw, (lx + 14, 336), r"k = ⌈(n+1)(1-\alpha)⌉, \quad \hat{q} = s_{(k)}", 22, color(WHITE, s2_a), anchor="lm")

        label(draw, (lx, 374), "③ 覆盖事件与排名完全等价", 18, color(VIOLET, s2_a), role="sans_bold")
        formula(draw, (lx + 14, 412), r"Y_{n+1} \in C(X_{n+1}) \;\Leftrightarrow\; s_{n+1} \le \hat{q} \;\Leftrightarrow\; \text{rank}(s_{n+1}) \le k", 20, color(WHITE, s2_a), anchor="lm")

    if step >= 3:
        draw.line((lx, 444, 636, 444), fill=FAINT, width=1)
        label(draw, (lx, 460), "④ 直接数前 k 个槽位，锁死上下双界（连续无打平）", 18, color(MINT, p), role="sans_bold")
        formula(
            draw,
            (lx + 4, 514),
            r"1-\alpha \;\le\; \frac{⌈(n+1)(1-\alpha)⌉}{n+1} \;\le\; \mathbb{P}\left(Y_{n+1}\in C(X_{n+1})\right) \;<\; 1-\alpha+\frac{1}{n+1}",
            18,
            color(WHITE, p),
            anchor="lm",
        )

    draw.line((654, 224, 654, 558), fill=FAINT, width=1)

    # Right: Uniform rank slots diagram (top) + 20,000-trial non-Gaussian empirical check (bottom)
    rx0, rx1 = 684, 1144
    label(draw, (rx0, 224), "新分数排名槽位：20,000 次重尾非高斯实测", 18, GOLD, role="sans_bold")
    box = (696, 286, 1140, 408)
    bx0, by0, bx1, by1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.03, "1"), (0.45, "100"), (0.83, "k=180"), (0.98, "200")],
        y_ticks=[(0.0, "0%"), (0.625, "5%"), (1.0, "8%")],
        x_label="测试点秩 rank (n = 199, n+1 = 200)",
        y_label="每箱落入概率 (10 秩/箱)",
    )

    rank_probs = sp["rank_bin_probs"]  # 20 bins, each ~0.05
    b_step = (bx1 - bx0 - 10) / len(rank_probs)
    b_w = b_step * 0.72
    anim_r = p if step in (1, 3) else 1.0
    y_unif = by1 - (by1 - by0) * (0.05 / 0.08)

    def _paint_ranks(d, m, s):
        for i, pr in enumerate(rank_probs):
            x_l = bx0 + 6 + i * b_step
            x_r = x_l + b_w
            ht = min(1.0, pr / 0.08) * (anim_r if step >= 1 else 0.45)
            yt = by1 - (by1 - by0) * ht
            col = MINT if i < 18 else CORAL
            d.rectangle((*m(x_l, yt), *m(x_r, by1)), fill=(*col, 95), outline=(*col, 230), width=max(1, int(1.5 * s)))
        # Uniform theoretical line at 5%
        draw_dashed_line(d, m(bx0, y_unif), m(bx1, y_unif), (*GOLD, 235), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)
        # Vertical cut between bin 18 and 19 (k = 180)
        x_cut = bx0 + 6 + 18 * b_step - 2
        if step >= 2:
            draw_dashed_line(d, m(x_cut, by0), m(x_cut, by1), (*GOLD, 240), width=max(2, int(2.2 * s)), dash=5 * s, gap=4 * s)

    aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_ranks)

    label(draw, (706, y_unif - 32), "理论均匀线：每 10 秩 = 10/(n+1) = 5%", 14, GOLD, role="sans_bold")

    # Bottom summary callout (zero overlap with Little Sigma at x > 1095, y > 515)
    if step >= 3:
        y_box = 482
        label(draw, (rx0, y_box), "非高斯重尾验证（Student-t(2.5) + 对数正态，20,000 次）", 15, color(MUTED, p), role="sans")
        label(
            draw,
            (rx0, y_box + 28),
            f"实测覆盖率 {sp['mc_emp_coverage']:.2f}%",
            22,
            color(MINT, p),
            role="sans_bold",
        )
        formula(
            draw,
            (rx0 + 216, y_box + 42),
            rf"\in [{sp['mc_lower_bound']:.1f}\%,\; {sp['mc_upper_bound']:.1f}\%)",
            20,
            color(GOLD, p),
            anchor="lm",
            color_map={},
        )
        label(draw, (rx0, y_box + 60), "既不欠覆盖，也不盲目保守！", 16, color(WHITE, p), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 5: Adaptive Prediction Sets (APS) & Conformalized Quantile Regression (CQR)
# ---------------------------------------------------------------------------
def draw_adaptive_sets_aps_cqr(draw, step, elapsed, t):
    heading(draw, "让集合大小会说话：APS 与 CQR", size=44)
    subheading(draw, "清晰样本给单解，模糊样本自动拉宽——把不确定性写成集合尺寸", "Romano et al., NeurIPS 2019 / 2020")

    p = progress(elapsed, 0.55)
    ac = sim_data()["aps_cqr"]

    # Left: APS Classification — Easy vs Ambiguous case side by side
    lx = 88
    label(draw, (lx, 224), "分类 · APS 累积过线即止（门槛 q = 0.88）", 19, VIOLET, role="sans_bold")
    formula(draw, (lx, 266), r"s(x,y) \;=\; \sum_{j:\,\hat{p}_j \;\ge\; \hat{p}_y} \hat{p}_j", 24, WHITE, anchor="lm")

    # Easy case (top) and Hard case (bottom) horizontal probability bars
    aps_a = p if step == 1 else (1.0 if step >= 1 else 0.45)

    def _draw_case(y_top, title_c, probs, n_keep, tag_txt, tag_col):
        label(draw, (lx, y_top), title_c, 17, WHITE, role="sans_bold")
        label(draw, (lx + 474, y_top), tag_txt, 17, color(tag_col, aps_a), role="sans_bold", anchor="rt")
        bw_max = 310
        bx0 = lx + 104

        def _paint_case(d, m, s):
            for idx, (_, pr) in enumerate(probs):
                yy = y_top + 28 + idx * 24
                w_p = bw_max * pr * aps_a
                keep = idx < n_keep
                col = tag_col if keep else FAINT
                d.rectangle((*m(bx0, yy), *m(bx0 + max(4, w_p), yy + 15)), fill=(*col, 155 if keep else 95), outline=(*col, 235 if keep else 150), width=max(1, int(1.5 * s)))

        aa_overlay(draw, (bx0 - 4, y_top + 22, bx0 + bw_max + 10, y_top + 128), _paint_case)
        for idx, (cname, pr) in enumerate(probs):
            yy = y_top + 35 + idx * 24
            keep = idx < n_keep
            label(draw, (lx + 96, yy), cname, 14, WHITE if keep else MUTED, role="sans", anchor="rm")
            label(draw, (bx0 + bw_max * pr * aps_a + 8, yy), f"{pr*100:.0f}%", 14, tag_col if keep else MUTED, role="sans_bold", anchor="lm")

    _draw_case(304, "清晰样本：置信集中", ac["easy_probs"], 1, "|C(x)| = 1 · 单标签", MINT)
    _draw_case(444, "模糊样本：概率分散", ac["hard_probs"], 3, "|C(x)| = 3 · 我拿不准！", GOLD)

    draw.line((596, 224, 596, 566), fill=FAINT, width=1)

    # Right: CQR vs Fixed-Width on heteroscedastic regression
    box = (662, 284, 1126, 468)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.25, "1"), (0.50, "2"), (0.75, "3"), (1.0, "4")],
        y_ticks=[(0.0, "-2"), (0.5, "0.5"), (1.0, "3")],
        x_label="输入特征 x（右段异方差放大）",
        y_label="响应 y",
    )

    def _to_px(xv, yv):
        u = xv / 4.0
        v = (yv - (-2.2)) / (3.4 - (-2.2))
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    xg = ac["x_grid"]
    fixed_lo = ac["fixed_lo"]
    fixed_hi = ac["fixed_hi"]
    cqr_lo = ac["cqr_lo"]
    cqr_hi = ac["cqr_hi"]
    sx = ac["scatter_x"]
    sy = ac["scatter_y"]

    show_fix = 1.0 if step >= 2 else 0.35
    show_cqr = p if step == 3 else (1.0 if step > 3 else 0.0)

    def _paint_cqr(d, m, s):
        # CQR luminous mint ribbon (step >= 3)
        if show_cqr > 0.02:
            poly = [m(*_to_px(xg[i], cqr_hi[i])) for i in range(len(xg))] + [
                m(*_to_px(xg[i], cqr_lo[i])) for i in range(len(xg) - 1, -1, -1)
            ]
            d.polygon(poly, fill=(*MINT, int(44 * show_cqr)))
            draw_glow_polyline_hi(d, [m(*_to_px(xg[i], cqr_hi[i])) for i in range(len(xg))], MINT, s, width=2.6, alpha=int(240 * show_cqr), glow=True)
            draw_glow_polyline_hi(d, [m(*_to_px(xg[i], cqr_lo[i])) for i in range(len(xg))], MINT, s, width=2.6, alpha=int(240 * show_cqr), glow=True)

        # Fixed-width dashed coral bounds (step >= 2)
        if step >= 2:
            fa = p if step == 2 else 0.72
            for band in (fixed_hi, fixed_lo):
                pts = [m(*_to_px(xg[i], band[i])) for i in range(0, len(xg), 2)]
                for i in range(len(pts) - 1):
                    if i % 2 == 0:
                        d.line((*pts[i], *pts[i + 1]), fill=(*CORAL, int(220 * fa)), width=max(2, int(2.0 * s)))

        # Scatter points
        for xv, yv in zip(sx, sy):
            px, py = _to_px(xv, yv)
            if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                mp = m(px, py)
                rr = 3.0 * s
                d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), fill=(*BLUE, 215))

    aa_overlay(draw, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), _paint_cqr)

    label(draw, (662, 218), "回归 · 异方差下的等宽 vs CQR 包络", 20, GOLD, role="sans_bold")
    if step >= 2:
        label(
            draw,
            (632, 536),
            f"等宽残差：总 {ac['cov_fixed_all']:.1f}%（低噪 {ac['cov_fixed_lo']:.0f}% / 高噪 {ac['cov_fixed_hi']:.1f}%）",
            15,
            color(CORAL, p if step == 2 else 0.85),
            role="sans_bold",
        )
    if step >= 3:
        label(
            draw,
            (632, 562),
            f"CQR 包络：总 {ac['cov_cqr_all']:.1f}%（低噪 {ac['cov_cqr_lo']:.1f}% / 高噪 {ac['cov_cqr_hi']:.1f}%）",
            15,
            color(MINT, p),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 6: Boundaries of the Magic — Distribution Shift, Weighted CP & ACI
# ---------------------------------------------------------------------------
def draw_shift_and_limits(draw, step, elapsed, t):
    heading(draw, "魔法的边界：条件覆盖与分布漂移", size=44)
    subheading(draw, "当新环境打破可交换性，如何用加权共形与 ACI 实时自救？", "Tibshirani 2019 · Gibbs & Candès 2021")

    p = progress(elapsed, 0.55)
    sh = sim_data()["shift"]

    # Left: Covariate shift bar comparison (IID -> Shifted -> Weighted CP)
    lx = 92
    label(draw, (lx, 220), "协变量漂移实验（目标覆盖 90%）", 21, GOLD, role="sans_bold")
    label(draw, (lx, 250), "测试人群外移打破可交换性，似然比权重 w(x) 精准纠偏", 15, MUTED)

    bars = [
        ("同分布基准 (IID)", sh["cov_iid"], BLUE),
        ("漂移后标准 CP", sh["cov_shifted_std"], CORAL),
        ("加权共形 CP", sh["cov_weighted"], MINT),
    ]
    box_l = (122, 314, 548, 474)
    x0, y0, x1, y1 = box_l
    draw_axis(
        draw,
        box_l,
        x_ticks=[(0.18, "同分布"), (0.50, "漂移标准"), (0.82, "加权 CP")],
        y_ticks=[(0.0, "60%"), (0.5, "80%"), (1.0, "100%")],
        y_label="实测覆盖率",
    )
    y_90 = y1 - (y1 - y0) * ((90.0 - 60.0) / 40.0)

    def _paint_shift_bars(d, m, s):
        draw_dashed_line(d, m(x0, y_90), m(x1, y_90), (*GOLD, 230), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
        n_show = 1 if step == 0 else (2 if step == 1 else 3)
        for idx in range(n_show):
            _, val, col = bars[idx]
            cx_b = x0 + (x1 - x0) * (0.18 + idx * 0.32)
            bw_b = 76
            anim = p if ((idx == 1 and step == 1) or (idx == 2 and step == 2)) else 1.0
            frac = max(0.0, (val - 60.0) / 40.0) * anim
            yt = y1 - (y1 - y0) * frac
            d.rectangle((*m(cx_b - bw_b * 0.5, yt), *m(cx_b + bw_b * 0.5, y1)), fill=(*col, 108), outline=(*col, 240), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), _paint_shift_bars)

    n_show = 1 if step == 0 else (2 if step == 1 else 3)
    for idx in range(n_show):
        _, val, col = bars[idx]
        cx_b = x0 + (x1 - x0) * (0.18 + idx * 0.32)
        yt = y1 - (y1 - y0) * ((val - 60.0) / 40.0)
        if idx == 1:
            # Place inside top of coral bar so the golden 90% dashed line stays pristine
            label(draw, (cx_b, yt + 18), f"{val:.1f}%", 17, WHITE, role="sans_bold", anchor="mm")
        else:
            label(draw, (cx_b, yt - 18), f"{val:.1f}%", 18, col, role="sans_bold", anchor="mm")

    if step >= 2:
        formula(draw, (lx + 16, 546), r"w(x) = \frac{dP_{\text{test}}(x)}{dP_{\text{cal}}(x)}", 22, color(BLUE, p), anchor="lm")
        label(draw, (lx + 210, 546), "给新分布样本加权校准", 16, color(MINT, p), role="sans_bold", anchor="lm")
    elif step == 0:
        label(draw, (lx, 546), "提醒：全局 90% 覆盖 ≠ 每个稀有亚群自动 90%", 17, color(CORAL, p), role="sans_bold")

    draw.line((586, 220, 586, 566), fill=FAINT, width=1)

    # Right: Online ACI time-varying drift recovery curve
    rx = 626
    label(draw, (rx, 220), "在线时变漂移：自适应共形推断 (ACI)", 21, MINT if step >= 2 else MUTED, role="sans_bold")
    label(draw, (rx, 250), "t = 40 噪声突增 1.85×：静态门槛崩盘 vs 负反馈自救", 15, MUTED)

    box_r = (676, 314, 1086, 474)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.0, "0"), (0.333, "t=40"), (0.667, "80"), (1.0, "120")],
        y_ticks=[(0.0, "40%"), (0.5, "70%"), (1.0, "100%")],
        x_label="时间步 t",
        y_label="滚动覆盖率",
    )

    roll_st = sh["aci_roll_static"]
    roll_ac = sh["aci_roll_aci"]
    T = sh["aci_T"]
    t_drift = sh["aci_drift_t"]

    def _r_pt(ti, val):
        u = ti / max(1, T - 1)
        v = max(0.0, min(1.0, (val - 40.0) / 60.0))
        return rx0 + (rx1 - rx0) * u, ry1 - (ry1 - ry0) * v

    yr_90 = _r_pt(0, 90.0)[1]
    x_dr = _r_pt(t_drift, 40.0)[0]

    def _paint_aci(d, m, s):
        draw_dashed_line(d, m(rx0, yr_90), m(rx1, yr_90), (*GOLD, 210), width=max(2, int(1.8 * s)), dash=6 * s, gap=4 * s)
        draw_dashed_line(d, m(x_dr, ry0), m(x_dr, ry1), (*CORAL, 180), width=max(2, int(1.8 * s)), dash=5 * s, gap=4 * s)
        if step >= 1:
            n_pts = max(2, int(T * (p if step == 1 else 1.0)))
            pts_st = [m(*_r_pt(i, roll_st[i])) for i in range(n_pts)]
            draw_glow_polyline_hi(d, pts_st, CORAL, s, width=2.5, alpha=230, glow=True)
        if step >= 2:
            n_pts = max(2, int(T * p))
            pts_ac = [m(*_r_pt(i, roll_ac[i])) for i in range(n_pts)]
            draw_glow_polyline_hi(d, pts_ac, MINT, s, width=2.9, alpha=245, glow=True)

    aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_aci)

    label(draw, (x_dr, ry0 - 14), "环境突变", 14, CORAL, role="sans_bold", anchor="mb")
    if step >= 1:
        label(draw, (rx0 + 12, ry1 - 24), f"静态 CP ({sh['aci_post_static']:.1f}%)", 15, CORAL, role="sans_bold", anchor="lm")
    if step >= 2:
        label(draw, (rx1, ry0 - 14), f"ACI 反馈 ({sh['aci_post_aci']:.1f}%)", 15, color(MINT, p), role="sans_bold", anchor="rb")
        formula(draw, (rx, 546), r"\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)", 21, color(WHITE, p), anchor="lm")
