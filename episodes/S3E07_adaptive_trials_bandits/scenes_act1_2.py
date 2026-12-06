"""Act 1 & Act 2 animated scenes for S3E07 (Thompson 1933 through 5,000-Round Bandit Arena)."""

import math

import numpy as np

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
    beta_pdf_grid,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_slot_arm_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: thompson_1933 (1933 Ethical Dilemma -> Biometrika Paper -> Timeline)
# ---------------------------------------------------------------------------


def draw_thompson_1933(draw, step, elapsed, t):
    heading(draw, "1933 沉睡八十年的论文")
    subheading(draw, "从临床试验的伦理困局，到多臂老虎机的百年复兴", "第一幕 · 历史谜题")

    if step <= 2:
        a0 = progress(elapsed, 0.55) if step == 0 else 1.0
        a1 = 0.0 if step == 0 else (progress(elapsed, 0.55) if step == 1 else 1.0)
        a2 = 0.0 if step < 2 else progress(elapsed, 0.55)

        # Left stage: dynamic patient-allocation flow (Fixed 50/50 vs Adaptive Posterior Tilt)
        tilt = 0.0 if step == 0 else (0.65 * a1 if step == 1 else 0.84)
        p_new = 0.50 + 0.34 * tilt
        p_old = 1.0 - p_new

        def _paint_alloc(d, m, s):
            src = (156, 392)
            dst_top = (420, 294)
            dst_bot = (420, 488)

            # Patient source node
            r_src = 32
            d.ellipse(
                (*m(src[0] - r_src, src[1] - r_src), *m(src[0] + r_src, src[1] + r_src)),
                fill=(*BLUE, int(36 * a0)),
                outline=(*BLUE, int(235 * a0)),
                width=max(2, int(2.6 * s)),
            )

            # Top arm (effective new drug) and bottom arm (weak control)
            w_top = 2.6 + 4.4 * tilt
            w_bot = max(1.6, 2.8 - 1.3 * tilt)
            col_top = MINT
            col_bot = CORAL

            # Smooth cubic paths
            for dst, col_rgb, bw, rate in (
                (dst_top, col_top, w_top, p_new),
                (dst_bot, col_bot, w_bot, p_old),
            ):
                pts = []
                for k in range(28):
                    u = k / 27.0
                    px = (1 - u) ** 3 * (src[0] + 34) + 3 * (1 - u) ** 2 * u * 276 + 3 * (1 - u) * u ** 2 * 308 + u ** 3 * (dst[0] - 46)
                    py = (1 - u) ** 3 * src[1] + 3 * (1 - u) ** 2 * u * src[1] + 3 * (1 - u) * u ** 2 * dst[1] + u ** 3 * dst[1]
                    pts.append(m(px, py))
                draw_glow_polyline_hi(d, pts, col_rgb, s, width=bw, alpha=int(230 * a0), glow=True)

                # Moving patient tokens along each branch proportional to allocation rate
                n_dots = 4 if rate >= 0.50 else (2 if rate >= 0.30 else 1)
                for j in range(n_dots):
                    ph = (t * 0.42 + j / max(1, n_dots)) % 1.0
                    px = (1 - ph) ** 3 * (src[0] + 34) + 3 * (1 - ph) ** 2 * ph * 276 + 3 * (1 - ph) * ph ** 2 * 308 + ph ** 3 * (dst[0] - 46)
                    py = (1 - ph) ** 3 * src[1] + 3 * (1 - ph) ** 2 * ph * src[1] + 3 * (1 - ph) * ph ** 2 * dst[1] + ph ** 3 * dst[1]
                    pr = 5.4
                    d.ellipse((*m(px - pr, py - pr), *m(px + pr, py + pr)), fill=(*col_rgb, int(250 * a0)))

            # Destination nodes
            for dst, col_rgb in ((dst_top, MINT), (dst_bot, CORAL)):
                rx, ry = 42, 34
                d.rounded_rectangle(
                    (*m(dst[0] - rx, dst[1] - ry), *m(dst[0] + rx, dst[1] + ry)),
                    radius=int(10 * s),
                    fill=(*col_rgb, int(30 * a0)),
                    outline=(*col_rgb, int(235 * a0)),
                    width=max(2, int(2.6 * s)),
                )

        aa_overlay(draw, (100, 232, 488, 558), _paint_alloc)

        label(draw, (156, 392), "患者", 18, color(WHITE, a0), role="sans_bold", anchor="mm")
        label(draw, (156, 444), "新入组队列", 15, color(MUTED, a0), role="sans", anchor="mt")

        label(draw, (420, 286), "新药 A", 19, color(MINT, a0), role="sans_bold", anchor="mm")
        label(draw, (420, 310), "疗效领先", 14, color(WHITE, a0), role="sans", anchor="mm")
        label(draw, (420, 480), "旧方案 B", 19, color(CORAL, a0), role="sans_bold", anchor="mm")
        label(draw, (420, 504), "疗效偏弱", 14, color(MUTED, a0), role="sans", anchor="mm")

        mode_tag = "传统 1 : 1 固定随机" if step == 0 else "汤普森自适应动态倾斜"
        label(draw, (286, 232), mode_tag, 18, color(CORAL if step == 0 else MINT, a0), role="sans_bold", anchor="mm")
        label(draw, (278, 286), f"{round(p_new * 100)}%", 21, color(MINT, a0), role="math_bold", anchor="mm")
        label(draw, (278, 498), f"{round(p_old * 100)}%", 21, color(CORAL, a0), role="math_bold", anchor="mm")

        # Right stage: historical arc
        rx = 532
        label(draw, (rx, 224), "临床伦理与数理统计的正面碰撞", 18, MUTED, role="sans")
        draw.line((rx, 254, 1148, 254), fill=FAINT, width=1)

        label(draw, (rx, 274), "传统 RCT 的困局", 20, color(CORAL, a0), role="sans_bold")
        label(draw, (rx, 306), "中期已显优劣，仍机械把一半危重患者分给较差方案", 18, color(WHITE, a0), role="sans")

        if step >= 1:
            draw.line((rx, 348, 1148, 348), fill=FAINT, width=1)
            label(draw, (rx, 366), "1933 · William R. Thompson (Biometrika, 10 页奇文)", 20, color(GOLD, a1), role="sans_bold")
            label(draw, (rx, 398), "按“哪种疗法是最佳方案”的后验概率，实时分配下一位患者：", 18, color(WHITE, a1), role="sans")
            formula(draw, (rx, 446), r"P(A_t = a) = P(\theta_a = \max_j \theta_j \mid \mathcal{D}_{t-1})", 22, color(MINT, a1), anchor="lm")

        if step >= 2:
            draw.line((rx, 488, 1148, 488), fill=FAINT, width=1)
            label(draw, (rx, 506), "沉睡近八十年的伏笔", 19, color(BLUE, a2), role="sans_bold")
            label(draw, (rx, 538), "1933 年没有计算机算多重积分；直到 2011 互联网与抗癌临床双双复活", 17, color(MUTED, a2), role="sans")
    else:
        # Step 3: Panoramic 100-Year Milestone Timeline (1933 -> 1952 -> 1985 -> 2002 -> 2011+)
        a3 = progress(elapsed, 0.65)
        y_line = 358
        milestones = [
            (156, "1933", "W. R. Thompson", "Biometrika", "贝叶斯自适应分配", GOLD),
            (388, "1952", "H. Robbins", "Bull. AMS", "多臂老虎机框架", BLUE),
            (620, "1985", "Lai & Robbins", "Adv. Appl. Math", "KL 对数遗憾下界", VIOLET),
            (852, "2002", "Auer 等", "Machine Learning", "UCB1 乐观算法", BLUE),
            (1084, "2011+", "Chapelle & I-SPY 2", "互联网 × 抗癌", "汤普森采样大复活", MINT),
        ]

        def _paint_tl(d, m, s):
            x_end = 156 + (1084 - 156) * a3
            d.line((*m(120, y_line), *m(x_end, y_line)), fill=(*GOLD, int(190 * a3)), width=max(2, int(2.8 * s)))
            for idx, (mx, _, _, _, _, col_rgb) in enumerate(milestones):
                loc = progress(max(0.0, elapsed - idx * 0.14), 0.45)
                if loc <= 0.02:
                    continue
                pulse = 1.0 + 0.14 * math.sin(t * 2.8 + idx)
                r_out = 18 * pulse * loc
                d.ellipse(
                    (*m(mx - r_out, y_line - r_out), *m(mx + r_out, y_line + r_out)),
                    fill=(*col_rgb, int(34 * loc)),
                    outline=(*col_rgb, int(245 * loc)),
                    width=max(2, int(2.6 * s)),
                )
                r_in = 7 * loc
                d.ellipse((*m(mx - r_in, y_line - r_in), *m(mx + r_in, y_line + r_in)), fill=(*col_rgb, int(255 * loc)))

        aa_overlay(draw, (96, 310, 1152, 412), _paint_tl)

        for idx, (mx, yr, author, venue, desc, col_rgb) in enumerate(milestones):
            loc = progress(max(0.0, elapsed - idx * 0.14), 0.45)
            if loc <= 0.04:
                continue
            label(draw, (mx, y_line - 64), yr, 28, color(col_rgb, loc), role="math_bold", anchor="mm")
            label(draw, (mx, y_line - 34), author, 18, color(WHITE, loc), role="sans_bold", anchor="mm")
            label(draw, (mx, y_line + 38), desc, 17, color(WHITE, loc), role="sans_bold", anchor="mm")
            label(draw, (mx, y_line + 64), venue, 14, color(MUTED, loc), role="sans", anchor="mm")

        # Balanced centered intellectual roots row at bottom (avoiding bottom-right mascot)
        a_root = progress(max(0.0, elapsed - 0.65), 0.50)
        if a_root > 0.05:
            paste_portrait(draw, "laplace", 296, 520, width=74, height=88, alpha=a_root * 0.9, ring_color=MINT)
            label(draw, (348, 502), "贝叶斯先驱：拉普拉斯", 15, color(MINT, a_root), role="sans_bold")
            label(draw, (348, 526), "Beta-二项共轭后验律", 14, color(MUTED, a_root), role="sans")

            paste_portrait(draw, "wald", 696, 520, width=74, height=88, alpha=a_root * 0.9, ring_color=GOLD)
            label(draw, (748, 502), "序贯先驱：亚伯拉罕 · 沃德", 15, color(GOLD, a_root), role="sans_bold")
            label(draw, (748, 526), "1945 序贯分析开启边看边决策", 14, color(MUTED, a_root), role="sans")


# ---------------------------------------------------------------------------
# Scene 2: explore_exploit (3-Arm Slot Machines + Cumulative Regret Identity)
# ---------------------------------------------------------------------------


def draw_explore_exploit(draw, step, elapsed, t):
    heading(draw, "多臂老虎机与累积遗憾")
    subheading(draw, "未知中奖率的三条手臂，如何量化“试错”与“错过”的代价？", "第一幕 · 核心矛盾")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.50) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.50) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left stage: Three minimal geometric bandit arms
    arm_xs = [166, 308, 450]
    arm_cy = 344
    arm_cols = [GOLD, BLUE, CORAL]
    arm_means = ["0.65", "0.45", "0.30"]
    arm_names = ["臂 1 (最优)", "臂 2", "臂 3"]

    def _paint_arms(d, m, s):
        for i, (ax, col_rgb) in enumerate(zip(arm_xs, arm_cols)):
            if step == 1:
                # Greedy stuck pulling suboptimal arm 2
                pull = max(0.0, math.sin(t * 4.2)) if i == 1 else 0.0
                glow = (i == 1)
            elif step == 2:
                # Fixed 1:1:1 round robin
                active = int(t * 2.2) % 3
                pull = max(0.0, math.sin(t * 6.9)) if i == active else 0.0
                glow = (i == active)
            else:
                pull = max(0.0, math.sin(t * 3.0 + i * 2.1)) * 0.65
                glow = (i == 0 and step == 3)
            draw_slot_arm_hi(d, ax, arm_cy, 96, 128, m, s, col_rgb, alpha=int(242 * a0), lever_pull=pull, glow=glow)

            # Gap bracket on step 3
            if step == 3 and i > 0 and a3 > 0.05:
                y_bar = 474 + (i - 1) * 34
                d.line((*m(arm_xs[0], y_bar), *m(ax, y_bar)), fill=(*CORAL, int(215 * a3)), width=max(2, int(2.2 * s)))
                d.ellipse((*m(arm_xs[0] - 4, y_bar - 4), *m(arm_xs[0] + 4, y_bar + 4)), fill=(*GOLD, int(240 * a3)))
                d.ellipse((*m(ax - 4, y_bar - 4), *m(ax + 4, y_bar + 4)), fill=(*CORAL, int(240 * a3)))

    aa_overlay(draw, (100, 250, 540, 540), _paint_arms)

    for i, (ax, col_rgb, mv, nm) in enumerate(zip(arm_xs, arm_cols, arm_means, arm_names)):
        label(draw, (ax, 258), nm, 16, color(col_rgb, a0), role="sans_bold", anchor="mm")
        disp = "?" if step == 0 else mv
        label(draw, (ax, 326), disp, 26, color(WHITE if step == 0 else col_rgb, a0), role="math_bold", anchor="mm")
        sub_txt = "黑布未知" if step == 0 else (f"Δ = {0.65 - float(mv):.2f}" if i > 0 else "μ* = 0.65")
        label(draw, (ax, 376), sub_txt, 14, color(MUTED if i > 0 else GOLD, a0), role="sans", anchor="mm")

    if step == 1:
        label(draw, (308, 444), "纯贪心：偶发运气差 → 永远锁死在臂 2！", 18, color(CORAL, a1), role="sans_bold", anchor="mm")
        label(draw, (308, 474), "只利用、不探索 → 遗憾随轮次线性爆炸 O(T)", 16, color(MUTED, a1), role="sans", anchor="mm")
    elif step == 2:
        label(draw, (308, 444), "固定 1:1:1 试验：永远 2/3 机会分给次优臂", 18, color(CORAL, a2), role="sans_bold", anchor="mm")
        label(draw, (308, 474), "只探索、不利用 → 遗憾同样线性爆炸 O(T)", 16, color(MUTED, a2), role="sans", anchor="mm")
    elif step == 3:
        formula(draw, (237, 462), r"\Delta_2 = 0.20", 16, color(CORAL, a3), anchor="mb")
        formula(draw, (368, 498), r"\Delta_3 = 0.35", 16, color(CORAL, a3), anchor="mb")

    # Right stage: exploration-exploitation dilemma & exact Regret identity
    rx = 576
    label(draw, (rx, 224), "探索 (Explore) 与利用 (Exploit) 的数学量化", 18, MUTED, role="sans")
    draw.line((rx, 254, 1164, 254), fill=FAINT, width=1)

    label(draw, (rx, 274), "① 纯贪心（只利用）", 19, color(CORAL if step == 1 else WHITE, a0), role="sans_bold")
    label(draw, (rx, 304), "前几轮一旦误判，永远错过真正冠军  →  R(T) ~ O(T)", 17, color(MUTED, a0), role="sans")

    if step >= 1:
        label(draw, (rx, 344), "② 固定均匀随机（传统 RCT）", 19, color(BLUE if step == 2 else WHITE, a1), role="sans_bold")
        label(draw, (rx, 374), "不停给差方案分配患者，从不倾斜  →  R(T) ~ O(T)", 17, color(MUTED, a1), role="sans")

    if step >= 3:
        draw.line((rx, 412, 1164, 412), fill=FAINT, width=1)
        label(draw, (rx, 428), "累积遗憾（Cumulative Regret）恒等分解", 19, color(GOLD, a3), role="sans_bold")
        formula(draw, (rx, 474), r"R(T) = T\mu^* - E[\sum_{t=1}^T X_t] = \sum_{a:\Delta_a>0} \Delta_a \cdot E[N_a(T)]", 22, color(WHITE, a3), anchor="lm")
        label(draw, (rx, 528), "目标：压低每条次优臂的期望错选次数！", 18, color(MINT, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: lai_robbins_limit (Bernoulli KL Distance & 1985 Lower Bound)
# ---------------------------------------------------------------------------


def draw_lai_robbins_limit(draw, step, elapsed, t):
    heading(draw, "信息论天花板：Lai–Robbins 下界")
    subheading(draw, "累积遗憾能不能压成常数 O(1)？KL 散度给出了冷酷的否定", "第二幕 · 理论极限")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.55)

    # Left stage: Bernoulli distribution comparison & KL divergence intuition
    box = (112, 244, 536, 488)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0.0"), (0.30, "0.30"), (0.45, "0.45"), (0.65, "0.65"), (1.0, "1.0")],
        y_ticks=[(0.0, "0"), (0.5, "采样分布"), (1.0, "高")],
        x_label="",
        y_label="似然密度",
    )

    x0, y0, x1, y1 = box
    xs = np.linspace(0.02, 0.98, 220)
    # Show finite-sample sampling densities around mu=0.30, 0.45, 0.65 (n=36)
    n_eff = 36.0
    curves = [
        (0.65, GOLD, "最优臂 μ* = 0.65"),
        (0.45, BLUE, "臂 2: 0.45 (KL = 0.083)"),
        (0.30, CORAL, "臂 3: 0.30 (KL = 0.253)"),
    ]

    def _paint_kl(d, m, s):
        # Shaded overlap between 0.45 and 0.65 on step 2
        if step >= 2 and a2 > 0.05:
            p_star = np.exp(-0.5 * ((xs - 0.65) / math.sqrt(0.65 * 0.35 / n_eff)) ** 2)
            p_mid = np.exp(-0.5 * ((xs - 0.45) / math.sqrt(0.45 * 0.55 / n_eff)) ** 2)
            ov = np.minimum(p_star, p_mid)
            poly = [m(x0 + (x1 - x0) * float(xv), y1) for xv in xs]
            poly_top = [m(x0 + (x1 - x0) * float(xv), y1 - (y1 - y0) * 0.84 * float(yv)) for xv, yv in zip(xs, ov)]
            d.polygon(poly_top + list(reversed(poly)), fill=(*VIOLET, int(92 * a2)))

        for mu_v, col_rgb, _ in curves:
            sd = math.sqrt(mu_v * (1.0 - mu_v) / n_eff)
            ys = np.exp(-0.5 * ((xs - mu_v) / sd) ** 2)
            pts = [m(x0 + (x1 - x0) * float(xv), y1 - (y1 - y0) * 0.84 * float(yv)) for xv, yv in zip(xs, ys)]
            draw_glow_polyline_hi(d, pts, col_rgb, s, width=2.8, alpha=int(240 * a0), glow=True)
            # Peak vertical dashed line
            px = x0 + (x1 - x0) * mu_v
            draw_dashed_line(d, m(px, y1), m(px, y0 + 26), (*col_rgb, int(130 * a0)), width=max(1, int(1.4 * s)), dash=int(7 * s), gap=int(6 * s))

        # Horizontal KL distance double-headed arrow between 0.45 and 0.65
        if step >= 2 and a2 > 0.05:
            y_arr = y0 + 52
            pa = m(x0 + (x1 - x0) * 0.45, y_arr)
            pb = m(x0 + (x1 - x0) * 0.65, y_arr)
            pulse_shift = 2.0 * math.sin(t * 3.0)
            d.line((pa[0], pa[1] + pulse_shift * s, pb[0], pb[1] + pulse_shift * s), fill=(*VIOLET, int(245 * a2)), width=max(2, int(2.6 * s)))

    aa_overlay(draw, (104, 236, 544, 496), _paint_kl)
    label(draw, (112, 542), "臂 2 重叠大 (KL=0.083)，远难辨于臂 3 (0.253)", 16, color(VIOLET if step >= 2 else MUTED, a0), role="sans_bold")

    # Right stage: 1985 Lai-Robbins theorem & intuitive proof sketch
    rx = 582
    label(draw, (rx, 224), "1985 · Tze Leung Lai & Herbert Robbins", 19, color(GOLD, a0), role="sans_bold")
    draw.line((rx, 254, 1158, 254), fill=FAINT, width=1)

    label(draw, (rx, 274), "对任意一致优良策略（对所有环境均有效）：", 18, color(WHITE, a0), role="sans")
    if step >= 1:
        formula(
            draw,
            (rx, 336),
            r"\lim_{T\to\infty} \frac{E[R(T)]}{\ln T} \ge \sum_{a:\Delta_a>0} \frac{\Delta_a}{D_{KL}(\nu_a || \nu^*)}",
            25,
            color(VIOLET, a1),
            anchor="lm",
        )
        label(draw, (rx, 392), "含义：没有任何算法能把累积遗憾压成 O(1) 常数！", 18, color(GOLD, a1), role="sans_bold")

    if step >= 2:
        draw.line((rx, 428, 1158, 428), fill=FAINT, width=1)
        label(draw, (rx, 444), "为什么必须至少试探 ln T / KL 次？（呼应 S2E04）", 18, color(BLUE, a2), role="sans_bold")
        formula(draw, (rx, 504), r"E[N_a(T)] \ge \frac{\ln T}{D_{KL}(\nu_a || \nu^*)}", 24, color(WHITE, a2), anchor="lm")
        label(draw, (rx, 558), "若抽样少于此数，算法无法排除次优臂其实是真冠军的可能。", 17, color(MUTED, a2), role="sans")


# ---------------------------------------------------------------------------
# Scene 4: ucb_derivation (Hoeffding -> UCB1 Formula + Optimistic Roofs)
# ---------------------------------------------------------------------------


def draw_ucb_derivation(draw, step, elapsed, t):
    heading(draw, "面对不确定保持乐观：UCB1 推导")
    subheading(draw, "从第一季的 Hoeffding 不等式出发，零跳步推出 2002 Auer UCB1 算法", "第二幕 · 数学高潮 ①")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left stage: 3-step zero-skip Hoeffding -> UCB1 derivation
    lx = 86
    label(draw, (lx, 222), "第一步 · Hoeffding 集中不等式（奖励 ∈ [0, 1]）", 18, color(GOLD if step == 1 else WHITE, max(a0, a1)), role="sans_bold")
    if step >= 1:
        formula(draw, (lx + 10, 270), r"P(\mu_a - \hat{\mu}_a \ge \varepsilon) \le e^{-2 N_a \varepsilon^2}", 26, color(WHITE, a1), anchor="lm")

    if step >= 2:
        draw.line((lx, 314, 626, 314), fill=FAINT, width=1)
        label(draw, (lx, 326), "第二步 · 令翻车概率按 t 的 -4 次方衰减，反解半径", 18, color(BLUE, a2), role="sans_bold")
        formula(draw, (lx + 10, 392), r"e^{-2 N_a \varepsilon^2} = t^{-4}  \Rightarrow  \varepsilon = \sqrt{\frac{2\ln t}{N_a(t)}}", 24, color(BLUE, a2), anchor="lm")

        draw.line((lx, 442, 626, 442), fill=FAINT, width=1)
        label(draw, (lx, 454), "第三步 · UCB1 乐观打分（每轮选最高屋顶）", 18, color(GOLD, a2), role="sans_bold")
        formula(draw, (lx + 10, 518), r"UCB_a(t) = \hat{\mu}_a(t) + \sqrt{\frac{2\ln t}{N_a(t)}}", 27, color(GOLD, a2), anchor="lm")

    if step >= 3:
        label(draw, (lx + 150, 568), "利用 (均值高)", 16, color(MINT, a3), role="sans_bold", anchor="mm")
        label(draw, (lx + 340, 568), "探索 (样本少 → 屋顶高)", 16, color(BLUE, a3), role="sans_bold", anchor="mm")

    # Right stage: Live 3-arm Optimistic Confidence Roof visualization
    box = (684, 268, 1146, 516)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.18, "臂 1 (n=40)"), (0.50, "臂 2 (n=5)"), (0.82, "臂 3 (n=18)")],
        y_ticks=[(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")],
        y_label="高度",
    )
    x0, y0, x1, y1 = box
    # Arm stats at t=63: arm 1 has high mean (0.65) & large n=40 -> tight CI;
    # arm 2 has medium mean (0.48) & tiny n=5 -> huge bonus, temporarily topping UCB!
    # arm 3 has low mean (0.31) & medium n=18 -> low roof.
    arms_vis = [
        (0.18, 0.64, 0.45, 0.17, GOLD, "0.81"),
        (0.50, 0.48, 0.48, 0.46, BLUE, "0.94"),
        (0.82, 0.31, 0.31, 0.25, CORAL, "0.56"),
    ]
    bonus_reveal = 0.0 if step < 2 else (a2 if step == 2 else 1.0)

    def _paint_ucb_bars(d, m, s):
        w_bar = 44
        for idx, (rx_r, mu_hat, _, rad, col_rgb, _) in enumerate(arms_vis):
            cx = x0 + (x1 - x0) * rx_r
            y_mean = y1 - (y1 - y0) * mu_hat
            # Mean bar
            d.rounded_rectangle(
                (*m(cx - w_bar / 2, y_mean), *m(cx + w_bar / 2, y1)),
                radius=int(5 * s),
                fill=(*col_rgb, int(55 * a0)),
                outline=(*col_rgb, int(235 * a0)),
                width=max(2, int(2.2 * s)),
            )
            # Optimistic bonus cap (upper confidence roof)
            if bonus_reveal > 0.02:
                breathe = 1.0 + (0.04 * math.sin(t * 3.6) if (idx == 1 and step >= 3) else 0.0)
                eff_rad = rad * bonus_reveal * breathe
                y_top = y1 - (y1 - y0) * min(0.98, mu_hat + eff_rad)
                # Glowing vertical CI stem + roof bar
                d.line((*m(cx, y_mean), *m(cx, y_top)), fill=(*BLUE, int(230 * bonus_reveal)), width=max(2, int(3.0 * s)))
                roof_col = GOLD if (idx == 1 and step >= 3) else BLUE
                d.line((*m(cx - 28, y_top), *m(cx + 28, y_top)), fill=(*roof_col, int(255 * bonus_reveal)), width=max(3, int(4.0 * s)))
                # Subtle bonus shaded band
                d.rectangle(
                    (*m(cx - w_bar / 2 + 4, y_top), *m(cx + w_bar / 2 - 4, y_mean)),
                    fill=(*roof_col, int(38 * bonus_reveal)),
                )

    aa_overlay(draw, (676, 258, 1154, 524), _paint_ucb_bars)

    if step >= 2:
        for idx, (rx_r, mu_hat, _, rad, col_rgb, top_txt) in enumerate(arms_vis):
            cx = x0 + (x1 - x0) * rx_r
            y_top = y1 - (y1 - y0) * min(0.98, mu_hat + rad * bonus_reveal)
            c_lbl = GOLD if (idx == 1 and step >= 3) else BLUE
            label(draw, (cx, y_top - 10), top_txt, 17, color(c_lbl, bonus_reveal), role="math_bold", anchor="mb")
        if step >= 3:
            label(draw, (915, 224), "臂 2 样本最少 → 乐观屋顶最高 → 自动触发探索！", 16, color(GOLD, a3), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: ucb_regret_proof (3-Line Finite-Time Logarithmic Proof + Lockout Plot)
# ---------------------------------------------------------------------------


def draw_ucb_regret_proof(draw, step, elapsed, t):
    heading(draw, "三行绝杀：UCB1 对数遗憾证明")
    subheading(draw, "为什么次优臂被拉动次数绝不会超过 8 ln T / Δ²？", "第二幕 · 数学高潮 ②")

    a0 = progress(elapsed, 0.45) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left stage: Zero-skip 3-line proof chain
    lx = 86
    label(draw, (lx, 220), "假设第 t 轮错选次优臂 a，且两边置信区间未失守：", 18, color(WHITE, a0), role="sans_bold")

    if step >= 1:
        label(draw, (lx, 256), "① 乐观夹逼链条（令半径 r = √(2 ln t / N)）：", 17, color(BLUE, a1), role="sans_bold")
        formula(draw, (lx + 6, 304), r"\mu_a + 2 r_a \ge \hat{\mu}_a + r_a \ge \hat{\mu}^* + r^* \ge \mu^*", 22, color(WHITE, a1), anchor="lm")

    if step >= 2:
        draw.line((lx, 344, 650, 344), fill=FAINT, width=1)
        label(draw, (lx, 360), "② 移项得次优差距 Δ，两边平方立得锁定门槛：", 17, color(GOLD, a2), role="sans_bold")
        formula(draw, (lx + 6, 416), r"2\sqrt{\frac{2\ln T}{N_a}} \ge \Delta_a  \Rightarrow  N_a(T) \le \frac{8\ln T}{\Delta_a^2}", 24, color(GOLD, a2), anchor="lm")

    if step >= 3:
        draw.line((lx, 466, 650, 466), fill=FAINT, width=1)
        label(draw, (lx, 480), "③ 加上越界失败概率求和（巴塞尔级数 π²/3）：", 17, color(MINT, a3), role="sans_bold")
        formula(draw, (lx + 6, 540), r"E[R(T)] \le \sum_{a:\Delta_a>0}\left(\frac{8\ln T}{\Delta_a} + \left(1 + \frac{\pi^2}{3}\right)\Delta_a\right)", 21, color(MINT, a3), anchor="lm")

    # Right stage: Geometric Lockout Curve — 2 * sqrt(2 ln T / N_a) dropping below Delta_a!
    box = (712, 246, 1146, 492)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.50, "锁定点 N*"), (1.0, "拉动次数 N")],
        y_ticks=[(0.0, "0"), (0.35, "Δ"), (1.0, "宽")],
        y_label="2 倍置信半径",
    )
    x0, y0, x1, y1 = box

    # Visual normalized curve: y(u) = 0.247 / sqrt(u) so at u = 0.50, y = 0.35 = Delta_a
    us = np.linspace(0.06, 0.98, 180)
    ys = np.minimum(0.98, 0.2475 / np.sqrt(us))
    lock_u = 0.50
    y_delta = y1 - (y1 - y0) * 0.35
    x_lock = x0 + (x1 - x0) * lock_u

    # Animated moving tracer along the curve in step >= 2
    u_trace = 0.16 + 0.34 * progress(elapsed, 1.3) if step == 2 else (0.50 if step >= 3 else 0.16 + 0.10 * math.sin(t * 2.0))
    u_trace = max(0.08, min(0.95, u_trace))
    y_trace_val = min(0.96, 0.2475 / math.sqrt(u_trace))

    def _paint_lock(d, m, s):
        # Sealed forbidden region to the right of N*
        if step >= 2:
            d.rectangle(
                (*m(x_lock, y_delta), *m(x1, y1)),
                fill=(*MINT, int(28 * a2)),
            )
            draw_dashed_line(d, m(x_lock, y0 + 8), m(x_lock, y1), (*GOLD, int(195 * a2)), width=max(2, int(2.0 * s)), dash=int(7 * s), gap=int(6 * s))

        # Horizontal red threshold line Delta_a
        draw_dashed_line(d, m(x0, y_delta), m(x1, y_delta), (*CORAL, int(235 * a0)), width=max(2, int(2.4 * s)), dash=int(9 * s), gap=int(6 * s))

        # Hyperbolic confidence radius curve
        pts = [m(x0 + (x1 - x0) * float(u), y1 - (y1 - y0) * float(v)) for u, v in zip(us, ys)]
        draw_glow_polyline_hi(d, pts, BLUE, s, width=3.0, alpha=int(245 * a0), glow=True)

        # Tracer dot
        tx = x0 + (x1 - x0) * u_trace
        ty = y1 - (y1 - y0) * y_trace_val
        r_dot = 6.5 + 1.5 * math.sin(t * 4.0)
        d.ellipse((*m(tx - r_dot, ty - r_dot), *m(tx + r_dot, ty + r_dot)), fill=(*GOLD, 255))

    aa_overlay(draw, (706, 238, 1154, 498), _paint_lock)

    label(draw, (1140, y_delta - 14), "次优差距 Δ", 16, color(CORAL, a0), role="sans_bold", anchor="rb")
    if step >= 2:
        label(draw, (x_lock + 12, y1 - 28), "跌破红线 → 彻底封印", 16, color(MINT, a2), role="sans_bold", anchor="lb")
        label(draw, (x_lock, y0 + 6), "8 ln T / Δ²", 16, color(GOLD, a2), role="math_bold", anchor="mb")


# ---------------------------------------------------------------------------
# Scene 6: thompson_sampling (Beta Conjugate Update + 4-Stage Posterior Dance)
# ---------------------------------------------------------------------------


def draw_thompson_sampling(draw, step, elapsed, t):
    heading(draw, "汤普森采样：Beta 后验的优雅之舞")
    subheading(draw, "1933 年的贝叶斯神来之笔：无需算积分，两行代码自然兼顾探索与利用", "第二幕 · 数学高潮 ③")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left stage: Beta-Binomial conjugate rule & 2-step sampling algorithm
    lx = 86
    beta_cmap = {"θ": MINT, "S": MINT, "F": CORAL, "A": GOLD, "D": VIOLET}
    label(draw, (lx, 222), "贝叶斯共轭更新（呼应 S2E03）", 18, color(GOLD, a0), role="sans_bold")
    if step >= 1:
        formula(draw, (lx + 6, 270), r"\theta_a \mid \mathcal{D} \sim \text{Beta}(1 + S_a,\; 1 + F_a)", 24, color(MINT, a1), anchor="lm", color_map=beta_cmap)
        label(draw, (lx + 6, 306), "先验 Beta(1, 1) 均匀分布；赢一次 α+1，输一次 β+1", 16, color(MUTED, a1), role="sans")

    if step >= 2:
        draw.line((lx, 344, 608, 344), fill=FAINT, width=1)
        label(draw, (lx, 362), "每轮只需极简两步（零积分！）：", 18, color(BLUE, a2), role="sans_bold")
        formula(draw, (lx + 6, 408), r"1.\; s_a \sim \text{Beta}(1+S_a,\; 1+F_a)", 22, color(WHITE, a2), anchor="lm", color_map=beta_cmap)
        formula(draw, (lx + 6, 452), r"2.\; A_t = \arg\max_a s_a", 23, color(GOLD, a2), anchor="lm")
        label(draw, (lx + 6, 496), "精确等价于：选中臂 a 的概率 = 臂 a 最优的后验概率", 16, color(MINT, a2), role="sans_bold")

    if step >= 3:
        draw.line((lx, 526, 608, 526), fill=FAINT, width=1)
        label(draw, (lx, 542), "2012–2013 Agrawal-Goyal 等严格证明：达 Lai–Robbins 渐近最优！", 15, color(VIOLET, a3), role="sans_bold")

    # Right stage: Real simulated Beta posterior evolution from sim_data.json (t = 0 -> 15 -> 60 -> 200)
    snaps = sim_data()["beta_trajectory"]
    keys = ["0", "15", "60", "200"]
    cur_key = keys[min(step, 3)]
    prev_key = keys[max(0, min(step, 3) - 1)]
    blend = progress(elapsed, 0.85) if step > 0 else 1.0

    cur_arms = snaps[cur_key]
    prev_arms = snaps[prev_key]

    box = (656, 246, 1074, 494)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0.0"), (0.30, "0.30"), (0.45, "0.45"), (0.65, "0.65"), (1.0, "1.0")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        x_label="",
        y_label="Beta 后验分布",
    )
    x0, y0, x1, y1 = box
    xs = np.linspace(0.01, 0.99, 220)
    arm_cols = [MINT, BLUE, CORAL]

    # Interpolate PDFs smoothly between checkpoints
    pdfs = []
    for i in range(3):
        p_cur = beta_pdf_grid(cur_arms[i]["alpha"], cur_arms[i]["beta"], xs)
        p_prv = beta_pdf_grid(prev_arms[i]["alpha"], prev_arms[i]["beta"], xs)
        pdf = (1.0 - blend) * p_prv + blend * p_cur
        pdfs.append(pdf)
    ymax = max(2.2, max(float(np.max(p)) for p in pdfs) * 1.12)

    # Animated random sample pins dancing smoothly under each Beta curve
    sample_xs = []
    for i in range(3):
        al = (1.0 - blend) * prev_arms[i]["alpha"] + blend * cur_arms[i]["alpha"]
        be = (1.0 - blend) * prev_arms[i]["beta"] + blend * cur_arms[i]["beta"]
        mean_v = al / (al + be)
        sd_v = math.sqrt((al * be) / ((al + be) ** 2 * (al + be + 1.0)))
        osc = math.sin(t * 2.5 + i * 2.3) * 0.85 * sd_v
        sample_xs.append(max(0.05, min(0.95, mean_v + osc)))
    win_idx = int(np.argmax(sample_xs))

    def _paint_betas(d, m, s):
        for i in (2, 1, 0):
            col_rgb = arm_cols[i]
            pts = [m(x0 + (x1 - x0) * float(xv), y1 - (y1 - y0) * float(yv / ymax)) for xv, yv in zip(xs, pdfs[i])]
            # Translucent area fill
            poly = pts + [m(x1, y1), m(x0, y1)]
            d.polygon(poly, fill=(*col_rgb, int(36 if i == 0 else 22)))
            draw_glow_polyline_hi(d, pts, col_rgb, s, width=3.0 if i == 0 else 2.4, alpha=245, glow=(i == 0))

            # Animated posterior draw pin on step >= 2
            if step >= 2:
                sx = x0 + (x1 - x0) * sample_xs[i]
                is_win = (i == win_idx)
                draw_dashed_line(d, m(sx, y1), m(sx, y0 + 20), (*col_rgb, 230 if is_win else 115), width=max(2, int((2.4 if is_win else 1.4) * s)), dash=int(6 * s), gap=int(5 * s))
                r_p = 6.5 if is_win else 4.5
                d.ellipse((*m(sx - r_p, y1 - r_p), *m(sx + r_p, y1 + r_p)), fill=(*col_rgb, 255))

    aa_overlay(draw, (654, 240, 1154, 502), _paint_betas)

    # Top-right checkpoint badge (well above mascot)
    n0_200 = snaps["200"][0]["n"]
    n0_60 = snaps["60"][0]["n"]
    stage_title = {
        "0": "t = 0（初始均匀先验）",
        "15": "t = 15（探索期：三峰宽阔重叠）",
        "60": f"t = 60（臂 1 展露优势：n={n0_60}）",
        "200": f"t = 200（收敛：臂 1 抽中 {n0_200} 次！）",
    }[cur_key]
    label(draw, (1120, 224), stage_title, 17, color(GOLD, 1.0), role="sans_bold", anchor="rt")

    # Compact legend under x-axis left of mascot
    n0, n1, n2 = cur_arms[0]["n"], cur_arms[1]["n"], cur_arms[2]["n"]
    label(draw, (652, 544), f"臂1 (0.65): n={n0}", 15, MINT, role="sans_bold")
    label(draw, (796, 544), f"臂2 (0.45): n={n1}", 15, BLUE, role="sans_bold")
    label(draw, (932, 544), f"臂3 (0.30): n={n2}", 15, CORAL, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: bandit_arena_sim (5,000-Round 5-Algorithm Arena from sim_data.json)
# ---------------------------------------------------------------------------


def draw_bandit_arena_sim(draw, step, elapsed, t):
    heading(draw, "五千轮竞技场：五大策略实测")
    subheading(draw, "150 场独立重复 · 三臂真实有效率 65% / 45% / 30% · 累积遗憾同台对决", "第二幕 · 仿真验证")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.70) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.70)

    arena = sim_data()["arena"]
    curves = arena["curves"]
    summ = arena["summary"]
    ts_grid = np.array(curves["t"], dtype=np.float64)

    # Left stage: Cumulative Regret Plot (linear scale capped neatly with smooth reveal, using sqrt-like or clean 0..220 zoom + fixed-RCT callout arrow!)
    # Better yet: use log1p(R) vertical axis? No, linear y-axis 0..200 with Fixed RCT shooting straight off the top roof (annotated "固定 1:1:1 → 916.5") makes linear vs logarithmic contrast VISCERAL and crystal-clear!
    box = (116, 244, 654, 510)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0"), (0.2, "1000"), (0.4, "2000"), (0.6, "3000"), (0.8, "4000"), (1.0, "5000")],
        y_ticks=[(0.0, "0"), (0.25, "45"), (0.5, "90"), (0.75, "135"), (1.0, "180+")],
        x_label="轮次 t",
        y_label="平均累积遗憾 R(t)",
    )
    x0, y0, x1, y1 = box
    ymax = 180.0

    def _pts_for(key, frac=1.0):
        vals = np.array(curves[key], dtype=np.float64)
        n_show = max(2, int(round(len(vals) * frac)))
        pts = []
        for xv, yv in zip(ts_grid[:n_show], vals[:n_show]):
            if yv > ymax * 1.04:
                # Clip at top edge cleanly
                pts.append((x0 + (x1 - x0) * float(xv / 5000.0), y0))
                break
            pts.append((x0 + (x1 - x0) * float(xv / 5000.0), y1 - (y1 - y0) * float(yv / ymax)))
        return pts

    def _paint_arena(d, m, s):
        # Step 0+: Fixed RCT shoots straight through ceiling at t~1100
        f_pts = [m(*p) for p in _pts_for("fixed_rct_regret", a0 if step == 0 else 1.0)]
        draw_glow_polyline_hi(d, f_pts, CORAL, s, width=2.8, alpha=225, glow=False)

        if step >= 1:
            g_pts = [m(*p) for p in _pts_for("greedy_regret", a1)]
            e_pts = [m(*p) for p in _pts_for("eps_greedy_regret", a1)]
            u_pts = [m(*p) for p in _pts_for("ucb1_regret", a1)]
            draw_glow_polyline_hi(d, g_pts, (220, 145, 110), s, width=2.2, alpha=205, glow=False)
            draw_glow_polyline_hi(d, e_pts, GOLD, s, width=2.5, alpha=230, glow=False)
            draw_glow_polyline_hi(d, u_pts, BLUE, s, width=3.0, alpha=250, glow=True)

        if step >= 2:
            # Lai-Robbins asymptotic reference dashed line
            lr_pts = [m(*p) for p in _pts_for("lai_robbins", a2)]
            for k in range(0, len(lr_pts) - 1, 2):
                d.line((*lr_pts[k], *lr_pts[k + 1]), fill=(*VIOLET, int(170 * a2)), width=max(1, int(1.8 * s)))
            # Thompson Sampling hugging the floor!
            ts_pts = [m(*p) for p in _pts_for("thompson_regret", a2)]
            draw_glow_polyline_hi(d, ts_pts, MINT, s, width=3.6, alpha=255, glow=True)
            # Pulsing highlight dot at final TS point
            if ts_pts:
                fx, fy = ts_pts[-1]
                rr = (6.0 + 1.8 * math.sin(t * 4.5)) * s
                d.ellipse((fx - rr, fy - rr, fx + rr, fy + rr), fill=(*MINT, 255))

    aa_overlay(draw, (110, 236, 662, 512), _paint_arena)

    # Curve inline callouts (cleanly separated from every polyline)
    label(draw, (236, 252), "固定 1:1:1 ↑ 916.5", 15, color(CORAL, a0), role="sans_bold", anchor="lt")
    if step >= 1:
        label(draw, (644, 246), "纯贪心 170.4", 15, color((220, 145, 110), a1), role="sans_bold", anchor="rm")
        label(draw, (644, 344), "ε-贪心 100.9", 15, color(GOLD, a1), role="sans_bold", anchor="rm")
        label(draw, (644, 406), "UCB1  85.6", 16, color(BLUE, a1), role="sans_bold", anchor="rm")
    if step >= 2:
        label(draw, (644, 444), "Lai–Robbins 渐近线", 14, color(VIOLET, a2), role="sans", anchor="rm")
        label(draw, (620, 498), "汤普森采样 17.5", 15, color(MINT, a2), role="sans_bold", anchor="rm")

    # Right stage: Clean horizontal scoreboard comparing Final Regret & Best-Arm Allocation %
    rx = 708
    label(draw, (rx, 224), "T = 5,000 轮终局榜单", 19, WHITE, role="sans_bold")
    label(draw, (1146, 226), "最优臂占比", 16, MUTED, role="sans", anchor="rt")
    draw.line((rx, 254, 1148, 254), fill=FAINT, width=1)

    rows = [
        ("固定 1:1:1", summ["fixed_rct"]["final_regret"], summ["fixed_rct"]["final_best_pct"], CORAL, step >= 0, a0),
        ("纯贪心", summ["greedy"]["final_regret"], summ["greedy"]["final_best_pct"], (220, 145, 110), step >= 1, a1),
        ("ε-贪心 (0.1)", summ["eps_greedy"]["final_regret"], summ["eps_greedy"]["final_best_pct"], GOLD, step >= 1, a1),
        ("UCB1 乐观界", summ["ucb1"]["final_regret"], summ["ucb1"]["final_best_pct"], BLUE, step >= 1, a1),
        ("汤普森采样", summ["thompson"]["final_regret"], summ["thompson"]["final_best_pct"], MINT, step >= 2, a2),
    ]

    def _paint_bars(d, m, s):
        for idx, (_, _, pct, col_rgb, show, al) in enumerate(rows):
            if not show or al <= 0.02:
                continue
            ry = 278 + idx * 52
            bar_x0, bar_x1 = rx + 186, 1068
            bar_w = (bar_x1 - bar_x0) * (pct / 100.0) * al
            d.rounded_rectangle((*m(bar_x0, ry + 4), *m(bar_x1, ry + 22)), radius=int(4 * s), fill=(26, 36, 54, int(180 * al)))
            d.rounded_rectangle((*m(bar_x0, ry + 4), *m(bar_x0 + max(4, bar_w), ry + 22)), radius=int(4 * s), fill=(*col_rgb, int(235 * al)))

    aa_overlay(draw, (700, 266, 1152, 542), _paint_bars)

    for idx, (nm, reg, pct, col_rgb, show, al) in enumerate(rows):
        if not show or al <= 0.04:
            continue
        ry = 278 + idx * 52
        label(draw, (rx, ry + 13), nm, 17, color(col_rgb, al), role="sans_bold", anchor="lm")
        label(draw, (rx + 174, ry + 13), f"R={reg:.1f}", 15, color(MUTED, al), role="math", anchor="rm")
        label(draw, (1146, ry + 13), f"{pct:.1f}%", 17, color(WHITE if idx < 4 else MINT, al), role="math_bold", anchor="rm")
