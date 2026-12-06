"""Act 1 & Act 2 animated scenes for S3E05 (Bootstrap Paradox through Permutation vs Bootstrap & Limits)."""

import math

import numpy as np

from .sim_check import (
    darwin_permutation_exact,
    ecdf_plug_in_demo,
    skewed_median_bootstrap,
    uniform_max_failure,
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
    draw_arrow_hi,
    draw_axis,
    draw_bootstrap_loop_hi,
    draw_dashed_line,
    draw_histogram_hi,
    draw_phylo_emblem_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: bootstrap_paradox (1 Sample -> Bootstrap Loop -> 3-Node Timeline)
# ---------------------------------------------------------------------------


def draw_bootstrap_paradox(draw, step, elapsed, t):
    heading(draw, "拔靴带自举与百年重抽样")
    subheading(draw, "没有解析方差公式时，如何用一份数据自己给自己估误差？", "第一幕 · 历史谜题")

    if step <= 2:
        a0 = progress(elapsed, 0.60) if step == 0 else 1.0
        show_resamples = step >= 2

        def _paint_loop(d, m, s):
            draw_bootstrap_loop_hi(
                d,
                286,
                384,
                148,
                m,
                s,
                alpha=int(248 * a0),
                loop_phase=t,
                show_resamples=show_resamples,
            )

        aa_overlay(draw, (112, 212, 462, 556), _paint_loop)
        if not show_resamples:
            label(draw, (286, 562), "手头仅有 1 份原始样本 x1, ..., xn", 16, color(MUTED, a0), role="sans", anchor="mt")
        else:
            a2_lbl = progress(elapsed, 0.50)
            label(draw, (286, 562), "有放回反复重抽自己：1 份数据生出 B 个副本", 16, color(GOLD, a2_lbl), role="sans_bold", anchor="mt")

        rx = 524
        label(draw, (rx, 224), "经典均值有现成公式，但现实世界远更复杂", 19, color(WHITE, a0), role="sans_bold")
        draw.line((rx, 256, 1136, 256), fill=FAINT, width=1)

        label(draw, (rx, 276), "样本均值", 18, color(BLUE, a0), role="sans_bold")
        formula(draw, (rx + 124, 286), r"SE(\bar{X}) = \frac{\sigma}{\sqrt{n}}", 23, color(WHITE, a0))
        label(draw, (rx + 368, 276), "有简洁闭合公式", 17, color(MUTED, a0), role="sans")

        if step >= 1:
            a1 = progress(elapsed, 0.55) if step == 1 else 1.0
            draw.line((rx, 330, 1136, 330), fill=FAINT, width=1)
            label(draw, (rx, 348), "复杂统计量", 18, color(CORAL, a1), role="sans_bold")
            label(draw, (rx + 150, 348), "偏态中位数 · F1 · ROC-AUC · 进化树分支", 19, color(WHITE, a1), role="sans_bold")
            label(draw, (rx + 150, 382), "解析标准误极难推导，甚至根本不存在闭合解！", 17, color(CORAL, a1), role="sans")

        if step >= 2:
            a2 = progress(elapsed, 0.55)
            draw.line((rx, 432, 1136, 432), fill=FAINT, width=1)
            label(draw, (rx, 450), "1979 Bradley Efron · Bootstrap（自助法）", 21, color(GOLD, a2), role="sans_bold")
            label(draw, (rx, 484), "借用男爵“扯着靴带把自己拔出泥潭”的寓言：", 17, color(MUTED, a2), role="sans")
            label(draw, (rx, 514), "用计算机重抽样算力，替代繁琐的解析公式推导！", 18, color(MINT, a2), role="sans_bold")
    else:
        line_y = 468
        xs = [258, 610, 960]
        draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

        p1 = progress(elapsed, 0.65)
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=CORAL, width=3)
        p2 = progress(max(0.0, elapsed - 0.32), 0.65)
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=GOLD, width=3)

        # Node 1: 1935 Ronald Fisher
        a0 = progress(elapsed, 0.55)
        paste_portrait(draw, "fisher", xs[0], 314, width=172, height=202, alpha=a0, ring_color=CORAL, ring_alpha=185)

        def _dot0(d, m, s):
            d.ellipse((*m(xs[0] - 7, line_y - 7), *m(xs[0] + 7, line_y + 7)), fill=(*CORAL, int(255 * a0)))

        aa_overlay(draw, (xs[0] - 12, line_y - 12, xs[0] + 12, line_y + 12), _dot0)
        label(draw, (xs[0], 492), "1935", 22, color(CORAL, a0), role="math_bold", anchor="mt")
        label(draw, (xs[0], 522), "罗纳德 · 费雪", 21, color(WHITE, a0), role="sans_bold", anchor="mt")
        label(draw, (xs[0], 550), "达尔文玉米与精确置换检验", 15, color(MUTED, a0), role="sans", anchor="mt")

        # Node 2: 1979 Bradley Efron
        a1 = progress(max(0.0, elapsed - 0.22), 0.55)
        paste_portrait(draw, "efron", xs[1], 314, width=172, height=202, alpha=a1, ring_color=GOLD, ring_alpha=185)

        def _dot1(d, m, s):
            d.ellipse((*m(xs[1] - 7, line_y - 7), *m(xs[1] + 7, line_y + 7)), fill=(*GOLD, int(255 * a1)))

        aa_overlay(draw, (xs[1] - 12, line_y - 12, xs[1] + 12, line_y + 12), _dot1)
        label(draw, (xs[1], 492), "1979", 22, color(GOLD, a1), role="math_bold", anchor="mt")
        label(draw, (xs[1], 522), "布拉德利 · 埃弗隆", 21, color(WHITE, a1), role="sans_bold", anchor="mt")
        label(draw, (xs[1], 550), "Bootstrap 经验分布重抽样", 15, color(MUTED, a1), role="sans", anchor="mt")

        # Node 3: 1985 Joseph Felsenstein (phylogeny emblem)
        a2 = progress(max(0.0, elapsed - 0.48), 0.55)

        def _node2(d, m, s):
            draw_phylo_emblem_hi(d, xs[2], 314, 172, 202, m, s, alpha=int(248 * a2))
            d.ellipse((*m(xs[2] - 7, line_y - 7), *m(xs[2] + 7, line_y + 7)), fill=(*MINT, int(255 * a2)))

        aa_overlay(draw, (xs[2] - 96, 204, xs[2] + 96, 484), _node2)
        label(draw, (xs[2], 492), "1985", 22, color(MINT, a2), role="math_bold", anchor="mt")
        label(draw, (xs[2], 522), "约瑟夫 · 费尔森斯坦", 21, color(WHITE, a2), role="sans_bold", anchor="mt")
        label(draw, (xs[2], 550), "进化树分支 Bootstrap 支持率", 15, color(MUTED, a2), role="sans", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 2: fisher_darwin_perm (Darwin 1876 15 Corn Pairs + Exact 2^15 Null)
# ---------------------------------------------------------------------------


def draw_fisher_darwin_perm(draw, step, elapsed, t):
    heading(draw, "1935 费雪置换检验：达尔文 15 对玉米")
    subheading(draw, "左：达尔文 15 对杂交减自交株高差（1/8 英寸） ｜ 右：全部 2^15 = 32,768 种符号翻转精确零分布", "第一幕 · 精确置换")

    dar = darwin_permutation_exact()
    diffs = dar["diffs"]

    # Left: horizontal bidirectional bar plot of 15 differences
    lx0, ly0, lx1, ly1 = 122, 232, 532, 548
    x_zero = lx0 + (lx1 - lx0) * (75.0 / 155.0)  # range [-75, +80]
    draw.line((lx0, ly1, lx1, ly1), fill=FAINT, width=2)
    draw.line((x_zero, ly0, x_zero, ly1), fill=MUTED, width=2)
    for val, txt in ((-60, "-60"), (-30, "-30"), (0, "0"), (30, "+30"), (60, "+60")):
        px = lx0 + (lx1 - lx0) * ((val + 75.0) / 155.0)
        draw.line((px, ly1, px, ly1 + 6), fill=FAINT, width=2)
        label(draw, (px, ly1 + 22), txt, 14, MUTED, role="sans", anchor="ms")
    label(draw, (lx0, ly0 - 12), "15 对玉米株高差（杂交 - 自交）", 16, MUTED, role="sans", anchor="lb")

    rev_bar = progress(elapsed, 0.70) if step == 0 else 1.0
    # Animate sign flipping slightly in step 1 to visualize exchangeability
    flip_phase = int(t * 2.4) % 3 if step == 1 else -1

    def _paint_bars(d, m, s):
        row_h = (ly1 - ly0 - 14) / 15.0
        for idx, val in enumerate(diffs):
            cy = ly0 + 10 + idx * row_h + row_h * 0.45
            v_show = val
            if step == 1 and ((idx + flip_phase) % 2 == 1):
                v_show = -val
            px_end = lx0 + (lx1 - lx0) * ((v_show * rev_bar + 75.0) / 155.0)
            col = BLUE if v_show >= 0 else CORAL
            a_bar = 210 if step != 1 else 185
            bx0, bx1 = min(x_zero, px_end), max(x_zero, px_end)
            d.rectangle((*m(bx0, cy - 5.2), *m(bx1, cy + 5.2)), fill=(*col, a_bar))

    aa_overlay(draw, (lx0 - 6, ly0 - 4, lx1 + 6, ly1 + 4), _paint_bars)

    label(draw, (lx0, 580), "13 正 2 负（-67, -48）· 实测均差 +20.93", 15, GOLD, role="sans_bold")

    # Right: exact 2^15 = 32,768 permutation histogram
    rx0, ry0, rx1, ry1 = 612, 232, 1054, 422
    draw_axis(
        draw,
        (rx0, ry0, rx1, ry1),
        x_ticks=[(0.0, "-40"), (0.25, "-20"), (0.5, "0"), (0.75, "+20"), (1.0, "+40")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        x_label="置换均差",
        y_label="原假设 H0 精确零分布（32,768 种翻转）",
    )

    if step >= 1:
        rev_h = progress(elapsed, 0.75) if step == 1 else 1.0
        obs = dar["obs_mean"]

        def _paint_null(d, m, s):
            draw_histogram_hi(
                d,
                dar["perm_means"],
                (rx0, ry0, rx1, ry1),
                xmin=-40.0,
                xmax=40.0,
                bins=44,
                m=m,
                s=s,
                base_fill=(*BLUE, 130),
                highlight_fn=(lambda v: abs(v) >= obs) if step >= 2 else None,
                highlight_fill=(*CORAL, 235),
                reveal=rev_h,
            )
            if step >= 2:
                a2 = progress(elapsed, 0.50) if step == 2 else 1.0
                for sgn in (-1.0, 1.0):
                    vx = rx0 + (rx1 - rx0) * ((sgn * obs + 40.0) / 80.0)
                    draw_dashed_line(
                        d,
                        m(vx, ry0),
                        m(vx, ry1),
                        (*GOLD, int(235 * a2)),
                        width=max(2, int(2.0 * s)),
                        dash=int(7 * s),
                        gap=int(5 * s),
                    )

        aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_null)

    if step == 1:
        a1 = progress(elapsed, 0.50)
        label(draw, (rx0, 496), "可交换性：若杂交无优势，每对符号翻转完全等可能", 16, color(WHITE, a1), role="sans_bold")
        label(draw, (rx0, 526), "不假设总体服从正态分布，直接生成精确零分布！", 15, color(MINT, a1), role="sans")
    elif step == 2:
        a2 = progress(elapsed, 0.50)
        label(draw, (rx0, 496), "极端组合：1,726 / 32,768  →  精确双侧 p = 0.0527", 17, color(CORAL, a2), role="sans_bold")
        label(draw, (rx0, 528), "对比经典配对 t 检验：t = 2.148（p = 0.0497 擦边过 0.05）", 15, color(MUTED, a2), role="sans")
    elif step >= 3:
        a3 = progress(elapsed, 0.50)
        label(draw, (rx0, 490), "大样本随机置换 B 次（Phipson & Smyth 2010 加一法）：", 15, color(GOLD, a3), role="sans_bold")
        formula(
            draw,
            (rx0 + 4, 540),
            r"p = \frac{1 + \#\{|T^{*(b)}| \ge |T_{obs}|\}}{B + 1}",
            22,
            color(WHITE, a3),
        )


# ---------------------------------------------------------------------------
# Scene 3: plug_in_ecdf (Unknown F -> Empirical CDF F_n -> Parallel Worlds)
# ---------------------------------------------------------------------------


def draw_plug_in_ecdf(draw, step, elapsed, t):
    heading(draw, "经验分布插件原理：用数据替代总体")
    subheading(draw, "为什么“对原样本有放回重抽”不是作弊，而是严格的数学插件估计？", "第二幕 · 理论骨架")

    demo = ecdf_plug_in_demo()
    xs = demo["xs"]
    true_cdf = demo["true_cdf"]
    samp = demo["sample"]

    # Left: stacked F(x) vs ECDF F_n(x)
    lx0, lx1 = 104, 570
    top_box = (lx0, 236, lx1, 366)
    bot_box = (lx0, 418, lx1, 550)

    draw_axis(draw, top_box, x_ticks=[], y_ticks=[(0.0, "0"), (1.0, "1")], y_label="未知真实总体分布 F(x)（不可见）")
    draw_axis(
        draw,
        bot_box,
        x_ticks=[(0.0, "0"), (0.5, "6"), (1.0, "12")],
        y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
        x_label="观测值 x",
        y_label="经验分布函数 F_n(x)（n = 20 样本阶梯）",
    )

    rev_ecdf = progress(elapsed, 0.85) if step == 1 else (1.0 if step >= 1 else 0.0)

    def _paint_cdfs(d, m, s):
        # True CDF dashed in top box
        pts_true = [m(lx0 + (lx1 - lx0) * (xv / 12.0), top_box[3] - (top_box[3] - top_box[1]) * yv) for xv, yv in zip(xs, true_cdf)]
        for a, b in zip(pts_true[:-1:2], pts_true[1::2]):
            d.line((*a, *b), fill=(*BLUE, 195), width=max(2, int(2.6 * s)))

        # Bottom box: faint true reference when step >= 2 + ECDF staircase
        if step >= 2:
            pts_ref = [m(lx0 + (lx1 - lx0) * (xv / 12.0), bot_box[3] - (bot_box[3] - bot_box[1]) * yv) for xv, yv in zip(xs, true_cdf)]
            d.line(pts_ref, fill=(*BLUE, 95), width=max(1, int(1.8 * s)))

        if rev_ecdf > 0.01:
            n_show = max(1, int(len(samp) * rev_ecdf))
            step_pts = [m(lx0, bot_box[3])]
            for idx in range(n_show):
                px = lx0 + (lx1 - lx0) * min(1.0, samp[idx] / 12.0)
                y_prev = bot_box[3] - (bot_box[3] - bot_box[1]) * (idx / len(samp))
                y_next = bot_box[3] - (bot_box[3] - bot_box[1]) * ((idx + 1) / len(samp))
                step_pts.append(m(px, y_prev))
                step_pts.append(m(px, y_next))
            if n_show == len(samp):
                step_pts.append(m(lx1, bot_box[1]))
            d.line(step_pts, fill=(*GOLD, 250), width=max(2, int(3.0 * s)))

            # Sample rug ticks along bottom axis
            for val in samp[:n_show]:
                px = lx0 + (lx1 - lx0) * min(1.0, val / 12.0)
                d.line((*m(px, bot_box[3] - 6), *m(px, bot_box[3] + 2)), fill=(*MINT, 210), width=max(1, int(1.8 * s)))

    aa_overlay(draw, (lx0 - 6, 226, lx1 + 6, 558), _paint_cdfs)
    label(draw, (lx1 - 12, top_box[1] + 26), "F(x) = ?", 22, BLUE, role="math_bold", anchor="rt")
    if step >= 1:
        label(draw, (lx1 - 12, bot_box[3] - 24), "每个点跃升 1/n", 15, GOLD, role="sans_bold", anchor="rb")

    # Right: Plug-in formula & parallel universes
    rx = 626
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (rx, 218), "1. 经验累积分布函数（每个点权 1/n）", 18, color(BLUE, a0), role="sans_bold")
    formula(draw, (rx + 8, 268), r"\hat{F}_n(x) = \frac{1}{n}\sum_{i=1}^{n} I(X_i \le x)", 24, color(WHITE, a0))

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((rx, 314, 1126, 314), fill=FAINT, width=1)
        label(draw, (rx, 330), "2. 平行宇宙：插件原理（Glivenko-Cantelli 护航）", 18, color(GOLD, a2), role="sans_bold")
        label(draw, (rx + 8, 366), "真实世界：", 17, color(BLUE, a2), role="sans_bold")
        formula(draw, (rx + 104, 376), r"F \;\to\; (X_1,\dots,X_n) \;\to\; \hat{\theta}", 21, color(WHITE, a2))
        label(draw, (rx + 8, 412), "自助世界：", 17, color(GOLD, a2), role="sans_bold")
        formula(draw, (rx + 104, 422), r"\hat{F}_n \;\to\; (X_1^*,\dots,X_n^*) \;\to\; \hat{\theta}^*", 21, color(WHITE, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 460, 1110, 460), fill=FAINT, width=1)
        label(draw, (rx, 474), "3. 算法等价：有放回重抽 B 次直算标准误", 18, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (rx + 8, 534),
            r"SE_{boot} = \sqrt{\frac{1}{B-1}\sum_{b=1}^{B} (\hat{\theta}^{*(b)} - \bar{\theta}^*)^2}",
            20,
            color(WHITE, a3),
        )


# ---------------------------------------------------------------------------
# Scene 4: magic_368_proof (10-Slot OOB Demo + (1-1/n)^n -> e^-1 Proof)
# ---------------------------------------------------------------------------


def draw_magic_368_proof(draw, step, elapsed, t):
    heading(draw, "36.8% 袋外魔术：零跳步极限推导")
    subheading(draw, "有放回抽 n 次，为什么总有约三分之一以上的样本一次都没被抽中？", "第二幕 · 数学高潮")

    demo = ecdf_plug_in_demo()
    counts = demo["counts_10"]
    ns = demo["ns"]
    probs = demo["oob_probs"]
    inv_e = demo["inv_e"]

    # Left top: n=10 sample slot grid showing hit counts & OOB slots
    sx0, sy0 = 96, 232
    label(draw, (sx0, sy0 - 12), "实演：从 n = 10 个样本有放回抽 10 次的命中次数", 16, MUTED, role="sans", anchor="lb")
    slot_w, slot_gap, slot_h = 40, 8, 56
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0

    def _paint_slots(d, m, s):
        for i, cnt in enumerate(counts):
            bx0 = sx0 + i * (slot_w + slot_gap)
            bx1 = bx0 + slot_w
            is_oob = (cnt == 0)
            col = MINT if is_oob else GOLD
            fill_a = int((56 if is_oob else 44 + 28 * min(cnt, 3)) * a0)
            d.rounded_rectangle(
                (*m(bx0, sy0 + 6), *m(bx1, sy0 + 6 + slot_h)),
                radius=int(6 * s),
                fill=(*col, fill_a),
                outline=(*col, int(235 * a0)),
                width=max(2, int(2.0 * s)),
            )

    aa_overlay(draw, (sx0 - 4, sy0, sx0 + 10 * (slot_w + slot_gap), sy0 + slot_h + 14), _paint_slots)

    for i, cnt in enumerate(counts):
        cx = sx0 + i * (slot_w + slot_gap) + slot_w * 0.5
        col = MINT if cnt == 0 else GOLD
        label(draw, (cx, sy0 + 26), f"{cnt}次", 15, color(col, a0), role="sans_bold", anchor="mm")
        label(draw, (cx, sy0 + 48), "OOB" if cnt == 0 else f"x{i+1}", 13, color(WHITE if cnt == 0 else MUTED, a0), role="math", anchor="mm")
    label(draw, (sx0, sy0 + 74), "金色 = 入袋（6 独特样本）  ｜  薄荷绿 = 袋外落选 OOB（4 样本）", 15, color(MINT, a0), role="sans_bold")

    # Left bottom: convergence plot of (1 - 1/n)^n -> e^-1 = 36.8%
    px0, py0, px1, py1 = 112, 366, 566, 548
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "2"), (0.31, "20"), (0.655, "40"), (1.0, "60")],
        y_ticks=[(0.0, "20%"), (0.5, "35%"), (1.0, "50%")],
        x_label="样本量 n",
        y_label="单个样本落选概率 (1 - 1/n)^n",
    )

    rev_c = progress(elapsed, 0.85) if step >= 2 else 0.35
    n_pts = max(2, int(len(ns) * rev_c))

    def _paint_conv(d, m, s):
        y_e = py1 - (py1 - py0) * ((inv_e - 0.20) / 0.30)
        draw_dashed_line(d, m(px0, y_e), m(px1, y_e), (*MINT, 210), width=max(2, int(2.0 * s)), dash=int(8 * s), gap=int(5 * s))
        pts = [
            m(px0 + (px1 - px0) * ((ns[i] - 2.0) / 58.0), py1 - (py1 - py0) * ((probs[i] - 0.20) / 0.30))
            for i in range(n_pts)
        ]
        d.line(pts, fill=(*GOLD, 245), width=max(2, int(3.0 * s)))
        if n_pts > 2:
            d.ellipse((pts[-1][0] - 4 * s, pts[-1][1] - 4 * s, pts[-1][0] + 4 * s, pts[-1][1] + 4 * s), fill=(*GOLD, 255))

    aa_overlay(draw, (px0 - 6, py0 - 6, px1 + 6, py1 + 6), _paint_conv)
    y_e_lbl = py1 - (py1 - py0) * ((inv_e - 0.20) / 0.30)
    label(draw, (px1 - 8, y_e_lbl - 12), "e^-1 ≈ 36.8%", 16, MINT, role="math_bold", anchor="rb")

    # Right: 4-step zero-skip calculus derivation
    rx = 626
    if step >= 1:
        a1 = progress(elapsed, 0.50) if step == 1 else 1.0
        label(draw, (rx, 216), "1. 单次抽样避开样本 x_i 的概率", 18, color(BLUE, a1), role="sans_bold")
        formula(draw, (rx + 10, 262), r"P(\text{单次未中}) = 1 - \frac{1}{n}", 24, color(WHITE, a1))

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (rx, 306), "2. 独立有放回连抽 n 次全部避开", 18, color(GOLD, a2), role="sans_bold")
        formula(draw, (rx + 10, 356), r"P(\text{全程未中}) = \left(1 - \frac{1}{n}\right)^n", 26, color(WHITE, a2))

        label(draw, (rx, 404), "3. 取自然对数 + 一阶泰勒展开", 18, color(VIOLET, a2), role="sans_bold")
        formula(draw, (rx + 10, 454), r"n\,\ln\left(1 - \frac{1}{n}\right) = n\left(-\frac{1}{n} - \frac{1}{2n^2} - \cdots\right) \to -1", 20, color(WHITE, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 492, 1110, 492), fill=FAINT, width=1)
        label(draw, (rx, 504), "4. 取回指数：袋外黄金常数！", 18, color(MINT, a3), role="sans_bold")
        formula(draw, (rx + 10, 554), r"\lim_{n \to \infty}\left(1 - \frac{1}{n}\right)^n = e^{-1} \approx 36.8\%", 25, color(MINT, a3))


# ---------------------------------------------------------------------------
# Scene 5: percentile_ci (Skewed Biomarker Median n=40, B=2,000, Percentile vs Normal)
# ---------------------------------------------------------------------------


def draw_percentile_ci(draw, step, elapsed, t):
    heading(draw, "偏态样本与百分位置信区间")
    subheading(draw, "n = 40 例右偏生物标志物中位数：B = 2,000 次 Bootstrap 对比对称正态近似", "第二幕 · 置信区间")

    sk = skewed_median_bootstrap()
    x = sk["x"]
    bmed = sk["boot_meds"]
    lo_p, hi_p = sk["ci_pct"]
    lo_n, hi_n = sk["ci_norm"]
    true_m = sk["true_median"]

    # Left top: raw skewed sample strip plot (range 0..35)
    lx0, lx1 = 104, 622
    top_box = (lx0, 232, lx1, 320)
    draw_axis(
        draw,
        top_box,
        x_ticks=[(0.0, "0"), (10 / 35, "10"), (20 / 35, "20"), (30 / 35, "30")],
        y_ticks=[],
        y_label="原始右偏样本（n = 40）",
        show_y=False,
    )

    def _paint_raw(d, m, s):
        # Jittered dots for the 40 raw values
        for idx, val in enumerate(x):
            vx = lx0 + (lx1 - lx0) * min(0.98, val / 35.0)
            vy = top_box[3] - 20 - ((idx * 17) % 42)
            d.ellipse((*m(vx - 3.6, vy - 3.6), *m(vx + 3.6, vy + 3.6)), fill=(*BLUE, 210))
        # Observed median & mean markers
        xm = lx0 + (lx1 - lx0) * (sk["obs_med"] / 35.0)
        xbar = lx0 + (lx1 - lx0) * (sk["obs_mean"] / 35.0)
        d.line((*m(xm, top_box[1] + 6), *m(xm, top_box[3])), fill=(*GOLD, 240), width=max(2, int(2.4 * s)))
        d.line((*m(xbar, top_box[1] + 6), *m(xbar, top_box[3])), fill=(*CORAL, 220), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (lx0 - 6, 224, lx1 + 6, 326), _paint_raw)
    label(draw, (lx1, top_box[1] + 4), "中位数 5.87 · 均值 9.12（真值 7.39）", 15, GOLD, role="sans_bold", anchor="rt")

    # Left bottom: B=2,000 Bootstrap median histogram (range 3.5..9.5)
    bot_box = (lx0, 384, lx1, 548)
    draw_axis(
        draw,
        bot_box,
        x_ticks=[(0.0, "3.5"), (0.25, "5.0"), (0.5, "6.5"), (0.75, "8.0"), (1.0, "9.5")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        x_label="Bootstrap 副本中位数",
        y_label="B = 2,000 次重抽样分布（SE = 0.74）",
    )

    if step >= 1:
        rev_h = progress(elapsed, 0.75) if step == 1 else 1.0

        def _paint_bhist(d, m, s):
            draw_histogram_hi(
                d,
                bmed,
                bot_box,
                xmin=3.5,
                xmax=9.5,
                bins=32,
                m=m,
                s=s,
                base_fill=(*GOLD, 185),
                highlight_fn=(lambda v: v < lo_p or v > hi_p) if step >= 2 else None,
                highlight_fill=(*FAINT, 175),
                reveal=rev_h,
            )
            if step >= 2:
                a2 = progress(elapsed, 0.55) if step == 2 else 1.0
                y_line_top = bot_box[1] + 48
                # Percentile 2.5% & 97.5% lines (Gold), cleanly stopping below upper-right legend
                for qv in (lo_p, hi_p):
                    qx = lx0 + (lx1 - lx0) * ((qv - 3.5) / 6.0)
                    d.line((*m(qx, y_line_top), *m(qx, bot_box[3])), fill=(*GOLD, int(255 * a2)), width=max(2, int(2.6 * s)))
                # True median vertical dashed Mint line
                tx = lx0 + (lx1 - lx0) * ((true_m - 3.5) / 6.0)
                draw_dashed_line(d, m(tx, y_line_top), m(tx, bot_box[3]), (*MINT, int(245 * a2)), width=max(2, int(2.2 * s)), dash=int(7 * s), gap=int(5 * s))
                # Normal symmetric CI bar positioned cleanly below legend band (Coral)
                nx0 = lx0 + (lx1 - lx0) * ((lo_n - 3.5) / 6.0)
                nx1 = lx0 + (lx1 - lx0) * ((hi_n - 3.5) / 6.0)
                ny = bot_box[1] + 56
                d.line((*m(nx0, ny), *m(nx1, ny)), fill=(*CORAL, int(235 * a2)), width=max(2, int(3.0 * s)))
                d.line((*m(nx0, ny - 6), *m(nx0, ny + 6)), fill=(*CORAL, int(235 * a2)), width=max(2, int(2.4 * s)))
                d.line((*m(nx1, ny - 6), *m(nx1, ny + 6)), fill=(*CORAL, int(235 * a2)), width=max(2, int(2.4 * s)))

        aa_overlay(draw, (lx0 - 6, 376, lx1 + 6, 556), _paint_bhist)

    if step >= 2:
        label(draw, (lx1, bot_box[1] + 6), "— 正态 (4.42, 7.32) 未覆盖真值", 14, CORAL, role="sans_bold", anchor="rt")
        label(draw, (lx1, bot_box[1] + 26), "-- 真实中位数 7.39", 14, MINT, role="sans_bold", anchor="rt")

    # Right column: Percentile CI formula & BCa upgrade
    rx = 668
    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    label(draw, (rx, 224), "1. 百分位置信区间（直接切左右 2.5% 尾）", 18, color(GOLD, a0), role="sans_bold")
    formula(draw, (rx + 8, 276), r"CI_{95\%} = [\hat{\theta}^*_{(0.025)},\; \hat{\theta}^*_{(0.975)}]", 25, color(WHITE, a0))

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((rx, 322, 1136, 322), fill=FAINT, width=1)
        label(draw, (rx, 338), "2. 实算对比（真值 = 7.39）", 18, color(MINT, a2), role="sans_bold")
        label(draw, (rx + 8, 372), "百分位 95% CI：(4.86, 7.93)  [覆盖真值]", 18, color(GOLD, a2), role="sans_bold")
        label(draw, (rx + 8, 404), "正态对称近似：(4.42, 7.32)  [× 漏掉真值]", 17, color(CORAL, a2), role="sans")
        label(draw, (rx + 8, 434), "优势：天然贴合偏态分布，自动守住非负/概率边界。", 15, color(MUTED, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 468, 1136, 468), fill=FAINT, width=1)
        label(draw, (rx, 484), "3. 进阶升级：BCa 偏倚校正加速法", 18, color(VIOLET, a3), role="sans_bold")
        label(draw, (rx + 8, 516), "当抽样分布有明显偏倚或异方差时，用 BCa 自动微调", 15, color(WHITE, a3), role="sans")
        label(draw, (rx + 8, 542), "分位点，二阶精度显著优于简单百分位区间。", 15, color(MUTED, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 6: compare_and_limits (Permutation vs Bootstrap + Uniform Max Failure)
# ---------------------------------------------------------------------------


def draw_compare_and_limits(draw, step, elapsed, t):
    if step <= 1:
        heading(draw, "一字之差：置换检验 vs Bootstrap")
        subheading(draw, "无放回打乱标签构造 H0 零分布，还是有放回重抽样本估计抽样波动？", "第二幕 · 核心辨析")

        # Left column: Permutation Test (Coral)
        lx, rx = 96, 650
        a0 = progress(elapsed, 0.55) if step == 0 else 1.0
        label(draw, (lx, 224), "置换检验（Permutation Test）", 24, color(CORAL, a0), role="sans_bold")
        draw.line((lx, 260, 586, 260), fill=CORAL, width=2)
        label(draw, (lx, 282), "抽样方式：无放回打乱分组标签", 19, color(WHITE, a0), role="sans_bold")
        label(draw, (lx, 318), "数学前提：原假设 H0 下样本可交换", 17, color(MUTED, a0), role="sans")
        label(draw, (lx, 352), "打破什么：强行切断特征与结果的关联", 17, color(MUTED, a0), role="sans")
        label(draw, (lx, 390), "核心产出：精确 / 蒙特卡洛 p 值", 20, color(CORAL, a0), role="sans_bold")
        label(draw, (lx, 426), "回答的问题：“看到的差异是不是纯随机？”", 17, color(WHITE, a0), role="sans")

        # Center vertical divider
        draw.line((616, 224, 616, 480), fill=FAINT, width=1)

        # Right column: Bootstrap (Gold)
        if step >= 1:
            a1 = progress(elapsed, 0.55)
            label(draw, (rx, 224), "自助法（Bootstrap）", 24, color(GOLD, a1), role="sans_bold")
            draw.line((rx, 260, 1140, 260), fill=GOLD, width=2)
            label(draw, (rx, 282), "抽样方式：有放回重抽观测样本", 19, color(WHITE, a1), role="sans_bold")
            label(draw, (rx, 318), "数学前提：样本独立同分布，代表总体 F", 17, color(MUTED, a1), role="sans")
            label(draw, (rx, 352), "保留什么：忠实保留真实分布与变量关系", 17, color(MUTED, a1), role="sans")
            label(draw, (rx, 390), "核心产出：标准误 SE 与置信区间 CI", 20, color(GOLD, a1), role="sans_bold")
            label(draw, (rx, 426), "回答的问题：“估计值有多准、波动多宽？”", 17, color(WHITE, a1), role="sans")

            draw.line((96, 496, 1080, 496), fill=FAINT, width=1)
            label(
                draw,
                (588, 534),
                "黄金口诀：置换问“有没有效应（H0）”，Bootstrap 问“效应有多大、多稳”",
                21,
                color(MINT, a1),
                role="sans_bold",
                anchor="mm",
            )
    else:
        heading(draw, "什么时候 Bootstrap 会翻车？")
        subheading(draw, "左：均匀分布 U(0, 10) 最大值经典失效反例 ｜ 右：三条统计红线与工程对策", "第二幕 · 失效边界")

        uf = uniform_max_failure()
        px0, py0, px1, py1 = 110, 236, 594, 536
        draw_axis(
            draw,
            (px0, py0, px1, py1),
            x_ticks=[(0.0, "8.2"), (0.333, "8.8"), (0.667, "9.4"), (1.0, "10.0")],
            y_ticks=[(0.0, "0"), (1.0, "高频")],
            x_label="最大值估计量",
            y_label="U(0, 10) 最大值（n = 30）：真分布 vs Bootstrap",
        )

        a2 = progress(elapsed, 0.70) if step == 2 else 1.0

        def _paint_fail(d, m, s):
            # True PDF smooth curve (Blue)
            grid = uf["grid"]
            pdf = uf["true_pdf"]
            ymax_pdf = float(np.max(pdf))
            pts = [
                m(px0 + (px1 - px0) * ((gv - 8.2) / 1.8), py1 - (py1 - py0) * 0.75 * (pv / ymax_pdf))
                for gv, pv in zip(grid, pdf)
            ]
            d.line(pts, fill=(*BLUE, int(235 * a2)), width=max(2, int(2.8 * s)))

            # Bootstrap discrete spike at obs_max = 9.701 (64.3%!)
            xmax_obs = uf["x_max"]
            # Also draw minor spikes for 2nd/3rd largest bootstrap maxima
            vals, cnts = np.unique(np.round(uf["boot_max"], 4), return_counts=True)
            for v, c in zip(vals, cnts):
                if v < 8.2:
                    continue
                prob = c / len(uf["boot_max"])
                vx = px0 + (px1 - px0) * ((v - 8.2) / 1.8)
                bh = (py1 - py0) * 0.92 * min(1.0, prob / 0.68) * a2
                d.rectangle((*m(vx - 5, py1 - bh), *m(vx + 5, py1)), fill=(*CORAL, 235))

            # Vertical wall at observed max 9.701
            wx = px0 + (px1 - px0) * ((xmax_obs - 8.2) / 1.8)
            draw_dashed_line(d, m(wx, py0), m(wx, py1), (*GOLD, 210), width=max(1, int(1.8 * s)), dash=int(7 * s), gap=int(5 * s))

        aa_overlay(draw, (px0 - 6, py0 - 6, px1 + 6, py1 + 6), _paint_fail)
        label(draw, (px0 + 12, py0 + 10), "— 真实最大值分布（平滑逼近 10）", 14, BLUE, role="sans_bold")
        label(draw, (px0 + 12, py0 + 34), "■ Bootstrap 在 9.701 卡死（实测 64.3% 尖刺！）", 14, CORAL, role="sans_bold")
        label(draw, (px0 + 12, py0 + 58), "永远抽不出 > 9.701 的样本值", 14, GOLD, role="sans")

        rx = 640
        label(draw, (rx, 224), "Bootstrap 的三条红线与破解之道", 21, WHITE, role="sans_bold")
        draw.line((rx, 256, 1136, 256), fill=FAINT, width=1)

        label(draw, (rx, 274), "01 · 边界极端统计量（max / min）", 18, CORAL, role="sans_bold")
        formula(draw, (rx + 12, 316), r"P(\hat{\theta}^* = \hat{\theta}) = 1 - \left(1 - \frac{1}{n}\right)^n \to 63.2\%", 19, WHITE)

        if step >= 3:
            a3 = progress(elapsed, 0.55)
            draw.line((rx, 354, 1136, 354), fill=FAINT, width=1)
            label(draw, (rx, 370), "02 · 极小样本（样本代表性不足）", 18, color(GOLD, a3), role="sans_bold")
            label(draw, (rx + 12, 400), "n 太小时 F_n 缺失总体尾部信息，重抽也变不出新信息。", 15, color(MUTED, a3), role="sans")

            draw.line((rx, 434, 1136, 434), fill=FAINT, width=1)
            label(draw, (rx, 450), "03 · 非独立数据（时间序列 / 多中心聚类）", 18, color(MINT, a3), role="sans_bold")
            label(draw, (rx + 12, 480), "打散单点会破坏自相关！必须改用：", 15, color(WHITE, a3), role="sans")
            label(draw, (rx + 12, 506), "分块自助法（Block）或整群自助法（Cluster）", 16, color(MINT, a3), role="sans_bold")
