"""Act 1 & Act 2 animated scenes for S3E01 (Lady Tasting Tea through Century Debate)."""

import math

import numpy as np

import cinekit as ck

from .sim_check import norm_cdf, norm_pdf, tea_hypergeometric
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
    draw_dashed_line,
    draw_teacup_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


def _gauss_pts(xs, mu, sd, x0, x1, y_base, peak_h, x_lo, x_hi, y_max):
    pts = []
    for x in xs:
        y = norm_pdf((x - mu) / sd) / sd
        px = x0 + (x - x_lo) / (x_hi - x_lo) * (x1 - x0)
        py = y_base - (y / y_max) * peak_h
        pts.append((px, py))
    return pts


# ---------------------------------------------------------------------------
# Scene 1: history (1920s Rothamsted Tea -> 1925/1935 Fisher -> 1933 Neyman-Pearson)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "一场午茶引发的统计革命")
    subheading(draw, "从罗桑斯特德的八杯奶茶，到假设检验的百年论战", "第一幕 · 历史谜题")

    line_y = 468
    xs = [252, 608, 964]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 1:
        p1 = progress(elapsed, 0.75) if step == 1 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=BLUE, width=3)
    if step >= 2:
        p2 = progress(elapsed, 0.75) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=GOLD, width=3)

    # Node 0: 1920s Rothamsted 8 teacups vector emblem
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    active0 = step == 0 or step == 3

    def _paint_tea_cluster(d, m, s):
        # Clean 2x4 grid of porcelain cups centered at (252, 316)
        cup_colors = [BLUE, GOLD, BLUE, GOLD, GOLD, BLUE, GOLD, BLUE]
        for idx, col in enumerate(cup_colors):
            row, col_i = divmod(idx, 4)
            cx = 252 + (col_i - 1.5) * 56
            cy = 286 + row * 68
            draw_teacup_hi(d, cx, cy, 38, col, m, s, alpha=int(240 * a0 * (1.0 if active0 else 0.76)), highlight=active0)
        p0 = m(xs[0] - 7, line_y - 7)
        p1 = m(xs[0] + 7, line_y + 7)
        d.ellipse((*p0, *p1), fill=(*BLUE, int(255 * a0)))

    aa_overlay(draw, (118, 224, 386, 482), _paint_tea_cluster)
    label(draw, (xs[0], 492), "1920s", 22, color(BLUE, a0), role="math_bold", anchor="mt")
    label(draw, (xs[0], 522), "罗桑斯特德午茶", 21, color(WHITE, a0), role="sans_bold", anchor="mt")
    label(draw, (xs[0], 550), "布里斯托尔：先倒奶还是先倒茶", 15, color(MUTED, a0), role="sans", anchor="mt")

    # Node 1: Ronald A. Fisher (1913 portrait)
    if step >= 1:
        a1 = progress(elapsed, 0.65) if step == 1 else 1.0
        active1 = step == 1 or step == 3
        paste_portrait(
            draw,
            "fisher",
            xs[1],
            316,
            width=174,
            height=204,
            alpha=a1 * (1.0 if active1 else 0.80),
            ring_color=BLUE if active1 else FAINT,
            ring_alpha=175 if active1 else 95,
        )

        def _dot1(d, m, s):
            p0 = m(xs[1] - 7, line_y - 7)
            p1 = m(xs[1] + 7, line_y + 7)
            d.ellipse((*p0, *p1), fill=(*BLUE, int(255 * a1)))

        aa_overlay(draw, (xs[1] - 12, line_y - 12, xs[1] + 12, line_y + 12), _dot1)
        label(draw, (xs[1], 492), "1925 / 1935", 22, color(BLUE, a1), role="math_bold", anchor="mt")
        label(draw, (xs[1], 522), "罗纳德·费雪", 21, color(WHITE, a1), role="sans_bold", anchor="mt")
        label(draw, (xs[1], 550), "零假设、p 值与精确检验", 15, color(MUTED, a1), role="sans", anchor="mt")

    # Node 2: Jerzy Neyman (1969 portrait) + Egon Pearson
    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        active2 = step >= 2
        paste_portrait(
            draw,
            "neyman",
            xs[2],
            316,
            width=174,
            height=204,
            alpha=a2 * (1.0 if active2 else 0.80),
            ring_color=GOLD if active2 else FAINT,
            ring_alpha=175 if active2 else 95,
        )

        def _dot2(d, m, s):
            p0 = m(xs[2] - 7, line_y - 7)
            p1 = m(xs[2] + 7, line_y + 7)
            d.ellipse((*p0, *p1), fill=(*GOLD, int(255 * a2)))

        aa_overlay(draw, (xs[2] - 12, line_y - 12, xs[2] + 12, line_y + 12), _dot2)
        label(draw, (xs[2], 492), "1928–1933", 22, color(GOLD, a2), role="math_bold", anchor="mt")
        label(draw, (xs[2], 522), "耶日·奈曼", 21, color(WHITE, a2), role="sans_bold", anchor="mt")
        label(draw, (xs[2], 550), "与埃贡·皮尔逊奠基决策理论", 15, color(MUTED, a2), role="sans", anchor="mt")

    if step == 3:
        a3 = progress(elapsed, 0.55)
        label(
            draw,
            (608, 594),
            "八杯奶茶的组合概率  →  似然比最优证明  →  AI A/B 测试 & FDA 临床审批红线",
            17,
            color(MINT, a3),
            role="sans_bold",
            anchor="mt",
        )


# ---------------------------------------------------------------------------
# Scene 2: tea_combinatorics (8 cups -> C(8,4)=70 -> Hypergeometric distribution)
# ---------------------------------------------------------------------------


def draw_tea_combinatorics(draw, step, elapsed, t):
    heading(draw, "八杯奶茶与超几何分布")
    subheading(draw, "1935《实验设计》第二章：费雪精确检验的原型", "第一幕 · 组合精确检验")

    tea = tea_hypergeometric()

    # Top row: 8 teacups with smooth randomization shuffle in step 0/1
    base_xs = [138 + i * 128 for i in range(8)]
    cup_y = 250
    # Initial sorted order: 4 MIF (BLUE), 4 TIF (GOLD)
    # Shuffled target permutation: [0, 4, 5, 1, 6, 2, 3, 7]
    perm = [0, 4, 5, 1, 6, 2, 3, 7]
    shuf_u = ck.smoothstep(0.35, 1.35, elapsed) if step == 0 else 1.0

    def _paint_cups(d, m, s):
        for orig_i in range(8):
            is_mif = orig_i < 4
            col = BLUE if is_mif else GOLD
            target_slot = perm.index(orig_i)
            x_cur = base_xs[orig_i] * (1.0 - shuf_u) + base_xs[target_slot] * shuf_u
            arc_y = -18.0 * math.sin(math.pi * shuf_u) * (1 if is_mif else -1)
            hi = (step == 3 and is_mif) or step == 0
            draw_teacup_hi(d, x_cur, cup_y + arc_y, 58, col, m, s, alpha=245, highlight=hi)
            if step == 3 and is_mif:
                # Subtle mint selection ring under the 4 MIF cups
                r0 = m(x_cur - 34, cup_y + 34)
                r1 = m(x_cur + 34, cup_y + 34)
                d.line((*r0, *r1), fill=(*MINT, 220), width=3 * s)

    aa_overlay(draw, (80, 186, 1140, 315), _paint_cups)

    # Legend under cups
    label(draw, (112, 312), "蓝色 = 先倒奶（4 杯）", 16, BLUE, role="sans")
    label(draw, (320, 312), "金色 = 先倒茶（4 杯）", 16, GOLD, role="sans")
    if step >= 1:
        label(draw, (540, 312), "已随机打乱顺序 · 仅告知“各有 4 杯”", 16, MUTED, role="sans")

    # Lower-left: Null hypothesis & combinatorics derivation
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (92, 354), "零假设（Null Hypothesis）", 18, color(BLUE, a1), role="sans_bold")
        formula(draw, (92, 396), "H_0 : 女士完全瞎猜（随机选 4 杯）", 23, color(WHITE, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(
            draw,
            (92, 456),
            r"\binom{8}{4} = \frac{8!}{4!\,4!} = 70",
            27,
            color(WHITE, a2),
            anchor="lm",
        )
        label(draw, (92, 502), "每种挑法等可能，共 70 种组合", 17, color(MUTED, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        formula(
            draw,
            (92, 554),
            r"p = P(k = 4 \mid H_0) = \frac{1}{70} \approx 1.43\% < 5\%",
            23,
            color(CORAL, a3),
            anchor="lm",
        )

    # Lower-right: Exact hypergeometric distribution bar chart (k = 0..4)
    if step >= 2:
        a_bar = progress(elapsed, 0.65) if step == 2 else 1.0
        box = (605, 368, 1080, 558)
        draw_axis(
            draw,
            box,
            x_ticks=[(i / 4.0 * 0.8 + 0.1, f"k={i}") for i in range(5)],
            y_ticks=[(0.0, "0%"), (0.5, "28%"), (1.0, "56%")],
            x_label="猜对先倒奶杯数 k",
            y_label="H0 精确概率",
        )
        x0, y0, x1, y1 = box
        max_p = 0.56
        bar_w = 50
        for k in range(5):
            prob = tea["probs"][k]
            cnt = tea["counts"][k]
            cx = x0 + (x1 - x0) * (0.1 + 0.2 * k)
            h = (prob / max_p) * (y1 - y0) * a_bar
            if step == 3 and k == 4:
                col = CORAL
            elif step == 2 and k >= 3:
                col = GOLD
            else:
                col = BLUE
            draw.rectangle((cx - bar_w / 2, y1 - h, cx + bar_w / 2, y1), fill=(*col, 225))
            pct_str = f"{cnt}/70"
            label(draw, (cx, y1 - h - 22), pct_str, 15, color(col, a_bar), role="math_bold", anchor="ms")
            label(draw, (cx, y1 - h - 6), f"{prob * 100:.1f}%", 14, color(MUTED, a_bar), role="math", anchor="ms")

        if step == 2:
            label(draw, (1080, 368), "P(k ≥ 3) = 17/70 = 24.3%", 17, color(GOLD, a_bar), role="sans_bold", anchor="rt")
            label(draw, (1080, 392), "靠运气碰上并不稀奇", 15, color(MUTED, a_bar), role="sans", anchor="rt")
        elif step == 3:
            a3 = progress(elapsed, 0.55)
            label(draw, (1080, 368), "仅 k = 4 满足 p < 5%", 17, color(CORAL, a3), role="sans_bold", anchor="rt")
            label(draw, (1080, 392), "1/70 ≈ 1.43% · 拒绝 H0", 15, color(MINT, a3), role="sans_bold", anchor="rt")


# ---------------------------------------------------------------------------
# Scene 3: pvalue_trap (Fisher's p-value & the biggest misconception)
# ---------------------------------------------------------------------------


def draw_pvalue_trap(draw, step, elapsed, t):
    heading(draw, "费雪的 p 值与最大误解")
    subheading(draw, "1925《研究工作者的统计方法》：条件概率绝不能颠倒", "第二幕 · 证据标尺")

    # Left plot: H0 sampling density + shaded coral tail
    box = (96, 250, 588, 520)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.125, "-3"), (0.5, "0"), (0.875, "+3")],
        y_ticks=[],
        x_label="检验统计量 T",
        y_label="H0 抽样密度",
        show_y=False,
    )
    x0, y0, x1, y1 = box
    x_lo, x_hi = -4.0, 4.0
    y_max = norm_pdf(0.0) * 1.12
    t_obs = 2.05
    p_tail = 1.0 - norm_cdf(t_obs)

    a_curve = progress(elapsed, 0.70) if step == 0 else 1.0

    def _paint_null(d, m, s):
        xs = np.linspace(x_lo, x_hi, 240)
        pts = [m(px, py) for px, py in _gauss_pts(xs, 0.0, 1.0, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        # Soft blue fill under H0
        poly = [m(x0, y1)] + pts + [m(x1, y1)]
        d.polygon(poly, fill=(*BLUE, int(28 * a_curve)))
        d.line(pts, fill=(*BLUE, int(245 * a_curve)), width=int(3.0 * s), joint="curve")

        # Shaded coral right tail for T >= t_obs
        xs_tail = np.linspace(t_obs, x_hi, 80)
        t_pts = [m(px, py) for px, py in _gauss_pts(xs_tail, 0.0, 1.0, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        x_obs = x0 + (t_obs - x_lo) / (x_hi - x_lo) * (x1 - x0)
        t_poly = [m(x_obs, y1)] + t_pts + [m(x1, y1)]
        d.polygon(t_poly, fill=(*CORAL, int(170 * a_curve)))
        draw_dashed_line(d, m(x_obs, y0 + 24), m(x_obs, y1), (*CORAL, int(230 * a_curve)), width=2 * s, dash=8 * s, gap=6 * s)

        # Pointer arrow from right of dashed line cleanly into shaded coral tail
        draw_arrow_hi(d, m(x_obs + 48, y1 - 92), m(x_obs + 20, y1 - 24), (*CORAL, int(235 * a_curve)), width=2 * s, head_len=10 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_null)

    x_obs_px = x0 + (t_obs - x_lo) / (x_hi - x_lo) * (x1 - x0)
    label(draw, (x_obs_px, y0 + 18), "观测值 t", 16, CORAL, role="sans_bold", anchor="mb")
    label(draw, (x_obs_px + 18, y1 - 126), "尾部面积", 16, CORAL, role="sans_bold", anchor="lb")
    label(draw, (x_obs_px + 18, y1 - 102), f"p = {p_tail:.3f}", 16, CORAL, role="math_bold", anchor="lb")
    label(draw, (x0 + (x1 - x0) * 0.5, y0 + 138), "假定 H0 成立", 17, BLUE, role="sans_bold", anchor="mm")
    formula(draw, (96, 566), "p = P(T ≥ t_{obs} | H_0)", 25, WHITE, anchor="lm")

    # Right panel: Misconception vs True Definition + Continuous scale
    rx = 668
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (rx, 224), "常见致命误解", 19, color(CORAL, a1), role="sans_bold")
        formula(draw, (rx, 272), "p ≠ P(H_0 | 数据)", 30, color(CORAL, a1), anchor="lm")
        label(draw, (rx, 304), "不是“零假设为真的概率”，也不是“纯属运气的概率”", 16, color(MUTED, a1), role="sans")

        # Bold subtle strikethrough cross on the right
        def _cross(d, m, s):
            cx, cy = 1096, 272
            d.line((*m(cx - 12, cy - 12), *m(cx + 12, cy + 12)), fill=(*CORAL, int(230 * a1)), width=3 * s)
            d.line((*m(cx + 12, cy - 12), *m(cx - 12, cy + 12)), fill=(*CORAL, int(230 * a1)), width=3 * s)

        aa_overlay(draw, (1076, 252, 1116, 292), _cross)

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((rx, 342, 1126, 342), fill=FAINT, width=1)
        label(draw, (rx, 358), "唯一严格定义", 19, color(MINT, a2), role="sans_bold")
        formula(draw, (rx, 404), "p = P(极端数据 | H_0)", 30, color(MINT, a2), anchor="lm")
        label(draw, (rx, 436), "由贝叶斯定理：由 P(数据|H0) 推 P(H0|数据) 还需先验 P(H0)", 15, color(MUTED, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 474, 1126, 474), fill=FAINT, width=1)
        label(draw, (rx, 490), "费雪本意：连续证据标尺（非断头台）", 18, color(GOLD, a3), role="sans_bold")
        # Gradient evidence bar from 0.20 (muted) to 0.001 (mint/coral)
        bar_x0, bar_x1, bar_y = rx, 1080, 536
        n_seg = 48
        for i in range(n_seg):
            u = i / (n_seg - 1)
            r = int(BLUE[0] * (1 - u) + CORAL[0] * u)
            g = int(BLUE[1] * (1 - u) + CORAL[1] * u)
            b = int(BLUE[2] * (1 - u) + CORAL[2] * u)
            sx0 = bar_x0 + (bar_x1 - bar_x0) * (i / n_seg)
            sx1 = bar_x0 + (bar_x1 - bar_x0) * ((i + 1) / n_seg)
            draw.rectangle((sx0, bar_y - 5, sx1, bar_y + 5), fill=color((r, g, b), a3))
        for u, txt in ((0.0, "0.20 弱证据"), (0.45, "0.05 参考线"), (0.78, "0.01 强"), (1.0, "0.001 极强")):
            tx = bar_x0 + (bar_x1 - bar_x0) * u
            draw.line((tx, bar_y - 9, tx, bar_y + 9), fill=color(WHITE, a3), width=2)
            label(draw, (tx, bar_y + 26), txt, 14, color(MUTED if u != 0.45 else GOLD, a3), role="sans", anchor="ms")


# ---------------------------------------------------------------------------
# Scene 4: two_errors (Neyman-Pearson 2x2 Matrix + Dual Bell Curves alpha/beta/Power)
# ---------------------------------------------------------------------------


def draw_two_errors(draw, step, elapsed, t):
    heading(draw, "两类错误与检验效能")
    subheading(draw, "奈曼-皮尔逊框架：引入备择假设 H1，量化 α、β 与 Power", "第二幕 · 决策几何")

    # Left side: Minimalist 2x2 decision truth table (pure hairline grid, no boxed cards)
    tx0, ty0 = 92, 246
    col_w, row_h = 186, 114
    gx1 = tx0 + 92
    gx2 = gx1 + col_w
    gx3 = gx2 + col_w
    gy1 = ty0 + 48
    gy2 = gy1 + row_h
    gy3 = gy2 + row_h

    a_tab = progress(elapsed, 0.55) if step == 0 else 1.0
    # Column headers: True state
    label(draw, (gx1 + col_w * 0.5, ty0 + 18), "真实：H0 为真", 17, color(BLUE, a_tab), role="sans_bold", anchor="mm")
    label(draw, (gx2 + col_w * 0.5, ty0 + 18), "真实：H1 为真", 17, color(GOLD, a_tab), role="sans_bold", anchor="mm")
    # Row headers: Decision
    label(draw, (tx0 + 42, gy1 + row_h * 0.5), "保留\nH0", 17, color(MUTED, a_tab), role="sans_bold", anchor="mm")
    label(draw, (tx0 + 42, gy2 + row_h * 0.5), "拒绝\nH0", 17, color(WHITE, a_tab), role="sans_bold", anchor="mm")

    # Hairline grid
    draw.line((gx1, gy1, gx3, gy1), fill=FAINT, width=2)
    draw.line((gx1, gy2, gx3, gy2), fill=FAINT, width=1)
    draw.line((gx1, gy1, gx1, gy3), fill=FAINT, width=2)
    draw.line((gx2, gy1, gx2, gy3), fill=FAINT, width=1)

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        # Cell (0,0): Correct retention 1 - alpha
        label(draw, (gx1 + col_w * 0.5, gy1 + 42), "正确保留", 18, color(MUTED, a1), role="sans_bold", anchor="mm")
        label(draw, (gx1 + col_w * 0.5, gy1 + 74), "概率 = 1 - α", 16, color(BLUE, a1), role="math", anchor="mm")

        # Cell (0,1): Type II error beta
        label(draw, (gx2 + col_w * 0.5, gy1 + 36), "第二类错误 β", 19, color(VIOLET, a1), role="sans_bold", anchor="mm")
        label(draw, (gx2 + col_w * 0.5, gy1 + 66), "假阴性 / 漏检", 15, color(MUTED, a1), role="sans", anchor="mm")

        # Cell (1,0): Type I error alpha
        label(draw, (gx1 + col_w * 0.5, gy2 + 36), "第一类错误 α", 19, color(CORAL, a1), role="sans_bold", anchor="mm")
        label(draw, (gx1 + col_w * 0.5, gy2 + 66), "假阳性 / 误报", 15, color(MUTED, a1), role="sans", anchor="mm")

        # Cell (1,1): Power 1 - beta
        label(draw, (gx2 + col_w * 0.5, gy2 + 36), "检验效能 1 - β", 19, color(MINT, a1), role="sans_bold", anchor="mm")
        label(draw, (gx2 + col_w * 0.5, gy2 + 66), "抓获真实效应", 15, color(MUTED, a1), role="sans", anchor="mm")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (tx0, 558), "样本量固定时：门槛 c 右移 → α 下降，β 必然飙升", 17, color(GOLD, a3), role="sans_bold")

    # Right side: Dual bell curves H0 ~ N(0, 1), H1 ~ N(2.5, 1) with dynamic threshold c
    box = (592, 248, 1086, 502)
    x0, y0, x1, y1 = box
    x_lo, x_hi = -3.2, 6.0
    mu0, mu1, sd = 0.0, 2.5, 1.0
    y_max = norm_pdf(0.0) * 1.15

    # Dynamic c sweeps smoothly in step 3 to demonstrate the seesaw tradeoff!
    if step <= 1:
        c_val = 1.645
    elif step == 2:
        c_val = 1.645
    else:
        # Smooth oscillation between 1.10 and 2.45
        c_val = 1.75 + 0.68 * math.sin(elapsed * 1.45 - 0.5)

    alpha_val = 1.0 - norm_cdf(c_val - mu0)
    beta_val = norm_cdf(c_val - mu1)
    power_val = 1.0 - beta_val

    draw_axis(
        draw,
        box,
        x_ticks=[((0.0 - x_lo) / (x_hi - x_lo), "H0: 0"), ((mu1 - x_lo) / (x_hi - x_lo), "H1: δ")],
        y_ticks=[],
        x_label="",
        show_y=False,
    )

    a_g = progress(elapsed, 0.65) if step == 0 else 1.0

    def _paint_dual(d, m, s):
        xs = np.linspace(x_lo, x_hi, 260)
        pts0 = [m(px, py) for px, py in _gauss_pts(xs, mu0, sd, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        pts1 = [m(px, py) for px, py in _gauss_pts(xs, mu1, sd, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]

        xc = x0 + (c_val - x_lo) / (x_hi - x_lo) * (x1 - x0)

        if step >= 2:
            # Power area: H1 right of c (MINT)
            xs_r = np.linspace(c_val, x_hi, 110)
            p1_r = [m(px, py) for px, py in _gauss_pts(xs_r, mu1, sd, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
            d.polygon([m(xc, y1)] + p1_r + [m(x1, y1)], fill=(*MINT, 75))

            # Beta area: H1 left of c (VIOLET)
            xs_l = np.linspace(x_lo, c_val, 110)
            p1_l = [m(px, py) for px, py in _gauss_pts(xs_l, mu1, sd, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
            d.polygon([m(x0, y1)] + p1_l + [m(xc, y1)], fill=(*VIOLET, 95))

            # Alpha area: H0 right of c (CORAL)
            p0_r = [m(px, py) for px, py in _gauss_pts(xs_r, mu0, sd, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
            d.polygon([m(xc, y1)] + p0_r + [m(x1, y1)], fill=(*CORAL, 165))

        d.line(pts0, fill=(*BLUE, int(245 * a_g)), width=int(2.8 * s), joint="curve")
        if step >= 1:
            d.line(pts1, fill=(*GOLD, int(245 * a_g)), width=int(2.8 * s), joint="curve")
        if step >= 2:
            draw_dashed_line(d, m(xc, y0 + 8), m(xc, y1), (*WHITE, 235), width=2 * s, dash=8 * s, gap=6 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_dual)

    xc_px = x0 + (c_val - x_lo) / (x_hi - x_lo) * (x1 - x0)
    label(draw, (x0 + (0.0 - x_lo) / (x_hi - x_lo) * (x1 - x0), y0 + 20), "H0", 18, BLUE, role="math_bold", anchor="mm")
    if step >= 1:
        label(draw, (x0 + (mu1 - x_lo) / (x_hi - x_lo) * (x1 - x0), y0 + 20), "H1", 18, GOLD, role="math_bold", anchor="mm")
    if step >= 2:
        label(draw, (xc_px, y0 - 6), f"门槛 c = {c_val:.2f}", 16, WHITE, role="sans_bold", anchor="mb")
        # Live readout strip below axis (safely left of mascot x <= 1060)
        label(draw, (592, 558), f"α = {alpha_val*100:4.1f}%", 20, CORAL, role="math_bold")
        label(draw, (740, 558), f"β = {beta_val*100:4.1f}%", 20, VIOLET, role="math_bold")
        label(draw, (886, 558), f"效能 = {power_val*100:4.1f}%", 20, MINT, role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 5: np_lemma (Neyman-Pearson Lemma: 4-line zero-skip proof + Venn geometry)
# ---------------------------------------------------------------------------


def draw_np_lemma(draw, step, elapsed, t):
    heading(draw, "奈曼-皮尔逊引理：最优检验的证明")
    subheading(draw, "1933 皇家学会哲学会刊：给定假阳性预算 α，似然比效能无可超越", "第二幕 · 严密推导")

    # Upper-left: f0 vs f1 density ratio carving R* (clear space above peaks for labels)
    box = (90, 246, 514, 392)
    x0, y0, x1, y1 = box
    x_lo, x_hi = -3.0, 5.5
    mu0, mu1 = 0.0, 2.2
    y_max = norm_pdf(0.0) * 1.15
    k_cut = 1.65

    draw_axis(draw, box, x_ticks=[], y_ticks=[], show_y=False)

    def _paint_lr(d, m, s):
        xs = np.linspace(x_lo, x_hi, 220)
        pts0 = [m(px, py) for px, py in _gauss_pts(xs, mu0, 1.0, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        pts1 = [m(px, py) for px, py in _gauss_pts(xs, mu1, 1.0, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        xk = x0 + (k_cut - x_lo) / (x_hi - x_lo) * (x1 - x0)

        # Shade optimal region R* = {x : f1(x)/f0(x) > k} in mint
        xs_r = np.linspace(k_cut, x_hi, 90)
        p1_r = [m(px, py) for px, py in _gauss_pts(xs_r, mu1, 1.0, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        d.polygon([m(xk, y1)] + p1_r + [m(x1, y1)], fill=(*MINT, 82))

        d.line(pts0, fill=(*BLUE, 235), width=int(2.6 * s), joint="curve")
        d.line(pts1, fill=(*GOLD, 240), width=int(2.6 * s), joint="curve")
        draw_dashed_line(d, m(xk, y0 + 6), m(xk, y1), (*VIOLET, 235), width=2 * s, dash=7 * s, gap=5 * s)
        # Clean pointer from bottom-right clear area into mint shaded region
        draw_arrow_hi(d, m(x1 - 24, y1 - 122), m(xk + 44, y1 - 54), (*MINT, 220), width=2 * s, head_len=9 * s)

    aa_overlay(draw, (x0 - 6, y0 - 8, x1 + 6, y1 + 8), _paint_lr)
    x_mu0 = x0 + (mu0 - x_lo) / (x_hi - x_lo) * (x1 - x0)
    x_mu1 = x0 + (mu1 - x_lo) / (x_hi - x_lo) * (x1 - x0)
    formula(draw, (x_mu0, y0 - 6), "f_0(x)", 16, BLUE, anchor="mm")
    formula(draw, (x_mu1, y0 - 6), "f_1(x)", 16, GOLD, anchor="mm")
    label(draw, (x1 + 2, y0 + 10), "R* (f1 > k f0)", 15, MINT, role="sans_bold", anchor="rt")

    # Lower-left: Venn diagram of R* vs any valid R (generous center lens spacing)
    if step >= 2:
        av = progress(elapsed, 0.55) if step == 2 else 1.0
        vcx1, vcx2, vcy, vr = 252, 352, 502, 78

        def _paint_venn(d, m, s):
            d.ellipse((*m(vcx1 - vr, vcy - vr), *m(vcx1 + vr, vcy + vr)), fill=(*MINT, int(46 * av)), outline=(*MINT, int(230 * av)), width=int(2.4 * s))
            d.ellipse((*m(vcx2 - vr, vcy - vr), *m(vcx2 + vr, vcy + vr)), fill=(*GOLD, int(42 * av)), outline=(*GOLD, int(230 * av)), width=int(2.4 * s))

        aa_overlay(draw, (140, 412, 464, 594), _paint_venn)
        formula(draw, (vcx1 - 36, vcy - 12), "R^* ∖ R", 16, color(MINT, av), anchor="mm")
        formula(draw, (vcx1 - 36, vcy + 15), "f_1 > k f_0", 13, color(WHITE, av), anchor="mm")
        formula(draw, (vcx2 + 36, vcy - 12), "R ∖ R^*", 16, color(GOLD, av), anchor="mm")
        formula(draw, (vcx2 + 36, vcy + 15), "f_1 ≤ k f_0", 13, color(WHITE, av), anchor="mm")
        label(draw, (302, vcy), "交集\n抵消", 13, color(MUTED, av), role="sans", anchor="mm")
        label(draw, (302, 590), "对称差集拆解示意图", 15, color(MUTED, av), role="sans", anchor="mt")

    # Right half: 4-step zero-skip proof with explicit braces \{ \} and set-minus ∖
    px = 562
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (px, 214), "优化目标：锁死假阳性预算 α，最大化效能", 17, color(MUTED, a0), role="sans")
    formula(draw, (px, 256), r"\max_R \int_R f_1(x)\,dx,\quad \text{s.t.}\;\int_R f_0(x)\,dx \le \alpha", 21, color(WHITE, a0), anchor="lm")

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (px, 298), "构造似然比拒绝域 R*（恰好用满预算 α）", 16, color(MINT, a1), role="sans_bold")
        formula(draw, (px, 342), r"R^* = \{\,x : f_1(x)/f_0(x) > k\,\},\quad \int_{R^*} f_0 = \alpha", 21, color(MINT, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (px, 386), "① 对比任一合法域 R，消去共同交集：", 16, color(BLUE, a2), role="sans_bold")
        formula(draw, (px, 428), r"\int_{R^*} f_1 - \int_R f_1 = \int_{R^* ∖ R} f_1 - \int_{R ∖ R^*} f_1", 21, color(WHITE, a2), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        label(draw, (px, 470), "② 代入 f1 > k f0 与 f1 ≤ k f0，再补回交集：", 16, color(VIOLET, a3), role="sans_bold")
        formula(draw, (px, 512), r"\ge k(\int_{R^* ∖ R} f_0 - \int_{R ∖ R^*} f_0) = k(\int_{R^*} f_0 - \int_R f_0)", 20, color(GOLD, a3), anchor="lm")

    if step >= 4:
        a4 = progress(elapsed, 0.55)
        formula(draw, (px, 560), r"= k(\alpha - \alpha_R) \ge 0 \;\Rightarrow\; \text{Power}(R^*) \ge \text{Power}(R)", 21, color(MINT, a4), anchor="lm")
        label(draw, (px, 592), "每花 1 份 α 预算，全挑似然比 f1/f0 最高性价比点", 15, color(MUTED, a4), role="sans")


# ---------------------------------------------------------------------------
# Scene 6: sample_size (Narrowing SE = sigma*sqrt(2/n) -> Sample Size Formula)
# ---------------------------------------------------------------------------


def draw_sample_size(draw, step, elapsed, t):
    heading(draw, "破除跷跷板：样本量公式推导")
    subheading(draw, "标准误按 √n 缩窄，推导两独立样本（1:1 分组）样本量方程", "第二幕 · 样本量几何")

    # Left: Dynamic dual sampling distributions as n grows (16 -> 63 -> 252)
    box = (90, 276, 580, 520)
    x0, y0, x1, y1 = box
    x_lo, x_hi = -0.75, 1.35
    delta = 0.50
    sigma = 1.0

    if step == 0:
        # Smooth interpolation of n from 16 -> 120 so viewer sees both tails shrink together
        u = ck.smoothstep(0.25, 2.2, elapsed)
        n_cur = 16.0 * ((120.0 / 16.0) ** u)
    elif step <= 2:
        n_cur = 63.0
    else:
        n_cur = 63.0

    se = sigma * math.sqrt(2.0 / n_cur)
    c_val = 1.96 * se
    # Normalize peak height to keep curve visually crisp across n
    y_max = (1.0 / (se * math.sqrt(2.0 * math.pi))) * 1.18

    draw_axis(
        draw,
        box,
        x_ticks=[((0.0 - x_lo) / (x_hi - x_lo), "0 (H0)"), ((delta - x_lo) / (x_hi - x_lo), "δ (H1)")],
        y_ticks=[],
        x_label="样本均值差",
        show_y=False,
    )

    def _paint_n(d, m, s):
        xs = np.linspace(x_lo, x_hi, 260)
        pts0 = [m(px, py) for px, py in _gauss_pts(xs, 0.0, se, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        pts1 = [m(px, py) for px, py in _gauss_pts(xs, delta, se, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        xc = x0 + (c_val - x_lo) / (x_hi - x_lo) * (x1 - x0)

        # Shade alpha (coral) & beta (violet)
        xs_r = np.linspace(c_val, x_hi, 90)
        p0_r = [m(px, py) for px, py in _gauss_pts(xs_r, 0.0, se, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        d.polygon([m(xc, y1)] + p0_r + [m(x1, y1)], fill=(*CORAL, 165))

        xs_l = np.linspace(x_lo, c_val, 90)
        p1_l = [m(px, py) for px, py in _gauss_pts(xs_l, delta, se, x0, x1, y1, y1 - y0, x_lo, x_hi, y_max)]
        d.polygon([m(x0, y1)] + p1_l + [m(xc, y1)], fill=(*VIOLET, 110))

        d.line(pts0, fill=(*BLUE, 240), width=int(2.8 * s), joint="curve")
        d.line(pts1, fill=(*GOLD, 240), width=int(2.8 * s), joint="curve")
        draw_dashed_line(d, m(xc, y0 + 26), m(xc, y1), (*WHITE, 225), width=2 * s, dash=7 * s, gap=5 * s)

        # Step >= 1: Geometric horizontal span arrows placed cleanly above peaks
        if step >= 1:
            x_mu0 = x0 + (0.0 - x_lo) / (x_hi - x_lo) * (x1 - x0)
            x_mu1 = x0 + (delta - x_lo) / (x_hi - x_lo) * (x1 - x0)
            ay = y0 - 6
            draw_arrow_hi(d, m(x_mu0 + 2, ay), m(xc - 3, ay), (*CORAL, 235), width=2 * s, head_len=9 * s)
            draw_arrow_hi(d, m(x_mu1 - 2, ay), m(xc + 3, ay), (*MINT, 235), width=2 * s, head_len=9 * s)

    aa_overlay(draw, (x0 - 8, y0 - 24, x1 + 8, y1 + 8), _paint_n)

    label(draw, (x0 + 6, y0 - 44), f"每组 n = {int(round(n_cur))} (σ = 1)", 16, GOLD, role="sans_bold", anchor="lb")
    formula(draw, (x0 + 188, y0 - 52), rf"SE = \sigma \cdot \sqrt{{\,2/n\,}} = {se:.3f}", 16, GOLD, anchor="lm")
    if step >= 1:
        x_mu0 = x0 + (0.0 - x_lo) / (x_hi - x_lo) * (x1 - x0)
        x_mu1 = x0 + (delta - x_lo) / (x_hi - x_lo) * (x1 - x0)
        xc_px = x0 + (c_val - x_lo) / (x_hi - x_lo) * (x1 - x0)
        formula(draw, ((x_mu0 + xc_px) * 0.5 - 8, y0 - 22), r"z_{\alpha/2}\cdot SE", 14, CORAL, anchor="mm")
        formula(draw, ((x_mu1 + xc_px) * 0.5 + 10, y0 - 22), r"z_{\beta}\cdot SE", 14, MINT, anchor="mm")

    # Right half: Step-by-step exact derivation (unified upper-tail notation z_{α/2}, z_β)
    rx = 632
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step > 1 else 0.0)
    if step >= 1:
        label(draw, (rx, 212), "① 两峰中心间距 δ 容纳双侧临界段：", 17, color(BLUE, a1), role="sans_bold")
        formula(draw, (rx, 271), r"\delta = (z_{\alpha/2} + z_{\beta})\,\sigma \cdot \sqrt{\,\frac{2}{n}\,}", 23, color(WHITE, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (rx, 314), "② 移项平方，得每组所需样本量：", 17, color(GOLD, a2), role="sans_bold")
        formula(draw, (rx, 372), r"n = \frac{2(z_{\alpha/2} + z_{\beta})^2\,\sigma^2}{\delta^2}", 24, color(GOLD, a2), anchor="lm")
        label(draw, (rx, 418), "核心规律：n 与效应量 δ 的平方成反比！", 17, color(CORAL, a2), role="sans_bold")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 444, 1118, 444), fill=FAINT, width=1)
        label(draw, (rx, 454), "③ 经典速算尺（α=0.05，Power=80%，记 d = δ/σ）：", 15, color(MINT, a3), role="sans_bold")
        formula(draw, (rx, 504), r"2(1.96 + 0.842)^2 \approx 15.7 \;\Rightarrow\; n \approx \frac{16}{d^2}", 21, color(MINT, a3), anchor="lm")

        # Visual bar comparison: d=0.5 (n=63) vs d=0.25 (n=252, 4x!) — cleanly left of mascot
        bx = rx
        by1, by2 = 540, 572
        w_full = 228 * a3
        draw.rectangle((bx, by1, bx + w_full * 0.25, by1 + 20), fill=(*BLUE, 225))
        label(draw, (bx + w_full * 0.25 + 12, by1 + 10), "d = 0.50 → 每组 63 人", 16, color(BLUE, a3), role="sans_bold", anchor="lm")

        draw.rectangle((bx, by2, bx + w_full, by2 + 20), fill=(*CORAL, 225))
        label(draw, (bx + w_full + 12, by2 + 10), "d = 0.25 → 252 人 (×4!)", 16, color(CORAL, a3), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 7: century_debate (Fisher vs Neyman-Pearson + Textbook Hybrid + 2016 ASA)
# ---------------------------------------------------------------------------


def draw_century_debate(draw, step, elapsed, t):
    heading(draw, "百年之争与教科书缝合怪")
    subheading(draw, "两套哲学本就回答不同问题，混用造就了大半科研误区", "第二幕 · 思想辨析")

    mid_x = 618
    draw.line((mid_x, 214, mid_x, 456), fill=FAINT, width=2)

    # Left column: Fisher (1925)
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    lx = 96
    label(draw, (lx, 218), "费雪学派（1925）", 26, color(BLUE, a0), role="sans_bold")
    label(draw, (lx, 254), "显著性检验 · Significance Testing", 17, color(MUTED, a0), role="sans")
    fisher_rows = [
        ("假设设定", "只设单一零假设 H0"),
        ("核心输出", "连续的证据度量 p 值"),
        ("科学定位", "归纳推断：评估本次实验证据强弱"),
        ("阈值态度", "0.05 只是经验参考，拒绝机械一刀切"),
    ]
    for i, (k_txt, v_txt) in enumerate(fisher_rows):
        row_a = ck.smoothstep(i * 0.28, i * 0.28 + 0.45, elapsed) if step == 0 else 1.0
        ry = 296 + i * 38
        label(draw, (lx, ry), k_txt, 16, color(BLUE, row_a), role="sans_bold")
        label(draw, (lx + 92, ry), v_txt, 17, color(WHITE, row_a), role="sans")

    # Right column: Neyman-Pearson (1933)
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        rx = 654
        label(draw, (rx, 218), "奈曼-皮尔逊学派（1933）", 26, color(GOLD, a1), role="sans_bold")
        label(draw, (rx, 254), "假设检验决策论 · Hypothesis Testing", 17, color(MUTED, a1), role="sans")
        np_rows = [
            ("假设设定", "明确对立的 H0 与备择假设 H1"),
            ("核心输出", "二元行动决策：拒绝或不拒绝 H0"),
            ("科学定位", "行为控制：保证长期重复实验错误率"),
            ("阈值态度", "实验前锁死 α、β 与所需样本量 n"),
        ]
        for i, (k_txt, v_txt) in enumerate(np_rows):
            row_a = ck.smoothstep(i * 0.28, i * 0.28 + 0.45, elapsed) if step == 1 else 1.0
            ry = 296 + i * 38
            label(draw, (rx, ry), k_txt, 16, color(GOLD, row_a), role="sans_bold")
            label(draw, (rx + 92, ry), v_txt, 17, color(WHITE, row_a), role="sans")

    # Bottom synthesis strip (aligned clean punctuation spacing)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((96, 474, 1110, 474), fill=FAINT, width=1)
        label(draw, (96, 492), "1950s 后教科书“混合缝合”：", 19, color(CORAL, a2), role="sans_bold")
        label(draw, (358, 493), "事前抄奈曼的 α = 0.05 断头台，事后拿费雪 p 值到处过度解读", 18, color(WHITE, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (96, 540), "2016 美国统计学会（ASA）声明：", 19, color(MINT, a3), role="sans_bold")
        label(draw, (388, 541), "绝不迷信 p < 0.05 开关  →  必报 效应量 + 置信区间 + 事前效能", 18, color(MINT, a3), role="sans_bold")
