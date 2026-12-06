"""Act 1 & Act 2 animated scenes for S2E04 (history through mutual information geometry)."""

import math
from functools import lru_cache

import numpy as np

import cinekit as ck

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
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached real numerical data (100% consistent with sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _bimodal_kl_sim():
    """Real bimodal Gaussian mixture and optimal Forward/Reverse KL Gaussian fits."""
    xs = np.linspace(-6.0, 6.0, 481)
    dx = xs[1] - xs[0]

    def norm_pdf(x, mu, sd):
        return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))

    p_mix = 0.5 * norm_pdf(xs, -2.2, 0.75) + 0.5 * norm_pdf(xs, 2.2, 0.75)
    p_mix /= np.sum(p_mix) * dx

    # Moment matching for forward KL: mu=0, sd=sqrt(2.2^2 + 0.75^2)=2.3243
    sd_fwd = math.sqrt(2.2 ** 2 + 0.75 ** 2)
    q_fwd = norm_pdf(xs, 0.0, sd_fwd)

    # Reverse KL mode-seeking optimum (verified by sim_check.py: mu=2.18, sd=0.77)
    q_rev = norm_pdf(xs, 2.180, 0.770)
    return xs, p_mix, q_fwd, q_rev


# ---------------------------------------------------------------------------
# Scene 1: history (1902 Gibbs -> 1948 Shannon -> 1951 Kullback & Leibler)
# ---------------------------------------------------------------------------


def draw_history(draw, step, elapsed, t):
    heading(draw, "从热力学到比特")
    subheading(draw, "一段跨越半个世纪的“信息度量”接力", "第一幕 · 历史谜题")

    line_y = 454
    xs = [258, 606, 954]
    draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

    if step >= 1:
        p1 = progress(elapsed, 0.75) if step == 1 else 1.0
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=BLUE, width=3)
    if step >= 2:
        p2 = progress(elapsed, 0.75) if step == 2 else 1.0
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=CORAL, width=3)

    people = [
        ("gibbs", "1902", "J. W. 吉布斯", "《统计力学基本原理》", "写下熵的非负不等式雏形", GOLD),
        ("shannon", "1948", "克劳德·香农", "贝尔实验室 · 通信数学理论", "用比特严格定义香农熵 H(P)", BLUE),
        ("kullback", "1951", "所罗门·库尔贝克", "与 R. Leibler 合作发表", "提出分布差异度量 KL 散度", CORAL),
    ]

    for idx, (key, year, name, work, desc, accent) in enumerate(people):
        if idx > step:
            continue
        a = progress(elapsed, 0.65) if idx == step else 1.0
        cx = xs[idx]
        is_active = (idx == step) or (step == 3)

        paste_portrait(
            draw,
            key,
            cx,
            310,
            width=168,
            height=196,
            alpha=a * (1.0 if is_active else 0.78),
            ring_color=accent if is_active else FAINT,
            ring_alpha=175 if is_active else 95,
        )

        # Timeline node dot
        def _dot(d, m, s, _cx=cx, _col=accent, _a=a):
            p0 = m(_cx - 7, line_y - 7)
            p1 = m(_cx + 7, line_y + 7)
            d.ellipse((*p0, *p1), fill=(*_col, int(255 * _a)))
        aa_overlay(draw, (cx - 12, line_y - 12, cx + 12, line_y + 12), _dot)

        label(draw, (cx, line_y - 26), year, 22, color(accent, a), role="math_bold", anchor="ms")
        label(draw, (cx, line_y + 28), name, 22, color(WHITE, a), role="serif_heavy", anchor="ms")
        label(draw, (cx, line_y + 56), work, 16, color(MUTED, a), role="sans", anchor="ms")
        label(draw, (cx, line_y + 82), desc, 16, color(accent if is_active else MUTED, a), role="sans", anchor="ms")

    if step >= 3:
        a3 = progress(elapsed, 0.70)
        formula(
            draw,
            (595, 586),
            r"H(P) \;\to\; D_{\text{KL}}(P ‖ Q) \;\to\; \text{LLM 对齐与单细胞干性}",
            28,
            color(WHITE, a3),
            anchor="mm",
            color_map={"P": BLUE, "H": BLUE, "Q": GOLD, "D": CORAL},
        )


# ---------------------------------------------------------------------------
# Scene 2: coding_puzzle (4-symbol prefix coding: 2.00 vs 1.75 vs 2.625 bit)
# ---------------------------------------------------------------------------


def draw_coding_puzzle(draw, step, elapsed, t):
    heading(draw, "四个符号怎么编？")
    subheading(draw, "从最短二进制码长，看见分布错配的额外代价", "第一幕 · 直觉冲突")

    syms = ["A", "B", "C", "D"]
    probs = [0.50, 0.25, 0.125, 0.125]
    p_strs = ["1/2", "1/4", "1/8", "1/8"]

    # Left: probability distribution P bars (y-axis headroom up to 0.60 so top bar never collides with y_label)
    ax_box = (104, 266, 444, 520)
    y_top_val = 0.60
    draw_axis(
        draw,
        ax_box,
        x_ticks=((0.14, "A"), (0.38, "B"), (0.62, "C"), (0.86, "D")),
        y_ticks=((0.0, "0"), (0.25 / y_top_val, "0.25"), (0.50 / y_top_val, "0.50")),
        y_label="真实分布 P",
    )

    x0, y0, x1, y1 = ax_box
    bar_w = 50
    for i, (sym, pr, pstr) in enumerate(zip(syms, probs, p_strs)):
        cx = x0 + (x1 - x0) * (0.14 + 0.24 * i)
        h_ratio = pr / y_top_val
        grow = progress(elapsed, 0.65) if step == 0 else 1.0
        top_y = y1 - (y1 - y0) * h_ratio * grow
        bar_col = BLUE if step >= 1 else MUTED
        if top_y < y1 - 2:
            draw.rectangle((cx - bar_w / 2, top_y, cx + bar_w / 2, y1 - 2), fill=(*bar_col, 215))
        label(draw, (cx, top_y - 12), pstr, 18, WHITE if step >= 1 else MUTED, role="math_bold", anchor="ms")

    # Right: coding schemes comparison table + average bit-length meter
    rx = 496
    schemes = [
        ("方案一 · 等长码", ["00", "01", "10", "11"], [2, 2, 2, 2], 2.000, MUTED),
        ("方案二 · 按真实 P", ["0", "10", "110", "111"], [1, 2, 3, 3], 1.750, BLUE),
        ("方案三 · 按错误 Q", ["110", "111", "10", "0"], [3, 3, 2, 1], 2.625, CORAL),
    ]

    # Column header (ample gap between scheme name column and column A)
    col_a_x = rx + 216
    col_step = 74
    avg_x = rx + 550
    label(draw, (rx, 232), "编码方案", 18, MUTED)
    for i, sym in enumerate(syms):
        label(draw, (col_a_x + i * col_step, 232), sym, 20, WHITE, role="math_bold", anchor="mt")
    label(draw, (avg_x, 232), "平均码长", 18, MUTED, anchor="mt")
    draw.line((rx, 260, 1110, 260), fill=FAINT, width=1)

    for s_idx, (title, codes, lens, avg, col) in enumerate(schemes):
        if s_idx > step:
            continue
        a = progress(elapsed, 0.55) if s_idx == step else 1.0
        row_y = 290 + s_idx * 84
        is_hi = (s_idx == step) or (step == 3 and s_idx in (1, 2))

        label(draw, (rx, row_y + 4), title, 18, color(col if is_hi else MUTED, a), role="sans_bold")
        for i, (code, ln) in enumerate(zip(codes, lens)):
            cx = col_a_x + i * col_step
            label(draw, (cx, row_y + 2), code, 20, color(WHITE if is_hi else MUTED, a), role="math_bold", anchor="mt")
            label(draw, (cx, row_y + 30), f"{ln} bit", 15, color(col if is_hi else FAINT, a), role="sans", anchor="mt")

        label(
            draw,
            (avg_x, row_y + 8),
            f"{avg:.3f} bit" if avg != 2.0 else "2.00 bit",
            22,
            color(col if is_hi else MUTED, a),
            role="math_bold",
            anchor="mt",
        )
        draw.line((rx, row_y + 60, 1110, row_y + 60), fill=(30, 42, 60), width=1)

    # Step 3: highlight the extra 0.875 bit cost bar cleanly below table (avoiding mascot on right)
    if step >= 3:
        a3 = progress(elapsed, 0.65)
        by = 566
        bx0 = 496
        scale_px = 196.0  # 2.625 * 196 = 514.5 px -> ends at 1010.5 < 1090!
        w_opt = 1.750 * scale_px * a3
        w_ext = 0.875 * scale_px * a3
        if w_opt > 1.0:
            draw.rectangle((bx0, by, bx0 + w_opt, by + 26), fill=(*BLUE, 220))
        if w_ext > 1.0:
            draw.rectangle((bx0 + w_opt, by, bx0 + w_opt + w_ext, by + 26), fill=(*CORAL, 235))
        if a3 > 0.35:
            label(draw, (bx0 + w_opt * 0.5, by + 13), "最优 1.750 bit", 16, INK, role="sans_bold", anchor="mm")
            label(draw, (bx0 + w_opt + w_ext * 0.5, by + 13), "+0.875 bit", 16, INK, role="math_bold", anchor="mm")
        label(draw, (bx0, by - 28), "多付出的 0.875 bit 学费 =", 19, color(CORAL, a3), role="sans_bold", anchor="lm")
        formula(
            draw,
            (bx0 + 244, by - 28),
            r"D_{\text{KL}}(P ‖ Q)",
            23,
            color(CORAL, a3),
            anchor="lm",
            color_map={"P": BLUE, "Q": GOLD, "D": CORAL},
        )


# ---------------------------------------------------------------------------
# Scene 3: shannon_entropy (axioms -> -log2 p -> H(P) + binary entropy curve)
# ---------------------------------------------------------------------------


def draw_shannon_entropy(draw, step, elapsed, t):
    heading(draw, "香农熵：不确定性的度量")
    subheading(draw, "两条公理锁定对数形式，求期望即得压缩底线", "第二幕 · 核心推导")

    # Left column: axiomatic derivation
    lx = 92
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (lx, 228), "公理 1 · 越稀罕，信息量越大", 21, color(WHITE if step == 0 else MUTED, a0), role="sans_bold")
    label(draw, (lx, 266), "公理 2 · 独立事件同时发生，信息量相加", 21, color(WHITE if step == 0 else MUTED, a0), role="sans_bold")
    formula(
        draw,
        (lx + 16, 314),
        r"I(p_1 \cdot p_2) = I(p_1) + I(p_2)",
        29,
        color(BLUE if step == 0 else MUTED, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (lx, 366), "唯一连续解（自信息，单位 bit）：", 19, color(MUTED, a1))
        formula(
            draw,
            (lx + 16, 412),
            r"I(p) = -\log_2 p",
            36,
            color(WHITE if step == 1 else MUTED, a1),
        )

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (lx, 466), "对所有可能结果求期望 → 香农熵：", 19, color(BLUE, a2), role="sans_bold")
        formula(
            draw,
            (lx + 16, 526),
            r"H(P) = -\sum_i p_i \log_2 p_i",
            38,
            color(WHITE, a2),
        )

    # Right column: binary entropy concave curve H(p)
    ax_box = (660, 246, 1086, 502)
    draw_axis(
        draw,
        ax_box,
        x_ticks=((0.0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1")),
        y_ticks=((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")),
        x_label="正面概率 p",
        y_label="二元熵 H(p) [bit]",
    )

    x0, y0, x1, y1 = ax_box
    ps = np.linspace(1e-4, 1.0 - 1e-4, 240)
    hs = -(ps * np.log2(ps) + (1.0 - ps) * np.log2(1.0 - ps))

    curve_alpha = 0.40 if step < 2 else (progress(elapsed, 0.70) if step == 2 else 1.0)
    if step >= 3:
        # Smooth scanning point along H(p) highlighting p=0.5 peak
        phase = ck.clamp(elapsed / 3.8, 0.0, 1.0)
        p_cur = 0.08 + 0.42 * ck.ease_in_out_cubic(min(1.0, phase * 1.45))
        if phase > 0.72:
            p_cur = 0.50 + 0.34 * math.sin((phase - 0.72) * math.pi * 1.1)
    else:
        p_cur = 0.50
    h_cur = -(p_cur * math.log2(p_cur) + (1.0 - p_cur) * math.log2(1.0 - p_cur))

    def _paint_binary_h(d, m, s):
        pts = [m(x0 + (x1 - x0) * float(p), y1 - (y1 - y0) * float(h)) for p, h in zip(ps, hs)]
        # Soft area fill under H(p)
        poly = [m(x0, y1)] + pts + [m(x1, y1)]
        d.polygon(poly, fill=(*BLUE, int(36 * curve_alpha)))
        d.line(pts, fill=(*BLUE, int(245 * curve_alpha)), width=3 * s)

        if step >= 3:
            # Peak vertical guide at p=0.5
            px_half = x0 + (x1 - x0) * 0.5
            draw_dashed_line(d, m(px_half, y1), m(px_half, y0), (*GOLD, 165), width=2 * s, dash=8 * s, gap=6 * s)
            # Moving dot
            cx_d = x0 + (x1 - x0) * p_cur
            cy_d = y1 - (y1 - y0) * h_cur
            draw_dashed_line(d, m(cx_d, y1), m(cx_d, cy_d), (*MINT, 150), width=2 * s, dash=6 * s, gap=5 * s)
            r = 7 * s
            cx_m, cy_m = m(cx_d, cy_d)
            d.ellipse((cx_m - r, cy_m - r, cx_m + r, cy_m + r), fill=(*MINT, 255), outline=(*WHITE, 255), width=2 * s)

    aa_overlay(draw, (x0 - 10, y0 - 14, x1 + 14, y1 + 10), _paint_binary_h)

    if step >= 3:
        label(draw, (x1, y0 - 12), "峰值 1.00 bit (p=0.5)", 17, GOLD, role="sans_bold", anchor="rb")
        label(
            draw,
            (x0 + (x1 - x0) * 0.5, 588),
            f"当前 p = {p_cur:.2f}  →  H(p) = {h_cur:.2f} bit",
            19,
            MINT,
            role="sans_bold",
            anchor="ms",
        )


# ---------------------------------------------------------------------------
# Scene 4: cross_entropy_kl (H(P,Q) = H(P) + D_KL(P||Q) & link to S2E01)
# ---------------------------------------------------------------------------


def draw_cross_entropy_kl(draw, step, elapsed, t):
    heading(draw, "交叉熵与 KL 散度")
    subheading(draw, "猜错分布时，总码长 = 固有不确定性 + 额外错配代价", "第二幕 · 核心推导")

    # Top formulas
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    label(draw, (96, 224), "按猜测分布 Q 分配码长，去编码真实分布 P：", 20, color(MUTED, a0))
    formula(
        draw,
        (96, 274),
        r"H(P, Q) = -\sum_i p_i \log_2 q_i",
        38,
        color(WHITE if step == 0 else MUTED, a0),
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(
            draw,
            (96, 356),
            r"D_{\text{KL}}(P ‖ Q) = H(P, Q) - H(P) = \sum_i p_i \log_2 \frac{p_i}{q_i}",
            36,
            color(WHITE if step == 1 else MUTED, a1),
            color_map={"P": BLUE, "p": BLUE, "H": BLUE, "Q": GOLD, "q": GOLD, "D": CORAL},
        )

    # Step 2: crisp proportional decomposition bar for the 4-symbol example
    if step >= 2:
        a2 = progress(elapsed, 0.65) if step == 2 else 1.0
        bx0, by0, bh = 96, 434, 42
        scale_px = 340.0  # 2.625 * 340 = 892.5 px -> ends at 988.5 < 1090!
        w_h = 1.750 * scale_px * a2
        w_kl = 0.875 * scale_px * a2

        # Outer thin bracket showing total H(P, Q) = 2.625 bit
        total_w = w_h + w_kl
        draw.line((bx0, by0 - 12, bx0 + total_w, by0 - 12), fill=GOLD, width=2)
        label(draw, (bx0 + total_w * 0.5, by0 - 20), "交叉熵 H(P, Q) = 2.625 bit", 19, GOLD, role="sans_bold", anchor="ms")

        if w_h > 1.0:
            draw.rectangle((bx0, by0, bx0 + w_h, by0 + bh), fill=(*BLUE, 225))
        if w_kl > 3.0:
            draw.rectangle((bx0 + w_h + 2, by0, bx0 + total_w, by0 + bh), fill=(*CORAL, 235))
        if a2 > 0.35:
            label(draw, (bx0 + w_h * 0.5, by0 + bh * 0.5), "香农熵 H(P) = 1.750 bit", 19, INK, role="sans_bold", anchor="mm")
            label(draw, (bx0 + w_h + w_kl * 0.5, by0 + bh * 0.5), "KL 散度 = 0.875 bit", 19, INK, role="sans_bold", anchor="mm")

    # Step 3: connect cleanly to S2E01 MLE / LLM cross-entropy training
    if step >= 3:
        a3 = progress(elapsed, 0.60)
        label(draw, (96, 514), "衔接 S2E01 · 当真实数据分布 P 固定，H(P) 为常数：", 20, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (96, 566),
            r"\argmin_{\theta}\, H(P, Q_{\theta}) = \argmin_{\theta}\, D_{\text{KL}}(P ‖ Q_{\theta})",
            34,
            color(WHITE, a3),
            color_map={"P": BLUE, "H": BLUE, "Q": GOLD, "D": CORAL, "θ": CORAL},
        )


# ---------------------------------------------------------------------------
# Scene 5: gibbs_proof (ln u <= u - 1 tangent geometry + 4-step proof)
# ---------------------------------------------------------------------------


def draw_gibbs_proof(draw, step, elapsed, t):
    heading(draw, "Gibbs 不等式：零跳步证明")
    subheading(draw, "一条切线护航整个信息论：为什么 KL 散度永远非负", "第二幕 · 核心定理")

    # Left: 4-step zero-skip algebraic proof
    lx = 88
    steps_tex = [
        (r"-D_{\text{KL}}(P ‖ Q) = \sum_i p_i \ln \frac{q_i}{p_i}", 262, 32),
        (r"\le \sum_i p_i \left(\frac{q_i}{p_i} - 1\right)", 344, 32),
        (r"= \sum_i q_i - \sum_i p_i = 1 - 1 = 0", 422, 31),
        (r"\Rightarrow\; D_{\text{KL}}(P ‖ Q) \ge 0 \quad (\text{当且仅当 } P = Q \text{ 取等})", 494, 28),
    ]

    if step == 0:
        a0 = progress(elapsed, 0.55)
        label(draw, (lx, 250), "待证目标（Gibbs 不等式）：", 22, color(MUTED, a0))
        formula(
            draw,
            (lx, 312),
            r"D_{\text{KL}}(P ‖ Q) \ge 0",
            44,
            color(WHITE, a0),
            color_map={"P": BLUE, "Q": GOLD, "D": CORAL},
        )
        label(draw, (lx, 386), "即：用任何错误分布 Q 编码，", 22, color(WHITE, a0))
        label(draw, (lx, 422), "平均码长绝不会短于真实熵 H(P)。", 22, color(BLUE, a0), role="sans_bold")
    else:
        # Step 1 shows tangent inequality on left header + geometry on right
        if step >= 1:
            a1 = progress(elapsed, 0.55) if step == 1 else 1.0
            label(draw, (lx, 204), "核心引理（严格上凸切线）：", 18, color(GOLD, a1), role="sans_bold")
            if step == 1:
                formula(draw, (lx + 240, 212), r"\ln u \le u - 1", 28, color(GOLD, a1))
            else:
                formula(draw, (lx + 240, 212), r"\ln u \le u - 1", 26, color(MUTED, 1.0))

        # Step 2 reveals lines 0 & 1; Step 3 reveals lines 2 & 3
        max_line = -1 if step == 1 else (1 if step == 2 else 3)
        for idx in range(max_line + 1):
            expr, yy, sz = steps_tex[idx]
            is_new = (step == 2 and idx in (0, 1)) or (step == 3 and idx in (2, 3))
            is_focus = is_new or (step == 4 and idx == 3)
            a_l = progress(elapsed, 0.55) if is_new else 1.0
            base_c = MINT if idx == 3 else (WHITE if is_focus else MUTED)
            formula(
                draw,
                (lx, yy),
                expr,
                sz,
                color(base_c, a_l),
                color_map={"P": BLUE, "p": BLUE, "Q": GOLD, "q": GOLD, "D": CORAL},
            )

    if step >= 4:
        a4 = progress(elapsed, 0.60)
        label(draw, (lx, 546), "顺推（换底成立）· 令 Q 为均匀分布 U：", 18, color(MINT, a4), role="sans_bold")
        formula(
            draw,
            (lx + 340, 558),
            r"H(P) \le \log_2 K",
            31,
            color(MINT, a4),
        )

    # Right: smooth antialiased geometry of y = ln(u) and tangent y = u - 1 at (1, 0)
    ax_box = (728, 226, 1110, 502)
    x0, y0, x1, y1 = ax_box
    u_min, u_max = 0.08, 3.2
    v_min, v_max = -2.2, 2.2

    def to_px(u, v):
        px = x0 + (u - u_min) / (u_max - u_min) * (x1 - x0)
        py = y1 - (v - v_min) / (v_max - v_min) * (y1 - y0)
        return px, py

    # Draw zero axes cleanly
    zx, zy = to_px(0.08, 0.0)
    draw.line((x0, zy, x1, zy), fill=FAINT, width=2)
    draw.line((x0, y0, x0, y1), fill=FAINT, width=2)
    label(draw, (x1 - 4, zy + 18), "u", 18, MUTED, role="math_it", anchor="rt")
    label(draw, (x0 + 8, y0 - 4), "y", 18, MUTED, role="math_it", anchor="lt")

    for tick_u in (1, 2, 3):
        tx, _ = to_px(tick_u, 0.0)
        draw.line((tx, zy - 4, tx, zy + 4), fill=FAINT, width=2)
        dx_t = -10 if tick_u == 1 else 0
        label(draw, (tx + dx_t, zy + 24), str(tick_u), 16, MUTED, role="sans", anchor="ms")

    geom_alpha = 0.35 if step == 0 else (progress(elapsed, 0.65) if step == 1 else 1.0)
    us = np.linspace(0.12, 3.15, 220)
    lns = np.log(us)
    tans = us - 1.0

    # Animated test point u = q/p oscillating gently around 1
    u_probe = 1.0 + 1.15 * math.sin(t * 0.75) if step >= 1 else 1.0
    u_probe = ck.clamp(u_probe, 0.25, 2.75)

    def _paint_tangent(d, m, s):
        # Gap fill between ln(u) and u - 1
        pts_ln = [m(*to_px(float(u), float(v))) for u, v in zip(us, lns)]
        pts_tan = [m(*to_px(float(u), float(v))) for u, v in zip(us, tans)]
        d.polygon(pts_tan + list(reversed(pts_ln)), fill=(*CORAL, int(34 * geom_alpha)))

        # Tangent line y = u - 1 (gold dashed)
        p_t0 = m(*to_px(0.12, -0.88))
        p_t1 = m(*to_px(3.15, 2.15))
        draw_dashed_line(d, p_t0, p_t1, (*GOLD, int(235 * geom_alpha)), width=3 * s, dash=10 * s, gap=6 * s)

        # Curve y = ln(u) (ice blue glow)
        d.line(pts_ln, fill=(*BLUE, int(250 * geom_alpha)), width=3 * s)

        # Vertical gap indicator at u_probe
        if step >= 1:
            p_lo = m(*to_px(u_probe, math.log(u_probe)))
            p_hi = m(*to_px(u_probe, u_probe - 1.0))
            d.line((*p_lo, *p_hi), fill=(*CORAL, int(210 * geom_alpha)), width=2 * s)
            r0 = 4 * s
            d.ellipse((p_lo[0] - r0, p_lo[1] - r0, p_lo[0] + r0, p_lo[1] + r0), fill=(*BLUE, 255))
            d.ellipse((p_hi[0] - r0, p_hi[1] - r0, p_hi[0] + r0, p_hi[1] + r0), fill=(*GOLD, 255))

        # Tangent touch point (1, 0)
        p10 = m(*to_px(1.0, 0.0))
        rt = 7 * s
        d.ellipse((p10[0] - rt, p10[1] - rt, p10[0] + rt, p10[1] + rt), fill=(*MINT, int(255 * geom_alpha)), outline=(*WHITE, 255), width=2 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_tangent)

    tx_tan, ty_tan = to_px(2.55, 1.85)
    label(draw, (tx_tan - 20, ty_tan - 8), "y = u − 1", 18, color(GOLD, geom_alpha), role="math_bold", anchor="rm")
    tx_ln, ty_ln = to_px(2.85, math.log(2.85))
    label(draw, (tx_ln - 10, ty_ln + 18), "y = ln u", 18, color(BLUE, geom_alpha), role="math_bold", anchor="rt")
    p10_x, p10_y = to_px(1.0, 0.0)
    label(draw, (p10_x + 12, p10_y + 24), "唯一切点 (1, 0)", 16, color(MINT, geom_alpha), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 6: kl_asymmetry (discrete asymmetry + bimodal Forward vs Reverse KL)
# ---------------------------------------------------------------------------


def draw_kl_asymmetry(draw, step, elapsed, t):
    heading(draw, "前向 KL 与反向 KL：截然相反的性格")
    subheading(draw, "不对称不是缺陷，它直接决定模型“覆盖全域”还是“绝不踩禁区”", "第二幕 · 几何直觉")

    if step == 0:
        a0 = progress(elapsed, 0.55)
        label(draw, (96, 232), "离散反例 · 令 P = (0.8, 0.2)，Q = (0.5, 0.5)：", 22, color(WHITE, a0), role="sans_bold")
        formula(
            draw,
            (120, 312),
            r"D_{\text{KL}}(P ‖ Q) = 0.278\;\text{bit}",
            40,
            color(BLUE, a0),
            color_map={"P": BLUE, "Q": GOLD, "D": CORAL},
        )
        formula(
            draw,
            (120, 404),
            r"D_{\text{KL}}(Q ‖ P) = 0.322\;\text{bit}",
            40,
            color(GOLD, a0),
            color_map={"P": BLUE, "Q": GOLD, "D": CORAL},
        )
        formula(
            draw,
            (120, 498),
            r"D_{\text{KL}}(P ‖ Q) \neq D_{\text{KL}}(Q ‖ P)",
            38,
            color(CORAL, a0),
            color_map={"P": BLUE, "Q": GOLD, "D": CORAL},
        )
        label(draw, (680, 326), "不满足对称性", 26, color(CORAL, a0), role="serif_heavy")
        label(draw, (680, 372), "因此称为“散度”而非数学距离。", 21, color(MUTED, a0))
        label(draw, (680, 424), "调换 P 和 Q 的位置，", 21, color(WHITE, a0))
        label(draw, (680, 458), "优化行为会出现本质分化。", 21, color(MINT, a0), role="sans_bold")
        return

    xs, p_mix, q_fwd, q_rev = _bimodal_kl_sim()
    y_max = 0.56

    def _draw_panel(box, title_prefix, title_tex, subtitle, q_curve, q_col, panel_alpha, show_q, note_text):
        x0, y0, x1, y1 = box
        mid_x = (x0 + x1) * 0.5
        label(draw, (mid_x - 16, y0 - 50), title_prefix, 22, color(q_col, panel_alpha), role="serif_heavy", anchor="rm")
        formula(
            draw,
            (mid_x - 8, y0 - 50),
            title_tex,
            23,
            color(q_col, panel_alpha),
            anchor="lm",
            color_map={"P": BLUE, "Q": GOLD, "D": q_col},
        )
        label(draw, (mid_x, y0 - 16), subtitle, 17, color(MUTED, panel_alpha), role="sans", anchor="ms")
        draw_axis(draw, box, x_ticks=((0.17, "−4"), (0.5, "0"), (0.83, "+4")), show_y=False)

        def to_px(xv, yv):
            px = x0 + (xv + 6.0) / 12.0 * (x1 - x0)
            py = y1 - (yv / y_max) * (y1 - y0)
            return px, py

        def _paint(d, m, s):
            pts_p = [m(*to_px(float(x), float(y))) for x, y in zip(xs, p_mix)]
            d.polygon([m(x0, y1)] + pts_p + [m(x1, y1)], fill=(*BLUE, int(44 * panel_alpha)))
            d.line(pts_p, fill=(*BLUE, int(235 * panel_alpha)), width=3 * s)

            if show_q:
                pts_q = [m(*to_px(float(x), float(y))) for x, y in zip(xs, q_curve)]
                d.polygon([m(x0, y1)] + pts_q + [m(x1, y1)], fill=(*q_col, int(52 * panel_alpha)))
                d.line(pts_q, fill=(*q_col, int(250 * panel_alpha)), width=3 * s)

        aa_overlay(draw, (x0 - 4, y0 - 4, x1 + 4, y1 + 4), _paint)
        if show_q and note_text:
            label(draw, (mid_x, y1 + 52), note_text, 18, color(q_col, panel_alpha), role="sans_bold", anchor="ms")

    # Left panel: Forward KL (mean-seeking / mode-covering)
    _draw_panel(
        (92, 274, 540, 504),
        "前向 KL：",
        r"\min\, D_{\text{KL}}(P ‖ Q)",
        "权重是 P：绝不敢漏掉 P>0 的地方",
        q_fwd,
        GOLD,
        1.0 if step == 2 else (0.85 if step >= 3 else 0.70),
        show_q=(step >= 2),
        note_text="拉宽盖住双峰，却在零密度谷底铺满概率",
    )

    # Right panel: Reverse KL (mode-seeking / zero-forcing)
    _draw_panel(
        (604, 274, 1052, 504),
        "反向 KL：",
        r"\min\, D_{\text{KL}}(Q ‖ P)",
        "权重是 Q：绝不敢踩进 P≈0 的禁区",
        q_rev,
        MINT,
        1.0 if step >= 3 else 0.60,
        show_q=(step >= 3),
        note_text="宁可放弃另一峰，精准锁定单一高密度峰",
    )

    # Legend at top right
    label(draw, (94, 588), "蓝线：真实双峰分布 P", 17, BLUE, role="sans")
    if step >= 4:
        a4 = progress(elapsed, 0.55)
        label(draw, (340, 588), "→ 大模型对齐 RLHF 正是利用反向 KL “绝不踩进禁区” 的特性！", 19, color(MINT, a4), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 7: mutual_info (3B1B Venn diagram + I(X;Y) = D_KL(P(X,Y) || P(X)P(Y)))
# ---------------------------------------------------------------------------


def draw_mutual_info(draw, step, elapsed, t):
    heading(draw, "互信息：KL 散度的几何化身")
    subheading(draw, "联合分布离“完全独立”有多远，就是两个变量共享的信息量", "第二幕 · 信息几何")

    # Left: classic 3B1B Venn diagram with gentle breathing / merging animation
    vcx, vcy, r_c = 340, 392, 134
    sep = 165.0 - 75.0 * (progress(elapsed, 0.85) if step == 0 else 1.0)
    x_l, x_r = vcx - sep * 0.5, vcx + sep * 0.5

    def _paint_venn(d, m, s):
        # Left circle H(X)
        xl0, yl0 = m(x_l - r_c, vcy - r_c)
        xl1, yl1 = m(x_l + r_c, vcy + r_c)
        d.ellipse((xl0, yl0, xl1, yl1), fill=(*BLUE, 48), outline=(*BLUE, 235), width=3 * s)

        # Right circle H(Y)
        xr0, yr0 = m(x_r - r_c, vcy - r_c)
        xr1, yr1 = m(x_r + r_c, vcy + r_c)
        d.ellipse((xr0, yr0, xr1, yr1), fill=(*GOLD, 44), outline=(*GOLD, 235), width=3 * s)

        # Highlight intersection lens for I(X; Y)
        if sep < 2.0 * r_c - 8:
            dx_half = sep * 0.5
            theta_max = math.acos(ck.clamp(dx_half / r_c, -1.0, 1.0))
            angs = np.linspace(-theta_max, theta_max, 70)
            arc_r = [m(x_l + r_c * math.cos(a), vcy + r_c * math.sin(a)) for a in angs]
            arc_l = [m(x_r - r_c * math.cos(a), vcy - r_c * math.sin(a)) for a in angs]
            lens_alpha = int(120 * (progress(elapsed, 0.65) if step == 1 else (1.0 if step >= 1 else 0.45)))
            d.polygon(arc_r + arc_l, fill=(*MINT, lens_alpha))

    aa_overlay(draw, (80, 220, 600, 560), _paint_venn)

    label(draw, (x_l - 48, vcy - 10), "H(X|Y)", 21, BLUE, role="math_bold", anchor="mm")
    label(draw, (x_r + 48, vcy - 10), "H(Y|X)", 21, GOLD, role="math_bold", anchor="mm")
    label(draw, (vcx, vcy - 10), "I(X;Y)", 23, MINT if step >= 1 else WHITE, role="math_bold", anchor="mm")
    label(draw, (x_l - 34, vcy - r_c - 22), "H(X)", 22, BLUE, role="math_bold", anchor="ms")
    label(draw, (x_r + 34, vcy - r_c - 22), "H(Y)", 22, GOLD, role="math_bold", anchor="ms")
    label(draw, (vcx, vcy + r_c + 28), "整体并集 = 联合熵 H(X, Y)", 18, MUTED, role="sans", anchor="ms")

    # Right: formulas + BSC(0.1) concrete numbers
    rx = 612
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    formula(
        draw,
        (rx, 266),
        r"I(X; Y) = D_{\text{KL}}(P(X,Y) ‖ P(X)P(Y))",
        29,
        color(WHITE if step == 0 else MUTED, a0),
        color_map={"P": BLUE, "I": MINT, "D": CORAL},
    )

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(
            draw,
            (rx, 338),
            r"= H(X) - H(X | Y) = H(X) + H(Y) - H(X, Y)",
            28,
            color(WHITE if step == 1 else MUTED, a1),
            color_map={"X": BLUE, "Y": GOLD},
        )

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(
            draw,
            (rx, 412),
            r"I(X; Y) \ge 0 \quad (\text{独立} \iff I = 0)",
            31,
            color(MINT, a2),
        )

    if step >= 3:
        a3 = progress(elapsed, 0.60)
        label(draw, (rx, 470), "数值示例（10% 翻转二元信道）：", 18, color(MUTED, a3))
        label(
            draw,
            (rx, 502),
            "H(X)=1.00  ·  H(X|Y)=0.469  →  I(X;Y)=0.531 bit",
            19,
            color(WHITE, a3),
            role="math_bold",
        )
        label(draw, (rx, 542), "→ S4E05 对比学习 InfoNCE 的理论地基", 19, color(VIOLET, a3), role="sans_bold")
