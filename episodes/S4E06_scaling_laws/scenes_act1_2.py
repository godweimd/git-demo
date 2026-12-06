"""Act I & Act II scene drawers for S4E06: Scaling Laws of Foundation Models.

Scenes:
  1. zipf_power_law_hook        — 1935 Zipf log-log straight line, scale invariance, 1951 Shannon portrait & timeline
  2. loss_anatomy_6nd           — Forward 2N + Backward 4N = 6ND FLOPs breakdown + L(N,D) = E + A/N^a + B/D^b stack
  3. lagrange_compute_optimal   — Zero-skip Lagrange multiplier proof -> golden balance + (N,D) contour tangency
  4. optimal_exponents_envelope — Closed-form a, b exponents + multi-scale training curves forming golden envelope
  5. why_power_laws_spectrum    — Heavy-tailed spectrum tail-integral proof + empirical slopes -(gamma-1) & manifold d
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
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_star_hi,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    shannon_portrait,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: 1935 Zipf Law, Scale Invariance & 1951 Shannon Entropy Floor
# ---------------------------------------------------------------------------
def draw_zipf_power_law_hook(draw, step, elapsed, t):
    heading(draw, "1935 · 齐夫定律与双对数直线", size=44)
    if step < 3:
        subheading(draw, "算力放大百万倍，损失为何偏偏走出笔直斜线？", "幂律 · Scale Invariance")
    else:
        subheading(draw, "从语言词频与信息熵底板，到现代大模型缩放法则", "1935 → 1951 → 2020 → 2022")

    p = progress(elapsed, 0.55)
    z = sim_data()["zipf"]
    ranks = z["ranks"]
    ideal = z["ideal_freq"]
    corpus = z["corpus_freq"]

    if step <= 2:
        box = (122, 250, 600, 524)
        x0, y0, x1, y1 = box
        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "1"), (0.25, "10"), (0.5, "100"), (0.75, "1k"), (1.0, "10k")],
            y_ticks=[(0.0, "1e-5"), (0.5, "1e-3"), (1.0, "0.1")],
            x_label="词频排名 r（对数）",
            y_label="词频 f(r)（对数）",
        )

        def _pt(r_val, f_val):
            u = math.log10(max(1.0, r_val)) / 4.0
            v = (math.log10(max(1e-6, f_val)) - (-5.2)) / ((-0.7) - (-5.2))
            return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

        draw_frac = progress(elapsed, 2.2) if step == 0 else 1.0
        p_a = _pt(10.0, ideal[11])
        p_b = _pt(100.0, ideal[22])

        def _paint_zipf(d, m, s):
            n_show = max(2, int(len(ranks) * draw_frac))
            line_pts = [m(*_pt(ranks[i], ideal[i])) for i in range(n_show)]
            draw_glow_polyline_hi(d, line_pts, GOLD, s, width=3.0, alpha=238, glow=True)

            # Live luminous scale probe gliding across the 4-decade power law in step 0
            if step == 0 and elapsed >= 1.2:
                u_probe = 0.08 + 0.84 * (0.5 - 0.5 * math.cos((elapsed - 1.2) * 0.45))
                r_pr = 10.0 ** (4.0 * u_probe)
                f_pr = 0.105 * (r_pr ** (-z["exponent"]))
                prx, pry = _pt(r_pr, f_pr)
                draw_dashed_line(d, m(prx, pry), m(prx, y1), (*GOLD, 95), width=max(1, int(1.4 * s)), dash=5 * s, gap=4 * s)
                draw_dashed_line(d, m(prx, pry), m(x0, pry), (*GOLD, 95), width=max(1, int(1.4 * s)), dash=5 * s, gap=4 * s)
                draw_star_hi(d, *m(prx, pry), 7.5 * s, GOLD, s, alpha=235)

            if step >= 1:
                sc_prog = progress(elapsed, 2.8) if step == 1 else 1.0
                for i in range(0, len(ranks), 2):
                    item_u = i / max(1, len(ranks) - 1)
                    if item_u > sc_prog + 0.02:
                        continue
                    dot_a = int(225 * min(1.0, (sc_prog - item_u + 0.08) / 0.10))
                    px, py = _pt(ranks[i], corpus[i])
                    if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                        mp = m(px, py)
                        rr = (3.8 + 0.4 * math.sin(t * 2.2 + i * 0.35)) * s
                        d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), fill=(*VIOLET, dot_a))

            if step == 2:
                p_h = progress(elapsed, 1.3)
                p_v = progress(elapsed - 1.2, 1.3)
                p_corner = (p_b[0], p_a[1])
                if p_h > 0.01:
                    hx = p_a[0] + (p_corner[0] - p_a[0]) * p_h
                    draw_dashed_line(d, m(*p_a), m(hx, p_a[1]), (*BLUE, int(235 * p_h)), width=max(1, int(2.0 * s)), dash=7 * s, gap=5 * s)
                if p_v > 0.01:
                    vy = p_corner[1] + (p_b[1] - p_corner[1]) * p_v
                    draw_dashed_line(d, m(*p_corner), m(p_corner[0], vy), (*MINT, int(235 * p_v)), width=max(1, int(2.0 * s)), dash=7 * s, gap=5 * s)
                pulse = 1.0 + 0.14 * math.sin(t * 3.0)
                for idx_h, pt_h in enumerate((p_a, p_b)):
                    dot_p = p_h if idx_h == 0 else p_v
                    if dot_p > 0.05:
                        mp = m(*pt_h)
                        rr = 5.5 * pulse * s
                        d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), fill=(*GOLD, int(245 * dot_p)))

        aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_zipf)

        if step == 2:
            p_h = progress(elapsed, 1.3)
            p_v = progress(elapsed - 1.2, 1.3)
            if p_h > 0.05:
                label(draw, ((p_a[0] + p_b[0]) * 0.5, p_a[1] - 18), "×10 倍排名", 16, color(BLUE, p_h), role="sans_bold", anchor="mm")
            if p_v > 0.05:
                label(draw, (p_b[0] + 14, (p_a[1] + p_b[1]) * 0.5), "等比下降", 16, color(MINT, p_v), role="sans_bold", anchor="lm")

        rx = 664
        a_hdr = progress(elapsed, 0.8) if step == 0 else 1.0
        a_pow = progress(elapsed - 2.0, 0.9) if step == 0 else 1.0
        a_log = progress(elapsed - 5.2, 0.9) if step == 0 else 1.0
        label(draw, (rx, 246), "自然界的双对数直线：幂律（Power Law）", 22, color(GOLD, a_hdr), role="sans_bold")
        if a_pow > 0.02:
            formula(draw, (rx, 306), r"f(r) \;\propto\; r^{-s}", 34, color(WHITE, a_pow), anchor="lm")
        if a_log > 0.02:
            label(draw, (rx, 354), "两边取对数，曲线拉直成斜率为 −s 的直线：", 18, color(MUTED, a_log))
            formula(draw, (rx, 404), r"\log f(r) \;=\; -s \log r + c", 28, color(VIOLET, a_log * (1.0 if step >= 1 else 0.72)), anchor="lm")

        if step >= 2:
            a_si = progress(elapsed - 1.8, 0.9)
            if a_si > 0.02:
                draw.line((rx, 444, rx + (1138 - rx) * a_si, 444), fill=FAINT, width=1)
                label(draw, (rx, 462), "统计物理核心对称性：尺度不变性", 20, color(MINT, a_si), role="sans_bold")
                formula(draw, (rx, 514), r"f(\lambda x) \;=\; \lambda^{-s} f(x)", 30, color(WHITE, a_si), anchor="lm")
    else:
        port = shannon_portrait(154, 186)
        a_port = progress(elapsed, 1.0)
        paste_portrait(draw, port, 196, 330, alpha=a_port, ring_color=GOLD)
        label(draw, (196, 442), "克劳德·香农（1951）", 19, color(WHITE, a_port), role="sans_bold", anchor="mm")
        label(draw, (196, 468), "测算自然语言不可约熵底板 E", 16, color(CORAL, a_port), role="sans", anchor="mm")
        label(draw, (196, 494), "MIT 1958 · Public Domain", 14, color(MUTED, a_port), role="sans", anchor="mm")

        # Staggered timeline synced to narration: 1935 (0.2s) -> 1951 (1.2s) -> 2020 (5.5s) -> 2022 (8.2s)
        tx0, tx1, ty = 370, 1130, 344
        line_prog = min(1.0, 0.38 * progress(elapsed, 1.6) + 0.62 * progress(elapsed - 4.8, 4.2))
        draw.line((tx0, ty, tx0 + (tx1 - tx0) * line_prog, ty), fill=FAINT, width=3)
        milestones = [
            (0.06, 0.2, "1935", "齐夫定律", "语言词频重尾幂律", VIOLET),
            (0.35, 1.0, "1951", "香农语言熵", "锁定不可约下界 E", CORAL),
            (0.66, 5.4, "2020", "Kaplan", "大模型神经缩放法则", BLUE),
            (0.95, 8.0, "2022", "Chinchilla", "算力最优黄金配比", GOLD),
        ]
        for u, t0_m, yr, title_m, desc_m, col in milestones:
            mp_i = progress(elapsed - t0_m, 0.85)
            mx = tx0 + (tx1 - tx0) * u
            if mp_i > 0.02:
                # Subtle breathing ring around the currently highlighted milestone
                pulse_r = 7 + (2.5 if 0.0 <= elapsed - t0_m <= 3.5 else 0.8) * (0.5 + 0.5 * math.sin(t * 3.0))
                draw.ellipse((mx - pulse_r - 3, ty - pulse_r - 3, mx + pulse_r + 3, ty + pulse_r + 3), fill=color(col, 0.22 * mp_i))
                draw.ellipse((mx - 7, ty - 7, mx + 7, ty + 7), fill=color(col, mp_i))
                label(draw, (mx, ty - 34), yr, 24, color(col, mp_i), role="math_bold", anchor="mm")
                label(draw, (mx, ty + 34), title_m, 20, color(WHITE, mp_i), role="sans_bold", anchor="mm")
                label(draw, (mx, ty + 62), desc_m, 16, color(MUTED, mp_i), role="sans", anchor="mm")

        a_eq = progress(elapsed - 9.8, 1.0)
        if a_eq > 0.02:
            formula(
                draw,
                (745, 508),
                r"L(N, D) \;=\; E \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}",
                34,
                color(WHITE, a_eq),
                anchor="mm",
            )


# ---------------------------------------------------------------------------
# Scene 2: Loss Anatomy & Why C ≈ 6ND FLOPs (Translucent 3B1B luminous bars)
# ---------------------------------------------------------------------------
def draw_loss_anatomy_6nd(draw, step, elapsed, t):
    heading(draw, "损失三分解与算力总账 6ND", size=44)
    subheading(draw, "每训练一个词元，每个参数精确消耗多少次浮点运算？", "C ≈ 6ND · 三项误差分解")

    p = progress(elapsed, 0.55)

    lx = 92
    label(draw, (lx, 224), "一笔算力总账：单词元 × N 参数", 22, GOLD, role="sans_bold")
    formula(draw, (lx, 282), r"C \;\approx\; 6 N D", 38, WHITE, anchor="lm")

    bar_x0, bar_y0, bar_h = 94, 344, 50
    bar_total_w = 468
    w_fwd = bar_total_w * (2.0 / 6.0)
    w_bwd_a = bar_total_w * (2.0 / 6.0)
    w_bwd_w = bar_total_w * (2.0 / 6.0)

    show_detail = 1.0 if step >= 1 else 0.55
    p_fwd = progress(elapsed, 1.0) if step == 1 else (progress(elapsed, 1.2) if step == 0 else 1.0)
    p_bwd1 = progress(elapsed - 3.6, 1.0) if step == 1 else (1.0 if step >= 2 else 0.0)
    p_bwd2 = progress(elapsed - 6.2, 1.0) if step == 1 else (1.0 if step >= 2 else 0.0)

    def _paint_flops_bar(d, m, s):
        wf = w_fwd * p_fwd
        if wf > 2:
            d.rectangle(
                (*m(bar_x0, bar_y0), *m(bar_x0 + wf, bar_y0 + bar_h)),
                fill=(*BLUE, int(68 * show_detail)),
                outline=(*BLUE, int(235 * show_detail)),
                width=max(2, int(2.0 * s)),
            )
        if step >= 1 and p_bwd1 > 0.02:
            wb1 = w_bwd_a * p_bwd1
            x1_s = bar_x0 + w_fwd + 6
            d.rectangle(
                (*m(x1_s, bar_y0), *m(x1_s + wb1, bar_y0 + bar_h)),
                fill=(*VIOLET, int(68 * show_detail)),
                outline=(*VIOLET, int(235 * show_detail)),
                width=max(2, int(2.0 * s)),
            )
        if step >= 1 and p_bwd2 > 0.02:
            wb2 = w_bwd_w * p_bwd2
            x2_s = bar_x0 + w_fwd + 12 + w_bwd_a
            d.rectangle(
                (*m(x2_s, bar_y0), *m(x2_s + wb2, bar_y0 + bar_h)),
                fill=(*MINT, int(68 * show_detail)),
                outline=(*MINT, int(235 * show_detail)),
                width=max(2, int(2.0 * s)),
            )

    aa_overlay(draw, (bar_x0 - 4, bar_y0 - 4, bar_x0 + bar_total_w + 20, bar_y0 + bar_h + 6), _paint_flops_bar)

    if p_fwd > 0.5:
        label(draw, (bar_x0 + w_fwd * 0.5, bar_y0 + bar_h * 0.5), "前向 2N", 19, color(WHITE, show_detail * p_fwd), role="sans_bold", anchor="mm")
    if step >= 1:
        if p_bwd1 > 0.5:
            label(draw, (bar_x0 + w_fwd + 6 + w_bwd_a * 0.5, bar_y0 + bar_h * 0.5), "激活梯度 2N", 17, color(WHITE, p_bwd1), role="sans_bold", anchor="mm")
        if p_bwd2 > 0.5:
            label(draw, (bar_x0 + w_fwd + 12 + w_bwd_a + w_bwd_w * 0.5, bar_y0 + bar_h * 0.5), "权重梯度 2N", 17, color(WHITE, p_bwd2), role="sans_bold", anchor="mm")

        b1 = progress(elapsed - 1.0, 0.8) if step == 1 else 1.0
        b2 = progress(elapsed - 4.8, 0.8) if step == 1 else 1.0
        b3 = progress(elapsed - 9.0, 0.8) if step == 1 else 1.0
        if b1 > 0.02:
            label(draw, (lx, 422), "• 前向传播：矩阵乘加（Multiply-Add）≈ 2N FLOPs", 18, color(BLUE, b1))
        if b2 > 0.02:
            label(draw, (lx, 456), "• 反向传播：对输入与权重各求一次矩阵乘 ≈ 4N FLOPs", 18, color(MINT, b2))
        if b3 > 0.02:
            label(draw, (lx, 492), "• 累计 D 个训练词元 → 总算力预算 C ≈ 6ND", 19, color(GOLD, b3), role="sans_bold")

    draw.line((602, 224, 602, 548), fill=FAINT, width=1)

    rx = 642
    # Pace the 3 right-hand loss blocks sequentially with narration in step 2: E (2.0s) -> A/N^a (7.2s) -> B/D^b (11.5s)
    r_hdr = progress(elapsed, 0.9) if step == 2 else (0.36 if step == 1 else 0.25)
    a_E = max(0.32, progress(elapsed - 1.8, 1.0)) if step == 2 else 0.28
    a_N = max(0.32, progress(elapsed - 7.0, 1.0)) if step == 2 else 0.28
    a_D = max(0.32, progress(elapsed - 11.2, 1.0)) if step == 2 else 0.28
    # Gentle active rim pulse while each block is being spoken about
    pulse_E = 1.0 + (0.28 * (0.5 + 0.5 * math.sin(t * 4.0)) if step == 2 and 1.8 <= elapsed <= 7.2 else 0.0)
    pulse_N = 1.0 + (0.28 * (0.5 + 0.5 * math.sin(t * 4.0)) if step == 2 and 7.0 <= elapsed <= 11.4 else 0.0)
    pulse_D = 1.0 + (0.28 * (0.5 + 0.5 * math.sin(t * 4.0)) if step == 2 and 11.2 <= elapsed <= 16.5 else 0.0)

    label(draw, (rx, 224), "交叉熵损失的三块积木", 22, color(WHITE, max(0.42, r_hdr)), role="sans_bold")
    formula(draw, (rx, 284), r"L(N, D) \;=\; E \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}", 32, color(WHITE, max(0.42, r_hdr)), anchor="lm")

    col_x0, col_x1 = 656, 744
    y_bot = 542
    h_E = 78
    h_N = 64
    h_D = 64
    gap = 7

    y_E_top = y_bot - h_E
    y_N_bot = y_E_top - gap
    y_N_top = y_N_bot - h_N
    y_D_bot = y_N_top - gap
    y_D_top = y_D_bot - h_D

    def _paint_loss_stack(d, m, s):
        d.rectangle((*m(col_x0, y_E_top), *m(col_x1, y_bot)), fill=(*CORAL, min(115, int(68 * a_E * pulse_E))), outline=(*CORAL, int(238 * a_E)), width=max(2, int(2.2 * s)))
        d.rectangle((*m(col_x0, y_N_top), *m(col_x1, y_N_bot)), fill=(*BLUE, min(115, int(68 * a_N * pulse_N))), outline=(*BLUE, int(238 * a_N)), width=max(2, int(2.2 * s)))
        d.rectangle((*m(col_x0, y_D_top), *m(col_x1, y_D_bot)), fill=(*MINT, min(115, int(68 * a_D * pulse_D))), outline=(*MINT, int(238 * a_D)), width=max(2, int(2.2 * s)))
        draw_dashed_line(d, m(col_x0 - 12, y_E_top), m(col_x1 + 12, y_E_top), (*CORAL, int(225 * a_E)), width=max(2, int(2.0 * s)), dash=5 * s, gap=4 * s)

    aa_overlay(draw, (col_x0 - 16, y_D_top - 8, col_x1 + 16, y_bot + 8), _paint_loss_stack)

    bar_cx = (col_x0 + col_x1) * 0.5
    formula(draw, (bar_cx, (y_D_top + y_D_bot) * 0.5), r"B/D^\beta", 18, color(MINT, a_D), anchor="mm", color_map={})
    formula(draw, (bar_cx, (y_N_top + y_N_bot) * 0.5), r"A/N^\alpha", 18, color(BLUE, a_N), anchor="mm", color_map={})
    formula(draw, (bar_cx, (y_E_top + y_bot) * 0.5), r"E", 24, color(CORAL, a_E), anchor="mm", color_map={})

    ax_lbl = 768
    label(draw, (ax_lbl, y_D_top + 10), "有限数据统计误差", 19, color(MINT, a_D), role="sans_bold")
    label(draw, (ax_lbl, y_D_top + 36), "数据量 D → ∞ 时趋近于 0", 16, color(MUTED, a_D))

    label(draw, (ax_lbl, y_N_top + 10), "有限模型容量误差", 19, color(BLUE, a_N), role="sans_bold")
    label(draw, (ax_lbl, y_N_top + 36), "参数量 N → ∞ 时趋近于 0", 16, color(MUTED, a_N))

    label(draw, (ax_lbl, y_E_top + 14), "不可约自然语言熵底板", 19, color(CORAL, a_E), role="sans_bold")
    label(draw, (ax_lbl, y_E_top + 42), "香农信息下界：神明也无法越过", 16, color(MUTED, a_E))


# ---------------------------------------------------------------------------
# Scene 3: Zero-Skip Lagrange Multiplier Optimal Allocation + Tangent Contour
# ---------------------------------------------------------------------------
def draw_lagrange_compute_optimal(draw, step, elapsed, t):
    heading(draw, "拉格朗日求解最优算力分配", size=44)
    subheading(draw, "零跳步推导：固定预算 6ND = C 下如何平衡参数与词元", "Golden Balance · 黄金平衡式")

    p = progress(elapsed, 0.55)
    lg = sim_data()["lagrange"]

    # Left half: Generous breathing room between headings and fraction numerators!
    lx = 88
    a0 = p if step == 0 else 1.0
    label(draw, (lx, 206), "① 优化目标与算力约束", 18, color(GOLD, a0), role="sans_bold")
    formula(draw, (lx, 260), r"\min_{N,D}\; E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \quad \text{s.t.}\; 6ND = C", 22, color(WHITE, a0), anchor="lm")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (lx, 306), "② 构造拉格朗日函数并求偏导", 18, color(VIOLET, a1), role="sans_bold")
        formula(draw, (lx, 344), r"\mathcal{L} = E + AN^{-\alpha} + BD^{-\beta} + \lambda(6ND - C)", 21, color(WHITE, a1), anchor="lm")

    if step >= 2:
        a2 = p if step == 2 else 1.0
        formula(draw, (lx, 398), r"\frac{\partial \mathcal{L}}{\partial N}=0 \;\Rightarrow\; \alpha \frac{A}{N^\alpha} = 6\lambda ND = \lambda C", 22, color(BLUE, a2), anchor="lm")
        formula(draw, (lx, 452), r"\frac{\partial \mathcal{L}}{\partial D}=0 \;\Rightarrow\; \beta \frac{B}{D^\beta} = 6\lambda ND = \lambda C", 22, color(MINT, a2), anchor="lm")

    if step >= 3:
        a3 = p
        draw.line((lx, 488, 594, 488), fill=GOLD, width=2)
        label(draw, (lx, 500), "③ 黄金平衡恒等式（两边同等于 λC）", 18, color(GOLD, a3), role="sans_bold")
        formula(draw, (lx, 560), r"\alpha \cdot \frac{A}{N^\alpha} \;=\; \beta \cdot \frac{B}{D^\beta}", 29, color(GOLD, a3), anchor="lm")

    box = (662, 240, 1072, 512)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "100M"), (0.333, "1B"), (0.667, "10B"), (1.0, "100B")],
        y_ticks=[(0.0, "10B"), (0.5, "100B"), (1.0, "1T")],
        x_label="参数量 N（对数）",
        y_label="训练词元 D（对数）",
    )

    def _to_px(logN, logD):
        u = (logN - 8.0) / (11.0 - 8.0)
        v = (logD - 10.0) / (12.2 - 10.0)
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    logN_s = math.log10(lg["N_star"])
    logD_s = math.log10(lg["D_star"])

    def _paint_contour(d, m, s):
        c_cols = [MINT, BLUE, VIOLET, FAINT]
        c_alphas = [235, 150, 120, 95]
        for idx, cnt in enumerate(lg["contours"]):
            pts = []
            for ln, ld in cnt["points"]:
                px, py = _to_px(ln, ld)
                if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                    pts.append(m(px, py))
            if len(pts) >= 2:
                col = c_cols[min(idx, len(c_cols) - 1)]
                is_tan = idx == 0
                draw_glow_polyline_hi(
                    d,
                    pts,
                    col,
                    s,
                    width=2.5 if is_tan else 1.8,
                    alpha=c_alphas[min(idx, len(c_alphas) - 1)],
                    glow=is_tan,
                )

        logND = math.log10(lg["C0"] / 6.0)
        clipped = []
        for k_i in range(41):
            ln = 8.4 + (11.1 - 8.4) * (k_i / 40.0)
            ld = logND - ln
            px, py = _to_px(ln, ld)
            if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                clipped.append(m(px, py))
        if len(clipped) >= 2:
            draw_glow_polyline_hi(d, clipped, GOLD, s, width=2.8, alpha=235, glow=True)

        sx, sy = _to_px(logN_s, logD_s)
        if step >= 3:
            offset = (1.0 - p) * 0.70 * math.cos(t * 2.0)
            cur_ln = logN_s + offset
            cur_ld = logND - cur_ln
            cx, cy = _to_px(cur_ln, cur_ld)
            draw_star_hi(d, *m(cx, cy), 11.0 * s, GOLD, s, alpha=250)
            draw_dashed_line(d, m(sx, sy), m(sx, y1), (*BLUE, int(170 * p)), width=max(1, int(1.5 * s)), dash=5 * s, gap=4 * s)
            draw_dashed_line(d, m(sx, sy), m(x0, sy), (*MINT, int(170 * p)), width=max(1, int(1.5 * s)), dash=5 * s, gap=4 * s)
        else:
            slide = 0.58 * math.sin(t * 1.1)
            cur_ln = logN_s + slide
            cur_ld = logND - cur_ln
            cx, cy = _to_px(cur_ln, cur_ld)
            if x0 + 4 <= cx <= x1 - 4 and y0 + 4 <= cy <= y1 - 4:
                mp = m(cx, cy)
                rr = 5.5 * s
                d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), fill=(*GOLD, 225))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_contour)

    label(draw, (1072, 228), "损失更低 ↗", 16, MINT, role="sans_bold", anchor="rb")
    label(draw, (856, 256), "固定算力线 6ND = C", 15, GOLD, role="sans_bold", anchor="lm")
    if step >= 3:
        sx, sy = _to_px(logN_s, logD_s)
        # Clean open corridor right of the golden line, well below both top labels
        tx_a = sx + 40
        ty_a = sy - 26
        label(draw, (tx_a, ty_a), "相切最优点 (N*, D*)", 16, color(GOLD, p), role="sans_bold", anchor="lm")
        label(draw, (tx_a, ty_a + 23), f"N*={lg['N_star']/1e9:.2f}B, D*={lg['D_star']/1e9:.0f}B", 15, color(WHITE, p), role="sans", anchor="lm")
        label(draw, (tx_a, ty_a + 46), f"平衡值 = {lg['balance_val']:.4f}", 15, color(MINT, p), role="sans", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 4: Closed-Form Exponents & Multi-Scale Lower Envelope
# ---------------------------------------------------------------------------
def draw_optimal_exponents_envelope(draw, step, elapsed, t):
    heading(draw, "最优幂指数与包络线定理", size=44)
    subheading(draw, "代入 D = C/(6N) 一步求闭式解，托出金色算力下包络", "a + b = 1 · Lower Envelope")

    p = progress(elapsed, 0.55)
    lg = sim_data()["lagrange"]

    lx = 88
    a0 = p if step == 0 else 1.0
    label(draw, (lx, 214), "① 将 D = C/(6N) 代入黄金平衡式", 18, color(MINT, a0), role="sans_bold")
    formula(draw, (lx, 268), r"\alpha A N^{-\alpha} \;=\; \beta B \left(\frac{C}{6N}\right)^{-\beta}", 25, color(WHITE, a0), anchor="lm")

    if step >= 1:
        a1 = progress(elapsed, 0.9) if step == 1 else 1.0
        a1_ab = progress(elapsed - 4.2, 0.9) if step == 1 else 1.0
        label(draw, (lx, 318), "② 合并 N 的幂次，开 (α + β) 次方", 18, color(BLUE, a1), role="sans_bold")
        formula(draw, (lx, 364), r"N^{\alpha+\beta} \propto C^\beta \;\Rightarrow\; N^* \propto C^a,\; D^* \propto C^b", 23, color(WHITE, a1), anchor="lm")
        if a1_ab > 0.02:
            formula(draw, (lx, 426), r"a = \frac{\beta}{\alpha+\beta}, \quad b = \frac{\alpha}{\alpha+\beta}, \quad a + b = 1", 25, color(GOLD, a1_ab), anchor="lm")

    if step >= 2:
        # Pace step 2: let narration dwell on a, b, a+b=1 first (0-6s), then reveal ③ at 6.2s!
        a2_line = progress(elapsed - 5.2, 0.8) if step == 2 else 1.0
        a2 = progress(elapsed - 6.0, 1.0) if step == 2 else 1.0
        if a2_line > 0.02:
            draw.line((lx, 470, lx + (594 - lx) * a2_line, 470), fill=FAINT, width=1)
        if a2 > 0.02:
            label(draw, (lx, 484), "③ 代回损失函数，导出算力最优前沿", 18, color(GOLD, a2), role="sans_bold")
            formula(draw, (lx, 542), r"L_{\text{opt}}(C) - E \;\propto\; C^{-\frac{\alpha\beta}{\alpha+\beta}}", 30, color(GOLD, a2), anchor="lm")

    box = (662, 240, 1072, 512)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "1e18"), (0.333, "1e20"), (0.667, "1e22"), (1.0, "1e24")],
        y_ticks=[(0.0, "0.1"), (0.5, "0.4"), (1.0, "1.6")],
        x_label="训练算力 C（FLOPs，对数）",
        y_label="超额损失 L − E（对数）",
    )

    def _to_px(logC, logExc):
        u = (logC - 18.0) / (24.5 - 18.0)
        v = (logExc - (-1.05)) / (0.28 - (-1.05))
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    env_curves = lg["envelope_curves"]
    env_line = lg["envelope_line"]
    curve_palette = [VIOLET, BLUE, MINT, CORAL]

    # Step 3 (04:09-04:27): sweep the 4 fixed-N curves sequentially (0..6.2s), then draw golden envelope (6.2..10.2s)
    env_frac = progress(elapsed - 6.2, 3.6) if step == 3 else 0.0

    def _paint_envelope(d, m, s):
        if step < 3:
            n_curves_show = 2 if step == 0 else (3 if step == 1 else 3)
            for idx in range(n_curves_show):
                c_obj = env_curves[idx]
                col = curve_palette[idx % len(curve_palette)]
                pts = [m(*_to_px(lc, le)) for lc, le in c_obj["points"] if x0 + 2 <= _to_px(lc, le)[0] <= x1 - 2 and y0 + 2 <= _to_px(lc, le)[1] <= y1 - 2]
                c_frac = progress(elapsed - idx * 1.4, 2.0) if step == 0 else 1.0
                n_p = max(2, int(len(pts) * c_frac))
                if n_p >= 2:
                    draw_glow_polyline_hi(d, pts[:n_p], col, s, width=2.2, alpha=165 if step == 2 else 210, glow=False)
            return

        # Step 3: Draw golden envelope beam smoothly sweeping across 1e18 -> 1e24
        if env_frac > 0.02:
            pts_e = [m(*_to_px(lc, le)) for lc, le in env_line if x0 + 2 <= _to_px(lc, le)[0] <= x1 - 2 and y0 + 2 <= _to_px(lc, le)[1] <= y1 - 2]
            n_e = max(2, int(len(pts_e) * env_frac))
            draw_glow_polyline_hi(d, pts_e[:n_e], GOLD, s, width=3.0, alpha=238, glow=True)

        # Sweep all 4 fixed-N curves sequentially in step 3 (0.0s, 1.4s, 2.8s, 4.2s)
        for idx, c_obj in enumerate(env_curves):
            col = curve_palette[idx % len(curve_palette)]
            c_prog = progress(elapsed - idx * 1.4, 1.8)
            if c_prog <= 0.02:
                continue
            pts = [m(*_to_px(lc, le)) for lc, le in c_obj["points"] if x0 + 2 <= _to_px(lc, le)[0] <= x1 - 2 and y0 + 2 <= _to_px(lc, le)[1] <= y1 - 2]
            n_p = max(2, int(len(pts) * c_prog))
            if n_p >= 2:
                draw_glow_polyline_hi(d, pts[:n_p], col, s, width=2.5, alpha=232, glow=False)
            tx, ty = _to_px(c_obj["C_opt_log10"], c_obj["excess_opt_log10"])
            dot_u = (c_obj["C_opt_log10"] - 18.0) / 6.5
            if x0 + 2 <= tx <= x1 - 2 and y0 + 2 <= ty <= y1 - 2 and env_frac >= dot_u * 0.92:
                mp = m(tx, ty)
                hr = (8.5 + 2.2 * math.sin(t * 2.4 + idx * 1.1)) * s
                d.ellipse((mp[0] - hr, mp[1] - hr, mp[0] + hr, mp[1] + hr), fill=(*GOLD, 65))
                rr = 4.8 * s
                d.ellipse((mp[0] - rr, mp[1] - rr, mp[0] + rr, mp[1] + rr), fill=(*GOLD, 252))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_envelope)

    # Anchor each model size label cleanly above its own tangency point / arm — unambiguous 1-to-1 pairing!
    n_lbl = len(env_curves) if step >= 3 else (3 if step >= 1 else 2)
    lbl_offsets = [(82, 16), (18, -26), (18, -26), (12, -26)]
    for idx in range(n_lbl):
        c_obj = env_curves[idx]
        lbl_a = progress(elapsed - idx * 1.4 - 0.8, 0.6) if step == 3 else (0.75 if step == 2 else 1.0)
        if lbl_a <= 0.02:
            continue
        tx, ty = _to_px(c_obj["C_opt_log10"], c_obj["excess_opt_log10"])
        dx_l, dy_l = lbl_offsets[idx]
        label(draw, (tx + dx_l, ty + dy_l), c_obj["name"], 15, color(curve_palette[idx % len(curve_palette)], lbl_a), role="sans_bold", anchor="mm")

    if step >= 3:
        a_env_lbl = progress(elapsed - 9.2, 0.9)
        if a_env_lbl > 0.02:
            label(draw, (852, 490), f"金色下包络线：斜率 = −{lg['envelope_exp']:.3f}", 16, color(GOLD, a_env_lbl), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 5: Why Power Laws? Heavy-Tailed Feature Spectrum Integral & Manifold d
# ---------------------------------------------------------------------------
def draw_why_power_laws_spectrum(draw, step, elapsed, t):
    heading(draw, "为什么误差恰好服从幂律？", size=44)
    subheading(draw, "重尾特征谱积分一步证明，再看数据流形的本征维数 d", "Tail Integral · Manifold Dimension")

    p = progress(elapsed, 0.55)
    sp = sim_data()["spectrum"]
    bars = sp["bars_gamma_1_6"]
    curves = sp["curves"]

    bx0, by0, bx1, by1 = 104, 240, 566, 396
    draw_axis(
        draw,
        (bx0, by0, bx1, by1),
        x_ticks=[(0.04, "1"), (0.33, "N"), (0.94, "k → ∞")],
        y_ticks=[(0.0, "0")],
        x_label="",
        y_label="特征方差谱（重尾衰减）",
    )
    # True Cambria Math subscript λ₁ on y-axis top tick!
    draw.line((bx0 - 6, by0, bx0, by0), fill=FAINT, width=2)
    formula(draw, (bx0 - 12, by0), r"\lambda_1", 18, MUTED, anchor="rm", color_map={})

    cut_k = 9
    bw = (bx1 - bx0 - 20) / len(bars)
    cx = bx0 + 10 + cut_k * bw - bw * 0.14

    def _paint_spectrum(d, m, s):
        bar_sweep = progress(elapsed, 3.2) if step == 0 else 1.0
        for i, val in enumerate(bars):
            u_b = i / max(1, len(bars) - 1)
            grow = min(1.0, max(0.0, (bar_sweep - u_b * 0.75) / 0.25)) if step == 0 else 1.0
            if grow <= 0.01:
                continue
            x = bx0 + 10 + i * bw
            bh = max(2.0, val * (by1 - by0 - 12) * grow)
            learned = i < cut_k
            col = MINT if learned else CORAL
            alpha_b = 225 if (step >= 1) else 175
            if step == 0:
                alpha_b = int(155 + 45 * math.sin(t * 2.2 - i * 0.28))
            elif not learned and step >= 2:
                alpha_b = int(195 + 48 * math.sin(t * 2.6 - i * 0.18))
            d.rectangle((*m(x, by1 - bh), *m(x + bw * 0.72, by1)), fill=(*col, alpha_b))

        cut_prog = progress(elapsed - 0.6, 1.2) if step == 1 else (1.0 if step >= 2 else 0.0)
        if cut_prog > 0.02:
            y_end = by0 + 8 + (by1 - (by0 + 8)) * cut_prog
            draw_dashed_line(d, m(cx, by0 + 8), m(cx, y_end), (*GOLD, 235), width=max(2, int(2.2 * s)), dash=6 * s, gap=4 * s)

    aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_spectrum)

    # Right-aligned cleanly left of the x=N dashed line, zero overlap with k=1 bar or dashed line
    a_lbl_sp = progress(elapsed - 1.2, 0.8) if step == 1 else (1.0 if step >= 2 else 0.0)
    if a_lbl_sp > 0.02:
        label(draw, (cx - 12, 264), "已捕获前 N 项", 15, color(MINT, a_lbl_sp), role="sans_bold", anchor="rm")
        label(draw, (425, 294), "未学到的长尾残差 → 积分！", 16, color(CORAL, a_lbl_sp), role="sans_bold", anchor="mm")

    if step >= 2:
        a2_eq = progress(elapsed - 1.2, 1.0) if step == 2 else 1.0
        a2_con = progress(elapsed - 5.2, 0.9) if step == 2 else 1.0
        if a2_eq > 0.02:
            formula(
                draw,
                (92, 474),
                r"\sum_{k=N+1}^{\infty} k^{-\gamma} \;\approx\; \int_N^\infty k^{-\gamma}\,dk \;=\; \frac{1}{\gamma - 1}\, N^{-(\gamma - 1)}",
                25,
                color(WHITE, a2_eq),
                anchor="lm",
            )
        if a2_con > 0.02:
            label(draw, (92, 540), "结论：重尾特征谱经尾积分后，损失严格服从幂律下降！", 18, color(GOLD, a2_con), role="sans_bold")
    else:
        a_lk = progress(elapsed - 0.8, 1.0) if step == 1 else progress(elapsed - 2.0, 1.0)
        if a_lk > 0.02:
            formula(draw, (92, 474), r"\lambda_k \;=\; c \cdot k^{-\gamma} \quad (\gamma > 1)", 28, color(VIOLET, a_lk * (1.0 if step == 1 else 0.72)), anchor="lm")
            label(draw, (92, 534), "衔接 S4E03 奇异值谱与 S4E06 齐夫词频：世界天然重尾", 17, color(MUTED, a_lk))

    # Right half: Exact log-linear y-ticks [-5.0, 0.0] -> 1e-5 (0.0), 1e-3 (0.4), 0.1 (0.8), 1.0 (1.0)!
    box_r = (662, 236, 1106, 434)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.0, "5"), (0.5, "80"), (1.0, "1280")],
        y_ticks=[(0.0, "1e-5"), (0.4, "1e-3"), (0.8, "0.1"), (1.0, "1.0")],
        x_label="保留特征数 N（对数）",
        y_label="截断尾误差（对数）",
    )

    def _r_pt(logN, logE):
        u = (logN - 0.65) / (3.15 - 0.65)
        v = (logE - (-5.0)) / (0.0 - (-5.0))
        return rx0 + (rx1 - rx0) * u, ry1 - (ry1 - ry0) * v

    g_cols = [GOLD, BLUE, MINT]

    def _paint_verify(d, m, s):
        for idx, c_obj in enumerate(curves):
            if step == 0:
                if idx > 0:
                    continue
                show_f = progress(elapsed - 4.0, 4.5) * 0.55
            elif step == 1:
                if idx > 1:
                    continue
                show_f = 0.70 if idx == 0 else progress(elapsed - 2.5, 4.0) * 0.55
            elif step == 2:
                show_f = progress(elapsed - idx * 1.6, 2.2) * 0.78
            else:
                # Step 3: Sweep each empirical verification line sequentially (0s, 1.8s, 3.6s) to 100%!
                show_f = progress(elapsed - idx * 1.8, 2.0)
            if show_f <= 0.02:
                continue
            pts = []
            for pt in c_obj["points"]:
                px, py = _r_pt(pt["log10_N"], pt["log10_err"])
                if rx0 + 1 <= px <= rx1 - 1 and ry0 + 1 <= py <= ry1 - 1:
                    pts.append(m(px, py))
            n_s = max(2, int(len(pts) * show_f))
            draw_glow_polyline_hi(d, pts[:n_s], g_cols[idx], s, width=2.8, alpha=235 if step >= 3 else 155, glow=True)
            for pt_m in pts[:n_s]:
                rr = 3.4 * s
                d.ellipse((pt_m[0] - rr, pt_m[1] - rr, pt_m[0] + rr, pt_m[1] + rr), fill=(*g_cols[idx], 240))

    aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_verify)

    if step >= 2:
        for idx, c_obj in enumerate(curves):
            a_l = progress(elapsed - idx * 1.8 - 0.6, 0.7) if step == 3 else (0.58 * progress(elapsed - idx * 1.6, 0.8))
            if a_l <= 0.02:
                continue
            ly = 362 + idx * 21
            label(
                draw,
                (rx0 + 16, ly),
                f"γ = {c_obj['gamma']:.1f}  →  实测斜率 {c_obj['empirical_slope']:.2f}",
                15,
                color(g_cols[idx], a_l),
                role="sans_bold",
                anchor="lm",
            )

    if step >= 3:
        a_m2 = progress(elapsed - 6.8, 1.0)
        if a_m2 > 0.02:
            draw.line((662, 502, 662 + (1086 - 662) * a_m2, 502), fill=FAINT, width=1)
            label(draw, (662, 512), "机制二 · 流形维数（Sharma & Kaplan 2022）", 17, color(VIOLET, a_m2), role="sans_bold")
            formula(draw, (662, 566), r"\alpha \;\approx\; \frac{4}{d}", 25, color(GOLD, a_m2), anchor="lm")
            label(draw, (766, 566), "数据本征维数 d 越低，幂律下降越陡", 17, color(WHITE, a_m2), role="sans", anchor="lm")
