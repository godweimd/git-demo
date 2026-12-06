"""Act 1 & Act 2 animated scenes for S3E06 (Smoking Debate through Potential Outcomes)."""

import math

import numpy as np

from .sim_check import cornfield_sensitivity_curve, kidney_stone_simpson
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
    draw_dag_edge_hi,
    draw_dag_node_hi,
    draw_dashed_line,
    formula,
    heading,
    label,
    paste_portrait,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: smoking_debate (1950 Doll & Hill -> 1957 Fisher -> 1959 Cornfield -> Timeline)
# ---------------------------------------------------------------------------


def draw_smoking_debate(draw, step, elapsed, t):
    heading(draw, "吸烟与肺癌：费雪的世纪质疑")
    subheading(draw, "从 1950s 吸烟致癌世纪大辩论，到百年因果推断三大里程碑", "第一幕 · 历史谜题")

    if step <= 2:
        a0 = progress(elapsed, 0.60) if step == 0 else 1.0
        a1 = 0.0 if step == 0 else (progress(elapsed, 0.60) if step == 1 else 1.0)
        a2 = 0.0 if step < 2 else progress(elapsed, 0.60)

        # Left stage: minimalist causal DAG diagram for smoking debate
        p_x = (176, 456)
        p_y = (416, 456)
        p_z = (296, 286)
        r_n = 36

        def _paint_dag(d, m, s):
            # Subtle dashed correlation/causal link X -> Y
            if step == 0:
                draw_dag_edge_hi(d, p_x, p_y, r_n, r_n, m, s, BLUE, alpha=int(240 * a0), width=3.0, pulse_phase=(t * 0.55) % 1.0)
            else:
                draw_dag_edge_hi(d, p_x, p_y, r_n, r_n, m, s, BLUE, alpha=int(180 * a0), width=2.4, dashed=True)

            # Nodes X and Y
            draw_dag_node_hi(d, p_x[0], p_x[1], r_n, m, s, BLUE, alpha=int(250 * a0))
            draw_dag_node_hi(d, p_y[0], p_y[1], r_n, m, s, CORAL, alpha=int(250 * a0))

            # Step 1+: Fisher's hidden genetic confounder Z
            if a1 > 0.02:
                draw_dag_edge_hi(
                    d, p_z, p_x, r_n, r_n, m, s, CORAL, alpha=int(235 * a1), width=2.8,
                    pulse_phase=((t * 0.50) % 1.0) if step == 1 else None,
                )
                draw_dag_edge_hi(
                    d, p_z, p_y, r_n, r_n, m, s, CORAL, alpha=int(235 * a1), width=2.8,
                    pulse_phase=((t * 0.50) % 1.0) if step == 1 else None,
                )
                draw_dag_node_hi(d, p_z[0], p_z[1], r_n, m, s, CORAL, alpha=int(248 * a1), dashed=True)

            # Step 2: Cornfield golden threshold ring around Z
            if a2 > 0.02:
                rr = r_n + 11
                d.ellipse(
                    (*m(p_z[0] - rr, p_z[1] - rr), *m(p_z[0] + rr, p_z[1] + rr)),
                    outline=(*GOLD, int(230 * a2)),
                    width=max(2, int(2.4 * s)),
                )

        aa_overlay(draw, (112, 214, 480, 520), _paint_dag)

        # Node captions
        label(draw, (p_x[0], p_x[1] - 4), "X", 26, color(BLUE, a0), role="math_bold", anchor="mm")
        label(draw, (p_x[0], p_x[1] + 54), "重度吸烟", 17, color(WHITE, a0), role="sans", anchor="mt")

        label(draw, (p_y[0], p_y[1] - 4), "Y", 26, color(CORAL, a0), role="math_bold", anchor="mm")
        label(draw, (p_y[0], p_y[1] + 54), "肺癌风险", 17, color(WHITE, a0), role="sans", anchor="mt")

        label(draw, (296, 484), "观测 RR ≈ 9×" if step == 0 else "相关 = 因果？", 16, color(GOLD if step == 0 else MUTED, a0), role="sans_bold", anchor="mt")

        if a1 > 0.05:
            label(draw, (p_z[0], p_z[1] - 4), "Z", 26, color(CORAL, a1), role="math_bold", anchor="mm")
            label(draw, (p_z[0], p_z[1] - 54), "未知共同基因？（费雪假说）", 16, color(CORAL, a1), role="sans_bold", anchor="mb")
        if a2 > 0.05:
            label(draw, (186, 364), "≥ 9×", 17, color(GOLD, a2), role="math_bold", anchor="rm")
            label(draw, (406, 364), "≥ 9×", 17, color(GOLD, a2), role="math_bold", anchor="lm")

        # Right stage: concise structured historical arc
        rx = 528
        label(draw, (rx, 224), "1950–1959 · 统计学与流行病学的世纪论战", 18, MUTED, role="sans")
        draw.line((rx, 254, 1152, 254), fill=FAINT, width=1)

        label(draw, (rx, 276), "1950 Doll & Hill (BMJ)", 19, color(BLUE, a0), role="sans_bold")
        label(draw, (rx, 306), "重度吸烟者肺癌风险约为不吸烟者的 9 倍以上", 18, color(WHITE, a0), role="sans")

        if step >= 1:
            draw.line((rx, 348, 1152, 348), fill=FAINT, width=1)
            label(draw, (rx, 366), "1957 罗纳德 · 费雪：基因混杂假说", 20, color(CORAL, a1), role="sans_bold")
            label(draw, (rx, 398), "“相关绝非因果”——会不会存在共同基因 Z 同时导致吸烟与肺癌？", 18, color(WHITE, a1), role="sans")

        if step >= 2:
            draw.line((rx, 444, 1152, 444), fill=FAINT, width=1)
            label(draw, (rx, 462), "1959 Cornfield et al. (JNCI) · 数学反击", 20, color(GOLD, a2), role="sans_bold")
            formula(draw, (rx, 506), "RR_{XZ} ≥ 9   且   RR_{ZY} ≥ 9", 24, GOLD, anchor="lm", alpha=a2)
            label(draw, (rx, 536), "未知基因须同时把吸烟与肺癌风险拉高 9 倍以上，几乎不可能", 17, color(MINT, a2), role="sans")
    else:
        # Step 3: Three archival portraits on minimalist timeline
        line_y = 468
        xs = [258, 610, 960]
        draw.line((xs[0], line_y, xs[2], line_y), fill=FAINT, width=2)

        p1 = progress(elapsed, 0.65)
        draw.line((xs[0], line_y, xs[0] + (xs[1] - xs[0]) * p1, line_y), fill=VIOLET, width=3)
        p2 = progress(max(0.0, elapsed - 0.30), 0.65)
        draw.line((xs[1], line_y, xs[1] + (xs[2] - xs[1]) * p2, line_y), fill=GOLD, width=3)

        # Node 1: 1923 Jerzy Neyman
        a0 = progress(elapsed, 0.55)
        paste_portrait(draw, "neyman", xs[0], 314, width=172, height=202, alpha=a0, ring_color=VIOLET, ring_alpha=185)

        def _dot0(d, m, s):
            d.ellipse((*m(xs[0] - 7, line_y - 7), *m(xs[0] + 7, line_y + 7)), fill=(*VIOLET, int(255 * a0)))

        aa_overlay(draw, (xs[0] - 12, line_y - 12, xs[0] + 12, line_y + 12), _dot0)
        label(draw, (xs[0], 492), "1923", 22, color(VIOLET, a0), role="math_bold", anchor="mt")
        label(draw, (xs[0], 522), "耶日 · 奈曼", 21, color(WHITE, a0), role="sans_bold", anchor="mt")
        label(draw, (xs[0], 550), "潜在结果框架奠基", 15, color(MUTED, a0), role="sans", anchor="mt")

        # Node 2: 1957 Ronald Fisher
        a1 = progress(max(0.0, elapsed - 0.22), 0.55)
        paste_portrait(draw, "fisher", xs[1], 314, width=172, height=202, alpha=a1, ring_color=CORAL, ring_alpha=185)

        def _dot1(d, m, s):
            d.ellipse((*m(xs[1] - 7, line_y - 7), *m(xs[1] + 7, line_y + 7)), fill=(*CORAL, int(255 * a1)))

        aa_overlay(draw, (xs[1] - 12, line_y - 12, xs[1] + 12, line_y + 12), _dot1)
        label(draw, (xs[1], 492), "1957", 22, color(CORAL, a1), role="math_bold", anchor="mt")
        label(draw, (xs[1], 522), "罗纳德 · 费雪", 21, color(WHITE, a1), role="sans_bold", anchor="mt")
        label(draw, (xs[1], 550), "混杂质疑与随机化金标准", 15, color(MUTED, a1), role="sans", anchor="mt")

        # Node 3: 1995/2000 Judea Pearl
        a2 = progress(max(0.0, elapsed - 0.48), 0.55)
        paste_portrait(draw, "pearl", xs[2], 314, width=172, height=202, alpha=a2, ring_color=GOLD, ring_alpha=185)

        def _dot2(d, m, s):
            d.ellipse((*m(xs[2] - 7, line_y - 7), *m(xs[2] + 7, line_y + 7)), fill=(*GOLD, int(255 * a2)))

        aa_overlay(draw, (xs[2] - 12, line_y - 12, xs[2] + 12, line_y + 12), _dot2)
        label(draw, (xs[2], 492), "1995 / 2000", 22, color(GOLD, a2), role="math_bold", anchor="mt")
        label(draw, (xs[2], 522), "朱迪亚 · 珀尔", 21, color(WHITE, a2), role="sans_bold", anchor="mt")
        label(draw, (xs[2], 550), "因果图、后门准则与 do-演算", 15, color(MUTED, a2), role="sans", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 2: simpson_kidney (Charig 1986 BMJ 700-Patient Kidney Stone Paradox)
# ---------------------------------------------------------------------------


def draw_simpson_kidney(draw, step, elapsed, t):
    heading(draw, "辛普森悖论：两组全赢，合并反输？")
    subheading(draw, "Charig 等 (1986, BMJ) 700 例肾结石真实临床数据：开放手术 vs 经皮取石术", "第一幕 · 直觉冲突")

    ks = kidney_stone_simpson()
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step == 0 else (progress(elapsed, 0.65) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.65) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.65)

    # Left: Grouped horizontal success-rate bars (Aggregate vs Small vs Large)
    bx0, by0, bx1, by1 = 198, 232, 578, 542
    draw_axis(
        draw,
        (bx0, by0, bx1, by1),
        x_ticks=[(0.0, "60%"), (0.5, "80%"), (1.0, "100%")],
        y_ticks=[],
        x_label="结石清除成功率",
        y_label="组别对比",
        show_y=True,
    )

    def _x_of(rate):
        return bx0 + (bx1 - bx0) * ((rate - 0.60) / 0.40)

    # Legend at top of left axis
    label(draw, (320, 214), "■ 开放手术", 16, BLUE, role="sans_bold", anchor="lm")
    label(draw, (445, 214), "■ 微创 PCNL", 16, MINT, role="sans_bold", anchor="lm")

    rows = [
        ("全部合并\n(n=700)", ks["r_tot_a"], ks["r_tot_b"], "273/350", "289/350", 268, a1, step >= 1),
        ("小结石\n(<2cm)", ks["r_small_a"], ks["r_small_b"], "81/87", "234/270", 374, a2, step >= 2),
        ("大结石\n(≥2cm)", ks["r_large_a"], ks["r_large_b"], "192/263", "55/80", 478, a2, step >= 2),
    ]

    def _paint_bars(d, m, s):
        # Step 0 preview frame: faint baseline guide
        for idx, (_name, ra, rb, _fa, _fb, cy, alp, show) in enumerate(rows):
            if not show or alp <= 0.02:
                continue
            xa = bx0 + (_x_of(ra) - bx0) * alp
            xb = bx0 + (_x_of(rb) - bx0) * alp
            d.rounded_rectangle((*m(bx0, cy - 22), *m(xa, cy - 2)), radius=int(4 * s), fill=(*BLUE, int(230 * alp)))
            d.rounded_rectangle((*m(bx0, cy + 4), *m(xb, cy + 24)), radius=int(4 * s), fill=(*MINT, int(230 * alp)))
            # Highlight winner marker
            if idx == 0 and step >= 1:
                # PCNL wins overall (illusion)
                d.rounded_rectangle((*m(bx0, cy + 4), *m(xb, cy + 24)), radius=int(4 * s), outline=(*CORAL, int(245 * alp)), width=max(2, int(2.2 * s)))
            elif idx > 0 and step >= 2:
                # Open wins both subgroups!
                d.rounded_rectangle((*m(bx0, cy - 22), *m(xa, cy - 2)), radius=int(4 * s), outline=(*GOLD, int(245 * alp)), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (bx0 - 4, by0, bx1 + 20, by1), _paint_bars)

    for idx, (name, ra, rb, fa, fb, cy, alp, show) in enumerate(rows):
        y_lines = name.split("\n")
        dim = 1.0 if show else 0.38
        label(draw, (bx0 - 14, cy - 8), y_lines[0], 17, color(WHITE, dim), role="sans_bold", anchor="rm")
        label(draw, (bx0 - 14, cy + 14), y_lines[1], 14, color(MUTED, dim), role="sans", anchor="rm")
        if show and alp > 0.25:
            xa = _x_of(ra)
            xb = _x_of(rb)
            label(draw, (xa + 8, cy - 12), f"{ra*100:.1f}% ({fa})", 14, color(BLUE, alp), role="math_bold", anchor="lm")
            label(draw, (xb + 8, cy + 14), f"{rb*100:.1f}% ({fb})", 14, color(MINT, alp), role="math_bold", anchor="lm")

    # Right stage: Step 0 staged intro (zero long static pause!) / Step 1-2 reversal / Step 3 Lever
    rx0, ry0, rx1, ry1 = 696, 232, 1138, 512
    if step <= 2:
        rx = 668
        label(draw, (rx, 226), "700 例临床统计表 · 发生了什么？", 20, color(WHITE, a0), role="sans_bold")
        draw.line((rx, 258, 1152, 258), fill=FAINT, width=1)
        a_n = progress(max(0.0, elapsed - 1.2), 0.70) if step == 0 else 1.0
        label(draw, (rx, 278), "总样本：开放手术 350 例  vs  经皮取石 350 例", 18, color(MUTED, a_n), role="sans")

        if step == 0:
            # Staged sample-split visual preview during 13s intro narration so stage stays alive!
            a_card = progress(max(0.0, elapsed - 3.2), 0.75)
            a_q = progress(max(0.0, elapsed - 6.8), 0.75)

            def _paint_intro_split(d, m, s):
                if a_card <= 0.02:
                    return
                w_bar = 210 * a_card
                d.rounded_rectangle((*m(rx, 326), *m(rx + w_bar, 362)), radius=int(5 * s), fill=(*BLUE, int(56 * a_card)), outline=(*BLUE, int(230 * a_card)), width=max(2, int(2.0 * s)))
                d.rounded_rectangle((*m(rx + 236, 326), *m(rx + 236 + w_bar, 362)), radius=int(5 * s), fill=(*MINT, int(56 * a_card)), outline=(*MINT, int(230 * a_card)), width=max(2, int(2.0 * s)))
                # Subtle scan line sweeping across left chart axis to invite attention
                scan_x = bx0 + (bx1 - bx0) * (0.15 + 0.70 * (0.5 + 0.5 * math.sin(t * 1.4)))
                draw_dashed_line(d, m(scan_x, by0 + 12), m(scan_x, by1 - 8), (*FAINT, int(130 * a_card)), width=max(1, int(1.5 * s)), dash=int(7 * s), gap=int(6 * s))

            aa_overlay(draw, (bx0, by0, 1160, by1), _paint_intro_split)
            if a_card > 0.15:
                label(draw, (rx + 105, 344), "开放手术 · 350 例", 16, color(BLUE, a_card), role="sans_bold", anchor="mm")
                label(draw, (rx + 341, 344), "微创 PCNL · 350 例", 16, color(MINT, a_card), role="sans_bold", anchor="mm")
            if a_q > 0.05:
                draw.line((rx, 396, 1152, 396), fill=FAINT, width=1)
                label(draw, (rx, 422), "直觉考题：哪一种手术的结石清除率更高？", 20, color(GOLD, a_q), role="sans_bold")
                label(draw, (rx, 460), "下面先看合并总账，再按结石大小拆开对比……", 17, color(WHITE, a_q), role="sans")

        if step >= 1:
            label(draw, (rx, 324), "看合并总账：", 18, color(MUTED, a1), role="sans")
            label(draw, (rx + 120, 322), "PCNL 82.6% > 开放 78.0%（+4.6%）", 20, color(CORAL, a1), role="sans_bold")
            label(draw, (rx, 354), "表面结论：似乎微创经皮取石术更胜一筹", 17, color(WHITE, a1), role="sans")

        if step >= 2:
            draw.line((rx, 396, 1152, 396), fill=FAINT, width=1)
            label(draw, (rx, 414), "按结石大小拆开：", 18, color(GOLD, a2), role="sans_bold")
            label(draw, (rx, 446), "• 小结石 (<2cm)：开放 93.1% > 微创 86.7%", 18, color(BLUE, a2), role="sans")
            label(draw, (rx, 476), "• 大结石 (≥2cm)：开放 73.0% > 微创 68.8%", 18, color(BLUE, a2), role="sans")
            label(draw, (rx, 512), "辛普森悖论：两个子群体全赢，合并后反而输了！", 19, color(GOLD, a2), role="sans_bold")
    else:
        # Weighted lever plot: x = Small (left) to Large (right), y = Success Rate (60%..100%)
        rx0, ry0, rx1, ry1 = 682, 232, 1118, 506
        draw_axis(
            draw,
            (rx0, ry0, rx1, ry1),
            x_ticks=[(0.20, "小结石 (<2cm)"), (0.80, "大结石 (≥2cm)")],
            y_ticks=[(0.0, "60%"), (0.5, "80%"), (1.0, "100%")],
            x_label="",
            y_label="样本权重杠杆（圆面积 ∝ 病例数）",
            show_y=True,
        )

        x_sm = rx0 + (rx1 - rx0) * 0.20
        x_lg = rx0 + (rx1 - rx0) * 0.80

        def _py(rate):
            return ry1 - (ry1 - ry0) * ((rate - 0.60) / 0.40)

        # Weighted centers of gravity on the lever
        x_avg_a = x_sm * (1 - ks["w_large_a"]) + x_lg * ks["w_large_a"]
        y_avg_a = _py(ks["r_tot_a"])
        x_avg_b = x_sm * ks["w_small_b"] + x_lg * (1 - ks["w_small_b"])
        y_avg_b = _py(ks["r_tot_b"])

        def _paint_lever(d, m, s):
            # Two parallel-ish descending lines (Open above PCNL everywhere!)
            d.line((*m(x_sm, _py(ks["r_small_a"])), *m(x_lg, _py(ks["r_large_a"]))), fill=(*BLUE, int(235 * a3)), width=max(2, int(2.8 * s)))
            d.line((*m(x_sm, _py(ks["r_small_b"])), *m(x_lg, _py(ks["r_large_b"]))), fill=(*MINT, int(235 * a3)), width=max(2, int(2.8 * s)))

            # Bubbles proportional to sqrt(n)
            for cx, cy, n_val, col in (
                (x_sm, _py(ks["r_small_a"]), 87, BLUE),
                (x_lg, _py(ks["r_large_a"]), 263, BLUE),
                (x_sm, _py(ks["r_small_b"]), 270, MINT),
                (x_lg, _py(ks["r_large_b"]), 80, MINT),
            ):
                rad = (math.sqrt(n_val) * 1.35) * a3
                d.ellipse((*m(cx - rad, cy - rad), *m(cx + rad, cy + rad)), fill=(*col, int(86 * a3)), outline=(*col, int(245 * a3)), width=max(2, int(2.2 * s)))

            # Aggregate centroids (showing vertical flip!) with short non-crossing leader lines
            draw_dashed_line(d, m(rx0, y_avg_b), m(x_avg_b, y_avg_b), (*MINT, int(155 * a3)), width=max(1, int(1.5 * s)), dash=int(6 * s), gap=int(5 * s))
            draw_dashed_line(d, m(rx0, y_avg_a), m(x_avg_a, y_avg_a), (*BLUE, int(155 * a3)), width=max(1, int(1.5 * s)), dash=int(6 * s), gap=int(5 * s))
            # Short leader lines to clean color-matched callout positions (staying on own side of curves!)
            d.line((*m(x_avg_b, y_avg_b + 8), *m(x_avg_b - 22, y_avg_b + 40)), fill=(*MINT, int(205 * a3)), width=max(1, int(1.6 * s)))
            d.line((*m(x_avg_a, y_avg_a - 8), *m(x_avg_a + 18, y_avg_a - 44)), fill=(*BLUE, int(205 * a3)), width=max(1, int(1.6 * s)))

            for cx, cy, col in ((x_avg_a, y_avg_a, BLUE), (x_avg_b, y_avg_b, MINT)):
                r_c = 7.5 * a3
                d.polygon([m(cx, cy - r_c), m(cx + r_c, cy), m(cx, cy + r_c), m(cx - r_c, cy)], fill=(*GOLD, int(250 * a3)), outline=(*col, int(250 * a3)))

        aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 16, ry1 + 8), _paint_lever)

        # Clean color-matched callouts strictly on each curve's own side (zero cross-line ambiguity!)
        label(draw, (x_lg + 8, _py(ks["r_large_a"]) + 42), "开放 75% 接大结石", 14, color(BLUE, a3), role="sans_bold", anchor="mt")
        label(draw, (x_sm + 6, _py(ks["r_small_a"]) - 20), "微创 77% 接小结石", 14, color(MINT, a3), role="sans_bold", anchor="lb")
        label(draw, (x_avg_b - 24, y_avg_b + 46), "微创总均 82.6%", 15, color(MINT, a3), role="sans_bold", anchor="mt")
        label(draw, (x_avg_a + 22, y_avg_a - 48), "开放总均 78.0%", 15, color(BLUE, a3), role="sans_bold", anchor="mb")
        label(draw, (658, 560), "结石大小严重拉偏权重 → 必须看因果图才能选对口径", 16, color(CORAL, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 3: causal_ladder (Judea Pearl's Three-Rung Ladder of Causation)
# ---------------------------------------------------------------------------


def draw_causal_ladder(draw, step, elapsed, t):
    heading(draw, "朱迪亚 · 珀尔的因果三阶梯")
    subheading(draw, "为什么再多第一层的大数据，也无法自动跨上第二层因果干预？", "第二幕 · 理论框架")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left: Architectural 3-rung glowing ladder (bottom = Rung 1, mid = Rung 2, top = Rung 3)
    lx0, lx1 = 136, 468
    rung_ys = [516, 386, 256]  # Rung 1 (bottom), Rung 2 (mid), Rung 3 (top)
    rung_cols = [BLUE, GOLD, VIOLET]
    rung_vis = [max(0.28, a1) if step >= 1 else 0.45 * a0, max(0.28, a2) if step >= 2 else 0.25 * a0, max(0.28, a3) if step >= 3 else 0.20 * a0]

    def _paint_ladder(d, m, s):
        # Vertical side rails
        d.line((*m(lx0 + 26, 224), *m(lx0 + 26, 566)), fill=(*FAINT, int(230 * a0)), width=max(2, int(3.0 * s)))
        d.line((*m(lx1 - 26, 224), *m(lx1 - 26, 566)), fill=(*FAINT, int(230 * a0)), width=max(2, int(3.0 * s)))

        # Upward arrow along left rail
        draw_arrow_hi(d, m(lx0 - 8, 540), m(lx0 - 8, 232), (*MUTED, int(190 * a0)), width=max(2, int(2.2 * s)), head_len=12 * s)

        # Rungs as sleek horizontal glowing beams
        for idx, (ry, col, vis) in enumerate(zip(rung_ys, rung_cols, rung_vis)):
            active = (step == idx + 1) or (step == 3 and idx == 2)
            bar_a = int(255 * vis) if active else int(140 * vis)
            d.rounded_rectangle(
                (*m(lx0 + 18, ry - 32), *m(lx1 - 18, ry + 32)),
                radius=int(8 * s),
                fill=(*col, int(bar_a * 0.16)),
                outline=(*col, bar_a),
                width=max(2, int((2.8 if active else 1.8) * s)),
            )

        # Barrier dashed line between Rung 1 and Rung 2 in step 3 (clean break + dark backing behind text!)
        if step >= 3:
            by = 452
            draw_dashed_line(d, m(lx0 - 12, by), m(204, by), (*CORAL, int(235 * a3)), width=max(2, int(2.4 * s)), dash=int(8 * s), gap=int(5 * s))
            draw_dashed_line(d, m(400, by), m(lx1 + 12, by), (*CORAL, int(235 * a3)), width=max(2, int(2.4 * s)), dash=int(8 * s), gap=int(5 * s))
            d.rounded_rectangle((*m(208, by - 13), *m(396, by + 13)), radius=int(4 * s), fill=(*INK, int(235 * a3)))

    aa_overlay(draw, (104, 212, 500, 580), _paint_ladder)

    # Labels inside rungs
    rung_specs = [
        (0, "阶梯 1 · 关联", "P(Y | X)", BLUE),
        (1, "阶梯 2 · 干预", "P(Y | do(X))", GOLD),
        (2, "阶梯 3 · 反事实", "P(Y_x | x', y')", VIOLET),
    ]
    for idx, title_txt, expr_txt, col in rung_specs:
        ry = rung_ys[idx]
        vis = 1.0 if step >= idx + 1 else (0.55 if step == 0 else 0.35)
        label(draw, (302, ry - 15), title_txt, 18, color(col, vis), role="sans_bold", anchor="mm")
        formula(draw, (302, ry + 13), expr_txt, 19, WHITE, anchor="mm", alpha=vis)

    if step >= 3:
        label(draw, (302, 452), "数据无法跨越的鸿沟", 14, color(CORAL, a3), role="sans_bold", anchor="mm")

    # Right stage: Spatially aligned 1-to-1 with left ladder rungs (bottom -> mid -> top reveal!)
    rx = 548
    if step == 0:
        label(draw, (rx, 260), "Judea Pearl · 《为什么》 / Causality (2000)", 19, MUTED, role="sans")
        draw.line((rx, 294, 1140, 294), fill=FAINT, width=1)
        label(draw, (rx, 322), "同样一份观察数据，为什么回答不了“该选哪种手术”？", 22, WHITE, role="sans_bold")
        label(draw, (rx, 368), "因为“看到某件事发生”与“主动改变某件事”，", 20, GOLD, role="sans")
        label(draw, (rx, 404), "在数学上属于完全不同的认知层级。", 20, GOLD, role="sans")
    else:
        # Align horizontally with rung_ys = [516 (bottom), 386 (mid), 256 (top)]
        tiers = [
            (
                1, 474, BLUE, a1,
                "第一层 · 关联（Seeing / 看到）",
                "看到气压计下跌 → 预测要来暴风雨",
                "经典回归、分类与绝大多数深度学习均停留于此",
            ),
            (
                2, 344, GOLD, a2,
                "第二层 · 干预（Doing / 动手做）",
                "强行用手拨动气压计指针 → 绝不会召来暴风雨！",
                "P(Y | do(X)) ≠ P(Y | X)：改变变量会重写分布",
            ),
            (
                3, 214, VIOLET, a3,
                "第三层 · 反事实（Imagining / 假如当初）",
                "“已经吃药病好了，假如当初没吃药还会好吗？”",
                "铁律：没有因果结构假设，大数据永远跨不上第二层",
            ),
        ]
        for req_s, ty, col, alp, head_t, ex_t, note_t in tiers:
            if step < req_s:
                continue
            label(draw, (rx, ty), head_t, 21, color(col, alp), role="sans_bold")
            label(draw, (rx, ty + 32), ex_t, 18, color(WHITE, alp), role="sans")
            label(draw, (rx, ty + 62), note_t, 16, color(MUTED if req_s < 3 else CORAL, alp), role="sans_bold" if req_s == 3 else "sans")
            if req_s == 2 and step >= 2:
                draw.line((rx, ty + 104, 1148, ty + 104), fill=FAINT, width=1)
            if req_s == 3 and step >= 3:
                draw.line((rx, ty + 104, 1148, ty + 104), fill=FAINT, width=1)


# ---------------------------------------------------------------------------
# Scene 4: dag_structures (Chain, Fork, Collider — Information Flow & Conditioning)
# ---------------------------------------------------------------------------


def draw_dag_structures(draw, step, elapsed, t):
    heading(draw, "因果图三大原子结构：链、叉与碰撞")
    subheading(draw, "有向无环图（DAG）中的信息通断法则：为什么不能把所有变量统统丢进回归？", "第二幕 · DAG 规则")

    cols = [
        (242, "1. 链（中介）", "Chain", GOLD, 1),
        (606, "2. 叉（混杂）", "Fork", CORAL, 2),
        (970, "3. 碰撞（对撞）", "Collider", VIOLET, 3),
    ]

    for idx, (cx, cn_name, en_name, accent, req_step) in enumerate(cols):
        if step == 0:
            vis = progress(elapsed, 0.55)
            active = True
            cond_mode = False
        else:
            vis = 1.0 if step >= req_step else 0.28
            active = (step == req_step) or (step > req_step)
            cond_mode = step >= req_step

        # Top column title
        label(draw, (cx, 214), cn_name, 23, color(accent, vis), role="sans_bold", anchor="mt")
        label(draw, (cx, 244), en_name, 16, color(MUTED, vis), role="math", anchor="mt")

        # Node coordinates
        r_n = 26
        if idx == 0:  # Chain: X -> M -> Y
            px, pm, py = (cx - 116, 336), (cx, 336), (cx + 116, 336)
            mid_lbl = "M"
        elif idx == 1:  # Fork: X <- Z -> Y
            px, pm, py = (cx - 104, 386), (cx, 294), (cx + 104, 386)
            mid_lbl = "Z"
        else:  # Collider: X -> C <- Y
            px, pm, py = (cx - 104, 294), (cx, 386), (cx + 104, 294)
            mid_lbl = "C"

        # Determine pulsing animation state
        # Without conditioning: Chain=OPEN, Fork=OPEN, Collider=BLOCKED
        # With conditioning on middle node: Chain=BLOCKED, Fork=BLOCKED, Collider=OPEN (spurious!)
        pulse = (t * 0.65) % 1.0 if active else None

        def _paint_triad(d, m, s, _idx=idx, _px=px, _pm=pm, _py=py, _acc=accent, _vis=vis, _cond=cond_mode, _pulse=pulse):
            a = int(248 * _vis)
            # When middle node has a square conditioning frame (pad = r_n + 8), pull arrow tips outside frame!
            r_mid = (r_n + 14) if _cond else r_n
            if _idx == 0:
                p_flow = _pulse if not _cond else None
                draw_dag_edge_hi(d, _px, _pm, r_n, r_mid, m, s, _acc, alpha=a, width=2.8, pulse_phase=p_flow)
                draw_dag_edge_hi(d, _pm, _py, r_mid, r_n, m, s, _acc, alpha=a, width=2.8, pulse_phase=p_flow)
            elif _idx == 1:
                p_flow = _pulse if not _cond else None
                draw_dag_edge_hi(d, _pm, _px, r_mid, r_n, m, s, _acc, alpha=a, width=2.8, pulse_phase=p_flow)
                draw_dag_edge_hi(d, _pm, _py, r_mid, r_n, m, s, _acc, alpha=a, width=2.8, pulse_phase=p_flow)
            else:
                draw_dag_edge_hi(d, _px, _pm, r_n, r_mid + 3, m, s, _acc, alpha=a, width=3.0)
                draw_dag_edge_hi(d, _py, _pm, r_n, r_mid + 3, m, s, _acc, alpha=a, width=3.0)
                if _cond:
                    # Spurious dashed arc opens between X and Y!
                    draw_dashed_line(d, m(_px[0] + r_n + 6, _px[1]), m(_py[0] - r_n - 6, _py[1]), (*CORAL, a), width=max(2, int(2.6 * s)), dash=int(7 * s), gap=int(5 * s))

            draw_dag_node_hi(d, _px[0], _px[1], r_n, m, s, BLUE, alpha=a)
            draw_dag_node_hi(d, _py[0], _py[1], r_n, m, s, WHITE, alpha=a)
            draw_dag_node_hi(d, _pm[0], _pm[1], r_n, m, s, _acc, alpha=a, controlled=_cond)

        aa_overlay(draw, (cx - 160, 260, cx + 160, 428), _paint_triad)

        label(draw, px, "X", 22, color(BLUE, vis), role="math_bold", anchor="mm")
        label(draw, pm, mid_lbl, 22, color(accent, vis), role="math_bold", anchor="mm")
        label(draw, py, "Y", 22, color(WHITE, vis), role="math_bold", anchor="mm")

        # Vertical dividers between columns
        if idx < 2:
            vx = cx + 182
            draw.line((vx, 224, vx, 578), fill=FAINT, width=1)

        # Bottom rule comparison
        if step >= req_step:
            a_txt = progress(elapsed, 0.50) if step == req_step else 1.0
            draw.line((cx - 148, 444, cx + 148, 444), fill=FAINT, width=1)
            if idx == 0:
                label(draw, (cx, 464), "不控 M：因果通路畅通", 17, color(MINT, a_txt), role="sans", anchor="mt")
                label(draw, (cx, 496), "控住 M：阻断真实效应！", 18, color(CORAL, a_txt), role="sans_bold", anchor="mt")
                label(draw, (cx, 534), "警示：绝不要误控中介变量", 15, color(MUTED, a_txt), role="sans", anchor="mt")
            elif idx == 1:
                label(draw, (cx, 464), "不控 Z：后门打开（假相关）", 17, color(CORAL, a_txt), role="sans", anchor="mt")
                label(draw, (cx, 496), "控住 Z：成功堵死混杂！", 18, color(MINT, a_txt), role="sans_bold", anchor="mt")
                label(draw, (cx, 534), "如：按结石大小 Z 分层控制", 15, color(MUTED, a_txt), role="sans", anchor="mt")
            else:
                label(draw, (cx, 464), "不控 C：天然阻断（独立）", 17, color(MINT, a_txt), role="sans", anchor="mt")
                label(draw, (cx, 496), "控住 C：凭空打开假相关！", 18, color(CORAL, a_txt), role="sans_bold", anchor="mt")
                label(draw, (cx, 534), "Berkson 悖论：忌全塞进回归", 15, color(GOLD, a_txt), role="sans_bold", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 5: backdoor_derivation (Graph Surgery + Backdoor Formula + Kidney Re-calc)
# ---------------------------------------------------------------------------


def draw_backdoor_derivation(draw, step, elapsed, t):
    heading(draw, "图手术与后门准则：把 do(X) 化成可算概率")
    subheading(draw, "剪断指向 X 的混杂箭头 → 三行推导出后门调整公式 → 一锤化解肾结石悖论", "第二幕 · 数学高潮 1")

    ks = kidney_stone_simpson()
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    cut_p = 0.0 if step == 0 else (progress(elapsed, 0.70) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.60)

    # Left: Graph Surgery DAG
    p_z = (276, 268)
    p_x = (156, 444)
    p_y = (396, 444)
    r_n = 34

    def _paint_surgery(d, m, s):
        # Backdoor Z -> X gets CUT in step >= 1!
        draw_dag_edge_hi(d, p_z, p_x, r_n, r_n, m, s, CORAL, alpha=235, width=2.8, cut_prog=cut_p, pulse_phase=((t * 0.5) % 1.0) if step == 0 else None)
        # Z -> Y remains intact
        draw_dag_edge_hi(d, p_z, p_y, r_n, r_n, m, s, CORAL, alpha=215, width=2.5)
        # X -> Y direct causal effect
        draw_dag_edge_hi(d, p_x, p_y, r_n, r_n, m, s, MINT if step >= 1 else BLUE, alpha=245, width=3.2, pulse_phase=((t * 0.55) % 1.0) if step >= 1 else None)

        draw_dag_node_hi(d, p_z[0], p_z[1], r_n, m, s, CORAL, alpha=245)
        draw_dag_node_hi(d, p_x[0], p_x[1], r_n, m, s, GOLD if step >= 1 else BLUE, alpha=250)
        draw_dag_node_hi(d, p_y[0], p_y[1], r_n, m, s, WHITE, alpha=245)

    aa_overlay(draw, (104, 212, 464, 520), _paint_surgery)

    label(draw, p_z, "Z", 25, CORAL, role="math_bold", anchor="mm")
    label(draw, (p_z[0], p_z[1] - 46), "结石大小（混杂）", 16, CORAL, role="sans", anchor="mb")
    label(draw, p_x, "X", 25, GOLD if step >= 1 else BLUE, role="math_bold", anchor="mm")
    label(draw, (p_x[0], p_x[1] + 46), "do(X = x)" if step >= 1 else "手术方案 X", 16, GOLD if step >= 1 else BLUE, role="sans_bold", anchor="mt")
    label(draw, p_y, "Y", 25, WHITE, role="math_bold", anchor="mm")
    label(draw, (p_y[0], p_y[1] + 46), "治愈结果 Y", 16, WHITE, role="sans", anchor="mt")

    if step >= 1:
        label(draw, (176, 336), "图手术剪断", 15, color(GOLD, cut_p), role="sans_bold", anchor="rm")
        formula(draw, (276, 544), "截断图 G_{do}：切断一切后门入边", 16, GOLD, anchor="mm", alpha=cut_p)
    else:
        label(draw, (276, 536), "原始观察图 G：后门 X ← Z → Y 打开", 16, color(CORAL, a0), role="sans", anchor="mt")

    # Right: Zero-skip 3-line Backdoor Adjustment derivation + Kidney calculation
    rx = 502
    label(draw, (rx, 224), "零跳步推导：从截断图导出后门调整公式", 19, MUTED, role="sans")
    draw.line((rx, 254, 1148, 254), fill=FAINT, width=1)

    # Line 1
    a_l1 = a0 if step == 0 else 1.0
    formula(draw, (rx, 280), "① 在截断图 G_{do} 中按 Z 做全概率展开：", 16, MUTED, anchor="lm", alpha=a_l1)
    formula(draw, (rx + 10, 314), "P(Y | do(X=x)) = Σ_z P_{do}(Y | x, z) · P_{do}(Z=z)", 22, WHITE, anchor="lm", alpha=a_l1)

    # Line 2
    if step >= 1:
        a_inv = cut_p
        label(draw, (rx, 350), "② 剪断 Z → X 不改变 Z 的分布，也不改变 Y 对 (X,Z) 的响应：", 16, color(GOLD, a_inv), role="sans")
        formula(draw, (rx + 10, 388), "P_{do}(Z=z) = P(Z=z),   P_{do}(Y | x, z) = P(Y | x, z)", 21, GOLD, anchor="lm", alpha=a_inv)

    # Line 3: Final Backdoor Adjustment Formula
    if step >= 2:
        draw.line((rx, 420, 1148, 420), fill=FAINT, width=1)
        label(draw, (rx, 434), "③ 后门调整公式（Backdoor Adjustment，全部可由观察数据算出）：", 16, color(MINT, a2), role="sans_bold")
        formula(draw, (rx + 10, 474), "P(Y | do(X=x)) = Σ_z P(Y | X=x, Z=z) · P(Z=z)", 24, MINT, anchor="lm", alpha=a2)

    # Step 3: Plug in Charig 1986 kidney stone numbers!
    if step >= 3:
        draw.line((rx, 506, 1148, 506), fill=FAINT, width=1)
        label(draw, (rx, 520), "代入肾结石全人群比例（小结石 51.0% · 大结石 49.0%）：开放净胜 +5.4%", 15, color(GOLD, a3), role="sans_bold")
        label(
            draw, (rx, 548),
            f"do(开放) = 93.1%×0.51 + 73.0%×0.49 = {ks['do_a']*100:.1f}%",
            17, color(BLUE, a3), role="math_bold",
        )
        label(
            draw, (rx, 574),
            f"do(微创) = 86.7%×0.51 + 68.8%×0.49 = {ks['do_b']*100:.1f}%",
            17, color(MINT, a3), role="math_bold",
        )


# ---------------------------------------------------------------------------
# Scene 6: cornfield_sensitivity (1959 Cornfield Inequality & E-value Hyperbola)
# ---------------------------------------------------------------------------


def draw_cornfield_sensitivity(draw, step, elapsed, t):
    heading(draw, "康菲尔德不等式：用代数反击“未知混杂”")
    subheading(draw, "如果混杂因子 U 根本没测到、后门堵不上，数学如何锁死它的最小强度？", "第二幕 · 灵敏度分析")

    cf = cornfield_sensitivity_curve(9.0)
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.60) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.65)

    # Left: 3-line algebraic proof of Cornfield inequality & E-value
    lx = 86
    label(draw, (lx, 224), "假设 X 对 Y 无真实因果效应，纯靠未知混杂 U 解释观测 RR：", 17, color(MUTED, a0), role="sans")
    draw.line((lx, 254, 626, 254), fill=FAINT, width=1)

    formula(draw, (lx, 282), "记 p_1 = P(U=1|X=1),  p_0 = P(U=1|X=0),  RR_{UY} 为致病倍数", 16, WHITE, anchor="lm", alpha=a0)
    formula(draw, (lx, 322), "RR_{obs} = [1 + p_1(RR_{UY} - 1)] / [1 + p_0(RR_{UY} - 1)]", 19, BLUE, anchor="lm", alpha=a0)

    if step >= 1:
        draw.line((lx, 356, 626, 356), fill=FAINT, width=1)
        formula(draw, (lx, 382), "由分子分母放缩（p_1 ≤ 1 且 1 + p_0(RR_{UY} - 1) ≥ 1）立得：", 15, GOLD, anchor="lm", alpha=a1)
        formula(draw, (lx, 420), "RR_{obs} ≤ RR_{XU} = p_1 / p_0   且   RR_{obs} ≤ RR_{UY}", 20, GOLD, anchor="lm", alpha=a1)
        label(draw, (lx, 454), "两项关联倍数必须各自同时 ≥ 观测到的相对风险！", 17, color(WHITE, a1), role="sans_bold")

    if step >= 2:
        draw.line((lx, 492, 626, 492), fill=FAINT, width=1)
        label(draw, (lx, 508), "现代联合下界（Ding & VanderWeele E-value）：", 16, color(MINT, a2), role="sans_bold")
        formula(draw, (lx, 550), "E = RR + √(RR(RR - 1))   ⇒   RR = 9 时 E = 17.49", 20, MINT, anchor="lm", alpha=a2)

    # Right: Sensitivity feasibility hyperbola plot (strictly clear of bottom-right mascot)
    px0, py0, px1, py1 = 696, 240, 1088, 526
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "1"), (0.2, "9"), (0.5, "22"), (1.0, "45")],
        y_ticks=[(0.0, "1"), (0.2, "9"), (0.5, "22"), (1.0, "45")],
        x_label="",
        y_label="",
        show_y=True,
    )
    formula(draw, (px0, py0 - 18), "混杂与结局关联 RR_{UY}", 17, MUTED, anchor="lm")
    formula(draw, ((px0 + px1) / 2, py1 + 52), "混杂与暴露关联 RR_{XU}", 17, MUTED, anchor="mm")

    def _to_xy(xv, yv):
        ux = (xv - 1.0) / 44.0
        uy = (yv - 1.0) / 44.0
        return px0 + (px1 - px0) * ux, py1 - (py1 - py0) * uy

    def _paint_hyperbola(d, m, s):
        if step < 1:
            return
        # Asymptote dashed lines at RR = 9.0
        ax9, ay9 = _to_xy(9.0, 9.0)
        draw_dashed_line(d, m(ax9, py0), m(ax9, py1), (*CORAL, int(140 * a1)), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))
        draw_dashed_line(d, m(px0, ay9), m(px1, ay9), (*CORAL, int(140 * a1)), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))

        # Clip curve points inside [1, 45]
        pts9 = []
        for xv, yv in zip(cf["xs"], cf["ys"]):
            if 1.0 <= xv <= 45.0 and 1.0 <= yv <= 45.0:
                pts9.append(_to_xy(xv, yv))
        n_draw = max(2, int(len(pts9) * (a1 if step == 1 else 1.0)))
        pts9_vis = pts9[:n_draw]

        if len(pts9_vis) >= 2:
            # Fill upper-right "must lie here to explain away RR=9" zone
            poly = [m(px, py) for px, py in pts9_vis] + [m(px1, py0)]
            d.polygon(poly, fill=(*CORAL, int(46 * a1)))
            d.line([m(px, py) for px, py in pts9_vis], fill=(*CORAL, int(245 * a1)), width=max(2, int(3.2 * s)))

        if step >= 2:
            # Mild RR = 2.0 curve for stark contrast
            pts2 = []
            for xv, yv in zip(cf["xs_mild"], cf["ys_mild"]):
                if 1.0 <= xv <= 45.0 and 1.0 <= yv <= 45.0:
                    pts2.append(_to_xy(xv, yv))
            if len(pts2) >= 2:
                d.line([m(px, py) for px, py in pts2], fill=(*BLUE, int(215 * a2)), width=max(2, int(2.4 * s)))

            # Highlight E-value point (17.49, 17.49)
            ex, ey = _to_xy(cf["e_val"], cf["e_val"])
            r_e = 6.5 * a2
            d.ellipse((*m(ex - r_e, ey - r_e), *m(ex + r_e, ey + r_e)), fill=(*GOLD, int(255 * a2)))
            # Highlight E-value point (3.41, 3.41) + crisp leader line clear of x=9 vertical asymptote
            ex2, ey2 = _to_xy(cf["e_val_mild"], cf["e_val_mild"])
            r_e2 = 5.0 * a2
            d.ellipse((*m(ex2 - r_e2, ey2 - r_e2), *m(ex2 + r_e2, ey2 + r_e2)), fill=(*BLUE, int(255 * a2)))
            lx2, ly2 = _to_xy(13.2, 5.4)
            d.line((*m(ex2 + 5, ey2 - 2), *m(lx2 - 4, ly2)), fill=(*BLUE, int(190 * a2)), width=max(1, int(1.6 * s)))

    aa_overlay(draw, (px0 - 6, py0 - 6, px1 + 8, py1 + 8), _paint_hyperbola)

    if step >= 1:
        label(draw, (px1 - 12, py0 + 20), "RR = 9 需落入此右上禁区", 15, color(CORAL, a1), role="sans_bold", anchor="rt")
    if step >= 2:
        ex, ey = _to_xy(cf["e_val"], cf["e_val"])
        label(draw, (ex + 12, ey - 10), "E = 17.49", 16, color(GOLD, a2), role="math_bold", anchor="lb")
        lx2, ly2 = _to_xy(13.2, 5.4)
        label(draw, (lx2, ly2), "RR=2 → E=3.41", 15, color(BLUE, a2), role="math_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 7: potential_outcomes (Neyman-Rubin Counterfactual Table & Selection Bias)
# ---------------------------------------------------------------------------


def draw_potential_outcomes(draw, step, elapsed, t):
    heading(draw, "潜在结果框架与随机化的魔力")
    subheading(draw, "Neyman (1923) · Rubin (1974)：反事实基本难题与选择偏误精确归零", "第二幕 · 数学高潮 2")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.60) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.65)

    # Left: Parallel-Universe Potential Outcomes Table (5 patients)
    tx = 88
    col_xs = [tx + 28, tx + 112, tx + 216, tx + 320, tx + 412]
    headers = ["患者", "分组 X", "Y(1) 用药", "Y(0) 对照", None]
    h_cols = [MUTED, BLUE, MINT, GOLD, VIOLET]
    for cx, ht, hc in zip(col_xs, headers, h_cols):
        if ht is not None:
            label(draw, (cx, 232), ht, 16, color(hc, a0), role="sans_bold", anchor="mm")
        else:
            formula(draw, (cx, 232), "τ_i", 19, hc, anchor="mm", alpha=a0)
    draw.line((tx, 252, tx + 448, 252), fill=FAINT, width=2)

    patients = [
        ("P1", 1, "82", "74", "+8"),
        ("P2", 1, "79", "73", "+6"),
        ("P3", 0, "86", "80", "+6"),
        ("P4", 0, "84", "79", "+5"),
        ("P5", 1, "76", "71", "+5"),
    ]
    for idx, (pid, x_val, y1_s, y0_s, tau_s) in enumerate(patients):
        ry = 286 + idx * 54
        draw.line((tx, ry + 26, tx + 448, ry + 26), fill=(26, 36, 52), width=1)
        label(draw, (col_xs[0], ry), pid, 17, color(WHITE, a0), role="math", anchor="mm")
        label(draw, (col_xs[1], ry), str(x_val), 18, color(BLUE if x_val == 1 else MUTED, a0), role="math_bold", anchor="mm")

        # In step == 0 show full God's-eye table; in step >= 1 mask counterfactual column as '?'
        if step == 0:
            label(draw, (col_xs[2], ry), y1_s, 18, color(MINT, a0), role="math", anchor="mm")
            label(draw, (col_xs[3], ry), y0_s, 18, color(GOLD, a0), role="math", anchor="mm")
            label(draw, (col_xs[4], ry), tau_s, 18, color(VIOLET, a0), role="math_bold", anchor="mm")
        else:
            if x_val == 1:
                label(draw, (col_xs[2], ry), y1_s, 18, MINT, role="math_bold", anchor="mm")
                label(draw, (col_xs[3], ry), "?", 21, color(VIOLET, a1), role="math_bold", anchor="mm")
            else:
                label(draw, (col_xs[2], ry), "?", 21, color(VIOLET, a1), role="math_bold", anchor="mm")
                label(draw, (col_xs[3], ry), y0_s, 18, GOLD, role="math_bold", anchor="mm")
            label(draw, (col_xs[4], ry), "?", 21, color(CORAL, a1), role="math_bold", anchor="mm")

    if step >= 1:
        label(draw, (tx, 560), "因果推断基本难题：每个体永远只能观测到一半平行宇宙", 16, color(VIOLET, a1), role="sans_bold")
    else:
        formula(draw, (tx, 568), "上帝视角：个体因果效应 τ_i = Y_i(1) - Y_i(0)", 16, MUTED, anchor="lm", alpha=a0)

    # Right: Zero-skip decomposition of observed mean difference + Randomization cancellation
    rx = 562
    label(draw, (rx, 224), "观察组差为什么常常骗人？三行恒等分解", 19, MUTED, role="sans")
    draw.line((rx, 254, 1152, 254), fill=FAINT, width=1)

    if step >= 1:
        label(draw, (rx, 272), "现实中我们只能算出用药组与对照组的观察均值差：", 16, color(MUTED, a1), role="sans")
        formula(draw, (rx, 310), "Δ_{obs} = E[Y(1) | X=1] − E[Y(0) | X=0]", 21, BLUE, anchor="lm", alpha=a1)

    if step >= 2:
        label(draw, (rx, 348), "加一项、减一项反事实 E[Y(0) | X=1]，立刻拆成两块：", 16, color(GOLD, a2), role="sans")
        formula(draw, (rx, 390), "Δ_{obs} = E[Y(1) − Y(0) | X=1]", 21, MINT, anchor="lm", alpha=a2)
        label(draw, (rx + 365, 390), "← 真实效应 ATT", 16, color(MINT, a2), role="sans_bold", anchor="lm")

        formula(draw, (rx + 46, 436), "+ ( E[Y(0) | X=1] − E[Y(0) | X=0] )", 20, CORAL, anchor="lm", alpha=a2)
        label(draw, (rx + 436, 436), "← 选择偏误" + (" = 0" if step >= 3 else ""), 16, color(MINT if step >= 3 else CORAL, a2), role="sans_bold", anchor="lm")

    if step >= 3:
        # Mint diagonal strike-through cancelling selection bias under RCT randomization!
        def _strike_bias(d, m, s):
            x_s, x_e = rx + 66, rx + 422
            x_cur = x_s + (x_e - x_s) * a3
            y_cur = 448 - 24 * a3
            d.line((*m(x_s, 448), *m(x_cur, y_cur)), fill=(*MINT, int(245 * a3)), width=max(2, int(3.0 * s)))

        aa_overlay(draw, (rx + 56, 414, rx + 436, 458), _strike_bias)

        draw.line((rx, 482, 1152, 482), fill=FAINT, width=1)
        label(draw, (rx, 498), "随机对照试验（RCT）的终极魔力：抛硬币保证分组独立于潜在结果", 16, color(MINT, a3), role="sans_bold")
        formula(draw, (rx, 540), "(Y(1), Y(0)) ⊥ X   ⇒   Δ_{obs} = E[Y(1) − Y(0)] = ATE", 21, GOLD, anchor="lm", alpha=a3)
