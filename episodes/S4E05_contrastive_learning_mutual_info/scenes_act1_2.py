"""Act I & Act II scene drawers for S4E05:
Contrastive Learning & Mutual Information — Teaching Images, Text, and Proteins One Language.

Scenes:
  1. contrastive_hook           — 3 heterogeneous modalities -> shared hypersphere + 2010-2021 timeline
  2. nce_partition_trick        — Unnormalized energy model Z(theta) trap vs NCE binary trick + 1D bimodal fit
  3. infonce_formula            — 1-of-N InfoNCE formula + hypersphere attraction/repulsion + NxN matrix
  4. mi_lower_bound_proof       — Zero-skip 4-step proof of I(X;Y) >= log N - L (Poole 2019 + S2E04 Gibbs) + N sweep
  5. alignment_uniformity       — Wang & Isola (2020) formulas + S^1 collapse (32.5%) vs InfoNCE (100%)
  6. temperature_batch_dynamics — Hard-negative softmax gradient profile (tau=0.03..1.0) + false-negative inverted-U
"""

import math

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
    colormap_sim,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_hypersphere_emblem_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 1: 2010 -> 2021 Hook & Cross-Modal Shared Hypersphere
# ---------------------------------------------------------------------------
def draw_contrastive_hook(draw, step, elapsed, t):
    heading(draw, "2010→2021 · 万物如何说同一种语言", size=42)
    if step < 3:
        subheading(draw, "图像像素、自然语言与氨基酸序列，如何共享同一片语义空间？", "Gutmann & Hyvärinen (2010) → CLIP (2021)")
    else:
        subheading(draw, "从绕开配分函数的统计巧思，到统一多模态的对比学习十年", "NCE → InfoNCE → SimCLR → CLIP")

    p = progress(elapsed, 0.55)

    if step <= 2:
        # Left side: 3 heterogeneous modalities converging via encoders into a shared hypersphere
        # Modality cards (ultra-minimal dark-stage horizontal bars, no boxy clutter)
        modalities = [
            (256, "图像模态", "百万连续像素矩阵", BLUE, "RGB [H×W×3]"),
            (374, "文本模态", "离散词元与语法序列", GOLD, "“a photo of a cat”"),
            (492, "蛋白模态", "数百氨基酸折叠序列", MINT, "MKTLLLTLVVVT..."),
        ]

        def _paint_left(d, m, s):
            cx, cy = 532, 374
            # Converging arrows from 3 modalities into the hypersphere
            for idx, (my, _, _, col_m, _) in enumerate(modalities):
                a_fade = p if step == 0 else 1.0
                # Vertical accent bar
                d.line((*m(92, my - 26), *m(92, my + 26)), fill=(*col_m, int(235 * a_fade)), width=max(2, int(4 * s)))
                # Arrow into sphere
                end_x = 398 if idx == 1 else 412
                end_y = cy + (my - cy) * 0.42
                draw_arrow_hi(d, m(322, my), m(end_x, end_y), (*col_m, int(195 * a_fade)), width=max(2, int(2.2 * s)), head_len=11 * s)

            draw_hypersphere_emblem_hi(d, m, s, cx, cy, r=118, phase=t * 0.24, alpha=p if step == 0 else 1.0)

        aa_overlay(draw, (80, 214, 676, 540), _paint_left)

        for my, title_m, desc_m, col_m, ex_m in modalities:
            a_fade = p if step == 0 else 1.0
            label(draw, (110, my - 28), title_m, 22, color(col_m, a_fade), "sans_bold")
            label(draw, (110, my + 2), desc_m, 16, color(MUTED, a_fade), "sans")
            label(draw, (110, my + 24), ex_m, 15, color(WHITE, a_fade * 0.8), "mono")

        label(draw, (532, 524), "共享单位超球面", 17, color(VIOLET, p if step == 0 else 1.0), "sans_bold", anchor="mm")

        # Right side: Step 1 shows Partition Function wall; Step 2 shows 2010 NCE breakthrough
        if step >= 1:
            a1 = p if step == 1 else 0.72
            draw.line((700, 232, 700, 540), fill=FAINT, width=1)
            label(draw, (728, 232), "经典生成建模的绝壁", 23, color(CORAL, a1), "sans_bold")
            formula(draw, (728, 294), r"p_{\theta}(x) \;=\; \frac{\exp(-E_{\theta}(x))}{Z(\theta)}", 26, color(WHITE, a1), anchor="lm")
            formula(draw, (728, 356), r"Z(\theta) \;=\; \int \exp(-E_{\theta}(x))\,dx", 24, color(CORAL, a1), anchor="lm")
            label(draw, (728, 394), "高维积分天文数字：算不出绝对概率", 17, color(MUTED, a1), "sans")

        if step >= 2:
            a2 = p
            draw.line((728, 434, 1130, 434), fill=FAINT, width=1)
            label(draw, (728, 450), "2010 NCE 的惊艳迂回", 23, color(MINT, a2), "sans_bold")
            label(draw, (728, 484), "放弃硬算配分函数 Z(θ)，改做对比游戏：", 18, color(WHITE, a2), "sans")
            label(draw, (728, 514), "“从大量已知噪声里，把真实样本认出来！”", 18, color(GOLD, a2), "sans_bold")
    else:
        # Step 3: Clean 4-milestone horizontal timeline 2010 -> 2018 -> 2020 -> 2021
        milestones = [
            ("2010", "NCE", "Gutmann & Hyvärinen", "真假对比绕开 Z(θ)", "AISTATS 2010", BLUE),
            ("2018", "InfoNCE", "Oord 等 (DeepMind)", "N 选 1 接通互信息下界", "CPC · arXiv 2018", GOLD),
            ("2020", "SimCLR", "Chen & Hinton 团队", "4,096 批次追平有监督", "ICML 2020 · 76.5%", VIOLET),
            ("2021", "CLIP", "Radford 等 (OpenAI)", "4 亿图文对统一多模态", "ICML 2021 · 76.2%", MINT),
        ]
        xs = [190, 455, 725, 995]
        line_y = 365

        def _paint_timeline(d, m, s):
            x_end = xs[0] + (xs[-1] - xs[0]) * p
            draw_glow_polyline_hi(d, [m(xs[0], line_y), m(x_end, line_y)], BLUE, s, width=3.0, alpha=215, glow=True)
            for idx, (_, _, _, _, _, col_ms) in enumerate(milestones):
                xm = xs[idx]
                vis = progress(elapsed - idx * 0.10, 0.42)
                if vis <= 0.02:
                    continue
                d.ellipse((*m(xm - 16, line_y - 16), *m(xm + 16, line_y + 16)), fill=(*col_ms, int(52 * vis)))
                d.ellipse(
                    (*m(xm - 8.5, line_y - 8.5), *m(xm + 8.5, line_y + 8.5)),
                    fill=(*col_ms, int(245 * vis)),
                    outline=(*WHITE, int(235 * vis)),
                    width=max(1, int(2 * s)),
                )
                # Vertical stem up and down
                d.line((*m(xm, line_y - 18), *m(xm, line_y - 68)), fill=(*col_ms, int(150 * vis)), width=max(1, int(1.6 * s)))
                d.line((*m(xm, line_y + 18), *m(xm, line_y + 42)), fill=(*col_ms, int(150 * vis)), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (80, 220, 1140, 560), _paint_timeline)

        for idx, (yr, tag, auth, desc, venue, col_ms) in enumerate(milestones):
            xm = xs[idx]
            vis = progress(elapsed - idx * 0.10, 0.42)
            if vis <= 0.02:
                continue
            label(draw, (xm, 240), yr, 28, color(col_ms, vis), "math_bold", anchor="mm")
            label(draw, (xm, 276), tag, 26, color(WHITE, vis), "sans_bold", anchor="mm")
            label(draw, (xm, 424), auth, 17, color(MUTED, vis), "sans", anchor="mm")
            label(draw, (xm, 456), desc, 18, color(WHITE, vis), "sans_bold", anchor="mm")
            label(draw, (xm, 488), venue, 16, color(col_ms, vis), "sans", anchor="mm")

        label(draw, (592, 558), "同一条统计主线：用相对对比替代绝对密度，让跨模态语义自然浮现", 19, color(GOLD, p), "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 2: NCE (2010) Bypassing Partition Function Z(theta) + 1D Bimodal Demo
# ---------------------------------------------------------------------------
def draw_nce_partition_trick(draw, step, elapsed, t):
    heading(draw, "绕开配分函数：噪声对比估计 NCE", size=42)
    subheading(draw, "把不可算的高维积分 Z(θ)，降维成一个普通可学习标量 c", "Gutmann & Hyvärinen (AISTATS 2010)")

    p = progress(elapsed, 0.55)
    nce = sim_data()["nce_1d_demo"]

    # Left derivation column (x=86..580)
    a0 = p if step == 0 else 1.0
    label(draw, (86, 226), "1. 未归一化能量模型", 21, color(CORAL, a0), "sans_bold")
    formula(draw, (86, 274), r"\log p_{\theta}(x) \;=\; -E_{\theta}(x) \;-\; \log Z(\theta)", 23, color(WHITE, a0), anchor="lm")
    label(draw, (86, 308), "直接极大似然每一步都要重算积分 Z(θ)", 16, color(MUTED, a0), "sans")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (86, 350), "2. 引入参考噪声做真假二分类", 21, color(BLUE, a1), "sans_bold")
        formula(draw, (86, 404), r"P(Y=1 \mid x) \;=\; \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + k\,p_n(x)}", 23, color(WHITE, a1), anchor="lm")
        label(draw, (86, 444), "真数据标 1，k 倍易采样噪声标 0 → 逻辑回归", 16, color(MUTED, a1), "sans")

    if step >= 2:
        a2 = p
        label(draw, (86, 486), "3. 绝妙一笔：把 -log Z 当作标量 c 联合优化", 21, color(MINT, a2), "sans_bold")
        formula(draw, (86, 536), r"\log p_{\theta, c}(x) \;=\; -E_{\theta}(x) + c,\quad c \approx -\log Z", 22, color(GOLD, a2), anchor="lm")

    # Right plot: 1D bimodal quartic potential NCE estimation (x=648..1104, y=252..494)
    box = (648, 256, 1104, 494)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.06, "-3"), (0.50, "0"), (0.94, "+3")],
        y_ticks=[(0.0, "0"), (0.50, "0.25"), (1.0, "0.50")],
        x_label="观测变量 x",
        y_label="概率密度",
    )

    xp = nce["x_plot"]
    pt = nce["p_true"]
    pn = nce["p_noise"]
    pe = nce["p_nce"]
    hc = nce["hist_centers"]
    hd = nce["hist_density"]

    def to_px(xv, yv):
        px = x0 + ((xv + 3.2) / 6.4) * (x1 - x0)
        py = y1 - (yv / 0.50) * (y1 - y0)
        return px, py

    def _paint_nce_plot(d, m, s):
        # Faint data sample histogram bars
        bar_w = (x1 - x0) / len(hc) * 0.72
        for cx_v, h_v in zip(hc, hd):
            px, py = to_px(cx_v, h_v)
            p_base = to_px(cx_v, 0.0)[1]
            d.rectangle((*m(px - bar_w * 0.5, py), *m(px + bar_w * 0.5, p_base)), fill=(*BLUE, 38))

        # Reference noise p_n(x) (step >= 1)
        if step >= 1:
            a_n = int(205 * (p if step == 1 else 0.85))
            pts_n = [m(*to_px(xv, yv)) for xv, yv in zip(xp, pn)]
            for i in range(0, len(pts_n) - 1, 2):
                d.line((*pts_n[i], *pts_n[i + 1]), fill=(*CORAL, a_n), width=max(2, int(2.0 * s)))

        # Ground-truth bimodal density (always shown smoothly)
        pts_t = [m(*to_px(xv, yv)) for xv, yv in zip(xp, pt)]
        draw_glow_polyline_hi(d, pts_t, BLUE, s, width=2.8, alpha=235, glow=True)

        # NCE recovered density (step >= 2, animating left to right)
        if step >= 2:
            n_show = max(2, int(len(xp) * p))
            pts_e = [m(*to_px(xp[i], pe[i])) for i in range(n_show)]
            draw_glow_polyline_hi(d, pts_e, MINT, s, width=3.0, alpha=250, glow=True)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_nce_plot)

    # Compact legend cleanly above plot
    label(draw, (1104, 218), "蓝：真实双峰密度", 15, BLUE, "sans_bold", anchor="rt")
    if step >= 1:
        label(draw, (964, 218), "红虚：参考噪声", 15, color(CORAL, p if step == 1 else 1.0), "sans", anchor="rt")
    if step >= 2:
        label(draw, (1104, 240), "绿：NCE 零积分还原", 15, color(MINT, p), "sans_bold", anchor="rt")
        # Numerical verification callout cleanly below axis & well left of mascot
        label(
            draw,
            (648, 574),
            f"实测(n=3000)：真 log Z = {nce['log_Z_true']:.3f} vs NCE {nce['log_Z_hat']:.3f}（误差 {nce['log_Z_rel_err_pct']:.2f}%）",
            16,
            color(GOLD, p),
            "sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 3: InfoNCE Formula, Hypersphere Gravity/Repulsion & NxN Matrix
# ---------------------------------------------------------------------------
def draw_infonce_formula(draw, step, elapsed, t):
    heading(draw, "InfoNCE 损失：从二分类到 N 选 1", size=42)
    subheading(draw, "在 1 个真实正样本与 N-1 个随机负样本之间，用 Softmax 找出原配", "van den Oord et al. (CPC, 2018)")

    p = progress(elapsed, 0.55)

    # Left: Main InfoNCE soul equation + clear semantic breakdown
    a0 = p if step == 0 else 1.0
    label(draw, (86, 222), "InfoNCE 核心方程", 21, color(VIOLET, a0), "sans_bold")
    formula(
        draw,
        (86, 304),
        r"\mathcal{L}_{\text{InfoNCE}} = -\mathbb{E}\left[\log \frac{\exp(s(x, y^+)/\tau)}{\exp(s(x, y^+)/\tau) + \sum_{j=1}^{N-1}\exp(s(x, y_j^-)/\tau)}\right]",
        22,
        color(WHITE, a0),
        anchor="lm",
    )

    if step >= 1:
        a1 = p if step == 1 else 1.0
        # Three crisp breakdown lines with color-coded bullets
        items = [
            (384, BLUE, "锚点样本 x", "给定一张图片 / 一句提问 / 一条蛋白序列"),
            (422, GOLD, "唯一正样本 y+", "真实配对的文本 / 答案段落 / 对应基因谱"),
            (460, CORAL, "N-1 个负样本 y-", "同一批次内随机抽取的其余无关样本"),
        ]
        for yy, col_i, head_i, body_i in items:
            draw.ellipse((88, yy + 6, 98, yy + 16), fill=color(col_i, a1))
            label(draw, (110, yy), head_i, 19, color(col_i, a1), "sans_bold")
            label(draw, (272, yy + 1), body_i, 17, color(MUTED, a1), "sans")

    if step >= 2:
        a2 = p if step == 2 else 1.0
        draw.line((86, 502, 640, 502), fill=FAINT, width=1)
        formula(
            draw,
            (86, 542),
            r"s(x, y) \;=\; u^{\text{T}} v \;=\; \frac{f(x)^{\text{T}} g(y)}{||f(x)|| \, ||g(y)||}",
            22,
            color(MINT, a2),
            anchor="lm",
        )
        label(draw, (518, 542), "单位超球面余弦相似度", 17, color(MUTED, a2), "sans", anchor="lm")

    # Right side: step <= 2 shows Hypersphere Attraction & Repulsion; step == 3 shows NxN Matrix
    if step <= 2:
        cx, cy, rad = 906, 376, 134

        def _paint_sphere_forces(d, m, s):
            a_s = p if step == 0 else 1.0
            d.ellipse((*m(cx - rad, cy - rad), *m(cx + rad, cy + rad)), outline=(*VIOLET, int(190 * a_s)), width=max(2, int(2.4 * s)))
            # Subtle center cross
            draw_dashed_line(d, m(cx - rad, cy), m(cx + rad, cy), (*FAINT, int(110 * a_s)), width=max(1, int(1.2 * s)), dash=6 * s, gap=6 * s)
            draw_dashed_line(d, m(cx, cy - rad), m(cx, cy + rad), (*FAINT, int(110 * a_s)), width=max(1, int(1.2 * s)), dash=6 * s, gap=6 * s)

            # Anchor x at angle -0.85 rad
            ang_x = -0.85
            px, py = cx + rad * math.cos(ang_x), cy + rad * math.sin(ang_x)

            # Positive y+ starts further away and gets pulled closer to x as step >= 2
            pull = progress(elapsed, 0.7) if step == 2 else (0.0 if step < 2 else 1.0)
            ang_pos = -0.15 - 0.50 * pull
            ppx, ppy = cx + rad * math.cos(ang_pos), cy + rad * math.sin(ang_pos)

            # 5 negatives pushed away around the sphere
            neg_base = [0.68, 1.48, 2.25, 3.08, -2.18]
            neg_push = [0.16, 0.14, 0.08, -0.06, -0.16]
            for nb, npush in zip(neg_base, neg_push):
                na = nb + npush * pull
                nx, ny = cx + rad * math.cos(na), cy + rad * math.sin(na)
                # Repulsion dashed red ray from x to negative
                if step >= 2:
                    draw_dashed_line(d, m(px, py), m(nx, ny), (*CORAL, int(135 * pull)), width=max(1, int(1.5 * s)), dash=7 * s, gap=6 * s)
                d.ellipse((*m(nx - 7, ny - 7), *m(nx + 7, ny + 7)), fill=(*CORAL, int(225 * a_s)))

            # Attraction glowing gold arc between x and y+
            arc_pts = []
            for k in range(21):
                u = k / 20.0
                aa = ang_x + (ang_pos - ang_x) * u
                rr = rad * (1.0 + 0.08 * math.sin(math.pi * u))
                arc_pts.append(m(cx + rr * math.cos(aa), cy + rr * math.sin(aa)))
            draw_glow_polyline_hi(d, arc_pts, GOLD, s, width=3.2, alpha=int(240 * a_s), glow=True)

            # Positive dot y+
            d.ellipse((*m(ppx - 11, ppy - 11), *m(ppx + 11, ppy + 11)), fill=(*GOLD, int(65 * a_s)))
            d.ellipse((*m(ppx - 7.5, ppy - 7.5), *m(ppx + 7.5, ppy + 7.5)), fill=(*GOLD, int(250 * a_s)), outline=(*WHITE, 230), width=max(1, int(1.5 * s)))

            # Anchor dot x
            d.ellipse((*m(px - 12, py - 12), *m(px + 12, py + 12)), fill=(*BLUE, int(70 * a_s)))
            d.ellipse((*m(px - 8, py - 8), *m(px + 8, py + 8)), fill=(*BLUE, int(250 * a_s)), outline=(*WHITE, 240), width=max(1, int(1.8 * s)))

        aa_overlay(draw, (728, 212, 1084, 540), _paint_sphere_forces)
        label(draw, (906, 540), "引力拉近正样本 y+  ·  斥力推远负样本 y-", 17, GOLD if step >= 2 else MUTED, "sans_bold", anchor="mm")
        # Crisp dot labels outside rim
        label(draw, (1012, 260), "锚点 x", 17, BLUE, "sans_bold")
        label(draw, (1044, 332), "正样本 y+", 17, GOLD, "sans_bold")
        label(draw, (734, 466), "负样本 y-", 17, CORAL, "sans_bold")
    else:
        # Step 3: Clean 6x6 Similarity Matrix lighting up the main diagonal
        n_mat = 6
        cell = 44
        mx0, my0 = 768, 248
        mw = n_mat * cell

        def _paint_matrix(d, m, s):
            for r in range(n_mat):
                for c in range(n_mat):
                    is_diag = r == c
                    val = (0.18 + 0.80 * p) if is_diag else (0.42 - 0.28 * p + 0.08 * math.sin(r * 2.1 + c * 1.7))
                    col_c = colormap_sim(val)
                    x_a, y_a = mx0 + c * cell + 3, my0 + r * cell + 3
                    x_b, y_b = mx0 + (c + 1) * cell - 3, my0 + (r + 1) * cell - 3
                    d.rounded_rectangle((*m(x_a, y_a), *m(x_b, y_b)), radius=5 * s, fill=(*col_c, 245))
                    if is_diag:
                        d.rounded_rectangle(
                            (*m(x_a, y_a), *m(x_b, y_b)),
                            radius=5 * s,
                            outline=(*GOLD, int(235 * p)),
                            width=max(1, int(2.0 * s)),
                        )

        aa_overlay(draw, (mx0 - 8, my0 - 8, mx0 + mw + 8, my0 + mw + 8), _paint_matrix)
        label(draw, (mx0 + mw * 0.5, my0 - 22), "候选模态 Y (1 … N)", 18, MINT, "sans_bold", anchor="mm")
        label(draw, (mx0 - 16, my0 + mw * 0.5), "锚点\nX", 18, BLUE, "sans_bold", anchor="rm")
        for idx in range(n_mat):
            label(draw, (mx0 + idx * cell + cell * 0.5, my0 + idx * cell + cell * 0.5), "+", 22, INK, "sans_bold", anchor="mm")
        label(draw, (mx0 + mw * 0.5, my0 + mw + 24), "主对角线（正对）点亮 · 非对角线压暗", 17, color(GOLD, p), "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 4: Zero-Skip Proof of I(X; Y) >= log(N) - L_InfoNCE + N Sweep Curve
# ---------------------------------------------------------------------------
def draw_mi_lower_bound_proof(draw, step, elapsed, t):
    heading(draw, "零跳步绝杀：推导出互信息严格下界", size=42)
    subheading(draw, "无需大 N 近似，借 S2E04 吉布斯不等式严格证出 I(X;Y) ≥ log N - L", "Oord (2018) & Poole et al. (ICML 2019)")

    p = progress(elapsed, 0.55)
    mi = sim_data()["mi_bound_sweep"]

    # Left column: 4 crisp zero-skip mathematical steps (x=84..636)
    # Step 1 (step >= 1): Definition of Mutual Information (callback to S2E04)
    a1 = p if step <= 1 else 1.0
    label(draw, (84, 214), "① 互信息定义（呼应 S2E04）", 19, color(MINT, a1), "sans_bold")
    formula(
        draw,
        (84, 258),
        r"I(X;Y) \;=\; D_{\text{KL}}(p(x,y)\,||\,p(x)p(y)) \;=\; \mathbb{E}\left[\log\frac{p(y|x)}{p(y)}\right]",
        20,
        color(WHITE, a1),
        anchor="lm",
    )

    # Step 2 (step >= 2): Random slot index K ~ Uniform{1..N} + Optimal PMI critic
    if step >= 2:
        a2 = p if step == 2 else 1.0
        label(draw, (84, 304), "② 正样本随机藏入第 K 槽：H(K) = log N，最优打分即 PMI", 18, color(GOLD, a2), "sans_bold")
        formula(
            draw,
            (84, 348),
            r"f^*(x,y) \;=\; \exp\left(\frac{s^*(x,y)}{\tau}\right) \;\propto\; \frac{p(y|x)}{p(y)}",
            21,
            color(WHITE, a2),
            anchor="lm",
        )

    # Step 3 (step >= 3): Cross-entropy >= Conditional Entropy via Gibbs KL >= 0
    if step >= 3:
        a3 = p if step == 3 else 1.0
        label(draw, (84, 396), "③ 吉布斯不等式（KL 散度非负，任意编码器成立）", 18, color(VIOLET, a3), "sans_bold")
        formula(
            draw,
            (84, 438),
            r"\mathcal{L}_{\text{InfoNCE}} \;=\; H(K|x,y_{1:N}) + D_{\text{KL}}(P||q) \;\ge\; H(K|x,y_{1:N})",
            19,
            color(WHITE, a3),
            anchor="lm",
        )

    # Step 4 (step >= 4): Chain rule & Golden Theorem box
    if step >= 4:
        a4 = p
        label(draw, (84, 482), "④ 移项 + 链式法则（负样本与 x 独立）→ 绝杀定理！", 18, color(MINT, a4), "sans_bold")

        def _paint_box(d, m, s):
            d.rounded_rectangle(
                (*m(84, 508), *m(634, 578)),
                radius=10 * s,
                fill=(14, 24, 38, int(215 * a4)),
                outline=(*GOLD, int(235 * a4)),
                width=max(2, int(2.2 * s)),
            )

        aa_overlay(draw, (78, 502, 642, 586), _paint_box)
        formula(
            draw,
            (359, 543),
            r"I(X; Y) \;\ge\; I(K; x, y_{1:N}) \;\ge\; \log N - \mathcal{L}_{\text{InfoNCE}}",
            22,
            color(GOLD, a4),
            anchor="mm",
        )

    # Right plot: MI lower bound sweep vs log2(N) (x=688..1104, y=254..490)
    box = (688, 254, 1104, 490)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "2"), (0.2, "8"), (0.4, "32"), (0.6, "128"), (0.8, "512"), (1.0, "2048")],
        y_ticks=[(0.0, "0"), (0.333, "2.0"), (0.667, "4.0"), (1.0, "6.0")],
        x_label="候选样本数 N（对数刻度）",
        y_label="互信息 (nats)",
    )

    sweep = mi["sweep"]
    true_mi = mi["true_mi_nats"]
    max_y = 6.0

    def to_px(N_val, y_val):
        u = (math.log2(N_val) - 1.0) / 10.0  # N=2 -> 0, N=2048 -> 1
        px = x0 + u * (x1 - x0)
        py = y1 - (min(y_val, max_y) / max_y) * (y1 - y0)
        return px, py

    def _paint_mi_plot(d, m, s):
        # True analytical MI horizontal dashed line (MINT)
        y_true_px = to_px(2, true_mi)[1]
        draw_dashed_line(d, m(x0, y_true_px), m(x1, y_true_px), (*MINT, 210), width=max(2, int(2.2 * s)), dash=9 * s, gap=6 * s)

        # Theoretical ceiling curve y = log(N) (BLUE dashed, clipped at y=6.0)
        ceil_pts = []
        for k in range(61):
            u = k / 60.0
            nv = 2.0 ** (1.0 + 10.0 * u)
            lnv = math.log(nv)
            if lnv <= max_y:
                ceil_pts.append(m(*to_px(nv, lnv)))
        if len(ceil_pts) >= 2:
            for i in range(0, len(ceil_pts) - 1, 2):
                d.line((*ceil_pts[i], *ceil_pts[i + 1]), fill=(*BLUE, 165), width=max(1, int(1.8 * s)))

        # InfoNCE lower bound curve (GOLD glowing)
        prog_curve = p if step == 4 else (0.35 if step <= 1 else (0.62 if step == 2 else 0.85))
        n_pts = max(2, int(round(len(sweep) * prog_curve)))
        lb_pts = [m(*to_px(r["N"], r["mi_lower_bound"])) for r in sweep[:n_pts]]
        draw_glow_polyline_hi(d, lb_pts, GOLD, s, width=3.2, alpha=248, glow=True)

        for r in sweep[:n_pts]:
            px, py = to_px(r["N"], r["mi_lower_bound"])
            d.ellipse((*m(px - 4.5, py - 4.5), *m(px + 4.5, py + 4.5)), fill=(*GOLD, 245))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_mi_plot)

    # Clean annotations inside/above right plot (zero overlap with mascot)
    label(draw, (1106, 224), "实测：4维高斯(ρ=0.92)", 16, MUTED, "sans", anchor="rt")
    y_true_px = to_px(2, true_mi)[1]
    label(draw, (x1 - 4, y_true_px - 10), f"真实互信息 = {true_mi:.2f} nats", 16, MINT, "sans_bold", anchor="rb")
    label(draw, (x0 + 18, y0 + 28), "天花板 log N", 16, BLUE, "sans_bold")
    if step >= 4:
        last = sweep[-1]
        label(
            draw,
            (688, 574),
            f"N=2048 捕获 {last['capture_pct']:.1f}% 互信息 ({last['mi_lower_bound']:.2f}/{true_mi:.2f})",
            16,
            color(GOLD, p),
            "sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 5: Hypersphere Geometry — Alignment & Uniformity (Wang & Isola 2020)
# ---------------------------------------------------------------------------
def draw_alignment_uniformity(draw, step, elapsed, t):
    heading(draw, "超球面几何：对齐性与均匀性", size=42)
    subheading(draw, "正样本负责把同一事物拉到一起，负样本像同种电荷防止表示坍缩", "Wang & Isola (ICML 2020)")

    p = progress(elapsed, 0.55)
    hs = sim_data()["hypersphere_geom"]
    cls_colors = [BLUE, GOLD, MINT, VIOLET]
    labels_arr = hs["labels"]

    # Top-left / top-right compact formulas (y=218..286)
    a0 = p if step == 0 else 1.0
    label(draw, (86, 214), "对齐性（Alignment）：正样本距离最小", 19, color(GOLD, a0), "sans_bold")
    formula(draw, (86, 256), r"\mathcal{L}_{\text{align}} \;=\; \mathbb{E}_{(x,y^+)}\left[\,||f(x)-g(y^+)||^2\,\right]", 20, color(WHITE, a0), anchor="lm")

    label(draw, (656, 214), "均匀性（Uniformity）：全局均匀散开保熵", 19, color(MINT, a0), "sans_bold")
    formula(draw, (656, 256), r"\mathcal{L}_{\text{uniform}} \;=\; \log\,\mathbb{E}_{x,y}\left[\,\exp(-2||f(x)-f(y)||^2)\,\right]", 19, color(WHITE, a0), anchor="lm")

    # Bottom dual unit circles S^1 comparison
    # Left circle: Representation Collapse (no negatives)
    cx_l, cy_c, rad = 330, 424, 108
    # Right circle: Full InfoNCE (Alignment + Uniformity)
    cx_r = 856

    col_data = hs["collapse"]
    opt_data = hs["infonce"]

    def _paint_circles(d, m, s):
        # Left circle (Collapse, highlights at step >= 2)
        al_l = 1.0 if step >= 2 else (0.45 if step == 1 else 0.25)
        d.ellipse((*m(cx_l - rad, cy_c - rad), *m(cx_l + rad, cy_c + rad)), outline=(*CORAL, int(195 * al_l)), width=max(2, int(2.2 * s)))
        d.ellipse((*m(cx_l - 3, cy_c - 3), *m(cx_l + 3, cy_c + 3)), fill=(*FAINT, int(180 * al_l)))

        # Animate collapse points pulling into a tight clump
        c_prog = progress(elapsed, 0.7) if step == 2 else (1.0 if step > 2 else 0.25)
        for idx, (au, av, cid) in enumerate(zip(col_data["ang_u"], col_data["ang_v"], labels_arr)):
            # Interpolate from spread to collapsed angle
            start_a = cid * (math.pi * 0.5) + (idx % 10) * 0.14
            ang_u = start_a + (au - start_a) * c_prog
            ang_v = start_a + (av - start_a) * c_prog
            ux, uy = cx_l + rad * math.cos(ang_u), cy_c + rad * math.sin(ang_u)
            vx, vy = cx_l + (rad - 11) * math.cos(ang_v), cy_c + (rad - 11) * math.sin(ang_v)
            col_c = cls_colors[cid]
            d.line((*m(ux, uy), *m(vx, vy)), fill=(*col_c, int(120 * al_l)), width=max(1, int(1.3 * s)))
            d.ellipse((*m(ux - 4.4, uy - 4.4), *m(ux + 4.4, uy + 4.4)), fill=(*col_c, int(225 * al_l)))

        # Collapse danger halo
        if step >= 2:
            hx = cx_l + rad * math.cos(0.72)
            hy = cy_c + rad * math.sin(0.72)
            d.ellipse((*m(hx - 24, hy - 24), *m(hx + 24, hy + 24)), outline=(*CORAL, int(220 * c_prog)), width=max(2, int(2.2 * s)))

        # Right circle (Full InfoNCE, highlights at step >= 3)
        al_r = 1.0 if step >= 3 else 0.28
        d.ellipse((*m(cx_r - rad, cy_c - rad), *m(cx_r + rad, cy_c + rad)), outline=(*MINT, int(205 * al_r)), width=max(2, int(2.4 * s)))
        d.ellipse((*m(cx_r - 3, cy_c - 3), *m(cx_r + 3, cy_c + 3)), fill=(*FAINT, int(180 * al_r)))

        o_prog = progress(elapsed, 0.7) if step == 3 else (1.0 if step > 3 else 0.15)
        for idx, (au, av, cid) in enumerate(zip(opt_data["ang_u"], opt_data["ang_v"], labels_arr)):
            # Interpolate from collapsed cluster outward to uniform quadrants!
            ang_u = 0.72 + (au - 0.72) * o_prog
            ang_v = 0.72 + (av - 0.72) * o_prog
            ux, uy = cx_r + rad * math.cos(ang_u), cy_c + rad * math.sin(ang_u)
            vx, vy = cx_r + (rad - 12) * math.cos(ang_v), cy_c + (rad - 12) * math.sin(ang_v)
            col_c = cls_colors[cid]
            d.line((*m(ux, uy), *m(vx, vy)), fill=(*col_c, int(165 * al_r)), width=max(1, int(1.5 * s)))
            d.ellipse((*m(ux - 4.6, uy - 4.6), *m(ux + 4.6, uy + 4.6)), fill=(*col_c, int(240 * al_r)))
            d.ellipse((*m(vx - 3.3, vy - 3.3), *m(vx + 3.3, vy + 3.3)), fill=(*WHITE, int(180 * al_r)))

    aa_overlay(draw, (190, 294, 1000, 554), _paint_circles)

    # Metrics cleanly flanking each circle (avoiding mascot on bottom-right)
    al_l_t = 1.0 if step >= 2 else 0.45
    label(draw, (330, 552), "无负样本：表示坍缩（全挤一点）", 19, color(CORAL, al_l_t), "sans_bold", anchor="mm")
    label(
        draw,
        (330, 580),
        f"对齐 {col_data['align_loss']:.4f}  |  均匀 {col_data['uniform_loss']:.2f}  |  分类 {col_data['linear_acc_pct']:.1f}%",
        16,
        color(MUTED, al_l_t),
        "sans",
        anchor="mm",
    )

    al_r_t = 1.0 if step >= 3 else 0.35
    label(draw, (856, 552), "完整 InfoNCE：对齐 + 均匀铺满", 19, color(MINT, al_r_t), "sans_bold", anchor="mm")
    label(
        draw,
        (856, 580),
        f"对齐 {opt_data['align_loss']:.4f}  |  均匀 {opt_data['uniform_loss']:.2f}  |  分类 {opt_data['linear_acc_pct']:.1f}%",
        16,
        color(GOLD if step >= 3 else MUTED, al_r_t),
        "sans_bold",
        anchor="mm",
    )

    # Middle divider arrow
    draw_arrow_hi(draw, (534, 424), (650, 424), color(VIOLET, 0.85 if step >= 3 else 0.35), width=3, head_len=12)
    label(draw, (592, 398), "加入负样本斥力", 16, color(VIOLET, 0.9 if step >= 3 else 0.4), "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 6: Temperature tau Hard-Negative Focus & False-Negative Tradeoff
# ---------------------------------------------------------------------------
def draw_temperature_batch_dynamics(draw, step, elapsed, t):
    heading(draw, "温度系数 τ 与大 Batch 的生死线", size=42)
    subheading(draw, "τ 控制硬负样本的梯度聚焦强度，在精细判别与假负样本容错间走钢丝", "Wang & Liu (CVPR 2021) · CLIP 初始 τ = 0.07")

    p = progress(elapsed, 0.55)
    th = sim_data()["temperature_hard_neg"]
    wp = th["weight_profiles"]

    # Left chart: 16 sorted negative samples' Softmax gradient weights under tau=0.03, 0.07, 1.00
    box_l = (96, 278, 566, 488)
    lx0, ly0, lx1, ly1 = box_l
    draw_axis(
        draw,
        box_l,
        x_ticks=[(0.06, "最硬 #1"), (0.35, "#6"), (0.68, "#11"), (0.96, "最远 #16")],
        y_ticks=[(0.0, "0%"), (0.50, "50%"), (1.0, "100%")],
        x_label="按相似度排序的负样本",
        y_label="梯度排斥权重",
    )
    label(draw, (96, 208), "负样本梯度权重分布（实测 16 负样本）", 19, WHITE, "sans_bold")

    w03 = wp["0.03"]["weights"]
    w07 = wp["0.07"]["weights"]
    w10 = wp["1.00"]["weights"]

    def _paint_left_bars(d, m, s):
        n_bars = len(w03)
        slot_w = (lx1 - lx0 - 16) / n_bars
        for idx in range(n_bars):
            cx_b = lx0 + 10 + (idx + 0.5) * slot_w
            # Bar for tau=0.03 (CORAL)
            if step >= 2:
                a03 = p if step == 2 else 0.90
                h03 = w03[idx] * (ly1 - ly0) * a03
                d.rectangle(
                    (*m(cx_b - slot_w * 0.36, ly1 - h03), *m(cx_b - slot_w * 0.06, ly1)),
                    fill=(*CORAL, int(230 * a03)),
                )
            # Bar for tau=0.07 (GOLD)
            a07 = p if step == 1 else 1.0
            h07 = w07[idx] * (ly1 - ly0) * a07
            d.rectangle(
                (*m(cx_b - slot_w * 0.04, ly1 - h07), *m(cx_b + slot_w * 0.24, ly1)),
                fill=(*GOLD, int(235 * a07)),
            )
            # Line/dots for tau=1.00 (BLUE flat)
            if step >= 3:
                h10 = w10[idx] * (ly1 - ly0)
                py10 = ly1 - h10
                d.ellipse((*m(cx_b - 3.6, py10 - 3.6), *m(cx_b + 3.6, py10 + 3.6)), fill=(*BLUE, int(235 * p)))

        if step >= 3:
            pts_10 = [m(lx0 + 10 + (idx + 0.5) * slot_w, ly1 - w10[idx] * (ly1 - ly0)) for idx in range(n_bars)]
            draw_glow_polyline_hi(d, pts_10, BLUE, s, width=2.4, alpha=int(220 * p), glow=False)

    aa_overlay(draw, (lx0 - 6, ly0 - 6, lx1 + 6, ly1 + 6), _paint_left_bars)

    # Crisp inline legend inside upper-right of left plot
    label(draw, (558, 286), f"τ=0.07（黄金）Top-1: {wp['0.07']['top1_pct']}%", 16, GOLD, "sans_bold", anchor="rt")
    if step >= 2:
        label(draw, (558, 312), f"τ=0.03（过尖）Top-1: {wp['0.03']['top1_pct']}%", 16, color(CORAL, p if step == 2 else 1.0), "sans_bold", anchor="rt")
    if step >= 3:
        label(draw, (558, 338), f"τ=1.00（过平）Top-1: {wp['1.00']['top1_pct']}%", 16, color(BLUE, p), "sans_bold", anchor="rt")

    # Gradient formula cleanly at bottom-left
    formula(
        draw,
        (96, 578),
        r"\frac{\partial \mathcal{L}}{\partial s_j^-} \;=\; \frac{p_j}{\tau},\quad p_j \propto \exp(s_j^-/\tau)",
        20,
        color(VIOLET, p if step == 1 else 1.0),
        anchor="lm",
    )

    # Right chart: Inverted-U tau sweep curve with in-batch false negatives (x=666..1100, y=278..488)
    box_r = (666, 278, 1100, 488)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.0, "0.015"), (0.36, "0.07"), (0.62, "0.20"), (1.0, "1.0")],
        y_ticks=[(0.0, "45%"), (0.40, "55%"), (0.80, "65%"), (1.0, "70%")],
        x_label="温度系数 τ（对数刻度）",
        y_label="语义检索 Top-1 准确率",
    )
    label(draw, (666, 208), "含同语义假负样本的倒 U 型实测", 19, WHITE, "sans_bold")

    sweep = th["tau_sweep"]
    log_lo, log_hi = math.log(0.015), math.log(1.0)

    def to_r(tv, acc):
        u = (math.log(tv) - log_lo) / (log_hi - log_lo)
        px = rx0 + u * (rx1 - rx0)
        py = ry1 - ((acc - 45.0) / 25.0) * (ry1 - ry0)
        return px, py

    def _paint_right_curve(d, m, s):
        # Shaded golden zone tau in [0.07, 0.25]
        gx0 = to_r(0.07, 45.0)[0]
        gx1 = to_r(0.25, 45.0)[0]
        d.rectangle((*m(gx0, ry0), *m(gx1, ry1)), fill=(*GOLD, int(30 * (1.0 if step >= 3 else 0.4))))

        n_show = len(sweep) if step >= 3 else (5 if step == 2 else 2)
        if step == 3:
            n_show = max(2, int(round(len(sweep) * (0.45 + 0.55 * p))))
        pts = [m(*to_r(r["tau"], r["class_top1_pct"])) for r in sweep[:n_show]]
        draw_glow_polyline_hi(d, pts, MINT, s, width=3.2, alpha=245, glow=True)

        for r in sweep[:n_show]:
            px, py = to_r(r["tau"], r["class_top1_pct"])
            is_best = abs(r["tau"] - 0.20) < 1e-4
            col_d = GOLD if is_best else MINT
            rad_d = 6.2 if is_best else 4.2
            d.ellipse((*m(px - rad_d, py - rad_d), *m(px + rad_d, py + rad_d)), fill=(*col_d, 250))

    aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_right_curve)

    label(draw, (rx0 + 12, ry1 - 28), "过小：撕裂同类", 15, CORAL, "sans_bold")
    if step >= 3:
        label(draw, (to_r(0.15, 67.4)[0], ry0 + 22), "黄金温度区 62.5%", 16, color(GOLD, p), "sans_bold", anchor="mm")
        label(draw, (rx1 - 8, ry1 - 28), "过大：边界模糊", 15, color(BLUE, p), "sans_bold", anchor="rt")
        label(draw, (666, 578), "大 Batch + 黄金 τ：兼顾互信息与语义容错", 16, color(GOLD, p), "sans_bold")
