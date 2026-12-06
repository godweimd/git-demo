"""Act 3 & Act 4 animated scenes for S1E06 (deep double descent through single-cell & outro)."""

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
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Cached deterministic illustrative clusters for Single-Cell Batch vs Bio
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _single_cell_clusters():
    """Illustrative 2 cell subtypes x 2 sequencing batches across 3 integration states."""
    rng = np.random.default_rng(202201)
    n_per = 18
    # Base local jitter for each of the 4 groups: (subtype in {0,1}, batch in {0,1})
    jitter = {(st, ba): rng.normal(0.0, 0.11, size=(n_per, 2)) for st in (0, 1) for ba in (0, 1)}

    # State 0: Uncorrected (high variance — batches dominate, split horizontally)
    centers_raw = {
        (0, 0): (-0.56, 0.34),
        (1, 0): (-0.42, -0.34),
        (0, 1): (0.44, 0.38),
        (1, 1): (0.58, -0.30),
    }
    # State 1: Balanced integration (batches merged, subtypes cleanly separated)
    centers_bal = {
        (0, 0): (-0.06, 0.44),
        (0, 1): (0.06, 0.42),
        (1, 0): (-0.05, -0.42),
        (1, 1): (0.05, -0.44),
    }
    # State 2: Over-corrected (high bias — everything collapsed into one mixed ball)
    centers_over = {
        (0, 0): (-0.04, 0.06),
        (0, 1): (0.05, -0.05),
        (1, 0): (-0.03, -0.04),
        (1, 1): (0.04, 0.05),
    }
    return jitter, (centers_raw, centers_bal, centers_over)


# ---------------------------------------------------------------------------
# Scene 8: deep_dd (Nakkiran et al. 2020 Generalized Double Descent + Ridge)
# ---------------------------------------------------------------------------


def _dd_profile(u, kind="width"):
    """Smooth C1-continuous double-descent profiles tailored to each Nakkiran et al. (2020) axis."""
    if kind == "width":
        # Sharp interpolation spike at u=0.46 with deeper second descent
        classical = 0.52 * math.exp(-10.5 * u)
        spike = 0.68 / (1.0 + ((u - 0.46) / 0.046) ** 2)
        floor = 0.19 - 0.09 * ck.smoothstep(0.46, 0.94, u)
        return min(0.92, classical + spike + floor)
    if kind == "epoch":
        # Fast initial drop, broader mid-training bump around u=0.50, gradual late descent
        initial = 0.58 * math.exp(-12.0 * u)
        bump = 0.42 * math.exp(-((u - 0.50) / 0.115) ** 2)
        floor = 0.22 - 0.10 * ck.smoothstep(0.50, 0.95, u)
        return min(0.90, initial + bump + floor)
    # kind == "sample": generally improves with n, except a distinct critical bump around u=0.54
    trend = 0.56 * math.exp(-3.4 * u) + 0.08
    bump = 0.38 * math.exp(-((u - 0.54) / 0.072) ** 2)
    return min(0.90, trend + bump)


def draw_deep_dd(draw, step, elapsed, t):
    heading(draw, "深度双下降与有效模型复杂度")
    subheading(draw, "Nakkiran, Kaplun, Bansal, Yang, Barak & Sutskever · ICLR 2020", "示意图 · 依据论文框架")

    panels = [
        ("模型宽度", "ResNet-18 / Transformer", "宽度 / 参数量", BLUE, 0.46, "width"),
        ("训练轮数", "Epoch-wise Double Descent", "训练步数", GOLD, 0.50, "epoch"),
        ("样本量（临界带）", "多加数据可能先碰尖峰", "样本量 n", CORAL, 0.54, "sample"),
    ]

    show_ridge = step == 3
    ridge_a = progress(elapsed, 0.95) if show_ridge else 0.0

    for idx, (title, sub, xlabel, tone, peak_u, kind) in enumerate(panels):
        if step == 0 and idx > 0:
            continue
        if step == 1 and idx > 1:
            continue
        a = progress(elapsed, 0.75) if (step == idx) else 1.0

        px0 = 92 + idx * 366
        px1 = px0 + 318
        py0, py1 = 262, 456
        box = (px0, py0, px1, py1)

        label(draw, (px0, 206), title, 23, color(tone, a), "sans_bold")
        label(draw, (px0, 236), sub, 16, color(MUTED, a))
        draw_axis(draw, box, x_ticks=((0.1, "低"), (peak_u, "临界"), (0.9, "高")), show_y=True)
        label(draw, ((px0 + px1) * 0.5, py1 + 38), xlabel, 17, MUTED, anchor="mt")

        us = np.linspace(0.05, 0.95, 130)
        pts = [(px0 + u * (px1 - px0), py1 - (py1 - py0) * _dd_profile(u, kind=kind)) for u in us]
        # Regularized (ridge / weight decay) curve flattens each spike smoothly
        ridge_pts = [
            (px0 + u * (px1 - px0), py1 - (py1 - py0) * (0.48 * math.exp(-4.2 * u) + 0.13))
            for u in us
        ]
        n_show = max(2, int(len(pts) * a))

        def _paint_panel(d, m, s, p_list=pts, r_list=ridge_pts, pk=peak_u, col=tone, n_s=n_show):
            tx = px0 + pk * (px1 - px0)
            draw_dashed_line(d, m(tx, py0 + 4), m(tx, py1), (*CORAL, 120), width=1 * s, dash=6 * s, gap=5 * s)
            alpha_orig = 110 if show_ridge else 255
            d.line([m(*pt) for pt in p_list[:n_s]], fill=(*col, alpha_orig), width=3 * s, joint="curve")
            if show_ridge and ridge_a > 0.02:
                nr = max(2, int(len(r_list) * ridge_a))
                d.line([m(*pt) for pt in r_list[:nr]], fill=(*MINT, 255), width=3 * s, joint="curve")

        aa_overlay(draw, (px0 - 6, py0 - 6, px1 + 6, py1 + 6), _paint_panel)

    if step == 2:
        a2 = progress(elapsed, 0.55)
        label(draw, (92, 562), "有效模型复杂度（EMC）统一了宽度、训练轮数与样本量三条轴", 21, color(WHITE, a2))
    elif step == 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (92, 522), "暗线：无正则化 (λ = 0)    |    绿线：岭正则化 (λ > 0)", 17, color(MUTED, a3))
        formula(draw, (92, 566), r"\hat{\beta}_{\lambda} = (X^{⊤}X + \lambda I)^{-1}X^{⊤}y", 27, color(MINT, a3))
        label(draw, (560, 566), "恰当的正则化（λ > 0）可直接压平临界尖峰", 20, color(MINT, a3), anchor="lm")


# ---------------------------------------------------------------------------
# Scene 9: llm_implication (Bridging S1E02 VC-bound vs Implicit Bias)
# ---------------------------------------------------------------------------


def draw_llm_implication(draw, step, elapsed, t):
    heading(draw, "大模型的启示：为什么百亿参数没有崩？")
    subheading(draw, "承接 S1E02 一致大数定律：从“最坏情况计数”到“解的几何结构”")

    # Clean two-column architectural comparison without heavy boxes
    lx, rx = 96, 650
    draw.line((602, 224, 602, 566), fill=FAINT, width=1)

    # Left: Classical uniform convergence (S1E02)
    a0 = progress(elapsed, 0.6) if step == 0 else 1.0
    label(draw, (lx, 224), "经典一致大数定律（S1E02）", 26, color(CORAL, a0), "serif_heavy")
    label(draw, (lx, 266), "盯着整个假设空间里“最坏的那一个函数”", 20, color(MUTED, a0))
    formula(draw, (lx, 336), r"\sup_{h \in \mathcal{H}}\ |\hat{R}_n(h) - R(h)|", 36, color(WHITE, a0))

    # Minimal geometric illustration: huge cloud of functions, highlighting worst-case red point
    cx_l, cy_l = 326, 462
    def _paint_h_cloud(d, m, s):
        mx, my = m(cx_l, cy_l)
        rx_e, ry_e = 175 * s, 68 * s
        d.ellipse((mx - rx_e, my - ry_e, mx + rx_e, my + ry_e), fill=(*CORAL, 24), outline=(*CORAL, 150), width=2 * s)
        # Scattered candidate hypotheses
        for i in range(14):
            ang = i * 2.39996
            rr = 0.25 + 0.62 * ((i % 5) / 5.0)
            px, py = m(cx_l + 150 * rr * math.cos(ang), cy_l + 52 * rr * math.sin(ang))
            d.ellipse((px - 3.5 * s, py - 3.5 * s, px + 3.5 * s, py + 3.5 * s), fill=(*MUTED, 150))
        # Worst-case corner dot
        wx, wy = m(cx_l + 136, cy_l - 28)
        r = (6.5 + 1.2 * math.sin(t * 3.0)) * s
        d.ellipse((wx - r, wy - r, wx + r, wy + r), fill=(*CORAL, 255))

    aa_overlay(draw, (130, 380, 520, 545), _paint_h_cloud)
    label(draw, (326, 558), "只数参数 p 或 VC 维 → 误判 p ≫ n 必崩", 19, color(CORAL, a0), anchor="mm")

    # Right: Modern overparameterization
    if step >= 1:
        a1 = progress(elapsed, 0.6) if step == 1 else 1.0
        label(draw, (rx, 224), "现代过参数化机制", 26, color(MINT, a1), "serif_heavy")
        label(draw, (rx, 266), "优化器不会瞎选，只走到极小的平滑子集", 20, color(MUTED, a1))

        # Two crisp pillars with generous breathing room
        label(draw, (rx, 316), "01 · 隐式偏置", 22, color(MINT, a1), "sans_bold")
        label(draw, (rx + 18, 350), "梯度下降天然偏爱低范数平滑解", 19, color(WHITE, a1))

        if step == 2:
            a2 = progress(elapsed, 0.6)
            label(draw, (rx, 412), "02 · 海量数据 + 权重衰减", 22, color(BLUE, a2), "sans_bold")
            label(draw, (rx + 18, 446), "将有效复杂度推离临界尖峰", 19, color(WHITE, a2))

            # Clean two-line closing note well clear of Little Sigma
            label(draw, (rx, 514), "并非免疫过拟合，", 20, color(GOLD, a2), "sans_bold")
            label(draw, (rx, 546), "而是靠几何约束避开了临界尖峰", 20, color(GOLD, a2), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: single_cell (Luecken et al. 2022 Nature Methods — scIB)
# ---------------------------------------------------------------------------


def draw_single_cell(draw, step, elapsed, t):
    heading(draw, "单细胞图谱整合：去批次与保信号的走钢丝")
    sub_l = "单细胞转录组整合基准测试 scIB（左图示意 · 右侧论文公式）" if step >= 5 else "单细胞转录组整合基准测试 scIB"
    subheading(draw, sub_l, "Luecken 等 · Nature Methods · 2022")

    # Steps 0..2: Published benchmark scale KPIs
    if step <= 2:
        a = progress(elapsed, 0.6)
        kpis = [
            ("68", "方法与预处理组合", BLUE),
            ("23", "项已发表研究", GOLD),
            ("85", "个测序批次", CORAL),
            (">120", "万个单细胞", MINT),
        ]
        n_vis = 1 if step == 0 else (2 if step == 1 else 4)
        for idx in range(n_vis):
            val, desc, tone = kpis[idx]
            cx = 198 + idx * 282
            aa = progress(elapsed, 0.6) if (idx >= (0 if step == 0 else (1 if step == 1 else 2))) else 1.0
            label(draw, (cx, 328), val, 58, color(tone, aa), "math_bold", anchor="mm")
            draw.line((cx - 72, 376, cx + 72, 376), fill=color(FAINT, aa), width=1)
            label(draw, (cx, 408), desc, 21, color(WHITE, aa), anchor="mm")

        if step == 2:
            label(draw, (640, 502), "覆盖 13 项图谱级整合任务（论文报告值）", 22, color(MUTED, a), anchor="mm")
        else:
            label(draw, (640, 502), "同一类细胞在不同医院与测序仪间带有强烈技术批次效应", 22, MUTED, anchor="mm")
        return

    # Steps 3..4: 3-state illustrative cell-embedding visualization
    if step in (3, 4):
        jitter, centers_list = _single_cell_clusters()
        titles = [
            ("未校正（高方差）", "技术批次撕裂同一细胞亚型", CORAL),
            ("适度整合（平衡）", "跨批次对齐，亚型边界清晰", MINT),
            ("过度校正（高偏差）", "批次混匀，但亚型差异被抹平", GOLD),
        ]
        active_max = 1 if step == 3 else 3

        label(draw, (86, 206), "圆形 ○ / 三角 △ = 两种真实细胞亚型    |    冰蓝 / 珊瑚红 = 两个测序批次（教学示意）", 18, MUTED)

        for p_idx in range(active_max):
            title, desc, tone = titles[p_idx]
            a_p = progress(elapsed, 0.65) if (p_idx == active_max - 1) else 1.0
            px0 = 92 + p_idx * 366
            px1 = px0 + 318
            py0, py1 = 278, 506
            cx_m, cy_m = (px0 + px1) * 0.5, (py0 + py1) * 0.5

            label(draw, (cx_m, 250), title, 21, color(tone, a_p), "sans_bold", anchor="mm")
            # Open minimalist L-shaped embedding axes on pure black stage (zero closed card box)
            ax_col = color(tone, 0.55 * a_p)
            draw.line((px0, py0 + 8, px0, py1), fill=ax_col, width=2)
            draw.line((px0, py1, px1 - 8, py1), fill=ax_col, width=2)

            centers = centers_list[p_idx]
            def _paint_cells(d, m, s, ctrs=centers, al=round(235 * a_p)):
                for st in (0, 1):
                    for ba in (0, 1):
                        col = BLUE if ba == 0 else CORAL
                        cx_g, cy_g = ctrs[(st, ba)]
                        pts_j = jitter[(st, ba)]
                        for dx, dy in pts_j:
                            gx = cx_m + (cx_g + dx) * 124.0
                            gy = cy_m - (cy_g + dy) * 112.0
                            px, py = m(gx, gy)
                            r = 4.6 * s
                            if st == 0:
                                # Circle for subtype A
                                d.ellipse((px - r, py - r, px + r, py + r), fill=(*col, al))
                            else:
                                # Triangle for subtype B
                                tri = [(px, py - r * 1.25), (px - r * 1.15, py + r), (px + r * 1.15, py + r)]
                                d.polygon(tri, fill=(*col, al))

            aa_overlay(draw, (px0, py0, px1, py1), _paint_cells)
            label(draw, (cx_m, 534), desc, 18, color(MUTED, a_p), anchor="mm")
        return

    # Steps 5..6: scIB 2D Trade-off Plane with 0.6 Bio + 0.4 Batch iso-contours
    box = (106, 240, 610, 526)
    bx0, by0, bx1, by1 = box
    draw_axis(
        draw,
        box,
        x_ticks=((0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")),
        y_ticks=((0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")),
        x_label="批次校正得分（Batch）",
        y_label="生物信号保留（Bio）",
        show_y=True,
    )

    def to_sc(b_val, bio_val):
        return (bx0 + b_val * (bx1 - bx0), by1 - bio_val * (by1 - by0))

    a5 = progress(elapsed, 0.8) if step == 5 else 1.0

    def _sc_frontier(b):
        return 0.85 - 0.51 * ((max(0.0, b - 0.16) / 0.72) ** 4.4)

    def _paint_scib(d, m, s):
        # Iso-score contours: 0.6 * Bio + 0.4 * Batch = C -> Bio = (C - 0.4*Batch)/0.6
        for c_val in (0.45, 0.60, 0.75, 0.88):
            pts = []
            for b in np.linspace(0.0, 1.0, 40):
                bio = (c_val - 0.4 * b) / 0.6
                if 0.0 <= bio <= 1.0:
                    pts.append(m(*to_sc(b, bio)))
            if len(pts) >= 2:
                d.line(pts, fill=(*FAINT, round(155 * a5)), width=1 * s)
        # Smooth trade-off frontier passing cleanly through all 3 regimes
        bs = np.linspace(0.14, 0.90, 80)
        frontier = [m(*to_sc(b, _sc_frontier(b))) for b in bs]
        d.line(frontier, fill=(*BLUE, round(215 * a5)), width=3 * s, joint="curve")
        regimes = [
            (0.18, _sc_frontier(0.18), CORAL),   # Uncorrected
            (0.68, _sc_frontier(0.68), MINT),    # Balanced optimum
            (0.88, _sc_frontier(0.88), GOLD),    # Over-corrected
        ]
        for b, bio, col in regimes:
            px, py = m(*to_sc(b, bio))
            r = (7.5 if col == MINT else 6.0) * s
            d.ellipse((px - r, py - r, px + r, py + r), fill=(*col, round(255 * a5)))

    aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_scib)
    p_raw = to_sc(0.18, _sc_frontier(0.18))
    p_bal = to_sc(0.68, _sc_frontier(0.68))
    p_ovr = to_sc(0.88, _sc_frontier(0.88))
    label(draw, (p_raw[0] - 8, p_raw[1] - 16), "未校正", 17, CORAL, anchor="lb")
    label(draw, (p_bal[0] + 12, p_bal[1] - 18), "平衡整合", 18, MINT, "sans_bold", anchor="lb")
    label(draw, (p_ovr[0] - 14, p_ovr[1] + 6), "过度校正", 17, GOLD, anchor="rm")
    label(draw, (to_sc(0.45, 0.93)[0], to_sc(0.45, 0.93)[1]), "权衡前沿（示意）", 16, BLUE, anchor="mm")

    # Right column: Official scIB formula & rationale
    rx = 668
    label(draw, (rx, 244), "scIB 官方综合评分权重", 25, WHITE, "serif_heavy")
    formula(draw, (rx, 326), r"\text{Overall} = 0.6 \times \text{Bio} + 0.4 \times \text{Batch}", 31, MINT)
    label(draw, (rx, 398), "60% 生物信号保留  vs  40% 批次校正", 21, GOLD, "sans_bold")
    if step == 6:
        a6 = progress(elapsed, 0.55)
        label(draw, (rx, 464), "残留批次噪声（方差）仍可复查校正", 21, color(BLUE, a6))
        label(draw, (rx, 504), "抹平真实生物差异（偏差）却不可逆转", 21, color(CORAL, a6), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: takeaway (Unified dual-plane synthesis)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "把两张图放在一起看")
    subheading(draw, "从过参数化大模型到单细胞图谱：同一把偏差-方差标尺")

    # Left mini-stage: Double Descent curve
    lbox = (96, 250, 566, 460)
    lx0, ly0, lx1, ly1 = lbox
    label(draw, (lx0, 212), "机器学习：双下降与隐式偏置", 22, MINT, "sans_bold")
    draw_axis(draw, lbox, x_ticks=((0.48, "p = n"), (0.9, "p ≫ n")), show_y=True)

    us = np.linspace(0.05, 0.95, 130)
    dd_pts = [(lx0 + u * (lx1 - lx0), ly1 - (ly1 - ly0) * _dd_profile(u, kind="width")) for u in us]
    # Right mini-stage: Single-cell Bio vs Batch
    rbox = (660, 250, 1130, 460)
    rx0, ry0, rx1, ry1 = rbox
    label(draw, (rx0, 212), "生物统计：去批次 vs 保生物信号", 22, GOLD, "sans_bold")
    draw_axis(draw, rbox, x_ticks=((0.15, "未校正"), (0.68, "平衡"), (0.9, "过度校正")), show_y=True)

    a = progress(elapsed, 0.7) if step == 0 else 1.0

    def _paint_both(d, m, s):
        tx = lx0 + 0.46 * (lx1 - lx0)
        draw_dashed_line(d, m(tx, ly0 + 4), m(tx, ly1), (*CORAL, 145), width=2 * s, dash=6 * s, gap=5 * s)
        d.line([m(*pt) for pt in dd_pts], fill=(*MINT, round(245 * a)), width=3 * s, joint="curve")

        # Right Pareto curve
        bs = np.linspace(0.14, 0.90, 70)
        sc_pts = [
            (rx0 + b * (rx1 - rx0), ry1 - (ry1 - ry0) * (0.85 - 0.51 * ((max(0.0, b - 0.16) / 0.72) ** 4.4)))
            for b in bs
        ]
        d.line([m(*pt) for pt in sc_pts], fill=(*GOLD, round(245 * a)), width=3 * s, joint="curve")
        # Highlight balanced dot
        bal_y = 0.85 - 0.51 * ((max(0.0, 0.68 - 0.16) / 0.72) ** 4.4)
        bx, by = m(rx0 + 0.68 * (rx1 - rx0), ry1 - (ry1 - ry0) * bal_y)
        r = (6.5 + 1.2 * math.sin(t * 3.0)) * s
        d.ellipse((bx - r, by - r, bx + r, by + r), fill=(*MINT, 255))

    aa_overlay(draw, (88, 240, 1140, 470), _paint_both)

    # Bottom two crisp synthesis takeaways
    label(draw, (96, 514), "1. 偏差-方差分解从未失效；过参数化时代，解的几何结构决定泛化。", 22, WHITE)
    if step >= 1:
        a1 = progress(elapsed, 0.55)
        label(draw, (96, 558), "2. 别盲目把训练误差或批次差异压到零——先分清哪块是偏差，哪块是方差。", 22, color(GOLD, a1), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 12: outro (Minimalist pure-black finale)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.7) if step == 0 else 1.0
    label(draw, (640, 224), "钟形之外", 78, color(WHITE, a0), "serif_heavy", anchor="mm")
    label(draw, (640, 314), "参数越多未必越乱，关键看你选了哪一个解", 31, color(GOLD, a0), "serif_heavy", anchor="mm")

    if step == 1:
        a1 = progress(elapsed, 0.65)
        draw.line((340, 368, 940, 368), fill=color(FAINT, a1), width=1)
        label(draw, (640, 412), "第一季《随机世界的基石》完结  ·  第二季《信息、似然与推断》敬请期待", 20, color(BLUE, a1), anchor="mm")
        label(
            draw,
            (640, 474),
            "GEMAN ET AL. (1992) · BELKIN ET AL. (2019, 2020) · NAKKIRAN ET AL. (2020)",
            17,
            color(MUTED, a1),
            "math",
            anchor="mm",
        )
        label(
            draw,
            (640, 504),
            "HASTIE ET AL. (2022) · LUECKEN ET AL. (NATURE METHODS, 2022)",
            17,
            color(MUTED, a1),
            "math",
            anchor="mm",
        )
