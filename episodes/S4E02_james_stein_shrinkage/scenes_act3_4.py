"""Act III, Act IV, Takeaway & Outro scene drawers for S4E02: James-Stein Shrinkage.

Scenes:
  8.  ridge_weight_decay   — SVD axis shrinkage + high-D Ridge U-curve (n=75, p=45) + AdamW
  9.  llm_shrinkage_modern — Label Smoothing, AdamW/LoRA decay, Multi-task / MoE borrowing strength
  10. bio_limma_eb         — 20,000-gene n=3/group limma Empirical Bayes variance shrinkage & moderated t
  11. bio_deseq2_lfc       — 2,500-gene RNA-seq MA-plot dynamic LFC shrinkage (DESeq2)
  12. takeaway             — One Blueprint across Math / AI / Bio + Season 4 strip & S4E03 teaser
  13. outro                — Pure-black minimalist closing aphorism
"""

import math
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
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: Ridge Regression & LLM Weight Decay (AdamW)
# ---------------------------------------------------------------------------
def draw_ridge_weight_decay(draw, step, elapsed, t):
    rd = sim_data()["ridge"]
    heading(draw, "岭回归与大模型 Weight Decay", size=42)
    subheading(draw, "Hoerl & Kennard (1970) → AdamW · 奇异值主轴上的自适应收缩", "第三幕 · AI 映射")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left half: Ridge objective + SVD singular-axis shrinkage bars
    formula(
        draw,
        (86, 220),
        r"\hat{\beta}_{\text{Ridge}} = \argmin_{\beta}\; ‖y - X\beta‖^2 + \lambda ‖\beta‖^2",
        21,
        WHITE,
        anchor="lm",
        alpha=a0,
    )
    if step >= 1:
        formula(
            draw,
            (86, 270),
            r"f_j = \frac{d_j^2}{d_j^2 + \lambda}",
            22,
            MINT,
            anchor="lm",
            alpha=a1,
        )
        label(draw, (242, 270), "沿第 j 条奇异值主轴的保留因子", 17, color(MUTED, a1), role="sans", anchor="lm")

    # SVD shrinkage factor bars (12 singular axes spanning full 45-dim spectrum d1..d45)
    s_box = (118, 348, 592, 476)
    draw_axis(
        draw,
        s_box,
        x_ticks=[(0.04, "d1"), (0.31, "d15"), (0.63, "d30"), (0.96, "d45")],
        y_ticks=[(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="奇异值主轴（信号强 → 噪声重）",
        y_label="主轴保留系数",
    )

    sx0, sy0, sx1, sy1 = s_box
    factors = rd["top_shrink_factors"]
    n_bars = len(factors)
    shrink_anim = ck.smoothstep(0.0, 1.15, elapsed) if step == 1 else (1.0 if step >= 2 else 0.0)

    def _paint_svd_bars(d, m, s):
        # OLS = 1.0 dashed ceiling
        draw_dashed_line(d, m(sx0, sy0), m(sx1, sy0), (*BLUE, 150), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))
        slot = (sx1 - sx0) / n_bars
        bw = slot * 0.62
        for i, f_target in enumerate(factors):
            cur_f = 1.0 - (1.0 - f_target) * shrink_anim
            bx_l = sx0 + i * slot + (slot - bw) * 0.5
            bx_r = bx_l + bw
            top_y = sy1 - (sy1 - sy0) * cur_f
            # Background ghost bar showing OLS=1.0
            d.rounded_rectangle(
                (*m(bx_l, sy0), *m(bx_r, sy1)),
                radius=int(3 * s),
                fill=(*BLUE, 26),
            )
            col_b = MINT if f_target >= 0.72 else (VIOLET if f_target >= 0.45 else CORAL)
            d.rounded_rectangle(
                (*m(bx_l, top_y), *m(bx_r, sy1)),
                radius=int(3 * s),
                fill=(*col_b, 215),
                outline=(*col_b, 255),
                width=max(1, int(1.5 * s)),
            )

    aa_overlay(draw, (108, 338, 604, 488), _paint_svd_bars)

    if step == 0:
        label(draw, (86, 558), "普通最小二乘（λ = 0）：全部分量原样放行，噪声被无限放大", 17, color(BLUE, a0), role="sans")
    else:
        label(draw, (86, 558), "大奇异值近乎不动（保信号）· 小奇异值狠压扁（去噪声）", 17, color(MINT, a1), role="sans_bold")

    # Vertical subtle divider
    draw.line((628, 214, 628, 576), fill=FAINT, width=1)

    # Right half: High-D Ridge Simulation U-curve (n=75, p=45)
    # y range [0.4, 3.3] so both test and train curves rise smoothly with zero flat-clipping
    r_box = (686, 246, 1094, 452)
    draw_axis(
        draw,
        r_box,
        x_ticks=[(0.0, "OLS"), (0.28, "1"), (0.59, "10"), (0.90, "100")],
        y_ticks=[(0.0, "0.4"), (0.379, "1.5"), (0.724, "2.5"), (1.0, "3.3")],
        x_label="正则化强度 λ（对数标尺）",
        y_label="测试集 MSE（n=75, p=45）",
    )

    rx0, ry0, rx1, ry1 = r_box
    lams = rd["lambdas"]
    t_mses = rd["test_mse"]
    tr_mses = rd["train_mse"]

    def map_lam(lv):
        # Map 0 -> 0.0, 0.2..250 -> log scale in [0.06, 1.0]
        if lv <= 0.0:
            return rx0
        u = (math.log10(lv) - math.log10(0.2)) / (math.log10(250.0) - math.log10(0.2))
        return rx0 + (rx1 - rx0) * (0.06 + 0.94 * max(0.0, min(1.0, u)))

    def map_mse(mv):
        u = (mv - 0.4) / 2.9
        return ry1 - (ry1 - ry0) * max(0.0, min(1.0, u))

    best_idx = int(np.argmin(t_mses))
    curve_prog = ck.smoothstep(0.0, 1.1, elapsed) if step == 2 else (1.0 if step >= 3 else (0.35 if step == 1 else 0.12))

    def _paint_ridge_curve(d, m, s):
        n_show = max(2, int(round(2 + (len(lams) - 2) * curve_prog)))
        pts_test = [m(map_lam(lams[i]), map_mse(t_mses[i])) for i in range(n_show)]
        pts_train = [m(map_lam(lams[i]), map_mse(tr_mses[i])) for i in range(n_show)]

        # Training MSE subtle line
        d.line(pts_train, fill=(*MUTED, 165), width=max(1, int(1.9 * s)), joint="curve")
        # Test MSE glowing curve
        draw_glow_polyline_hi(d, pts_test, GOLD, s, width=3.2, alpha=250, glow=True)

        # OLS point
        ox_p, oy_p = map_lam(0.0), map_mse(t_mses[0])
        d.ellipse((*m(ox_p - 5.5, oy_p - 5.5), *m(ox_p + 5.5, oy_p + 5.5)), fill=(*CORAL, 255))

        # Best Ridge point when reached + delicate vertical pointer into open U-bowl
        if n_show > best_idx:
            bx_p, by_p = map_lam(lams[best_idx]), map_mse(t_mses[best_idx])
            draw_dashed_line(d, m(bx_p, by_p), m(bx_p, ry1), (*MINT, 190), width=max(1, int(1.8 * s)), dash=int(6 * s), gap=int(5 * s))
            d.line((*m(bx_p, by_p - 8), *m(bx_p, by_p - 46)), fill=(*MINT, 175), width=max(1, int(1.5 * s)))
            d.ellipse((*m(bx_p - 7, by_p - 7), *m(bx_p + 7, by_p + 7)), fill=(*MINT, 255), outline=(*WHITE, 230), width=max(1, int(1.6 * s)))

    aa_overlay(draw, (674, 236, 1110, 466), _paint_ridge_curve)

    # Zero-collision annotations placed cleanly in open pockets
    label(draw, (map_lam(0.0) + 12, map_mse(t_mses[0]) - 18), f"OLS {rd['ols_test_mse']:.3f}", 15, CORAL, role="math_bold", anchor="lb")
    if step >= 2:
        bx_p, by_p = map_lam(lams[best_idx]), map_mse(t_mses[best_idx])
        label(draw, (bx_p, by_p - 82), f"最优 Ridge {rd['ridge_best_mse']:.3f}", 16, MINT, role="sans_bold", anchor="mm")
        label(draw, (bx_p, by_p - 60), f"λ={rd['best_lambda']:.1f} · 降 {rd['mse_drop_pct']:.1f}%", 15, GOLD, role="sans_bold", anchor="mm")
        label(draw, (rx1 - 8, ry1 - 12), "训练误差（灰线）", 14, (182, 196, 218), role="sans", anchor="rb")

    # Right-bottom summary / AdamW reveal (strictly kept left of x=1085 to protect mascot clearance)
    if step == 2:
        label(
            draw,
            (662, 534),
            f"权重模长：OLS {rd['ols_beta_norm']:.2f} → Ridge {rd['ridge_beta_norm']:.2f}（真值 {rd['true_beta_norm']:.2f}）",
            17,
            color(MINT, a2),
            role="sans_bold",
        )
        label(draw, (662, 564), "适度向原点收缩，测试误差暴跌 46.6%！", 17, color(GOLD, a2), role="sans")
    elif step >= 3:
        label(draw, (662, 518), "大模型标配 AdamW（解耦权重衰减）：", 17, color(VIOLET, a3), role="sans_bold")
        formula(
            draw,
            (662, 558),
            r"\theta_{t+1} = (1 - \eta\lambda)\,\theta_t - \eta\,\hat{m}_t / \sqrt{\hat{v}_t}",
            20,
            WHITE,
            anchor="lm",
            alpha=a3,
        )


# ---------------------------------------------------------------------------
# Scene 9: Modern LLM Shrinkage Family (Label Smoothing, LoRA/AdamW, MoE)
# ---------------------------------------------------------------------------
def draw_llm_shrinkage_modern(draw, step, elapsed, t):
    heading(draw, "现代大模型里的收缩家族", size=42)
    subheading(draw, "从防过度自信、低秩微调到多任务跨群体“借力”", "第三幕 · 现代 AI 图谱")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.55)

    # 3 clean frameless columns (3B1B minimalist)
    col_x = [244, 608, 972]
    col_w = 304
    act_alpha = [
        a0 if step == 0 else 1.0,
        a1 if step >= 1 else 0.35 * a0,
        a2 if step >= 2 else 0.35 * a0,
    ]

    # Top column headers + thin accent rules
    headers = [
        ("① 标签平滑", "Label Smoothing", BLUE),
        ("② AdamW 与 LoRA", "参数向零收缩", VIOLET),
        ("③ 多任务与 MoE", "跨任务“借力”", MINT),
    ]
    for i, (h_cn, h_en, col_h) in enumerate(headers):
        al = act_alpha[i]
        cx = col_x[i]
        label(draw, (cx, 224), h_cn, 22, color(col_h, al), role="serif_heavy", anchor="mm")
        label(draw, (cx, 250), h_en, 15, color(MUTED, al), role="sans", anchor="mm")
        draw.line((cx - 122, 266, cx + 122, 266), fill=color(col_h, al * 0.8), width=2)

    # Vertical faint separators between columns
    draw.line((426, 220, 426, 514), fill=FAINT, width=1)
    draw.line((790, 220, 790, 514), fill=FAINT, width=1)

    # Minimal vector schematics inside y = 284..404
    def _paint_schematics(d, m, s):
        # --- Col 1: One-hot bar shrinking slightly toward uniform distribution ---
        al1 = act_alpha[0]
        bx0, by_base = col_x[0] - 104, 392
        pulse1 = 0.5 + 0.5 * math.sin(t * 1.8) if step >= 1 else 0.3
        vals_raw = [0.0, 1.0, 0.0, 0.0]
        eps_ls = 0.16 * (0.5 + 0.5 * pulse1)
        vals_ls = [(1 - eps_ls) * v + eps_ls * 0.25 for v in vals_raw]
        u_y = by_base - 88 * 0.25
        draw_dashed_line(d, m(bx0 - 8, u_y), m(bx0 + 208, u_y), (*GOLD, int(175 * al1)), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))
        for k, (vr, vl) in enumerate(zip(vals_raw, vals_ls)):
            x_l = bx0 + k * 52 + 8
            x_r = x_l + 32
            h_raw = 88 * vr
            h_ls = 88 * vl
            if h_raw > 2:
                d.rounded_rectangle((*m(x_l, by_base - h_raw), *m(x_r, by_base)), radius=int(3 * s), outline=(*CORAL, int(160 * al1)), width=max(1, int(1.6 * s)))
            d.rounded_rectangle((*m(x_l, by_base - max(4, h_ls)), *m(x_r, by_base)), radius=int(3 * s), fill=(*BLUE, int(215 * al1)))
        # Small inward arrow on tall bar
        draw_arrow_hi(d, m(bx0 + 76, by_base - 92), m(bx0 + 76, by_base - 88 * vals_ls[1] - 4), (*GOLD, int(235 * al1)), width=max(2, int(2.0 * s)), head_len=7 * s)
        d.line((*m(bx0 - 8, by_base), *m(bx0 + 208, by_base)), fill=(*FAINT, int(220 * al1)), width=max(1, int(1.8 * s)))

        # --- Col 2: LoRA ΔW = BA radial contraction toward W_0 (no center dot blocking text) ---
        al2 = act_alpha[1]
        cx2, cy2 = col_x[1], 342
        r_out, r_in = 56, 32
        d.ellipse((*m(cx2 - r_out, cy2 - r_out), *m(cx2 + r_out, cy2 + r_out)), fill=(*VIOLET, int(20 * al2)), outline=(*VIOLET, int(185 * al2)), width=max(2, int(2.0 * s)))
        d.ellipse((*m(cx2 - r_in, cy2 - r_in), *m(cx2 + r_in, cy2 + r_in)), fill=(*MINT, int(28 * al2)), outline=(*MINT, int(235 * al2)), width=max(2, int(2.2 * s)))
        pull2 = 0.06 * math.sin(t * 2.2)
        for ang in (0.35, 1.9, 3.5, 5.1):
            p0 = m(cx2 + r_out * (0.94 + pull2) * math.cos(ang), cy2 + r_out * (0.94 + pull2) * math.sin(ang))
            p1 = m(cx2 + r_in * 1.12 * math.cos(ang), cy2 + r_in * 1.12 * math.sin(ang))
            draw_arrow_hi(d, p0, p1, (*VIOLET, int(245 * al2)), width=max(2, int(2.1 * s)), head_len=8 * s)

        # --- Col 3: Multi-task / MoE hub-and-spoke borrowing strength ---
        al3 = act_alpha[2]
        cx3, cy3 = col_x[2], 342
        # Central shared representation hub
        d.ellipse((*m(cx3 - 26, cy3 - 26), *m(cx3 + 26, cy3 + 26)), fill=(*MINT, int(42 * al3)), outline=(*MINT, int(245 * al3)), width=max(2, int(2.4 * s)))
        spokes = [(-86, -34, BLUE), (86, -34, GOLD), (-86, 36, VIOLET), (86, 36, CORAL)]
        for idx_s, (dx, dy, col_s) in enumerate(spokes):
            nx, ny = cx3 + dx, cy3 + dy
            d.line((*m(cx3 + dx * 0.34, cy3 + dy * 0.34), *m(nx - dx * 0.22, ny - dy * 0.22)), fill=(*MINT, int(195 * al3)), width=max(2, int(2.0 * s)))
            # Travelling pulse dot showing information sharing
            ph = (t * 0.7 + idx_s * 0.25) % 1.0
            px = nx - dx * 0.22 - (dx * 0.44) * ph
            py = ny - dy * 0.22 - (dy * 0.44) * ph
            d.ellipse((*m(px - 3.5, py - 3.5), *m(px + 3.5, py + 3.5)), fill=(*GOLD, int(240 * al3)))
            d.ellipse((*m(nx - 15, ny - 15), *m(nx + 15, ny + 15)), fill=(*col_s, int(42 * al3)), outline=(*col_s, int(235 * al3)), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (96, 276, 1136, 410), _paint_schematics)

    # Labels inside schematics
    label(draw, (col_x[0] + 106, 364), "均匀", 13, color(GOLD, act_alpha[0]), role="sans_bold", anchor="rm")
    formula(draw, (col_x[1], 342), "W_0", 20, WHITE, anchor="mm", alpha=act_alpha[1])
    label(draw, (col_x[2], 342), "共享", 14, color(MINT, act_alpha[2]), role="sans_bold", anchor="mm")

    # Formulas & concise takeaways under each column (y = 432..502)
    formula(draw, (col_x[0], 434), r"y_{\text{LS}} = (1 - \varepsilon)\, y + \varepsilon / K", 19, BLUE, anchor="mm", alpha=act_alpha[0])
    label(draw, (col_x[0], 470), "拉回极端 1/0 概率，专治过度自信", 16, color(WHITE, act_alpha[0]), role="sans", anchor="mm")
    label(draw, (col_x[0], 498), "等价于向均匀分布做收缩", 15, color(MUTED, act_alpha[0]), role="sans", anchor="mm")

    formula(draw, (col_x[1], 434), r"W = W_0 + \Delta W,\; \Delta W \to 0", 19, VIOLET, anchor="mm", alpha=act_alpha[1])
    label(draw, (col_x[1], 470), "微调增量锚定原点，防小样本过拟合", 16, color(WHITE, act_alpha[1]), role="sans", anchor="mm")
    label(draw, (col_x[1], 498), "每步衰减都是高维径向收缩", 15, color(MUTED, act_alpha[1]), role="sans", anchor="mm")

    formula(draw, (col_x[2], 434), r"\theta_{\text{task}} \leftarrow \text{Shared Prior}", 19, MINT, anchor="mm", alpha=act_alpha[2])
    label(draw, (col_x[2], 470), "跨子任务共享表征、互相校准方差", 16, color(WHITE, act_alpha[2]), role="sans", anchor="mm")
    label(draw, (col_x[2], 498), "样本稀缺时向全体“借力”", 15, color(MUTED, act_alpha[2]), role="sans", anchor="mm")

    # Bottom unified insight safely away from mascot
    draw.line((86, 530, 1086, 530), fill=FAINT, width=1)
    label(
        draw,
        (86, 558),
        "共同数学灵魂：主动引入一点点偏差，换取高维方差的大幅坍缩（经验贝叶斯的现代回响）",
        18,
        color(GOLD, max(a0 * 0.7, a2)),
        role="sans_bold",
    )


# ---------------------------------------------------------------------------
# Scene 10: Biostatistics Part 1 — Microarray & limma Moderated t-statistic
# ---------------------------------------------------------------------------
def draw_bio_limma_eb(draw, step, elapsed, t):
    lm = sim_data()["bio_limma"]
    pts = lm["vis_points"]

    heading(draw, "基因芯片与 limma：向群体借方差", size=42)
    subheading(draw, "Smyth (2004) · 20,000 基因每组仅 n = 3 重复的小样本救星", "第四幕 · 生物医药 1")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left half: Scatter plot (gene SD vs |t|), smoothly morphing from ordinary t -> limma moderated t
    box = (128, 246, 594, 480)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "0.0"), (0.333, "0.5 (先验)"), (0.667, "1.0"), (1.0, "1.5")],
        y_ticks=[(0.0, "0"), (0.25, "4"), (0.5, "8"), (0.75, "12"), (1.0, "16")],
        x_label="基因标准差（原始 → 收缩后）",
        y_label="|t| 统计量",
    )

    bx0, by0, bx1, by1 = box
    s_max = 1.5
    t_max = 16.0
    shrink_p = ck.smoothstep(0.0, 1.35, elapsed) if step == 2 else (1.0 if step >= 3 else 0.0)

    def map_pt(sv, tv):
        px = bx0 + (bx1 - bx0) * min(1.0, max(0.0, sv / s_max))
        py = by1 - (by1 - by0) * min(1.0, max(0.0, tv / t_max))
        return px, py

    def _paint_limma_scatter(d, m, s):
        # Prior s0 = 0.50 vertical dashed line
        x_s0, _ = map_pt(lm["s0"], 0.0)
        draw_dashed_line(d, m(x_s0, by0), m(x_s0, by1), (*GOLD, 185), width=max(1, int(1.9 * s)), dash=int(7 * s), gap=int(5 * s))

        # Danger zone highlight in step 1 (tiny variance false positives!)
        if step == 1:
            p_tl = m(*map_pt(0.02, 15.8))
            p_br = m(*map_pt(0.28, 4.8))
            d.rounded_rectangle((*p_tl, *p_br), radius=int(8 * s), fill=(*CORAL, int(28 * a1)), outline=(*CORAL, int(210 * a1)), width=max(2, int(2.0 * s)))

        # Draw points with subtle migration trails during/after shrinkage
        for pt in pts:
            s_cur = pt["sg"] + (pt["s_tilde"] - pt["sg"]) * shrink_p
            t_cur = pt["abs_t_ord"] + (pt["abs_t_mod"] - pt["abs_t_ord"]) * shrink_p
            x0_p, y0_p = map_pt(pt["sg"], pt["abs_t_ord"])
            xc_p, yc_p = map_pt(s_cur, t_cur)

            is_de = pt["is_de"] == 1
            is_tiny_fp = (not is_de) and (pt["abs_t_ord"] > 5.0) and (pt["sg"] < 0.30)

            if shrink_p > 0.04 and is_tiny_fp:
                d.line((*m(x0_p, y0_p), *m(xc_p, yc_p)), fill=(*CORAL, 115), width=max(1, int(1.4 * s)))

            if is_de:
                col_p, rad, al_p = MINT, 3.6, 215
            elif is_tiny_fp:
                col_p, rad, al_p = CORAL, 4.8, 250
            else:
                col_p, rad, al_p = BLUE, 2.7, 130
            d.ellipse((*m(xc_p - rad, yc_p - rad), *m(xc_p + rad, yc_p + rad)), fill=(*col_p, al_p))

    aa_overlay(draw, (116, 238, 608, 506), _paint_limma_scatter)

    # Legend cleanly inside top-right of scatter plot
    label(draw, (bx1 - 8, by0 + 10), "● 真实差异基因", 14, MINT, role="sans_bold", anchor="rt")
    label(draw, (bx1 - 8, by0 + 32), "● 小方差假阳性（无差异）", 14, CORAL, role="sans_bold", anchor="rt")
    label(draw, (bx1 - 8, by0 + 54), "● 普通无差异基因", 14, BLUE, role="sans", anchor="rt")
    if step == 1:
        label(draw, (bx0 + 12, by0 + 14), "假阳性重灾区！", 15, CORAL, role="sans_bold")
    elif step >= 2:
        label(draw, (bx0 + 6, by0 + 14), "向全局先验 0.50 收缩", 14, GOLD, role="sans_bold")

    # Left bottom summary
    label(draw, (116, 558), "红点：仅因 3 次测量碰巧接近导致方差趋零，收缩后瞬间归位！", 16, MUTED, role="sans")

    # Right half: Problem -> limma formula -> 3 simulation metrics
    draw.line((636, 214, 636, 574), fill=FAINT, width=1)
    rx = 666

    if step == 0:
        label(draw, (rx, 232), "高通量小样本困局", 23, color(GOLD, a0), role="serif_heavy")
        label(draw, (rx, 286), "· 同时检测 20,000 个基因差异表达", 19, color(WHITE, a0), role="sans")
        label(draw, (rx, 326), "· 受限于标本经费，每组仅 n = 3 重复", 19, color(CORAL, a0), role="sans_bold")
        label(draw, (rx, 366), "· 每个基因的方差自由度仅有 d_g = 4", 19, color(WHITE, a0), role="sans")
        formula(draw, (rx, 434), r"t_g = \frac{\Delta \bar{x}_g}{s_g \sqrt{2/n}}", 27, BLUE, anchor="lm", alpha=a0)
    elif step == 1:
        label(draw, (rx, 232), "普通 t 检验为何翻车？", 23, color(CORAL, a1), role="serif_heavy")
        formula(draw, (rx, 298), r"t_g = \frac{\Delta \bar{x}_g}{s_g \sqrt{2/n}}", 27, CORAL, anchor="lm", alpha=a1)
        label(draw, (rx, 364), "· 20,000 次独立检验里，必有上百无辜基因", 18, color(WHITE, a1), role="sans")
        label(draw, (rx, 398), "  纯粹碰巧 3 次测得极接近 → s_g ≈ 0", 18, color(CORAL, a1), role="sans_bold")
        label(draw, (rx, 438), "· 极小分母一除，|t| 飙破天际炸出海量假阳性！", 18, color(GOLD, a1), role="sans_bold")
    else:
        # limma EB formula always visible in steps 2 & 3
        label(draw, (rx, 224), "limma 经验贝叶斯方差收缩（Smyth 2004）", 20, color(MINT, a2), role="serif_heavy")
        formula(
            draw,
            (rx, 286),
            r"s_{g,\text{mod}}^2 = \frac{d_0\, s_0^2 + d_g\, s_g^2}{d_0 + d_g}",
            25,
            WHITE,
            anchor="lm",
            alpha=a2,
        )
        formula(
            draw,
            (rx + 272, 286),
            r"t_{g,\text{mod}} = \frac{\Delta \bar{x}_g}{s_{g,\text{mod}} \sqrt{2/n}}",
            23,
            MINT,
            anchor="lm",
            alpha=a2,
        )
        label(draw, (rx, 342), "用全部 20,000 基因估出全局先验方差，拉回极端小方差", 17, color(MUTED, a2), role="sans")

        if step == 2:
            label(draw, (rx, 396), "· 样本方差极小 → 向上拉向全局先验，摁死假阳性", 18, color(CORAL, a2), role="sans_bold")
            label(draw, (rx, 434), "· 样本方差极大 → 向下拉向全局先验，救回真信号", 18, color(MINT, a2), role="sans_bold")
            label(draw, (rx, 474), "· 等价于把有效自由度从 4 扩充为 8！", 18, color(GOLD, a2), role="sans_bold")
        else:
            # Step 3: Clean 3-row metric bar scoreboard (strictly x <= 1068, y <= 556)
            draw.line((rx, 372, 1086, 372), fill=FAINT, width=1)
            label(draw, (rx, 384), "20,000 基因仿真战绩（普通 t → limma）", 17, color(GOLD, a3), role="sans_bold")

            metrics = [
                ("Top-500 假阳性", f"{lm['fp_top500_ord']} → {lm['fp_top500_mod']}（腰斩 -55%）", lm['fp_top500_ord'] / 200.0, lm['fp_top500_mod'] / 200.0, CORAL, MINT),
                ("Top-1000 真阳性", f"{lm['tp_top1000_ord']} → {lm['tp_top1000_mod']}（+126 个）", lm['tp_top1000_ord'] / 1000.0, lm['tp_top1000_mod'] / 1000.0, BLUE, MINT),
                ("全局 ROC-AUC", f"{lm['auc_ord']:.3f} → {lm['auc_mod']:.3f}", (lm['auc_ord'] - 0.85) / 0.15, (lm['auc_mod'] - 0.85) / 0.15, BLUE, GOLD),
            ]

            def _paint_limma_bars(d, m, s):
                bx_l, bx_r = rx, 1066
                for i, (_, _, v_old, v_new, c_old, c_new) in enumerate(metrics):
                    yy = 434 + i * 46
                    w_old = (bx_r - bx_l) * max(0.05, min(1.0, v_old)) * a3
                    w_new = (bx_r - bx_l) * max(0.05, min(1.0, v_new)) * a3
                    d.rounded_rectangle((*m(bx_l, yy), *m(bx_l + w_old, yy + 9)), radius=int(3 * s), fill=(*c_old, 160))
                    d.rounded_rectangle((*m(bx_l, yy + 13), *m(bx_l + w_new, yy + 23)), radius=int(3 * s), fill=(*c_new, 240))

            aa_overlay(draw, (rx - 4, 426, 1076, 562), _paint_limma_bars)
            for i, (m_name, m_val, _, _, _, c_new) in enumerate(metrics):
                yy = 414 + i * 46
                label(draw, (rx, yy), m_name, 15, color(WHITE, a3), role="sans_bold")
                label(draw, (1066, yy), m_val, 15, color(c_new, a3), role="sans_bold", anchor="rt")


# ---------------------------------------------------------------------------
# Scene 11: Biostatistics Part 2 — RNA-seq & DESeq2 MA-Plot LFC Shrinkage
# ---------------------------------------------------------------------------
def draw_bio_deseq2_lfc(draw, step, elapsed, t):
    ds = sim_data()["bio_deseq2"]
    pts = ds["vis_points"]

    heading(draw, "RNA-seq 与 DESeq2：倍数变化收缩", size=42)
    subheading(draw, "Love, Huber & Anders (2014, Genome Biology) · 2,500 基因 MA-plot", "第四幕 · 生物医药 2")

    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.55) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.55)

    # Left half: Classic MA-plot (log10 baseMean vs log2FC) dynamically shrinking
    box = (132, 242, 650, 482)
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "1"), (0.24, "10"), (0.48, "10²"), (0.73, "10³"), (0.97, "10⁴")],
        y_ticks=[(0.0, "-4"), (0.25, "-2"), (0.5, "0"), (0.75, "+2"), (1.0, "+4")],
        x_label="平均表达计数（对数坐标）",
        y_label="log2 倍数变化（LFC）",
    )

    bx0, by0, bx1, by1 = box
    shrink_p = ck.smoothstep(0.0, 1.35, elapsed) if step == 2 else (1.0 if step >= 3 else 0.0)

    def map_ma(log10_m, lfc):
        ux = (log10_m - 0.0) / 4.5
        uy = (lfc + 4.0) / 8.0
        px = bx0 + (bx1 - bx0) * min(1.0, max(0.0, ux))
        py = by1 - (by1 - by0) * min(1.0, max(0.0, uy))
        return px, py

    def _paint_ma(d, m, s):
        # Zero baseline
        _, y0_line = map_ma(0.0, 0.0)
        draw_dashed_line(d, m(bx0, y0_line), m(bx1, y0_line), (*GOLD, 165), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))

        # Low-count trumpet zone highlight (count < 20 -> log10_m < 1.30)
        x_low, _ = map_ma(1.30, 0.0)
        if step == 1:
            d.rectangle((*m(bx0 + 2, by0 + 2), *m(x_low, by1 - 2)), fill=(*CORAL, int(24 * a1)))
        draw_dashed_line(d, m(x_low, by0), m(x_low, by1), (*CORAL, 145 if step == 1 else 80), width=max(1, int(1.4 * s)), dash=int(6 * s), gap=int(5 * s))

        # Plot genes with smooth vertical contraction from lfc_raw -> lfc_shrunk
        for pt in pts:
            cur_lfc = pt["lfc_raw"] + (pt["lfc_shrunk"] - pt["lfc_raw"]) * shrink_p
            px, py = map_ma(pt["log10_m"], cur_lfc)
            is_de = pt["is_de"] == 1
            is_low_spike = (not is_de) and (pt["log10_m"] < 1.30) and (abs(pt["lfc_raw"]) > 1.5)

            if shrink_p > 0.04 and is_low_spike:
                _, py_raw = map_ma(pt["log10_m"], pt["lfc_raw"])
                d.line((*m(px, py_raw), *m(px, py)), fill=(*CORAL, 110), width=max(1, int(1.2 * s)))

            if is_de:
                col_p, rad, al_p = MINT, 3.6, 225
            elif is_low_spike:
                col_p, rad, al_p = CORAL, 4.4, 245
            else:
                col_p, rad, al_p = BLUE, 2.5, 130
            d.ellipse((*m(px - rad, py - rad), *m(px + rad, py + rad)), fill=(*col_p, al_p))

    aa_overlay(draw, (120, 236, 664, 510), _paint_ma)

    label(draw, (bx0 + 10, by0 + 10), "低计数区 (<20)" if step < 2 else "收缩后：低计数归零！", 14, CORAL if step < 2 else MINT, role="sans_bold")
    label(draw, (bx1 - 8, by0 + 10), "● 真实差异基因", 14, MINT, role="sans_bold", anchor="rt")
    label(draw, (bx1 - 8, by0 + 32), "● 低计数假尖峰", 14, CORAL, role="sans_bold", anchor="rt")

    status_txt = "原始 MLE 倍数变化：左侧低计数像喇叭口剧烈发散" if step < 2 else "DESeq2 经验贝叶斯收缩：压平低计数噪声，保真高计数信号"
    label(draw, (118, 558), status_txt, 16, CORAL if step == 1 else (MINT if step >= 2 else MUTED), role="sans_bold")

    # Right half: DESeq2 prior formula & quantitative scoreboard
    draw.line((682, 214, 682, 574), fill=FAINT, width=1)
    rx = 710

    if step == 0:
        label(draw, (rx, 232), "现代生信另一座丰碑", 23, color(GOLD, a0), role="serif_heavy")
        label(draw, (rx, 286), "· 2014 Love, Huber & Anders", 19, color(WHITE, a0), role="sans_bold")
        label(draw, (rx, 322), "  发表于《Genome Biology》", 18, color(MUTED, a0), role="sans")
        label(draw, (rx, 370), "· 解决 RNA-seq 高通量测序差异分析：", 18, color(WHITE, a0), role="sans")
        label(draw, (rx, 406), "  基因表达计数跨越整整 5 个数量级！", 18, color(BLUE, a0), role="sans_bold")
    elif step == 1:
        label(draw, (rx, 232), "低计数“喇叭口”陷阱", 23, color(CORAL, a1), role="serif_heavy")
        label(draw, (rx, 286), "· 高表达基因（>200 读段）：", 18, color(MINT, a1), role="sans_bold")
        label(draw, (rx, 318), "  抽样噪声极小，倍数变化稳如磐石", 17, color(WHITE, a1), role="sans")
        label(draw, (rx, 366), "· 低表达基因（<20 读段）：", 18, color(CORAL, a1), role="sans_bold")
        label(draw, (rx, 398), "  多读 2 条就翻倍，原始 LFC 乱飙 3–4 倍！", 17, color(WHITE, a1), role="sans")
        label(draw, (rx, 452), f"· 本次仿真低计数无差异假尖峰：{ds['low_extreme_raw']} 个", 18, color(GOLD, a1), role="sans_bold")
    else:
        label(draw, (rx, 224), "DESeq2 经验贝叶斯零中心收缩", 20, color(MINT, a2), role="serif_heavy")
        formula(
            draw,
            (rx, 288),
            r"\hat{\beta}_{\text{shrunk}} = \frac{\tau^2}{\tau^2 + \text{Var}(\hat{\beta}_g)}\;\hat{\beta}_g",
            23,
            WHITE,
            anchor="lm",
            alpha=a2,
        )
        label(draw, (rx, 344), "· 低计数 → Var 极大 → 强力拉回零轴", 17, color(CORAL, a2), role="sans_bold")
        label(draw, (rx, 376), "· 高计数 → Var 极小 → 信号原封不动", 17, color(MINT, a2), role="sans_bold")

        if step >= 3:
            draw.line((rx, 408, 1110, 408), fill=FAINT, width=1)
            label(draw, (rx, 422), "2,500 基因实测战报", 18, color(GOLD, a3), role="sans_bold")
            label(draw, (rx, 456), f"· 低计数假尖峰 (|LFC|>1.5)：{ds['low_extreme_raw']} → {ds['low_extreme_shrunk']}（清零！）", 17, color(MINT, a3), role="sans_bold")
            label(draw, (rx, 490), f"· 高计数真实差异幅值保留：{ds['high_de_retain_pct']:.1f}%", 17, color(BLUE, a3), role="sans_bold")
            label(draw, (rx, 524), f"· 全局 LFC MSE：{ds['mse_raw']:.3f} → {ds['mse_shrunk']:.3f}（-{ds['mse_drop_pct']:.1f}%）", 17, color(GOLD, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 12: Takeaway — One Blueprint Across Math / AI / Bio + S4E03 Teaser
# ---------------------------------------------------------------------------
def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图：高维收缩贯通三个世界", size=42)
    subheading(draw, "孤立地死盯单个估计，往往会被维度噪声吞没", "收束 · 知识总览")

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.55)

    cols = [
        (
            88,
            GOLD,
            "数理绝杀",
            [
                "1956/61 三维门槛：p ≥ 3 样本均值不可容许",
                "高维几何：θ ⊥ ε ⇒ 观测向量必然过长",
                "斯坦因引理 + SURE：三行绝杀一致占优",
                "1973 经验贝叶斯：从群体自估先验方差 τ²",
            ],
        ),
        (
            458,
            VIOLET,
            "大模型与 AI",
            [
                "1970 岭回归：沿奇异值主轴自适应压缩",
                "高维仿真：测试 MSE 骤降 46.6%",
                "AdamW 权重衰减与 LoRA 防小样本过拟合",
                "标签平滑 & MoE：跨任务向群体“借力”",
            ],
        ),
        (
            828,
            MINT,
            "实证与生物信息",
            [
                "1970 MLB 18 人：总误差暴跌 71.7% (3.53×)",
                "2004 limma：n=3 假阳性 155→70，+126 真阳性",
                "2014 DESeq2：低计数假尖峰 37→0 清零",
                "高计数真信号保留 89.0%，LFC 误差 -45.8%",
            ],
        ),
    ]

    for cx, col_rgb, title, items in cols:
        label(draw, (cx, 218), title, 22, color(col_rgb, a0), role="serif_heavy")
        draw.line((cx, 250, cx + 318, 250), fill=color(col_rgb, a0 * 0.78), width=2)
        for j, item in enumerate(items):
            label(draw, (cx, 268 + j * 34), f"· {item}", 15, color(WHITE, a0), role="sans")

    # Step 1: Season 4 7-Episode Constellation Strip + S4E03 Teaser
    if step >= 1:
        draw.line((88, 418, 1138, 418), fill=FAINT, width=1)
        label(draw, (88, 432), "第四季《高维宇宙与基础模型》路线图", 18, color(GOLD, a1), role="sans_bold")

        eps = [
            ("E01", "高维几何"),
            ("E02", "收缩估计"),
            ("E03", "PCA 与 SVD"),
            ("E04", "Attention"),
            ("E05", "对比学习"),
            ("E06", "Scaling Law"),
            ("E07", "共形预测"),
        ]
        xs = [128 + i * 150 for i in range(7)]
        y_node = 504

        def _paint_s4_strip(d, m, s):
            d.line((*m(xs[0], y_node), *m(xs[-1], y_node)), fill=(*FAINT, int(210 * a1)), width=max(2, int(2.2 * s)))
            d.line((*m(xs[0], y_node), *m(xs[2], y_node)), fill=(*BLUE, int(205 * a1)), width=max(2, int(2.6 * s)))
            for i, x_n in enumerate(xs):
                if i == 1:
                    c_rgb = MINT
                    rr = 10.5 + 1.4 * math.sin(t * 3.5)
                elif i == 2:
                    c_rgb = GOLD
                    rr = 9.0 + 1.0 * math.sin(t * 3.0 + 1.0)
                elif i == 0:
                    c_rgb = BLUE
                    rr = 7.5
                else:
                    c_rgb = FAINT
                    rr = 6.5
                d.ellipse((*m(x_n - rr, y_node - rr), *m(x_n + rr, y_node + rr)), fill=(*c_rgb, int(245 * a1)))

        aa_overlay(draw, (92, 478, 1084, 532), _paint_s4_strip)
        for i, (code, nm) in enumerate(eps):
            c_code = MINT if i == 1 else (GOLD if i == 2 else MUTED)
            c_nm = MINT if i == 1 else (GOLD if i == 2 else (WHITE if i == 0 else MUTED))
            label(draw, (xs[i], y_node - 24), code, 14, color(c_code, a1), role="math_bold", anchor="mm")
            label(draw, (xs[i], y_node + 22), nm, 14, color(c_nm, a1), role="sans_bold" if i in (1, 2) else "sans", anchor="mm")

        label(
            draw,
            (88, 566),
            "下集预告 · S4E03《PCA、SVD 与低秩世界的奥秘》：千亿大模型 LoRA 的低秩骨架",
            18,
            color(GOLD, a1),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 13: Outro — Pure-Black Fullscreen Closing Aphorism
# ---------------------------------------------------------------------------
def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.70) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.70)

    label(draw, (640, 290), "“在喧嚣的高维世界里，向群体适度低头，", 36, color(WHITE, a0), role="serif_heavy", anchor="mm")
    label(draw, (640, 356), "不是妥协，而是抵御噪声的智慧。”", 36, color(GOLD, a0), role="serif_heavy", anchor="mm")

    if step >= 1:
        draw.line((420, 428, 860, 428), fill=color(FAINT, a1), width=1)
        label(draw, (640, 468), "钟形之外 · BeyondTheBell · S4E02 · James-Stein 收缩估计", 20, color(BLUE, a1), role="sans_bold", anchor="mm")
