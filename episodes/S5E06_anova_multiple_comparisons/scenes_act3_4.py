"""Act 3 & Act 4 visual scenes (scenes 7–10) for S5E06: Two-Factor Interaction, AI Ablation, Biostatistics & Outro."""

import math

import numpy as np

from cinekit.easing import smoothstep

from .styles import (
    BLUE,
    COLOR_MAP,
    CORAL,
    CTRL_COLOR,
    FAINT,
    GOLD,
    HIGH_COLOR,
    LOW_COLOR,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_ci_bar_hi,
    draw_dashed_line,
    draw_dot_hi,
    draw_glow_polyline_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: two_factor_interaction (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_two_factor_interaction(draw, step, elapsed, t):
    data = sim_data()
    inter = data["interaction"]
    heading(draw, "第二个因素登场：交互作用的几何", size=44)
    subheading(draw, "§10.3 两因素 2×2 均值图 · 两个组间差的相减（完整二因素方差表留给补集）", right_text="剂量 × 生物标志物")

    y_min, y_max = -5.0, 11.0

    def _draw_2x2_panel(box, title_txt, title_col, panel_data, anim_p, show_did, show_marginal=False):
        x0, y0, x1, y1 = box
        x_ctrl = x0 + (x1 - x0) * 0.25
        x_high = x0 + (x1 - x0) * 0.75

        def py(v: float) -> float:
            return y1 - (v - y_min) / (y_max - y_min) * (y1 - y0)

        label(draw, ((x0 + x1) * 0.5, y0 - 36), title_txt, 20, color(title_col, anim_p), role="sans_bold", anchor="ms")
        draw_axis(
            draw,
            box,
            x_ticks=[(0.25, "对照组"), (0.75, "高剂量组")],
            y_ticks=[((v - y_min) / (y_max - y_min), f"{v:+d}" if v != 0 else "0") for v in (-3, 0, 3, 6, 9)],
            y_label="组均值",
        )

        bn_c, bn_h = panel_data["B_neg"]["control"], panel_data["B_neg"]["high"]
        bp_c, bp_h = panel_data["B_pos"]["control"], panel_data["B_pos"]["high"]

        def _paint(d, m, s):
            draw_dashed_line(d, m(x0, py(0.0)), m(x1, py(0.0)), (*FAINT, 150), width=max(1, int(1.4 * s)))

            # Optional marginal mean dashed line (Control -3 -> High +4)
            if show_marginal:
                mc, mh = panel_data["marginal_ctrl"], panel_data["marginal_high"]
                draw_dashed_line(
                    d, m(x_ctrl, py(mc)), m(x_high, py(mh)), (*MINT, int(195 * anim_p)), width=max(2, int(2.2 * s)), dash=7 * s, gap=5 * s
                )
                draw_dot_hi(d, m(x_high, py(mh)), 4.8, MINT, s, alpha=anim_p, glow=False)

            # B- line (BLUE)
            cur_bn_h = bn_c + (bn_h - bn_c) * anim_p
            draw_glow_polyline_hi(d, [m(x_ctrl, py(bn_c)), m(x_high, py(cur_bn_h))], BLUE, s, width=3.0, alpha=anim_p)
            draw_dot_hi(d, m(x_ctrl, py(bn_c)), 6.6, BLUE, s, alpha=anim_p)
            draw_dot_hi(d, m(x_high, py(cur_bn_h)), 6.6, BLUE, s, alpha=anim_p)

            # B+ line (GOLD)
            cur_bp_h = bp_c + (bp_h - bp_c) * anim_p
            draw_glow_polyline_hi(d, [m(x_ctrl, py(bp_c)), m(x_high, py(cur_bp_h))], GOLD, s, width=3.0, alpha=anim_p)
            draw_dot_hi(d, m(x_ctrl, py(bp_c)), 6.6, GOLD, s, alpha=anim_p)
            draw_dot_hi(d, m(x_high, py(cur_bp_h)), 6.6, GOLD, s, alpha=anim_p)

            # Vertical rise braces at right edge showing each subgroup's treatment diff
            if show_did:
                bx_n = x_high + 20
                bx_p = x_high + 42
                draw_arrow_hi(d, m(bx_n, py(bn_c)), m(bx_n, py(bn_h)), (*BLUE, 220), width=max(2, int(2.0 * s)), head_len=8 * s)
                draw_arrow_hi(d, m(bx_p, py(bp_c)), m(bx_p, py(bp_h)), (*GOLD, 220), width=max(2, int(2.0 * s)), head_len=8 * s)

        aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 60, y1 + 12), _paint)

        # Point labels
        label(draw, (x_ctrl - 14, py(bn_c) + 12), f"B− ({bn_c:+.0f})", 15, color(BLUE, anim_p), role="sans_bold", anchor="rt")
        label(draw, (x_ctrl - 14, py(bp_c) - 14), f"B+ ({bp_c:+.0f})", 15, color(GOLD, anim_p), role="sans_bold", anchor="rb")
        if anim_p > 0.65:
            label(draw, (x_high - 10, py(bn_h) + 14), f"{bn_h:+.0f}", 15, color(BLUE, anim_p), role="math_bold", anchor="rt")
            label(draw, (x_high - 10, py(bp_h) - 14), f"{bp_h:+.0f}", 15, color(GOLD, anim_p), role="math_bold", anchor="rb")
        if show_did:
            dn = panel_data["B_neg"]["diff"]
            dp = panel_data["B_pos"]["diff"]
            label(draw, (x_high + 20, py(bn_h) - 14), f"{dn:+.0f}", 15, BLUE, role="math_bold", anchor="ms")
            label(draw, (x_high + 44, py(bp_h) - 14), f"{dp:+.0f}", 15, GOLD, role="math_bold", anchor="ms")
        if show_marginal:
            # Place marginal difference callout in pure open dark space to the right of the +4 endpoint
            label(draw, (x_high + 56, py(4.4)), "合并边际差 +7", 15, MINT, role="sans_bold", anchor="lm")
            label(draw, (x_high + 56, py(2.8)), "(对照 -3 → 高 +4)", 13, MUTED, role="sans", anchor="lm")

    # Left panel: No interaction (parallel lines) — visible from step 1
    if step >= 1:
        p_left = progress(elapsed, 0.7) if step == 2 else (0.35 if step == 1 else 1.0)
        _draw_2x2_panel(
            (132, 270, 502, 478),
            "情形一：无交互（两条折线平行）",
            MINT,
            inter["parallel"],
            anim_p=p_left,
            show_did=(step >= 3),
            show_marginal=False,
        )
    if step >= 3:
        a3 = progress(elapsed, 0.5) if step == 3 else 1.0
        formula(
            draw,
            (116, 536),
            r"\text{差的差} = (+6) - (+6) = 0 \;\Rightarrow\; \text{主效应直接可读}",
            19,
            color(MINT, a3),
            anchor="lm",
            color_map=COLOR_MAP,
        )

    # Right panel: Strong interaction (non-parallel scissors) — visible from step 4
    if step >= 4:
        p_right = progress(elapsed, 0.75) if step == 4 else 1.0
        _draw_2x2_panel(
            (668, 270, 1038, 478),
            "情形二：强交互（折线明显张开）",
            CORAL,
            inter["non_parallel"],
            anim_p=p_right,
            show_did=(step >= 5),
            show_marginal=(step >= 6),
        )
    if step >= 5:
        a5 = progress(elapsed, 0.5) if step == 5 else 1.0
        formula(
            draw,
            (638, 536),
            r"\text{交互} = (+12) - (+2) = +10 \neq 0",
            20,
            color(CORAL, a5),
            anchor="lm",
            color_map=COLOR_MAP,
        )
    if step >= 6:
        a6 = progress(elapsed, 0.5) if step == 6 else 1.0
        label(draw, (638, 570), "强交互下须分亚型汇报，不可只报平均主效应", 17, color(GOLD, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: ai_ablation_comparison (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_ai_ablation_comparison(draw, step, elapsed, t):
    data = sim_data()
    ai_groups = data["ai_groups"]
    ai = data["ai_anova"]
    heading(draw, "AI 对照：多配置消融的同时比较", size=44)
    subheading(draw, "4 种大模型配置 × 6 个独立随机种子 · 区分真提升与种子噪声", right_text="教学模拟 · N = 24")

    # Left: 4-config dot & mean plot
    box = (114, 238, 526, 488)
    x0, y0, x1, y1 = box
    y_min, y_max = 65.5, 81.8

    def py(v: float) -> float:
        return y1 - (v - y_min) / (y_max - y_min) * (y1 - y0)

    cfg_names = ("Baseline", "+Prompt", "+CoT", "+RAG")
    cfg_cols = (BLUE, MUTED, GOLD, MINT)
    xs_pos = [x0 + (x1 - x0) * (i + 0.5) / 4.0 for i in range(4)]

    draw_axis(
        draw,
        box,
        x_ticks=[((i + 0.5) / 4.0, nm) for i, nm in enumerate(cfg_names)],
        y_ticks=[((v - y_min) / (y_max - y_min), str(v)) for v in (66, 70, 74, 78)],
        y_label="评测得分",
    )

    if step >= 1:
        def _paint_ai_pts(d, m, s):
            for idx, (nm, col) in enumerate(zip(cfg_names, cfg_cols)):
                p_c = smoothstep(idx * 0.16, idx * 0.16 + 0.45, elapsed) if step == 1 else 1.0
                if p_c <= 0.01:
                    continue
                vals = ai_groups[nm]
                mu = ai["means"][nm]
                cx = xs_pos[idx]
                # Mean bar
                d.line((*m(cx - 24, py(mu)), *m(cx + 24, py(mu))), fill=(*col, int(235 * p_c)), width=max(2, int(3.0 * s)))
                for j, v in enumerate(vals):
                    jx = (j - 2.5) * 5.2
                    draw_dot_hi(d, m(cx + jx, py(v)), 4.8, col, s, alpha=p_c * 0.9, glow=False)

        aa_overlay(draw, (x0 - 10, y0 - 10, x1 + 10, y1 + 10), _paint_ai_pts)
        for idx, (nm, col) in enumerate(zip(cfg_names, cfg_cols)):
            mu = ai["means"][nm]
            top_v = max(ai_groups[nm])
            label(draw, (xs_pos[idx], py(top_v) - 14), f"{mu:.1f}", 16, col, role="math_bold", anchor="ms")

    if step >= 2:
        a2 = progress(elapsed, 0.5) if step == 2 else 1.0
        label(
            draw,
            (88, 540),
            f"总体 F(3, 20) = {ai['f_stat']:.2f} > 3.10，p = {ai['p_val']:.5f}",
            18,
            color(VIOLET, a2),
            role="sans_bold",
        )

    # Right: Simultaneous CI forest plot highlighting +CoT vs Baseline trap!
    pair_map = {(p["a"], p["b"]): p for p in ai["pairs"]}
    show_pairs = [
        ("+RAG − Baseline", pair_map[("Baseline", "+RAG")], MINT),
        ("+RAG − +Prompt", pair_map[("+Prompt", "+RAG")], MINT),
        ("+CoT − Baseline", pair_map[("Baseline", "+CoT")], GOLD),
        ("+Prompt − Baseline", pair_map[("Baseline", "+Prompt")], MUTED),
    ]
    fx0, fy0, fx1, fy1 = 594, 232, 1088, 502
    v_min, v_max = -2.5, 9.5

    def px(v: float) -> float:
        return fx0 + (v - v_min) / (v_max - v_min) * (fx1 - fx0)

    if step >= 2:
        draw_axis(
            draw,
            (fx0, fy0, fx1, fy1),
            x_ticks=[((v - v_min) / (v_max - v_min), f"{v:+d}" if v != 0 else "0") for v in (-2, 0, 2, 4, 6, 8)],
            y_ticks=(),
            x_label="配置均分差（95% 置信区间）",
            show_y=False,
        )
        bar_ys = (278.0, 342.0, 416.0, 482.0)

        def _paint_ai_cis(d, m, s):
            zx = px(0.0)
            # Break zero line around row label bands so dashed line never crosses text
            if step == 3:
                draw_dashed_line(d, m(zx, fy0 + 6), m(zx, bar_ys[2] - 32), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
                draw_dashed_line(d, m(zx, bar_ys[2] - 8), m(zx, fy1), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
            elif step == 4:
                draw_dashed_line(d, m(zx, fy0 + 6), m(zx, bar_ys[2] - 42), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
                draw_dashed_line(d, m(zx, bar_ys[2] - 16), m(zx, fy1), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
            else:
                draw_dashed_line(d, m(zx, fy0 + 6), m(zx, bar_ys[0] - 34), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
                draw_dashed_line(d, m(zx, bar_ys[0] - 8), m(zx, bar_ys[1] - 34), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
                draw_dashed_line(d, m(zx, bar_ys[1] - 8), m(zx, bar_ys[2] - 42), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
                draw_dashed_line(d, m(zx, bar_ys[2] - 16), m(zx, bar_ys[3] - 34), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)
                draw_dashed_line(d, m(zx, bar_ys[3] - 8), m(zx, fy1), (*WHITE, 190), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)

            # +CoT vs Baseline spotlight (index 2):
            # step 3 shows unadjusted LSD [+0.29, +5.11] in CORAL; step >= 4 widens to Tukey [-0.53, +5.93]
            cot_pr = show_pairs[2][1]
            if step >= 3:
                lo_u, hi_u = cot_pr["ci_lsd"]
                lo_t, hi_t = cot_pr["ci_tukey"]
                est = cot_pr["diff"]
                if step == 3:
                    p_u = progress(elapsed, 0.55)
                    draw_ci_bar_hi(d, m, s, px(est - (est - lo_u) * p_u), px(est), px(est + (hi_u - est) * p_u), bar_ys[2], CORAL, alpha=p_u)
                else:
                    # Ghost of naive LSD bar slightly above, Tukey bar widening smoothly
                    draw_ci_bar_hi(d, m, s, px(lo_u), px(est), px(hi_u), bar_ys[2] - 12, CORAL, alpha=0.45, width=2.0, cap=5.0, dot_r=3.6)
                    p_w = progress(elapsed, 0.7) if step == 4 else 1.0
                    cur_lo = lo_u + (lo_t - lo_u) * p_w
                    cur_hi = hi_u + (hi_t - hi_u) * p_w
                    draw_ci_bar_hi(d, m, s, px(cur_lo), px(est), px(cur_hi), bar_ys[2] + 9, GOLD, alpha=1.0)

            # Other 3 pairs appear cleanly at step >= 5
            if step >= 5:
                p5 = progress(elapsed, 0.6)
                for idx in (0, 1, 3):
                    pr = show_pairs[idx][1]
                    col = show_pairs[idx][2]
                    lo, hi = pr["ci_tukey"]
                    est = pr["diff"]
                    draw_ci_bar_hi(
                        d,
                        m,
                        s,
                        px(est - (est - lo) * p5),
                        px(est),
                        px(est + (hi - est) * p5),
                        bar_ys[idx],
                        col,
                        alpha=p5,
                    )

        aa_overlay(draw, (fx0 - 10, fy0 - 10, fx1 + 10, fy1 + 10), _paint_ai_cis)
        label(draw, (px(0.0), fy0 - 6), "0", 15, MUTED, anchor="ms")

        if step >= 3:
            cot_pr = show_pairs[2][1]
            if step == 3:
                label(draw, (fx0 + 6, bar_ys[2] - 28), "+CoT − Baseline (+2.7)", 17, CORAL, role="sans_bold")
                label(draw, (fx1 - 4, bar_ys[2] - 28), "未校正 LSD：[+0.29, +5.11] 误报!", 15, CORAL, role="sans_bold", anchor="rt")
            else:
                label(draw, (fx0 + 6, bar_ys[2] - 38), "+CoT − Baseline (+2.7)", 17, GOLD, role="sans_bold")
                label(draw, (fx1 - 4, bar_ys[2] - 38), "Tukey：[-0.53, +5.93] 跨零拦假赢", 15, GOLD, role="sans_bold", anchor="rt")

        if step >= 5:
            p5 = progress(elapsed, 0.55)
            for idx in (0, 1, 3):
                nm, pr, col = show_pairs[idx]
                lo, hi = pr["ci_tukey"]
                tag = "Tukey 显著" if pr["sig_tukey"] else "跨零"
                label(draw, (fx0 + 6, bar_ys[idx] - 30), f"{nm} ({pr['diff']:+.1f})", 16, color(col, p5), role="sans_bold")
                label(
                    draw,
                    (fx1 - 4, bar_ys[idx] - 30),
                    f"[{lo:+.2f}, {hi:+.2f}] · {tag}",
                    15,
                    color(WHITE if pr["sig_tukey"] else MUTED, p5),
                    anchor="rt",
                )


# ---------------------------------------------------------------------------
# Scene 9: biostat_comparison_hierarchy (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_biostat_comparison_hierarchy(draw, step, elapsed, t):
    heading(draw, "生统落地：三类比较的清晰边界", size=44)
    subheading(draw, "临床试验开盲前锁定假设层级 · 严控整族错误率而不白白牺牲功效", right_text="衔接 S1E05 · S3E02")

    cols_spec = [
        (
            84,
            396,
            VIOLET,
            "01 · 总体比较",
            "Omnibus F 检验",
            ("问题：三组均值是否全等？", "假设：三组总体均值完全相等", "本例：F = 7.80, p = 0.0048", "边界：全局闸门，不点名谁不同"),
            1,
        ),
        (
            428,
            740,
            MINT,
            "02 · 预设剂量对照",
            "Dunnett（仅 2 次 vs 对照）",
            ("问题：低 / 高是否各胜对照？", "只比较预设 2 对，不互比高低", "半宽 4.45 < Tukey 4.74", "优势：区间更窄、检验效能更高"),
            2,
        ),
        (
            772,
            1086,
            GOLD,
            "03 · 探索性全两两",
            "Tukey HSD / Bonferroni",
            ("问题：全部 3 对谁与谁不同？", "低 vs 对照、高 vs 对照显著", "高 vs 低 (+2.0) 跨零不显著", "代价：全覆盖必付更宽半宽"),
            4,
        ),
    ]

    for x0, x1, col, tag, sub, bullets, mstep in cols_spec:
        active = step >= mstep
        a = (progress(elapsed, 0.55) if step == mstep else 1.0) if active else 0.28
        # Minimalist top accent hairline (no heavy box!)
        draw.line((x0, 228, x1, 228), fill=color(col, a), width=3)
        label(draw, (x0, 244), tag, 22, color(col, a), role="sans_bold")
        label(draw, (x0, 276), sub, 16, color(WHITE, a), role="sans")
        draw.line((x0, 304, x1, 304), fill=color(FAINT, a), width=1)
        for j, b in enumerate(bullets):
            if mstep == 2 and j >= 2 and step < 3:
                continue
            bj_a = progress(elapsed, 0.5) if (mstep == 2 and j >= 2 and step == 3) else a
            label(draw, (x0, 322 + j * 38), b, 16, color(WHITE if j == 2 else MUTED, bj_a), role="sans_bold" if j == 2 else "sans")

    # Bottom Dunnett vs Tukey mini comparison + FWER vs FDR spectrum (step >= 3 / 5)
    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        draw.line((84, 492, 1086, 492), fill=FAINT, width=1)
        # Compact visual bar for Dunnett 4.45 vs Tukey 4.74
        label(draw, (84, 518), "半宽直尺：", 17, color(MUTED, a3), role="sans_bold", anchor="lm")
        label(draw, (176, 518), "Dunnett ±4.45 (2 对)", 17, color(MINT, a3), role="sans_bold", anchor="lm")
        label(draw, (376, 518), "<", 18, color(WHITE, a3), role="math_bold", anchor="lm")
        label(draw, (404, 518), "Tukey ±4.74 (3 对)", 17, color(GOLD, a3), role="sans_bold", anchor="lm")
        label(draw, (582, 518), "<", 18, color(WHITE, a3), role="math_bold", anchor="lm")
        label(draw, (610, 518), "Bonferroni ±4.92 (3 对)", 17, color(BLUE, a3), role="sans_bold", anchor="lm")

    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0

        def _paint_arrow(d, m, s):
            draw_arrow_hi(d, m(380, 560), m(670, 560), (*VIOLET, int(220 * a5)), width=max(2, int(2.4 * s)), head_len=10 * s)

        aa_overlay(draw, (370, 544, 684, 576), _paint_arrow)
        label(draw, (84, 560), "少组临床 (k = 3~6)：严控 FWER", 18, color(MINT, a5), role="sans_bold", anchor="lm")
        label(draw, (688, 560), "万基因筛查 (S3E02)：改控 FDR", 18, color(CORAL, a5), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 10: outro_bridge (5 steps: 0..4)
# ---------------------------------------------------------------------------


def draw_outro_bridge(draw, step, elapsed, t):
    if step == 4:
        # Pure black full-screen minimal closing quote (3B1B signature finish)
        a = progress(elapsed, 0.8)
        label(
            draw,
            (640, 316),
            "方差分析把混沌的总波动拆出秩序，",
            36,
            color(WHITE, a),
            role="serif_heavy",
            anchor="mm",
        )
        label(
            draw,
            (640, 382),
            "多重比较与交互思维，守住从差异走向结论的最后关口。",
            32,
            color(GOLD, a),
            role="serif_heavy",
            anchor="mm",
        )
        draw.line((460, 434, 820, 434), fill=color(FAINT, a), width=1)
        label(
            draw,
            (640, 466),
            "钟形之外 · 数理统计专题 S5E06 · 第 10 章 方差分析",
            18,
            color(MUTED, a),
            role="sans",
            anchor="mm",
        )
        return

    heading(draw, "全集收束：从方差分析到相关回归", size=44)
    subheading(draw, "第 10 章三条核心主干 · 下一集迈入第 11 章", right_text="S5E06 → S5E07")

    pillars = [
        ("01 · 平方和分解与总体 F", "SST = SSB + SSW，均方比 F = MSB / MSW 判定多组是否不全相等。", VIOLET, 0),
        ("02 · 多重比较与同时区间", "F 显著不是终点；用 Tukey / Dunnett 控制整族错误率 FWER。", GOLD, 1),
        ("03 · 二因素交互看平行", "两个组间差相减非零即交互；强交互下必须分亚型解读。", CORAL, 2),
    ]
    for idx, (tit, desc, col, mstep) in enumerate(pillars):
        if step < mstep:
            continue
        a = progress(elapsed, 0.55) if step == mstep else 1.0
        yy = 232 + idx * 102
        draw.line((84, yy, 84, yy + 64), fill=color(col, a), width=4)
        label(draw, (104, yy + 4), tit, 22, color(col, a), role="sans_bold")
        label(draw, (104, yy + 38), desc, 18, color(WHITE, a), role="sans")

    # Step 3: S5E07 teaser scatter + regression line on right
    if step >= 3:
        a3 = progress(elapsed, 0.65)
        bx0, by0, bx1, by1 = 710, 266, 1084, 476
        label(draw, (bx0, 212), "下集预告 · S5E07 相关分析与线性回归", 19, color(MINT, a3), role="sans_bold")
        draw_axis(draw, (bx0, by0, bx1, by1), x_label="连续基线值 X", y_label="随访值 Y")

        rng_pts = [
            (0.12, 0.22), (0.18, 0.34), (0.26, 0.25), (0.33, 0.44),
            (0.41, 0.39), (0.49, 0.56), (0.56, 0.48), (0.64, 0.67),
            (0.72, 0.59), (0.80, 0.78), (0.88, 0.83),
        ]
        # Exact OLS fit so residuals balance symmetrically above and below the line
        rx_arr = np.array([p[0] for p in rng_pts], dtype=float)
        ry_arr = np.array([p[1] for p in rng_pts], dtype=float)
        ols_m, ols_b = np.polyfit(rx_arr, ry_arr, 1)

        def _paint_teaser(d, m, s):
            x_start = 0.06
            x_end = x_start + (0.94 - x_start) * a3
            y_start = float(ols_m * x_start + ols_b)
            y_end = float(ols_m * x_end + ols_b)
            p0 = m(bx0 + x_start * (bx1 - bx0), by1 - y_start * (by1 - by0))
            p1 = m(bx0 + x_end * (bx1 - bx0), by1 - y_end * (by1 - by0))
            draw_glow_polyline_hi(d, [p0, p1], MINT, s, width=2.8, alpha=a3)
            for rx, ry in rng_pts:
                px = bx0 + rx * (bx1 - bx0)
                py = by1 - ry * (by1 - by0) + math.sin(t * 1.4 + rx * 6.0) * 1.5
                draw_dot_hi(d, m(px, py), 5.4, BLUE, s, alpha=a3, glow=True)

        aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_teaser)
        label(draw, (bx0, 544), "相关有多强，回归线又能预测多准？", 18, color(GOLD, a3), role="sans_bold")
