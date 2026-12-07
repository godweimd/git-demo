"""Act 2 (finish), Act 3 & Act 4 visual scenes (scenes 7–10) for S5E08: Experimental Design."""

import math

from cinekit.easing import clamp, smoothstep

from .styles import (
    BLUE,
    COLOR_MAP,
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
    draw_check_badge,
    draw_cross_badge,
    draw_dashed_line,
    draw_dot_hi,
    draw_glow_polyline_hi,
    draw_l4_table,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: replicates_unlock_error (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_replicates_unlock_error(draw, step, elapsed, t):
    heading(draw, "加入独立重复：拆出纯误差与 F 检验", size=41)
    subheading(draw, "每组独立随机重复 r = 2 次（N = 8），释放 4 个误差自由度", right_text="教材第 12 章 §12.4（357）")

    data = sim_data()
    cr = data["core_rep"]

    # Left stage (x=88..598): Replicated L4 table (steps 0..4) -> ANOVA table (steps 4..7)
    if step <= 3:
        label(draw, (88, 214), "L4(2³) × 2 次独立随机重复（均值保持 10, 14, 18, 26）", 19, GOLD if step >= 1 else MUTED, role="sans_bold")
        headers = ["号", "A B C", "重复1", "重复2", "均值", "组内 SS"]
        rows = [
            ["1", "1 1 1", "9", "11", "10", "2" if step >= 3 else "—"],
            ["2", "1 2 2", "12", "16", "14", "8" if step >= 3 else "—"],
            ["3", "2 1 2", "17", "19", "18", "2" if step >= 3 else "—"],
            ["4", "2 2 1", "24", "28", "26", "8" if step >= 3 else "—"],
        ]
        ccols = {}
        for i in range(4):
            ccols[(i, 0)] = MUTED
            ccols[(i, 2)] = BLUE if step >= 1 else WHITE
            ccols[(i, 3)] = BLUE if step >= 1 else WHITE
            ccols[(i, 4)] = GOLD
            ccols[(i, 5)] = CORAL if step >= 3 else MUTED
        draw_l4_table(
            draw, 88, 254, [52, 92, 82, 82, 82, 98], 42,
            headers, rows,
            header_colors=[MUTED, WHITE, BLUE, BLUE, GOLD, CORAL],
            cell_colors=ccols,
            font_size=19,
            header_size=17,
        )

        # Mini dot-pair spread visualization underneath table
        if step >= 2:
            a2 = progress(elapsed, 0.6) if step == 2 else 1.0
            def _paint_spread(d, m, s):
                pairs = ((9, 11, 10), (12, 16, 14), (17, 19, 18), (24, 28, 26))
                for idx, (v1, v2, vm) in enumerate(pairs):
                    x1 = 96 + (v1 - 6) * 20.0
                    x2 = 96 + (v2 - 6) * 20.0
                    xm = 96 + (vm - 6) * 20.0
                    yy = 492.0
                    d.line((*m(x1, yy), *m(x2, yy)), fill=(*CORAL, int(215 * a2)), width=max(2, int(2.6 * s)))
                    draw_dot_hi(d, m(x1, yy), 5.0, BLUE, s, alpha=a2, glow=False)
                    draw_dot_hi(d, m(x2, yy), 5.0, BLUE, s, alpha=a2, glow=False)
                    draw_dot_hi(d, m(xm, yy), 4.0, GOLD, s, alpha=a2, glow=False)
            aa_overlay(draw, (88, 470, 580, 520), _paint_spread)
            label(draw, (88, 524), "红线段 = 同组合内两次独立读数之差 → 纯误差", 17, color(CORAL, a2), role="sans_bold")
    else:
        # Steps 4..7: Complete Replicated ANOVA Table on left!
        label(draw, (88, 214), "带独立重复的正交方差分析表（N = 8）", 20, WHITE, role="sans_bold")
        headers = ["来源", "SS", "df", "MS", "F 值", "p 值"]
        rows = [
            ["因素 A", "200", "1", "200", "40.0" if step >= 5 else "—", "0.0032" if step >= 6 else "—"],
            ["因素 B", "72", "1", "72", "14.4" if step >= 5 else "—", "0.0192" if step >= 6 else "—"],
            ["因素 C", "8", "1", "8", "1.6" if step >= 5 else "—", "0.2746" if step >= 6 else "—"],
            ["纯误差 e", "20", "4", "5.0", "", ""],
            ["总计 T", "300", "7", "", "", ""],
        ]
        row_hl = {3: CORAL} if step == 4 else ({0: MINT, 1: MINT} if step >= 6 else None)
        ccols = {
            (0, 0): GOLD, (1, 0): BLUE, (2, 0): MINT, (3, 0): CORAL, (4, 0): VIOLET,
            (3, 1): CORAL, (3, 2): CORAL, (3, 3): CORAL,
            (0, 4): GOLD, (1, 4): BLUE, (2, 4): MUTED,
            (0, 5): MINT, (1, 5): MINT, (2, 5): CORAL,
        }
        draw_l4_table(
            draw, 88, 254, [96, 72, 52, 72, 86, 102], 42,
            headers, rows,
            header_colors=[MUTED, WHITE, VIOLET, WHITE, GOLD, MINT],
            row_highlights=row_hl,
            cell_colors=ccols,
            font_size=18,
            header_size=17,
        )
        if step >= 6:
            a6 = progress(elapsed, 0.55) if step == 6 else 1.0
            label(draw, (88, 524), "临界值 F(0.05; 1, 4) = 7.709", 18, color(CORAL, a6), role="math_bold")
            label(draw, (88, 554), "A、B 稳稳显著；C (p = 0.2746) 淹没在噪声中", 17, color(WHITE, a6))

    # Right stage (x=612..1180)
    draw.line((598, 214, 598, 574), fill=FAINT, width=1)

    if step <= 4:
        rx = 630
        label(draw, (rx, 218), "纯误差均方的拆解", 22, GOLD, role="sans_bold")
        if step >= 3:
            a3 = progress(elapsed, 0.55) if step == 3 else 1.0
            formula(draw, (rx, 282), r"SS_e = 2 + 8 + 2 + 8 = 20", 25, color(CORAL, a3), anchor="lm", color_map=COLOR_MAP)
            formula(draw, (rx, 342), r"df_e = 4 \times (2 - 1) = 4", 25, color(VIOLET, a3), anchor="lm", color_map=COLOR_MAP)
            formula(draw, (rx, 408), r"MS_e = \frac{SS_e}{df_e} = \frac{20}{4} = 5.0", 28, color(WHITE, a3), anchor="lm", color_map=COLOR_MAP)
        if step >= 4:
            a4 = progress(elapsed, 0.55)
            formula(draw, (rx, 488), r"200 + 72 + 8 + 20 = 300 = SS_T", 22, color(MINT, a4), anchor="lm", color_map=COLOR_MAP)
            label(draw, (rx, 532), "有了纯误差均方 MS_e = 5.0，F 检验正式启动！", 18, color(GOLD, a4), role="sans_bold")
    else:
        # Steps 5..7: F(1, 4) density curve with F_crit = 7.709 and markers for F_C=1.6, F_B=14.4, F_A=40.0!
        label(draw, (626, 214), "F(1, 4) 零分布曲线与三个检验落点", 20, WHITE, role="sans_bold")
        box = (636.0, 260.0, 1168.0, 468.0)
        x0, y0, x1, y1 = box
        xmax = 44.0

        def fx_to_px(v: float) -> float:
            return x0 + clamp(v / xmax, 0.0, 1.0) * (x1 - x0)

        def fy_to_py(v: float) -> float:
            # Zoom vertical scale so right tail & rejection zone are clearly legible
            return y1 - clamp(v / 0.45, 0.0, 1.0) * (y1 - y0)

        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "0"), (7.709 / xmax, "7.7"), (14.4 / xmax, "14.4"), (40.0 / xmax, "40")],
            show_y=False,
        )

        fcurve = data["f14_curve"]
        xs, ys = fcurve["x"], fcurve["y"]
        crit = fcurve["crit_05"]

        def _paint_f_curve(d, m, s):
            cx_crit = fx_to_px(crit)
            # Soft rejection-region zone tint (F >= 7.709) + true tail fill under density curve
            d.rectangle((*m(cx_crit, y0 + 10), *m(x1, y1)), fill=(*CORAL, 20))
            pts = [m(fx_to_px(vx), fy_to_py(vy)) for vx, vy in zip(xs, ys)]
            tail_pts = [m(cx_crit, y1)] + [m(fx_to_px(vx), fy_to_py(vy)) for vx, vy in zip(xs, ys) if vx >= crit] + [m(fx_to_px(xmax), y1)]
            if len(tail_pts) >= 3:
                d.polygon(tail_pts, fill=(*CORAL, 95))
            draw_glow_polyline_hi(d, pts, BLUE, s, width=2.4, alpha=0.95)
            # Critical value vertical dashed line
            draw_dashed_line(d, m(cx_crit, y0 + 10), m(cx_crit, y1), (*CORAL, 225), width=max(2, int(2.0 * s)), dash=6 * s, gap=5 * s)

            # Uniform-height test-statistic markers along x-axis (avoids implying density rises with F)
            p5 = progress(elapsed, 0.65) if step == 5 else 1.0
            pin_y = 376.0
            markers = [(1.6, MINT), (14.4, BLUE), (40.0, GOLD)]
            for fv, col_m in markers:
                px_m = fx_to_px(fv)
                d.line((*m(px_m, pin_y), *m(px_m, y1)), fill=(*col_m, int(230 * p5)), width=max(2, int(2.4 * s)))
                draw_dot_hi(d, m(px_m, pin_y), 6.2, col_m, s, alpha=p5, glow=True)

        aa_overlay(draw, (624, 248, 1180, 482), _paint_f_curve)

        label(draw, (fx_to_px(crit) + 8, 276), "拒绝域  F ≥ 7.709 (α = 0.05)", 16, CORAL, role="sans_bold", anchor="lm")
        label(draw, (fx_to_px(1.6) + 10, 360), "C = 1.6", 15, MINT, role="math_bold", anchor="lm")
        label(draw, (fx_to_px(14.4), 354), "B = 14.4", 17, BLUE, role="math_bold", anchor="mm")
        label(draw, (fx_to_px(40.0) - 6, 354), "A = 40.0", 17, GOLD, role="math_bold", anchor="rm")

        if step >= 7:
            a7 = progress(elapsed, 0.55)
            formula(draw, (626, 520), r"\text{注（§12.4）：换大表 }\; L_8(2^7)\;\text{ 留空列也可估误差，}", 17, color(MUTED, a7), anchor="lm")
            label(draw, (626, 548), "但空列会混入交互项；真独立重复才是最纯粹的误差标尺。", 16, color(GOLD, a7), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: ai_config_screening (7 steps: 0..6)
# ---------------------------------------------------------------------------


def draw_ai_config_screening(draw, step, elapsed, t):
    heading(draw, "AI 对照：三项二水平配置的快速筛选", size=41)
    subheading(draw, "大模型 RAG 评测消融：用 L4(2³) 省一半算力 + 验证试验防混杂（教学模拟）", right_text="8 套 → 4 套 + 1 验证")

    # Left stage (x=88..602): AI L4(2^3) screening table
    label(draw, (88, 214), "三项二水平配置：A 重排 · B 上下文 · C 模板", 19, GOLD if step >= 1 else MUTED, role="sans_bold")

    headers = ["号", "A 重排", "B 上下文", "C 模板", "得分"]
    rows = [
        ["1", "关", "4k", "精简", "68%" if step >= 2 else "—"],
        ["2", "关", "16k", "结构化", "71%" if step >= 2 else "—"],
        ["3", "开", "4k", "结构化", "77%" if step >= 2 else "—"],
        ["4", "开", "16k", "精简", "84%" if step >= 2 else "—"],
    ]
    if step >= 5:
        rows.append(["验证", "开", "16k", "结构化", "86%" if step >= 6 else "预测 82%"])

    row_hl = {4: MINT} if step >= 6 else ({4: GOLD} if step == 5 else None)
    ccols = {}
    for i in range(len(rows)):
        ccols[(i, 0)] = MINT if i == 4 else MUTED
        ccols[(i, 1)] = GOLD if rows[i][1] == "开" else WHITE
        ccols[(i, 2)] = BLUE if rows[i][2] == "16k" else WHITE
        ccols[(i, 3)] = MINT if rows[i][3] == "结构化" else WHITE
        ccols[(i, 4)] = MINT if (i == 4 and step >= 6) else (GOLD if i in (3, 4) else WHITE)

    draw_l4_table(
        draw, 88, 254, [66, 98, 108, 108, 118], 42,
        headers, rows,
        header_colors=[MUTED, GOLD, BLUE, MINT, WHITE],
        row_highlights=row_hl,
        cell_colors=ccols,
        font_size=18,
        header_size=17,
    )

    if step >= 2 and step < 5:
        label(draw, (88, 492), "全因子 8 套评测 → 正交筛选仅 4 套（算力 -50%）", 18, MINT, role="sans_bold")
    elif step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        label(draw, (88, 524), "验证组合 (开, 16k, 结构化) 不在原 4 套中：", 18, color(GOLD, a5), role="sans_bold")
        if step >= 6:
            a6 = progress(elapsed, 0.55)
            label(draw, (88, 554), "实测 86% > 预测 82%（且超越原最高 84%）！", 18, color(MINT, a6), role="sans_bold")

    # Right stage (x=622..1180): Horizontal Main-Effect Bar Chart + Confounding Warning
    draw.line((608, 214, 608, 574), fill=FAINT, width=1)
    rx = 638

    label(draw, (rx, 214), "正交主效应拆解（水平 2 − 水平 1）", 20, WHITE, role="sans_bold")

    if step >= 3:
        a3 = progress(elapsed, 0.65) if step == 3 else 1.0
        zero_x = 900.0
        px_per_pt = 16.5

        def _paint_ai_bars(d, m, s):
            # Zero vertical axis
            d.line((*m(zero_x, 260), *m(zero_x, 428)), fill=(*MUTED, 190), width=max(1, int(1.8 * s)))
            items = [
                (292.0, +11.0, GOLD),
                (348.0, +5.0, BLUE),
                (404.0, -2.0, CORAL if step >= 4 else MINT),
            ]
            for by, val, col_b in items:
                bx_end = zero_x + val * px_per_pt * a3
                lx0, lx1 = min(zero_x, bx_end), max(zero_x, bx_end)
                d.rounded_rectangle((*m(lx0, by - 14), *m(lx1, by + 14)), radius=5 * s, fill=(*col_b, 225))

        aa_overlay(draw, (630, 250, 1170, 440), _paint_ai_bars, scale=2)

        label(draw, (638, 292), "A · 检索重排", 17, GOLD, role="sans_bold", anchor="lm")
        label(draw, (zero_x + 11.0 * px_per_pt * a3 + 10, 292), "+11.0%", 18, color(GOLD, a3), role="math_bold", anchor="lm")

        label(draw, (638, 348), "B · 长上下文", 17, BLUE, role="sans_bold", anchor="lm")
        label(draw, (zero_x + 5.0 * px_per_pt * a3 + 10, 348), "+5.0%", 18, color(BLUE, a3), role="math_bold", anchor="lm")

        c_col = CORAL if step >= 4 else MINT
        label(draw, (638, 404), "C · 结构化模板", 17, c_col, role="sans_bold", anchor="lm")
        label(draw, (zero_x - 2.0 * px_per_pt * a3 - 10, 404), "-2.0%", 18, color(c_col, a3), role="math_bold", anchor="rm")

    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        draw.line((rx, 452, 1156, 452), fill=FAINT, width=1)
        label(draw, (rx, 468), "混杂警报：C 列 -2% 与 A×B 协同绑在一起！", 18, color(CORAL, a4), role="sans_bold")
        label(draw, (rx, 500), "若误把结构化模板直接删掉，反而错失最优解。", 17, color(MUTED, a4))
    if step >= 6:
        a6 = progress(elapsed, 0.55)
        draw_check_badge(draw, rx + 10, 546, MINT, alpha=a6, r=8.0)
        label(draw, (rx + 28, 536), "标准工程闭环：L4 筛选 + 关键交互验证", 18, color(MINT, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: biostat_workflow_design (8 steps: 0..7)
# ---------------------------------------------------------------------------


def draw_biostat_workflow_design(draw, step, elapsed, t):
    heading(draw, "生统落地：曝光、平滑与阈值的正交校准", size=40)
    subheading(draw, "54 人试验入组前：荧光成像细胞计数仿真校准（L4 × 2 独立重复）", right_text="教学仿真 · 接 S5E06 & S3E01")

    # Left stage (x=88..602): Biostat L4 x 2 table + Confirmation run
    label(draw, (88, 212), "A 曝光(50/120ms) · B 平滑(弱/强) · C 阈值(低/高)", 18, GOLD if step >= 1 else MUTED, role="sans_bold")

    headers = ["号", "A 曝光", "B 平滑", "C 阈值", "2 次重复", "均值"]
    rows = [
        ["1", "50ms", "弱", "低", "79, 81" if step >= 2 else "—", "80" if step >= 3 else "—"],
        ["2", "50ms", "强", "高", "68, 72" if step >= 2 else "—", "70" if step >= 3 else "—"],
        ["3", "120ms", "弱", "高", "85, 87" if step >= 2 else "—", "86" if step >= 3 else "—"],
        ["4", "120ms", "强", "低", "82, 86" if step >= 2 else "—", "84" if step >= 3 else "—"],
    ]
    if step >= 6:
        rows.append(["验证", "120ms", "弱", "低", "89, 91" if step >= 7 else "待测", "90" if step >= 7 else "预测 90"])

    row_hl = {4: MINT} if step >= 7 else ({4: GOLD} if step == 6 else None)
    ccols = {}
    for i in range(len(rows)):
        ccols[(i, 0)] = MINT if i == 4 else MUTED
        ccols[(i, 1)] = GOLD if rows[i][1] == "120ms" else WHITE
        ccols[(i, 2)] = BLUE if rows[i][2] == "弱" else WHITE
        ccols[(i, 3)] = MINT if rows[i][3] == "低" else WHITE
        ccols[(i, 5)] = MINT if (i == 4 and step >= 7) else (GOLD if i in (2, 4) else WHITE)

    draw_l4_table(
        draw, 88, 250, [58, 86, 68, 68, 108, 92], 42,
        headers, rows,
        header_colors=[MUTED, GOLD, BLUE, MINT, WHITE, GOLD],
        row_highlights=row_hl,
        cell_colors=ccols,
        font_size=17,
        header_size=16,
    )

    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        formula(draw, (88, 526), r"\text{纯误差 }\; MS_e = 5.0\;(df = 4) \;\cdot\; F_{0.05}(1, 4) = 7.709", 18, color(CORAL, a4), anchor="lm")
    if step >= 7:
        a7 = progress(elapsed, 0.55)
        label(draw, (88, 554), "实测 [89, 91] 均值 90.0，稳胜原最优 86.0！", 18, color(MINT, a7), role="sans_bold")

    # Right stage (x=612..1180): Three main-effect slope plots + ANOVA F badges + Untested Optimal Callout
    draw.line((596, 212, 596, 574), fill=FAINT, width=1)
    label(draw, (622, 212), "主效应与显著性检验（总均值 80）", 20, WHITE, role="sans_bold")

    py_top, py_bot = 258.0, 412.0
    vmin, vmax = 72.0, 88.0

    def y_to_py(v: float) -> float:
        return py_bot - (v - vmin) / (vmax - vmin) * (py_bot - py_top)

    panels = [
        ("曝光 A", "50", "120", 75.0, 85.0, 10.0, "F=40.0*", GOLD),
        ("平滑 B", "弱", "强", 83.0, 77.0, 6.0, "F=14.4*", BLUE),
        ("阈值 C", "低", "高", 82.0, 78.0, 4.0, "F=6.4 (边缘)", MINT),
    ]
    px_starts = (650.0, 838.0, 1026.0)

    if step >= 3:
        a3 = progress(elapsed, 0.65) if step == 3 else 1.0

        def _paint_bio_slopes(d, m, s):
            y80 = y_to_py(80.0)
            draw_dashed_line(d, m(622, y80), m(1168, y80), (*MUTED, 150), width=max(1, int(1.6 * s)), dash=7 * s, gap=5 * s)
            for idx, (_, _, _, m1, m2, _, _, col) in enumerate(panels):
                x1, x2 = px_starts[idx], px_starts[idx] + 114.0
                d.line((*m(x1 - 12, py_bot), *m(x2 + 12, py_bot)), fill=(*FAINT, 180), width=max(1, int(1.5 * s)))
                pt1, pt2 = m(x1, y_to_py(m1)), m(x2, y_to_py(m2))
                draw_glow_polyline_hi(d, [pt1, pt2], col, s, width=2.8, alpha=a3)
                draw_dot_hi(d, pt1, 6.0, col, s, alpha=a3, glow=(m1 > m2 and step >= 5))
                draw_dot_hi(d, pt2, 6.0, col, s, alpha=a3, glow=(m2 > m1 and step >= 5))

        aa_overlay(draw, (614, 246, 1182, 426), _paint_bio_slopes)

        for idx, (pname, l1, l2, m1, m2, r_val, ftxt, col) in enumerate(panels):
            x1, x2 = px_starts[idx], px_starts[idx] + 114.0
            cx_p = 0.5 * (x1 + x2)
            label(draw, (x1, 426), l1, 15, MUTED, anchor="mm")
            label(draw, (x2, 426), l2, 15, MUTED, anchor="mm")
            label(draw, (x1, y_to_py(m1) - 16), f"{int(m1)}", 16, col, role="math_bold", anchor="mm")
            dy2 = -16 if m2 >= m1 else 18
            label(draw, (x2, y_to_py(m2) + dy2), f"{int(m2)}", 16, col, role="math_bold", anchor="mm")
            label(draw, (cx_p, 448), f"{pname} (R={int(r_val)})", 16, col, role="sans_bold", anchor="mm")
            if step >= 4:
                a4 = progress(elapsed, 0.55) if step == 4 else 1.0
                fcol = MINT if idx < 2 else CORAL
                label(draw, (cx_p, 472), ftxt, 15, color(fcol, a4), role="sans_bold", anchor="mm")

    if step >= 5:
        a5 = progress(elapsed, 0.55) if step == 5 else 1.0
        draw.line((622, 494, 1156, 494), fill=FAINT, width=1)
        label(draw, (622, 508), "推荐最优：A2 (120ms) + B1 (弱平滑) + C1 (低阈值)", 18, color(GOLD, a5), role="sans_bold")
    if step >= 6:
        a6 = progress(elapsed, 0.55) if step == 6 else 1.0
        label(draw, (622, 540), "★ 该组合不在已测 4 组中 → 验证实测 90.0 兑现预测！", 16, color(MINT if step >= 7 else WHITE, a6), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: series_finale_recap (6 steps: 0..5)
# ---------------------------------------------------------------------------


def draw_series_finale_recap(draw, step, elapsed, t):
    if step < 5:
        heading(draw, "全集收束与《从样本到结论》完结地图", size=40)
        subheading(draw, "八集打通高祖新、言方荣《概率论与数理统计》第 6–12 章", right_text="数理统计专题完结")

        # Step 0: 5-step Ch.12 summary ribbon at top
        if step == 0:
            a0 = progress(elapsed, 0.6)
            label(draw, (88, 224), "第 12 章《试验设计》五句实战心法", 22, color(GOLD, a0), role="sans_bold")
            pills = [
                ("01", "三原则防混杂", "重复给误差 · 随机消偏倚 · 区组控中心", GOLD),
                ("02", "正交表省次数", "L4(2³) 以 4 代 8，整齐可比 + 均衡分散", BLUE),
                ("03", "混杂列要清醒", "C 列与 -A×B 重合，主效应依赖无交互假设", CORAL),
                ("04", "独立重复算 F 值", "饱和表无误差自由度；独立重复解锁纯误差均方", VIOLET),
                ("05", "验证试验来兜底", "对未测最优组合补跑独立验证，闭环防翻车", MINT),
            ]
            for idx, (num, head_t, body_t, col) in enumerate(pills):
                yy = 282 + idx * 56
                p_i = smoothstep(idx * 0.14, idx * 0.14 + 0.45, elapsed)
                label(draw, (96, yy), num, 20, color(col, p_i), role="math_bold")
                label(draw, (146, yy), head_t, 20, color(col, p_i), role="sans_bold")
                label(draw, (338, yy), body_t, 19, color(WHITE, p_i))
        else:
            # Steps 1..4: Complete 8-episode series journey map (2 rows x 4 episodes)
            eps = [
                ("S5E01", "抽样分布", "第 6 章 · 均值波动与 χ²/t/F", BLUE),
                ("S5E02", "点估计", "第 7 章前 · 矩估计/MLE/MSE", BLUE),
                ("S5E03", "区间估计", "第 7 章后 · t 枢轴与覆盖率", BLUE),
                ("S5E04", "参数检验", "第 8 章 · 配对与独立 t 检验", GOLD),
                ("S5E05", "非参数检验", "第 9 章 · 拟合优度与秩和", GOLD),
                ("S5E06", "方差分析", "第 10 章 · F 检验与多重比较", GOLD),
                ("S5E07", "相关与回归", "第 11 章 · 斜率与预测区间", GOLD),
                ("S5E08", "试验设计", "第 12 章 · 三原则与正交表", MINT),
            ]

            def _is_lit(idx: int) -> bool:
                if step == 1:
                    return True
                if step == 2:
                    return idx <= 2
                if step == 3:
                    return 3 <= idx <= 6
                return idx == 7

            def _paint_map_links(d, m, s):
                # Row 1 connecting line & Row 2 connecting line + S-curve wrap
                y_r1, y_r2 = 298.0, 442.0
                d.line((*m(160, y_r1), *m(1040, y_r1)), fill=(*FAINT, 180), width=max(2, int(2.2 * s)))
                d.line((*m(160, y_r2), *m(1040, y_r2)), fill=(*FAINT, 180), width=max(2, int(2.2 * s)))
                for idx in range(8):
                    r, c = idx // 4, idx % 4
                    cx = 190.0 + c * 276.0
                    cy = y_r1 if r == 0 else y_r2
                    col = eps[idx][3]
                    lit = _is_lit(idx)
                    alp = 1.0 if lit else 0.30
                    pulse = (1.0 + 0.14 * math.sin(t * 3.0)) if (idx == 7 and step == 4) else 1.0
                    draw_dot_hi(d, m(cx, cy), (10.0 if lit else 6.5) * pulse, col, s, alpha=alp, glow=lit)

            aa_overlay(draw, (84, 240, 1180, 500), _paint_map_links)

            for idx, (code, title, sub, col) in enumerate(eps):
                r, c = idx // 4, idx % 4
                cx = 190.0 + c * 276.0
                cy = 298.0 if r == 0 else 442.0
                lit = _is_lit(idx)
                alp = 1.0 if lit else 0.34
                label(draw, (cx, cy - 30), code, 18, color(col, alp), role="math_bold", anchor="mm")
                label(draw, (cx, cy + 28), title, 21, color(WHITE if lit else MUTED, alp), role="sans_bold", anchor="mm")
                label(draw, (cx, cy + 56), sub, 14, color(MUTED, alp), anchor="mm")

            # Bottom banner narrative per step
            if step == 2:
                label(draw, (640, 548), "第一段（E01–E03）：从随机波动出发，学会给未知参数丈量误差疆界", 19, BLUE, role="sans_bold", anchor="mm")
            elif step == 3:
                label(draw, (640, 548), "第二、三段（E04–E07）：把样本差异与变量关联，转化为严密的统计证据", 19, GOLD, role="sans_bold", anchor="mm")
            elif step == 4:
                a4 = progress(elapsed, 0.55)
                label(draw, (640, 542), "“等试验做完再找统计学家，往往只能帮着给试验验尸。” —— R. A. Fisher", 19, color(MINT, a4), role="sans_bold", anchor="mm")
    else:
        # Step 5: Pure-black minimal philosophical closing quote (3B1B finale!)
        a5 = progress(elapsed, 0.85)
        draw.line((320, 250, 960, 250), fill=color(FAINT, a5), width=1)
        label(draw, (640, 326), "真正严谨的结论，从来不是事后算出来的，", 34, color(WHITE, a5), role="serif_heavy", anchor="mm")
        label(draw, (640, 386), "而是从设计第一个试验开始，就埋下了秩序。", 34, color(GOLD, a5), role="serif_heavy", anchor="mm")
        draw.line((320, 448, 960, 448), fill=color(FAINT, a5), width=1)
        label(draw, (640, 494), "钟形之外 · BeyondTheBell · 数理统计专题《从样本到结论》完结", 20, color(MUTED, a5), role="sans", anchor="mm")
