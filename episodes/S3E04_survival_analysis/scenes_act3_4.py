"""Act 3 & Act 4 animated scenes for S3E04 (AI Survival, KEYNOTE-024, RMST, Takeaway, Outro)."""

import numpy as np

from .sim_check import (
    ai_eos_hazard_demo,
    keynote024_anchored_curves,
    non_ph_rmst_sim,
)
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
    draw_censor_cross_hi,
    draw_dashed_line,
    draw_step_curve_hi,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: ai_survival (Churn, GPU Lifetime, LLM <EOS> Hazard, DeepSurv)
# ---------------------------------------------------------------------------


def draw_ai_survival(draw, step, elapsed, t):
    heading(draw, "AI、工程与大模型里的生存分析")
    subheading(draw, "只要关注“何时发生”且观测尚未结束，底层数学就与医学随访完全同构", "第三幕 · AI 与大模型")

    eos = ai_eos_hazard_demo()
    ts = eos["t"]

    # Left: stacked LLM <EOS> hazard h(t) & sequence length survival S(t) (10px extra breathing below subheading)
    lx0, lx1 = 104, 578
    top_box = (lx0, 238, lx1, 368)
    bot_box = (lx0, 424, lx1, 562)

    draw_axis(
        draw,
        top_box,
        x_ticks=[],
        y_ticks=[(0.0, "0"), (0.5, "0.06"), (1.0, "0.12")],
        y_label="LLM 终止风险 h(t) = P(EOS | L ≥ t)",
    )
    draw_axis(
        draw,
        bot_box,
        x_ticks=[(0.0, "0"), (0.375, "24"), (0.797, "51"), (1.0, "64 tok")],
        y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="生成词元位置 t",
        y_label="序列尚未结束概率 S(t) = Π(1 - h)",
    )

    rev = progress(elapsed, 0.85) if step == 2 else (1.0 if step >= 2 else 0.35)
    n_show = max(2, int(len(ts) * rev))

    def _paint_eos(d, m, s):
        y50 = bot_box[3] - (bot_box[3] - bot_box[1]) * 0.5
        draw_dashed_line(d, m(lx0, y50), m(lx1, y50), (*FAINT, 180), width=max(1, int(1.5 * s)), dash=int(8 * s), gap=int(6 * s))

        def _line(box, ys, ymax, col, w=3.0):
            x0, y0, x1, y1 = box
            pts = [m(x0 + (x1 - x0) * (ts[i] / 64.0), y1 - (y1 - y0) * min(1.0, ys[i] / ymax)) for i in range(n_show)]
            d.line(pts, fill=col, width=max(2, int(w * s)))

        _line(top_box, eos["h_short"], 0.16, (*GOLD, 240), 2.8)
        _line(bot_box, eos["s_short"], 1.0, (*GOLD, 240), 3.0)
        _line(top_box, eos["h_long"], 0.16, (*VIOLET, 245), 2.8)
        _line(bot_box, eos["s_long"], 1.0, (*VIOLET, 245), 3.0)

    aa_overlay(draw, (lx0 - 6, 218, lx1 + 6, 568), _paint_eos)

    # Top-left empty space above both low-start hazard curves (t=0..24, h ~ 0.01)
    label(draw, (lx0 + 12, top_box[1] + 6), "— 简答模式（中位 24 tok）", 14, GOLD, role="sans_bold", anchor="lt")
    label(draw, (lx0 + 12, top_box[1] + 28), "— 深度推理 CoT（中位 51 tok）", 14, VIOLET, role="sans_bold", anchor="lt")

    # Right: three structured engineering / AI mappings
    rx = 638
    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    label(draw, (rx, 220), "生存分析的三大现代 AI 与工程战场", 20, color(WHITE, a0), role="sans_bold")
    draw.line((rx, 252, 1140, 252), fill=FAINT, width=1)

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (rx, 270), "01 · 用户留存与万卡集群 GPU 寿命", 19, color(BLUE, a1), role="sans_bold")
        label(draw, (rx + 14, 300), "截至今天仍在健康运转的 GPU / 未流失用户全是右删失。", 16, color(MUTED, a1), role="sans")
        label(draw, (rx + 14, 326), "若剔除健康机器只算坏卡，会严重低估硬件平均寿命。", 16, color(WHITE, a1), role="sans")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((rx, 364, 1140, 364), fill=FAINT, width=1)
        label(draw, (rx, 380), "02 · 大模型自回归解码终止概率", 19, color(VIOLET, a2), role="sans_bold")
        formula(draw, (rx + 14, 424), r"h(t) = P(EOS_t \mid L \ge t),\quad S(t) = \prod_{s=1}^t (1 - h(s))", 19, color(WHITE, a2))

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 464, 1140, 464), fill=FAINT, width=1)
        label(draw, (rx, 480), "03 · DeepSurv 与多模态病理大模型", 19, color(MINT, a3), role="sans_bold")
        formula(draw, (rx + 14, 524), r"h(t \mid x) = h_0(t)\exp(f_\theta(x))", 22, color(WHITE, a3))
        label(draw, (rx + 14, 558), "用神经网络替代线性打分，端到端最小化负对数偏似然。", 15, color(MUTED, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 9: keynote024_clinical (KEYNOTE-024 Real Oncology OS / PFS / HR)
# ---------------------------------------------------------------------------


def draw_keynote024_clinical(draw, step, elapsed, t):
    heading(draw, "抗癌实战：KEYNOTE-024 生存曲线")
    subheading(draw, "Reck et al. (NEJM 2016 / JCO 2021) · 305 例 PD-L1≥50% 晚期肺癌免疫 vs 化疗", "第四幕 · 生物医药主场")

    kn = keynote024_anchored_curves()
    tp, sp, ctp, csp = kn["pembro"]
    tc, sc, ctc, csc = kn["chemo"]

    # Left: Anchored KM OS plot (0-66 months)
    px0, py0, px1, py1 = 110, 232, 650, 536
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "0"), (12 / 66, "12"), (24 / 66, "24"), (36 / 66, "36"), (48 / 66, "48"), (60 / 66, "60月")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="随访时间（月）",
        y_label="总生存率 OS（基于论文锚点重建）",
    )

    rev = 66.0 * (progress(elapsed, 0.90) if step == 0 else 1.0)

    def _paint_kn(d, m, s):
        y50 = py1 - (py1 - py0) * 0.5
        draw_dashed_line(d, m(px0, y50), m(px1, y50), (*FAINT, 185), width=max(1, int(1.5 * s)), dash=int(8 * s), gap=int(6 * s))

        # 60-month 5-year landmark vertical line stops cleanly at the 31.9% Mint dot (zero legend collision!)
        x60 = px0 + (px1 - px0) * (60.0 / 66.0)
        if step >= 2:
            yp5_line = py1 - (py1 - py0) * 0.319
            draw_dashed_line(d, m(x60, yp5_line), m(x60, py1), (*GOLD, 185), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))

        draw_step_curve_hi(d, tc, sc, (px0, py0, px1, py1), 66.0, m, s, fill=(*BLUE, 235), width=3.0, reveal_t=rev)
        draw_step_curve_hi(d, tp, sp, (px0, py0, px1, py1), 66.0, m, s, fill=(*MINT, 255), width=3.5, reveal_t=rev)

        for ct, cs in zip(ctc, csc):
            if ct <= rev:
                draw_censor_cross_hi(d, px0 + (px1 - px0) * (ct / 66.0), py1 - (py1 - py0) * cs, 4.5, m, s, fill=(*BLUE, 210), width=1.8)
        for ct, cs in zip(ctp, csp):
            if ct <= rev:
                draw_censor_cross_hi(d, px0 + (px1 - px0) * (ct / 66.0), py1 - (py1 - py0) * cs, 4.5, m, s, fill=(*GOLD, 225), width=1.8)

        # Highlight 5-year OS dots in step >= 2
        if step >= 2:
            yp5 = py1 - (py1 - py0) * 0.319
            yc5 = py1 - (py1 - py0) * 0.163
            d.ellipse((*m(x60 - 5.5, yp5 - 5.5), *m(x60 + 5.5, yp5 + 5.5)), fill=(*MINT, 255))
            d.ellipse((*m(x60 - 5.5, yc5 - 5.5), *m(x60 + 5.5, yc5 + 5.5)), fill=(*BLUE, 255))

        # Highlight long tail plateau box in step == 3
        if step >= 3:
            a3 = progress(elapsed, 0.55)
            x42 = px0 + (px1 - px0) * (42.0 / 66.0)
            y_top = py1 - (py1 - py0) * 0.44
            y_bot = py1 - (py1 - py0) * 0.25
            d.rounded_rectangle((*m(x42, y_top), *m(px1 - 4, y_bot)), radius=int(8 * s), outline=(*GOLD, int(210 * a3)), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (px0 - 8, py0 - 8, px1 + 10, py1 + 8), _paint_kn)

    label(draw, (px1 - 6, py0 + 8), "— 帕博利珠单抗 (n=154)", 15, MINT, role="sans_bold", anchor="rt")
    label(draw, (px1 - 6, py0 + 32), "— 含铂化疗对照 (n=151)", 15, BLUE, role="sans", anchor="rt")
    if step >= 2:
        x60 = px0 + (px1 - px0) * (60.0 / 66.0)
        label(draw, (x60 - 10, py1 - (py1 - py0) * 0.319 - 14), "31.9%", 16, MINT, role="math_bold", anchor="rb")
        label(draw, (x60 - 10, py1 - (py1 - py0) * 0.163 + 12), "16.3%", 16, BLUE, role="math_bold", anchor="rt")

    # Right: Published clinical metrics stack
    rx = 696
    label(draw, (rx, 224), "KEYNOTE-024 真实临床终点报告", 20, WHITE, role="sans_bold")
    draw.line((rx, 256, 1146, 256), fill=FAINT, width=1)

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (rx, 274), "主终点 · 无进展生存期 PFS（2016 NEJM）", 17, color(GOLD, a1), role="sans_bold")
        label(draw, (rx + 8, 304), "中位 PFS：10.3 月 vs 6.0 月", 20, color(WHITE, a1), role="sans_bold")
        label(draw, (rx + 8, 334), "HR = 0.50 (95% CI 0.37–0.68, P < 0.001)", 16, color(MINT, a1), role="math_bold")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((rx, 372, 1146, 372), fill=FAINT, width=1)
        label(draw, (rx, 388), "金标准 · 五年总生存期 OS（2021 JCO）", 17, color(MINT, a2), role="sans_bold")
        label(draw, (rx + 8, 418), "中位 OS：26.3 月 vs 13.4 月", 20, color(WHITE, a2), role="sans_bold")
        label(draw, (rx + 8, 448), "HR = 0.62 (0.48–0.81) · 5年 OS 31.9% vs 16.3%", 15, color(BLUE, a2), role="sans")
        label(draw, (rx + 8, 474), "即便化疗组 66.0% 后续交叉免疫药，优势仍持续！", 15, color(MUTED, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 506, 1146, 506), fill=FAINT, width=1)
        label(draw, (rx, 520), "生物统计深水区：长尾平台与延迟起效", 17, color(GOLD, a3), role="sans_bold")
        label(draw, (rx + 8, 550), "免疫曲线若早期重叠交叉，比例风险假设还稳吗？", 15, color(WHITE, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 10: ph_check_rmst (Crossing Curves, log(-log S) Check & RMST Area)
# ---------------------------------------------------------------------------


def draw_ph_check_rmst(draw, step, elapsed, t):
    heading(draw, "比例风险失效时：交叉曲线与 RMST")
    subheading(draw, "曲线交叉让单一 HR 失真：用双对数图诊断，用曲线下面积 RMST 破局", "第四幕 · 前沿临床统计")

    sim = non_ph_rmst_sim()
    ts = sim["t"]
    sa, sb = sim["s_a"], sim["s_b"]

    # Left: Crossing survival curves + RMST shaded area
    px0, py0, px1, py1 = 108, 232, 628, 536
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "0"), (20 / 60, "20"), (40 / 60, "40"), (1.0, "60月 (τ)")],
        y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="随访月数",
        y_label="生存曲线 S(t)（非比例风险模拟）",
    )

    rev = progress(elapsed, 0.85) if step == 0 else 1.0
    n_show = max(2, int(len(ts) * rev))

    def _paint_cross(d, m, s):
        pts_a = [m(px0 + (px1 - px0) * (ts[i] / 60.0), py1 - (py1 - py0) * sa[i]) for i in range(n_show)]
        pts_b = [m(px0 + (px1 - px0) * (ts[i] / 60.0), py1 - (py1 - py0) * sb[i]) for i in range(n_show)]

        # Step 2: shade RMST net advantage area cleanly
        if step >= 2:
            a2 = progress(elapsed, 0.65)
            # Fill under Arm B in translucent Mint, highlight difference after crossing
            poly_b = pts_b + [m(px1, py1), m(px0, py1)]
            d.polygon(poly_b, fill=(*MINT, int(36 * a2)))
            # Net positive region where sb > sa
            idx_cross = int(np.argmax(ts >= sim["t_cross"]))
            diff_poly = pts_b[idx_cross:] + list(reversed(pts_a[idx_cross:]))
            if len(diff_poly) >= 3:
                d.polygon(diff_poly, fill=(*VIOLET, int(80 * a2)))

        d.line(pts_a, fill=(*BLUE, 235), width=max(2, int(3.0 * s)))
        d.line(pts_b, fill=(*MINT, 255), width=max(2, int(3.4 * s)))

        # Crossing marker at t=20m
        if rev > 0.38:
            xc = px0 + (px1 - px0) * (sim["t_cross"] / 60.0)
            idx_c = int(np.argmax(ts >= sim["t_cross"]))
            yc = py1 - (py1 - py0) * sa[idx_c]
            d.ellipse((*m(xc - 6.5, yc - 6.5), *m(xc + 6.5, yc + 6.5)), outline=(*CORAL, 255), width=max(2, int(2.4 * s)))

    aa_overlay(draw, (px0 - 8, py0 - 8, px1 + 8, py1 + 8), _paint_cross)

    label(draw, (px1 - 6, py0 + 8), "— 新疗法（延迟起效长尾）", 15, MINT, role="sans_bold", anchor="rt")
    label(draw, (px1 - 6, py0 + 32), "— 标准对照（恒定风险）", 15, BLUE, role="sans", anchor="rt")
    xc_lbl = px0 + (px1 - px0) * (sim["t_cross"] / 60.0)
    label(draw, (xc_lbl + 12, py0 + 114), "t = 20 月曲线交叉！", 15, CORAL, role="sans_bold", anchor="lm")
    label(draw, (px0 + 10, py1 - 14), "早期 HR > 1  →  后期 HR < 1", 15, GOLD, role="sans_bold", anchor="lb")

    # Right top: log(-log S(t)) vs log(t) diagnostic plot (step >= 1)
    dx0, dy0, dx1, dy1 = 696, 232, 1118, 376
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        draw_axis(
            draw,
            (dx0, dy0, dx1, dy1),
            x_ticks=[(0.0, "ln 1.5"), (1.0, "ln 60")],
            y_ticks=[(0.0, "-3"), (1.0, "+1")],
            y_label="PH 诊断：ln(-ln S(t)) 对 ln t",
        )
        lt = sim["log_t"]
        ca, cb = sim["clog_a"], sim["clog_b"]
        lt_min, lt_max = float(lt[0]), float(lt[-1])

        def _paint_diag(d, m, s):
            def _map_d(xv, yv):
                ux = (xv - lt_min) / (lt_max - lt_min)
                uy = (yv - (-3.2)) / (1.2 - (-3.2))
                return m(dx0 + (dx1 - dx0) * ux, dy1 - (dy1 - dy0) * max(0.0, min(1.0, uy)))

            pa = [_map_d(lt[i], ca[i]) for i in range(len(lt))]
            pb = [_map_d(lt[i], cb[i]) for i in range(len(lt))]
            d.line(pa, fill=(*BLUE, int(235 * a1)), width=max(2, int(2.6 * s)))
            d.line(pb, fill=(*MINT, int(245 * a1)), width=max(2, int(2.8 * s)))

        aa_overlay(draw, (dx0 - 6, dy0 - 6, dx1 + 6, dy1 + 6), _paint_diag)
        # Placed cleanly in top-left empty region well above both ascending curves
        label(draw, (dx0 + 12, dy0 + 6), "不平行且交叉 → PH 违背！", 15, color(CORAL, a1), role="sans_bold", anchor="lt")

    # Right bottom: RMST formula & concrete numerical gain (step >= 2)
    if step >= 2:
        a2 = progress(elapsed, 0.55)
        draw.line((696, 412, 1118, 412), fill=FAINT, width=1)
        label(draw, (696, 424), "破局工具：限制性平均生存时间 RMST", 18, color(VIOLET, a2), role="sans_bold")
        formula(draw, (696, 476), r"RMST(\tau) = \int_0^\tau S(t)\,dt", 25, color(WHITE, a2))
        label(draw, (696, 520), f"5 年内平均生存：{sim['rmst_b']:.1f} 月 vs {sim['rmst_a']:.1f} 月", 18, color(MINT, a2), role="sans_bold")
        label(draw, (696, 550), f"免比例风险假设 · 净获益 ΔRMST = +{sim['delta_rmst']:.1f} 月", 16, color(GOLD, a2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: takeaway (One Blueprint, Three Worlds + S3E05 Preview)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "从战时弹孔到现代肿瘤临床与大模型，生存分析让时间成为可计算的语言", "全集回顾")

    cols = [
        (
            "数学基石",
            BLUE,
            [
                "右删失守恒：失访前留在风险集分母",
                "KM 乘积极限：S(t) = Π(1 - dj/nj)",
                "Cox 半参数：h(t|x) = h0(t)·exp(βx)",
                "偏似然消元 h0(tj)：风险集 Softmax",
            ],
        ),
        (
            "AI 与工程",
            VIOLET,
            [
                "用户留存与万卡 GPU 故障寿命预测",
                "剔除健康机器会制造幸存者偏差",
                "LLM 结束符 <EOS> 即离散风险 h(t)",
                "DeepSurv 端到端优化神经 Cox 损失",
            ],
        ),
        (
            "生物医药",
            MINT,
            [
                "KEYNOTE-024：PFS HR=0.50",
                "五年 OS 31.9% vs 16.3% (HR 0.62)",
                "双对数图与残差检验比例风险假设",
                "曲线交叉时用 RMST 曲线下面积破局",
            ],
        ),
    ]

    xs = [96, 456, 816]
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    for idx, (title_txt, col, bullets) in enumerate(cols):
        cx = xs[idx]
        label(draw, (cx, 232), title_txt, 26, color(col, a0), role="serif_heavy")
        draw.line((cx, 272, cx + 312, 272), fill=color(col, 0.65 * a0), width=2)
        for bi, btxt in enumerate(bullets):
            label(draw, (cx, 298 + bi * 42), f"· {btxt}", 17, color(WHITE if bi < 2 else MUTED, a0), role="sans")

    if step >= 1:
        a1 = progress(elapsed, 0.55)
        draw.line((96, 494, 1110, 494), fill=FAINT, width=1)
        label(draw, (96, 514), "下集预告 · S3E05", 18, color(GOLD, a1), role="sans_bold")
        label(draw, (96, 546), "Bootstrap 与置换检验：没有解析公式时，如何用数据自己给自己估误差？", 21, color(WHITE, a1), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 12: outro (Minimalist Philosophy Quote)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.85) if step == 0 else 1.0
    label(
        draw,
        (640, 296),
        "“没有走完的故事，不是无效的数据；",
        36,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(
        draw,
        (640, 358),
        "生存分析教会我们，在时间尚未落幕时，依然诚实地丈量生命。”",
        34,
        color(MINT, a0),
        role="serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.70)
        draw.line((450, 434, 830, 434), fill=color(FAINT, a1), width=1)
        label(draw, (640, 474), "钟形之外 · BeyondTheBell · S3E04", 22, color(MUTED, a1), role="sans", anchor="mm")
