"""Act 3 & Act 4 animated scenes for S3E03 (LLM Softmax, Linear Probe, Case-Control OR, Framingham, Outro)."""

import math

import numpy as np

import cinekit as ck

from .sim_check import (
    ai_softmax_probe_sim,
    case_control_or_sim,
    framingham_risk_sim,
    sigmoid,
)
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
# Scene 7: ai_softmax (LLM LM Head = K-class Logistic Regression + Temperature)
# ---------------------------------------------------------------------------


def draw_ai_softmax(draw, step, elapsed, t):
    heading(draw, "大模型输出层：Softmax 即逻辑回归")
    subheading(draw, "Transformer 隐藏向量 h 经词表线性层投影，再用 Softmax 输出下一词概率", "第三幕 · 现代 AI 映射")

    ai = ai_softmax_probe_sim()
    tokens = ai["tokens"]
    logits = ai["logits"]

    # Choose live probability distribution (step 3 gently cycles temperature τ to visualize sharpening/flattening)
    if step == 3:
        phase = 0.5 - 0.5 * math.cos(t * 1.15)
        # Smoothly interpolate between crisp low-temp (0.6) and flat high-temp (1.8)
        tau = 0.6 + 1.2 * phase
        z_s = logits / tau
        z_s = z_s - np.max(z_s)
        probs = np.exp(z_s) / np.sum(np.exp(z_s))
    else:
        tau = 1.0
        probs = ai["probs_t1"]

    # Left: Pipeline diagram (h -> W_vocab h = z -> Softmax bars)
    lx = 92
    label(draw, (lx, 212), "大语言模型下一词预测（词表 K ≈ 128,000 维）", 18, WHITE, role="sans_bold")
    draw.line((lx, 240, 650, 240), fill=FAINT, width=1)

    # Compact vector-to-logits visual on left of bars
    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)

    def _paint_head(d, m, s):
        # Hidden vector h column (6 glowing mini cells)
        hx = 104
        for i in range(6):
            yy = 296 + i * 34
            val = 0.45 + 0.45 * math.sin(t * 1.6 + i * 0.9)
            d.rectangle((*m(hx, yy), *m(hx + 22, yy + 26)), fill=(*VIOLET, int((90 + 135 * val) * a0)), outline=(*VIOLET, int(220 * a0)))
        # Arrow h -> logits z
        draw_arrow_hi(d, m(138, 394), m(196, 394), (*GOLD, int(230 * a1)), width=max(2, int(2.6 * s)), head_len=11 * s)

    aa_overlay(draw, (88, 280, 210, 520), _paint_head)
    formula(draw, (115, 270), "h ∈ R^d", 17, color(VIOLET, a0), anchor="mm")
    label(draw, (115, 518), "隐藏表征", 14, color(MUTED, a0), role="sans", anchor="mt")
    formula(draw, (167, 368), "W · h", 16, color(GOLD, a1), anchor="mm")

    # Logits + Softmax horizontal bars with generous clearance between token, z-value, and bar
    bar_x = 376
    bar_max_w = 216
    for i, (tok, zval, pval) in enumerate(zip(tokens, logits, probs)):
        yy = 292 + i * 48
        # Token name cleanly left of z-column (>= 24px gap!)
        label(draw, (206, yy), f"“{tok}”", 17, color(WHITE, a1), role="sans_bold", anchor="lm")
        label(draw, (364, yy), f"z = {zval:+.1f}", 14, color(GOLD, a1), role="math", anchor="rm")
        # Probability bar
        bw = max(4.0, bar_max_w * float(pval) * a1)
        bcol = MINT if i == 0 else (BLUE if i <= 2 else FAINT)
        draw.rectangle((bar_x, yy - 11, bar_x + bw, yy + 11), fill=(*bcol, 225))
        label(draw, (bar_x + bw + 8, yy), f"{pval * 100:.1f}%", 16, color(MINT if i == 0 else WHITE, a1), role="math_bold", anchor="lm")

    if step == 3:
        label(
            draw,
            (206, 542),
            f"当前解码温度 τ = {tau:.2f}（低温更确定，高温更发散）",
            16,
            CORAL if tau > 1.2 else MINT,
            role="sans_bold",
        )
    else:
        label(draw, (206, 542), "标准 Softmax（温度 τ = 1.00，交叉熵 MLE 训练）", 15, MUTED, role="sans")

    # Right: Exact mathematical proof that Softmax (K=2) collapses identically to Sigmoid
    rx = 696
    label(draw, (rx, 212), "数学同源：Softmax 就是 K 分类逻辑回归", 19, WHITE, role="sans_bold")
    draw.line((rx, 240, 1148, 240), fill=FAINT, width=1)

    formula(draw, (rx + 6, 286), "P( y = k | h ) = e^{z_k / τ} / Σ_j e^{z_j / τ}", 23, color(BLUE, a1), anchor="lm")

    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        draw.line((rx, 326, 1140, 326), fill=FAINT, width=1)
        label(draw, (rx, 344), "令类别数 K = 2，分子分母同除", 16, color(MINT, a2), role="sans_bold")
        formula(draw, (rx + 230, 353), "e^{z_1}", 19, color(GOLD, a2), anchor="lm")
        label(draw, (rx + 266, 344), "：", 16, color(MINT, a2), role="sans_bold")
        formula(draw, (rx + 6, 388), "P(y=2) = e^{z_2} / ( e^{z_1} + e^{z_2} )", 22, color(WHITE, a2), anchor="lm")
        formula(draw, (rx + 6, 434), "= 1 / ( 1 + e^{-(z_2 - z_1)} ) = σ( β^T h )", 24, color(MINT, a2), anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx, 472, 1085, 472), fill=FAINT, width=1)
        label(draw, (rx, 490), "千亿大模型的 LM Head =", 17, color(GOLD, a3), role="sans_bold")
        label(draw, (rx, 518), "十万维多分类逻辑回归 + 极大似然！", 17, color(WHITE, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: ai_linear_probe (Alain & Bengio 2016: Real 4-Layer MLP Two-Spirals Probe)
# ---------------------------------------------------------------------------


def draw_ai_linear_probe(draw, step, elapsed, t):
    heading(draw, "线性探针：用逻辑回归透视黑箱")
    subheading(draw, "Alain & Bengio (2016) · 真实 4 层 MLP 双螺旋：深层把流形揉直给逻辑回归切开", "第三幕 · 可解释性")

    ai = ai_softmax_probe_sim()
    X_raw = ai["X_raw"]
    y_raw = ai["y_raw"]
    H_last = ai["H_last"]
    beta_raw = ai["beta_raw"]
    beta_last = ai["beta_last"]
    layer_names = ai["layer_names"]
    probe_accs = ai["probe_accs"]

    # Panel 1 (Left): Raw 2D Two-Spirals + Weak Linear Probe (59.8%)
    box1 = (86, 256, 358, 514)
    # Panel 2 (Mid): Final 2D Hidden Space + Crisp Linear Probe (99.2%)
    box2 = (402, 256, 674, 514)
    # Panel 3 (Right): Layer-wise Probe Accuracy Bar Chart (right edge 1044 -> >85px clear of mascot!)
    box3 = (746, 256, 1044, 488)

    def _draw_scatter_panel(box, pts_2d, beta_lin, title_txt, acc_val, alpha_p, highlight_col):
        px0, py0, px1, py1 = box
        xmin, xmax = float(np.min(pts_2d[:, 0])) - 0.18, float(np.max(pts_2d[:, 0])) + 0.18
        ymin, ymax = float(np.min(pts_2d[:, 1])) - 0.18, float(np.max(pts_2d[:, 1])) + 0.18

        def mp(xv, yv):
            x = px0 + (xv - xmin) / (xmax - xmin) * (px1 - px0)
            y = py1 - (yv - ymin) / (ymax - ymin) * (py1 - py0)
            return x, y

        def _paint(d, m, s):
            d.rectangle((*m(px0, py0), *m(px1, py1)), fill=(10, 15, 26, int(130 * alpha_p)), outline=(*FAINT, int(210 * alpha_p)), width=max(1, int(1.5 * s)))
            b0, b1, b2 = float(beta_lin[0]), float(beta_lin[1]), float(beta_lin[2])
            seg = []
            if abs(b2) > 1e-6:
                for xv in (xmin, xmax):
                    yv = -(b0 + b1 * xv) / b2
                    if ymin <= yv <= ymax:
                        seg.append((xv, yv))
            if abs(b1) > 1e-6 and len(seg) < 2:
                for yv in (ymin, ymax):
                    xv = -(b0 + b2 * yv) / b1
                    if xmin <= xv <= xmax:
                        seg.append((xv, yv))
            if len(seg) >= 2:
                draw_dashed_line(
                    d,
                    m(*mp(*seg[0])),
                    m(*mp(*seg[1])),
                    (*highlight_col, int(240 * alpha_p)),
                    width=max(2, int(2.6 * s)),
                    dash=8 * s,
                    gap=5 * s,
                )

            rad = 2.5 * s
            for (xv, yv), lbl in zip(pts_2d, y_raw):
                pt = m(*mp(float(xv), float(yv)))
                c = BLUE if lbl < 0.5 else CORAL
                d.ellipse((pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad), fill=(*c, int(205 * alpha_p)))

        aa_overlay(draw, (px0 - 4, py0 - 4, px1 + 4, py1 + 4), _paint)
        label(draw, ((px0 + px1) * 0.5, py0 - 28), title_txt, 17, color(WHITE, alpha_p), role="sans_bold", anchor="mm")
        label(
            draw,
            ((px0 + px1) * 0.5, py1 + 22),
            f"逻辑回归探针：{acc_val * 100:.1f}%",
            17,
            color(highlight_col, alpha_p),
            role="sans_bold",
            anchor="mm",
        )

    a_left = progress(elapsed, 0.60) if step <= 1 else 1.0
    _draw_scatter_panel(box1, X_raw, beta_raw, "原始输入空间（双螺旋）", probe_accs[0], a_left, CORAL)

    a_mid = progress(elapsed, 0.70) if step == 2 else (0.28 if step < 2 else 1.0)
    _draw_scatter_panel(box2, H_last, beta_last, "第 4 隐藏层空间（揉直！）", probe_accs[-1], a_mid, MINT)

    # Connecting arrow from Panel 1 -> Panel 2
    def _arr(d, m, s):
        pulse = 0.75 + 0.25 * math.sin(t * 3.0)
        draw_arrow_hi(d, m(363, 385), m(397, 385), (*VIOLET, int(235 * a_mid * pulse)), width=max(2, int(2.6 * s)), head_len=10 * s)

    aa_overlay(draw, (358, 365, 402, 405), _arr)

    # Panel 3: Layer-wise Linear Probe Accuracy progression — title strictly aligned at y=228!
    bx0, by0, bx1, by1 = box3
    n_bars = len(probe_accs)
    ratios = [(i + 0.5) / n_bars for i in range(n_bars)]
    label(draw, ((bx0 + bx1) * 0.5, by0 - 28), "逐层线性探针准确率", 17, WHITE, role="sans_bold", anchor="mm")
    draw_axis(
        draw,
        box3,
        x_ticks=[(r, name) for r, name in zip(ratios, layer_names)],
        y_ticks=[(0.0, "40%"), (0.5, "70%"), (1.0, "100%")],
        x_label="",
        y_label="",
    )

    def _paint_probe_bars(d, m, s):
        a_b = progress(elapsed, 0.75) if step == 2 else (0.35 if step == 1 else 0.20)
        bw = (bx1 - bx0) / (n_bars * 1.65)
        pts = []
        for i, acc in enumerate(probe_accs):
            cx = bx0 + (bx1 - bx0) * ratios[i]
            frac = ck.clamp((acc - 0.40) / 0.60, 0.04, 1.0) * a_b
            top_y = by1 - frac * (by1 - by0)
            col = CORAL if i == 0 else (GOLD if i == 1 else MINT)
            x_l, x_r = cx - bw * 0.5, cx + bw * 0.5
            d.rectangle((*m(x_l, top_y), *m(x_r, by1)), fill=(*col, 195))
            pts.append(m(cx, top_y))
        d.line(pts, fill=(*WHITE, int(225 * a_b)), width=max(2, int(2.2 * s)))
        for pt in pts:
            d.ellipse((pt[0] - 4.0 * s, pt[1] - 4.0 * s, pt[0] + 4.0 * s, pt[1] + 4.0 * s), fill=(*WHITE, int(250 * a_b)))

    aa_overlay(draw, (bx0 - 6, by0 - 16, bx1 + 6, by1 + 6), _paint_probe_bars)

    if step >= 2:
        a2 = progress(elapsed, 0.65)
        for i, acc in enumerate(probe_accs):
            cx = bx0 + (bx1 - bx0) * ratios[i]
            frac = ck.clamp((acc - 0.40) / 0.60, 0.04, 1.0)
            top_y = by1 - frac * (by1 - by0)
            col = CORAL if i == 0 else (GOLD if i == 1 else MINT)
            # Offset labels on rising slope slightly left & high so white polyline never crosses text
            dx = -16 if i == 0 else (-10 if i == 1 else 0)
            dy = -16 if i in (0, 1) else -14
            label(draw, (cx + dx, top_y + dy), f"{acc*100:.1f}%", 13, color(col, a2), role="math_bold", anchor="mm")
        label(
            draw,
            (86, 574),
            "深层网络干的活：把纠缠流形逐层揉直，让最后一层逻辑回归一刀切开！",
            18,
            color(MINT, a2),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 9: case_control_or (Cornfield 1951 & Prentice-Pyke 1979 OR Invariance)
# ---------------------------------------------------------------------------


def draw_case_control_or(draw, step, elapsed, t):
    heading(draw, "病例对照研究的 OR 不变性")
    subheading(draw, "Cornfield (1951) · Prentice & Pyke (1979)：1:1 偏采样只移截距，斜率纹丝不动", "第四幕 · 生物医药主场")

    cc = case_control_or_sim()

    # Left: 100,000 Population -> 1:1 Case-Control Sampling visual + Live Numerical Comparison
    lx = 92
    label(draw, (lx, 212), "100,000 人罕见病总体 vs 1:1 医院病例对照", 18, WHITE, role="sans_bold")
    draw.line((lx, 240, 616, 240), fill=FAINT, width=1)

    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)

    # Bar 1: Natural population (1.99% prevalence) — unified high-contrast INK text on bright BLUE bar
    label(draw, (lx, 260), "自然人群总体（N = 100,000）", 16, color(BLUE, a1), role="sans_bold")
    label(draw, (614, 260), f"真实患病率 {cc['prevalence']*100:.2f}%", 15, color(MUTED, a1), role="sans", anchor="rt")
    bx0, bx1 = lx, 614
    w_tot = bx1 - bx0
    w_case_pop = max(12.0, w_tot * cc["prevalence"])
    draw.rectangle((bx0, 286, bx0 + w_case_pop, 312), fill=(*CORAL, int(235 * a1)))
    draw.rectangle((bx0 + w_case_pop + 2, 286, bx1, 312), fill=(*BLUE, int(195 * a1)))
    label(draw, (bx0 + w_case_pop + 14, 299), "98.0% 健康人群", 14, INK, role="sans_bold", anchor="lm")

    # Bar 2: 1:1 Case-Control sample (50% cases / 50% controls)
    label(draw, (lx, 336), "1:1 病例对照抽样（500 病例 + 500 对照）", 16, color(GOLD, a1), role="sans_bold")
    label(draw, (614, 336), "样本病例比 50.0%！", 15, color(CORAL, a1), role="sans_bold", anchor="rt")
    w_half = w_tot * 0.50 * a1
    if w_half > 1:
        draw.rectangle((bx0, 362, bx0 + w_half, 388), fill=(*CORAL, int(225 * a1)))
    if w_half > 3:
        draw.rectangle((bx0 + w_half + 2, 362, bx0 + w_half * 2, 388), fill=(*BLUE, int(195 * a1)))
    label(draw, (bx0 + w_half * 0.5, 375), "500 病例 (π1)", 14, INK, role="sans_bold", anchor="mm")
    label(draw, (bx0 + w_half * 1.5, 375), "500 对照 (π0)", 14, INK, role="sans_bold", anchor="mm")

    # Step 3: Side-by-side exact simulation numbers table
    if step >= 3:
        a3 = progress(elapsed, 0.60)
        draw.line((lx, 416, 614, 416), fill=FAINT, width=1)
        label(draw, (lx, 430), "十万人代码实测（真实 OR = 3.00）", 17, color(MINT, a3), role="sans_bold")

        col_x = [lx, 336, 504]
        label(draw, (col_x[0], 464), "参数", 15, MUTED, role="sans")
        label(draw, (col_x[1], 464), "全队列 (10万)", 15, BLUE, role="sans_bold", anchor="mt")
        label(draw, (col_x[2], 464), "1:1 病例对照", 15, GOLD, role="sans_bold", anchor="mt")

        label(draw, (col_x[0], 496), "截距", 16, CORAL, role="sans_bold")
        formula(draw, (col_x[0] + 40, 505), "β_0", 18, CORAL, anchor="lm")
        label(draw, (col_x[1], 496), f"{cc['b0_pop']:.3f}", 19, color(WHITE, a3), role="math", anchor="mt")
        label(draw, (col_x[2], 496), f"{cc['b0_cc']:.3f}  (+3.91!)", 19, color(CORAL, a3), role="math_bold", anchor="mt")

        label(draw, (col_x[0], 536), "比值比", 16, MINT, role="sans_bold")
        formula(draw, (col_x[0] + 54, 545), "OR = e^{β_1}", 17, MINT, anchor="lm")
        label(draw, (col_x[1], 536), f"{cc['or_pop']:.2f}", 22, color(MINT, a3), role="math_bold", anchor="mt")
        label(draw, (col_x[2], 536), f"{cc['or_cc']:.2f}  (纹丝不动!)", 22, color(MINT, a3), role="math_bold", anchor="mt")

    # Right: Three-line zero-skip Bayes proof
    rx = 668
    label(draw, (rx, 212), "三行贝叶斯零跳步证明", 19, WHITE, role="sans_bold")
    draw.line((rx, 240, 1146, 240), fill=FAINT, width=1)

    a2 = progress(elapsed, 0.55) if step == 2 else (1.0 if step >= 2 else 0.25)
    label(draw, (rx, 258), "设 S = 1 为入选样本，病例抽样率 π1、对照抽样率 π0：", 15, color(MUTED, a2), role="sans")
    formula(draw, (rx + 6, 300), "P(Y=1 | x, S=1) / P(Y=0 | x, S=1)", 20, color(WHITE, a2), anchor="lm")
    formula(draw, (rx + 6, 344), "= ( π_1 / π_0 ) · ( P(Y=1 | x) / P(Y=0 | x) )", 20, color(GOLD, a2), anchor="lm")

    label(draw, (rx, 386), "两边同时取自然对数（logit）：", 15, color(MINT, a2), role="sans_bold")
    formula(draw, (rx + 6, 428), "logit P(Y=1 | x, S=1) = ( β_0 + ln(π_1/π_0) ) + β^T x", 20, color(WHITE, a2), anchor="lm")

    # Highlight annotations for shifted intercept vs invariant slope (clear of mascot at bottom-right!)
    if step >= 2:
        def _paint_brackets(d, m, s):
            pulse = 0.78 + 0.22 * math.sin(t * 2.8)
            d.line((*m(rx + 218, 452), *m(rx + 362, 452)), fill=(*CORAL, int(235 * a2 * pulse)), width=max(2, int(2.6 * s)))
            d.line((*m(rx + 382, 452), *m(rx + 448, 452)), fill=(*MINT, int(245 * a2 * pulse)), width=max(2, int(2.6 * s)))

        aa_overlay(draw, (rx + 200, 444, rx + 460, 464), _paint_brackets)
        label(draw, (rx + 290, 472), "截距平移 +3.90", 15, color(CORAL, a2), role="sans_bold", anchor="mt")
        label(draw, (rx + 415, 472), "斜率不变!", 15, color(MINT, a2), role="sans_bold", anchor="mt")

        label(draw, (rx, 514), "罕见病无需追踪十万人，", 16, color(MUTED, a2), role="sans")
        label(draw, (rx, 538), "医院 1:1 病例对照即可精准估出 OR！", 16, color(MINT, a2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: framingham_risk (Framingham Heart Study Forest Plot + Sigmoid Risk + ROC)
# ---------------------------------------------------------------------------


def draw_framingham_risk(draw, step, elapsed, t):
    heading(draw, "Framingham 心脏研究与临床风险")
    subheading(draw, "1948 队列 · Truett, Cornfield & Kannel (1967) 多元逻辑回归 · 4,000 例教学队列", "第四幕 · 临床里程碑")

    fr = framingham_risk_sim()
    rows = fr["rows"]

    # Left: Publication-grade Forest Plot (compact width -> >= 55px clean gutter to right Sigmoid axis!)
    fbox = (232, 272, 558, 534)
    fx0, fy0, fx1, fy1 = fbox
    or_min, or_max = 0.75, 3.60

    def or_x(v):
        return fx0 + (v - or_min) / (or_max - or_min) * (fx1 - fx0)

    label(draw, (88, 210), "多元逻辑回归比值比森林图（95% 置信区间）", 18, WHITE, role="sans_bold")

    a1 = progress(elapsed, 0.70) if step == 1 else (1.0 if step >= 1 else 0.40)

    def _paint_forest(d, m, s):
        x_null = or_x(1.0)
        draw_dashed_line(d, m(x_null, fy0), m(x_null, fy1), (*MUTED, 195), width=max(1, int(1.6 * s)), dash=7 * s, gap=5 * s)
        d.line((*m(fx0, fy1), *m(fx1, fy1)), fill=(*FAINT, 210), width=max(1, int(1.8 * s)))

        for idx, r in enumerate(rows):
            ai = progress(max(0.0, elapsed - idx * 0.10), 0.50) if step == 1 else a1
            yy = fy0 + 26 + idx * 50
            x_lo = or_x(r["ci_lo"])
            x_hi = or_x(r["ci_hi"])
            x_pt = or_x(r["or"])
            col = CORAL if idx <= 1 else (GOLD if idx == 2 else BLUE)
            d.line((*m(x_lo, yy), *m(x_hi, yy)), fill=(*col, int(230 * ai)), width=max(2, int(2.6 * s)))
            d.line((*m(x_lo, yy - 6), *m(x_lo, yy + 6)), fill=(*col, int(230 * ai)), width=max(2, int(2.0 * s)))
            d.line((*m(x_hi, yy - 6), *m(x_hi, yy + 6)), fill=(*col, int(230 * ai)), width=max(2, int(2.0 * s)))
            rad = 5.8 * s
            pt = m(x_pt, yy)
            d.rectangle((pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad), fill=(*col, int(255 * ai)))

    aa_overlay(draw, (fx0 - 10, fy0 - 10, fx1 + 10, fy1 + 10), _paint_forest)

    for idx, r in enumerate(rows):
        yy = fy0 + 26 + idx * 50
        col = CORAL if idx <= 1 else (GOLD if idx == 2 else BLUE)
        label(draw, (220, yy), r["name"], 15, color(WHITE, a1), role="sans", anchor="rm")
        label(
            draw,
            (or_x(r["ci_hi"]) + 8, yy),
            f"{r['or']:.2f} ({r['ci_lo']:.2f}-{r['ci_hi']:.2f})",
            14,
            color(col, a1),
            role="math_bold",
            anchor="lm",
        )

    for tv in (1.0, 2.0, 3.0):
        tx = or_x(tv)
        draw.line((tx, fy1, tx, fy1 + 6), fill=FAINT, width=2)
        label(draw, (tx, fy1 + 22), f"{tv:.1f}", 14, MUTED, role="sans", anchor="ms")
    # Cleanly below main heading (y=210) with >= 30px vertical gap!
    label(draw, (or_x(1.0), fy0 - 10), "OR = 1 (无效应)", 13, MUTED, role="sans", anchor="mb")

    # Right Top: Individual 10-year CHD Sigmoid Risk Curve (Low 3.2% vs High 69.3%)
    sbox = (734, 256, 1140, 424)
    sx0, sy0, sx1, sy1 = sbox
    emin, emax = -4.8, 2.4

    def s_px(eta, p):
        px = sx0 + (eta - emin) / (emax - emin) * (sx1 - sx0)
        py = sy1 - p * (sy1 - sy0)
        return px, py

    label(draw, (sx0, 210), "个体 10 年冠心病绝对风险", 18, WHITE, role="sans_bold")
    formula(draw, (sx0 + 226, 220), "p = σ(β^T x)", 19, BLUE, anchor="lm")
    draw_axis(
        draw,
        sbox,
        x_ticks=[(0.0, "-4.5"), (0.50, "-1.2"), (1.0, "+2.4")],
        y_ticks=[(0.0, "0%"), (0.5, "50%"), (1.0, "100%")],
        x_label="",
        y_label="",
    )

    a2 = progress(elapsed, 0.65) if step == 2 else (1.0 if step >= 2 else 0.35)

    def _paint_risk_sig(d, m, s):
        etas = np.linspace(emin, emax, 100)
        pts = [m(*s_px(float(e), float(sigmoid(e)))) for e in etas]
        d.line(pts, fill=(*BLUE, int(235 * a2)), width=max(2, int(2.8 * s)), joint="curve")

        if step >= 2:
            lo_raw = s_px(fr["eta_low"], fr["p_low"])
            hi_raw = s_px(fr["eta_high"], fr["p_high"])
            p_lo = m(*lo_raw)
            p_hi = m(*hi_raw)
            draw_dashed_line(d, m(lo_raw[0], sy1), p_lo, (*MINT, int(200 * a2)), width=max(1, int(1.6 * s)), dash=5 * s, gap=4 * s)
            draw_dashed_line(d, m(hi_raw[0], sy1), p_hi, (*CORAL, int(200 * a2)), width=max(1, int(1.6 * s)), dash=5 * s, gap=4 * s)
            # Crisp thin leader line from clean upper-left pocket down to low-risk dot
            d.line((*m(lo_raw[0] - 10, lo_raw[1] - 42), *m(lo_raw[0] - 2, lo_raw[1] - 7)), fill=(*MINT, int(195 * a2)), width=max(1, int(1.4 * s)))
            pulse = 5.8 + 1.1 * math.sin(t * 3.0)
            d.ellipse((p_lo[0] - pulse * s, p_lo[1] - pulse * s, p_lo[0] + pulse * s, p_lo[1] + pulse * s), fill=(*MINT, 255))
            d.ellipse((p_hi[0] - pulse * s, p_hi[1] - pulse * s, p_hi[0] + pulse * s, p_hi[1] + pulse * s), fill=(*CORAL, 255))

    aa_overlay(draw, (sx0 - 4, sy0 - 4, sx1 + 4, sy1 + 4), _paint_risk_sig)

    if step >= 2:
        lo_pt = s_px(fr["eta_low"], fr["p_low"])
        hi_pt = s_px(fr["eta_high"], fr["p_high"])
        # Placed cleanly in dark pocket well above & left of the blue Sigmoid curve!
        label(draw, (lo_pt[0] - 58, lo_pt[1] - 60), f"低危 45岁：{fr['p_low']*100:.1f}%", 15, color(MINT, a2), role="sans_bold")
        label(draw, (hi_pt[0] - 12, hi_pt[1] - 14), f"高危 65岁：{fr['p_high']*100:.1f}%", 15, color(CORAL, a2), role="sans_bold", anchor="rm")

    # Right Bottom: Open minimal L-axis ROC micro-plot + crisp 45° diagonal + AUC = 0.756
    if step >= 3:
        a3 = progress(elapsed, 0.60)
        rbox = (746, 466, 868, 562)
        rx0, ry0, rx1, ry1 = rbox
        fpr, tpr = fr["fpr"], fr["tpr"]

        def _paint_roc(d, m, s):
            # Open L-axis (no stiff full box) + visible 45° chance diagonal drawn over fill
            idx_sub = np.linspace(0, len(fpr) - 1, 70).astype(int)
            pts = [m(rx0 + float(fpr[k]) * (rx1 - rx0), ry1 - float(tpr[k]) * (ry1 - ry0)) for k in idx_sub]
            poly = pts + [m(rx1, ry1), m(rx0, ry1)]
            d.polygon(poly, fill=(*MINT, int(44 * a3)))
            draw_dashed_line(d, m(rx0, ry1), m(rx1, ry0), (*MUTED, int(195 * a3)), width=max(1, int(1.6 * s)), dash=5 * s, gap=4 * s)
            d.line(pts, fill=(*MINT, int(245 * a3)), width=max(2, int(2.4 * s)), joint="curve")
            d.line((*m(rx0, ry0), *m(rx0, ry1), *m(rx1, ry1)), fill=(*FAINT, 225), width=max(1, int(1.6 * s)))

        aa_overlay(draw, (rx0 - 4, ry0 - 4, rx1 + 4, ry1 + 4), _paint_roc)
        label(draw, (rx0 - 6, ry0 + 4), "TPR", 11, MUTED, role="math", anchor="rt")
        label(draw, (rx1, ry1 + 12), "FPR", 11, MUTED, role="math", anchor="rt")
        label(draw, (892, 474), "模型判别力（C-statistic）", 15, color(MUTED, a3), role="sans")
        label(draw, (892, 500), f"AUC = {fr['auc']:.3f}", 28, color(MINT, a3), role="math_bold")
        label(draw, (892, 538), "456 / 4,000 例冠心病事件", 14, color(MUTED, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 11: takeaway (One Blueprint, Three Worlds + S3E04 Teaser)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "从高尔顿的身高散点出发，同一套回归骨架撑起统计、AI 与临床医学", "全景收束")

    cols = [
        (
            246,
            "数学基石",
            GOLD,
            [
                ("text", "高尔顿身高回归与方差守恒"),
                ("math", "β = (X^T X)^{-1} X^T y"),
                ("math", "logit(p) = β^T x ,   OR = e^β"),
                ("text", "凹海森 IRLS 6 步收敛 & GLM"),
            ],
        ),
        (
            584,
            "AI 与大模型",
            VIOLET,
            [
                ("text", "Softmax 即多分类逻辑回归"),
                ("text", "K = 2 时精准退回 Sigmoid"),
                ("text", "温度系数 τ 调控分布锐度"),
                ("text", "线性探针 59.8% → 99.2% 透视"),
            ],
        ),
        (
            922,
            "生物医药主场",
            MINT,
            [
                ("text", "罕见病 1:1 病例对照抽样"),
                ("text", "偏采样只改截距，OR 纹丝不动"),
                ("text", "Framingham 心脏风险森林图"),
                ("text", "低危 3.2% vs 高危 69.3%"),
            ],
        ),
    ]

    for idx, (cx, title_s, col, items) in enumerate(cols):
        ai = progress(max(0.0, elapsed - idx * 0.14), 0.55) if step == 0 else 1.0
        if idx > 0:
            draw.line((cx - 168, 240, cx - 168, 488), fill=FAINT, width=1)
        label(draw, (cx, 244), title_s, 25, color(col, ai), role="sans_bold", anchor="mt")
        draw.line((cx - 64, 280, cx + 64, 280), fill=color(col, ai * 0.7), width=2)
        for j, (kind, line) in enumerate(items):
            if kind == "math":
                formula(draw, (cx, 323 + j * 42), line, 17, color(MUTED, ai), anchor="mm")
            else:
                label(draw, (cx, 314 + j * 42), line, 16, color(WHITE if j == 0 else MUTED, ai), role="sans", anchor="mt")

    if step >= 1:
        a1 = progress(elapsed, 0.60)
        draw.line((120, 518, 1060, 518), fill=FAINT, width=1)
        label(draw, (584, 540), "下集预告 · S3E04《生存分析：失访的人为什么不能删？》", 20, color(BLUE, a1), role="sans_bold", anchor="mt")
        label(draw, (584, 574), "从二战轰炸机弹孔，到 Kaplan-Meier 曲线与 Cox 比例风险模型", 16, color(MUTED, a1), role="sans", anchor="mt")


# ---------------------------------------------------------------------------
# Scene 12: outro (Minimalist Pure-Black Closing Quote)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.85) if step == 0 else 1.0
    label(
        draw,
        (640, 290),
        "从一把直尺投影复杂世界，到一条 S 曲线度量生命风险；",
        29,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    a1 = progress(max(0.0, elapsed - 0.28), 0.85) if step == 0 else 1.0
    label(
        draw,
        (640, 348),
        "最朴素的线性结构，往往藏在最深邃智能的最后一公里。",
        29,
        color(GOLD, a1),
        role="serif_heavy",
        anchor="mm",
    )

    pulse = 0.72 + 0.28 * math.sin(t * 2.0)
    hw = 220 * a1
    draw.line((640 - hw, 412, 640 + hw, 412), fill=color(BLUE, 0.75 * pulse), width=2)

    a2 = progress(elapsed, 0.65) if step == 1 else 0.45 * a1
    label(draw, (640, 456), "钟形之外  ·  BeyondTheBell  ·  S3E03", 20, color(MUTED, a2), role="sans", anchor="mm")
