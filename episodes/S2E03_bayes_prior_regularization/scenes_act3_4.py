"""Act 3 & Act 4 animated scenes for S2E03 (BNN/Laplace-LoRA, ICL, Cancer Screening, Takeaway, Outro)."""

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
    WIDTH,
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
# Cached real numerical simulations (100% reproducible, matches sim_check.py)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _bnn_rbf_sim():
    """Real 1D Bayesian RBF regression with central data gap & OOD regions."""
    rng = np.random.default_rng(1763)
    x_left = np.linspace(-2.4, -0.85, 8)
    x_right = np.linspace(0.85, 2.4, 8)
    x_train = np.concatenate([x_left, x_right])
    f_true = lambda x: np.sin(1.4 * x) + 0.25 * x
    sigma_y = 0.14
    y_train = f_true(x_train) + rng.normal(0.0, sigma_y, size=len(x_train))

    centers = np.linspace(-3.2, 3.2, 18)
    ell = 0.55

    def phi(x):
        x = np.atleast_1d(x)[:, None]
        return np.exp(-0.5 * ((x - centers[None, :]) / ell) ** 2)

    Phi = phi(x_train)
    S_inv = np.eye(len(centers)) + (Phi.T @ Phi) / (sigma_y ** 2)
    S_post = np.linalg.inv(S_inv)
    m_post = S_post @ (Phi.T @ y_train) / (sigma_y ** 2)

    x_grid = np.linspace(-3.1, 3.1, 180)
    Phi_g = phi(x_grid)
    mean_g = Phi_g @ m_post
    var_ep = np.sum((Phi_g @ S_post) * Phi_g, axis=1)
    std_g = np.sqrt(var_ep + sigma_y ** 2)

    # Sample 7 posterior functions cleanly
    rng_s = np.random.default_rng(2026)
    L = np.linalg.cholesky(S_post + 1e-8 * np.eye(len(centers)))
    samples = []
    for _ in range(7):
        w_s = m_post + L @ rng_s.normal(size=len(centers))
        samples.append(Phi_g @ w_s)

    return x_train, y_train, x_grid, mean_g, std_g, samples


@lru_cache(maxsize=1)
def _icl_posterior_sim():
    """Exact Bayesian posterior evolution over 4 latent concepts for k = 0..5 examples."""
    like_per_step = np.array([
        [0.85, 0.45, 0.15, 0.15],
        [0.85, 0.40, 0.15, 0.15],
        [0.85, 0.20, 0.15, 0.15],
        [0.85, 0.15, 0.15, 0.15],
        [0.85, 0.15, 0.15, 0.15],
    ])
    p = np.array([0.25, 0.25, 0.25, 0.25])
    history = [p.copy()]
    for lk in like_per_step:
        p = p * lk
        p /= p.sum()
        history.append(p.copy())
    return np.asarray(history)


# ---------------------------------------------------------------------------
# Scene 7: bnn_lora (From MAP point estimate -> BNN uncertainty + Laplace-LoRA)
# ---------------------------------------------------------------------------


def draw_bnn_lora(draw, step, elapsed, t):
    heading(draw, "超越单点估计：BNN 与 Laplace-LoRA")
    subheading(draw, "保留后验分布宽度，让模型诚实说出“我不知道”", "第三幕 · 深度学习")

    x_tr, y_tr, xg, mg, sg, samples = _bnn_rbf_sim()

    # Left half: 1D Bayesian RBF regression (real numerical computation)
    lbox = (92, 266, 622, 520)
    draw_axis(
        draw,
        lbox,
        x_ticks=((0.11, "-2.4"), (0.50, "缺口 0"), (0.89, "+2.4")),
        y_label="预测输出 y",
        show_y=True,
    )
    bx0, by0, bx1, by1 = lbox
    y_min, y_max = -2.4, 2.7

    def _to_xy(xv, yv):
        px = bx0 + (xv + 3.1) / 6.2 * (bx1 - bx0)
        py = by1 - ck.clamp((yv - y_min) / (y_max - y_min), 0.0, 1.0) * (by1 - by0)
        return px, py

    show_band = step >= 1
    band_a = progress(elapsed, 0.70) if step == 1 else (1.0 if step >= 2 else 0.0)

    def _paint_bnn(d, m, s):
        # Highlight gap region subtly when step >= 2
        if step >= 2:
            gx0 = _to_xy(-0.80, 0)[0]
            gx1 = _to_xy(0.80, 0)[0]
            d.rectangle((*m(gx0, by0 + 4), *m(gx1, by1 - 2)), fill=(*VIOLET, 22))
        if show_band:
            # ±2σ predictive uncertainty band
            upper = [m(*_to_xy(xv, mv + 2.0 * sv * band_a)) for xv, mv, sv in zip(xg, mg, sg)]
            lower = [m(*_to_xy(xv, mv - 2.0 * sv * band_a)) for xv, mv, sv in zip(xg[::-1], mg[::-1], sg[::-1])]
            d.polygon(upper + lower, fill=(*VIOLET, int(68 * band_a)))
            # Sampled posterior functions
            for idx, ys_s in enumerate(samples):
                pts_s = [m(*_to_xy(xv, yv)) for xv, yv in zip(xg, ys_s)]
                d.line(pts_s, fill=(*MINT, int(110 * band_a)), width=1 * s, joint="curve")

        # Mean / MAP curve
        pts_m = [m(*_to_xy(xv, mv)) for xv, mv in zip(xg, mg)]
        mean_col = GOLD if step == 0 else WHITE
        d.line(pts_m, fill=(*mean_col, 245), width=3 * s, joint="curve")

        # Training points
        for xv, yv in zip(x_tr, y_tr):
            px, py = m(*_to_xy(xv, yv))
            r = 4.2 * s
            d.ellipse((px - r, py - r, px + r, py + r), fill=(*BLUE, 255))

    aa_overlay(draw, (bx0 - 8, by0 - 8, bx1 + 8, by1 + 8), _paint_bnn)

    if step == 0:
        label(draw, (bx0, 212), "普通点估计（MAP）：只有一条线，盲目自信", 17, CORAL, "sans_bold")
    elif step == 1:
        label(draw, (bx0, 212), "BNN（Blundell et al. 2015）：权重服从分布 q(w)", 17, MINT, "sans_bold")
    else:
        label(draw, (bx0, 212), "实测标准差：数据区 0.17  vs  缺口/外推 0.63（张开 3.7×）", 17, VIOLET, "sans_bold")

    # Right half: Step 0-2 conceptual contrast -> Step 3 Laplace-LoRA (ICLR 2024)
    draw.line((662, 214, 662, 554), fill=FAINT, width=1)
    if step < 3:
        rx = 700
        label(draw, (rx, 224), "从单个权重到权重分布", 22, WHITE, "serif_heavy")
        formula(draw, (rx, 286), r"w \in \mathbb{R} \quad \rightarrow \quad w \sim q(w)", 27, GOLD if step == 0 else MINT)
        label(draw, (rx, 344), "点估计（MAP）：", 18, CORAL, "sans_bold")
        label(draw, (rx, 372), "只保留后验峰值，陌生样本依然给 99% 置信度", 16, MUTED)
        if step >= 1:
            a1 = progress(elapsed, 0.55) if step == 1 else 1.0
            label(draw, (rx, 424), "贝叶斯预测边缘化：", 18, color(MINT, a1), "sans_bold")
            formula(draw, (rx, 474), r"p(y | x, D) = \int p(y | x, w)\,p(w | D)\,dw", 23, color(WHITE, a1))
            label(draw, (rx, 520), "多组采样权重投票 → 陌生区域自动亮起不确定", 16, color(VIOLET, a1))
    else:
        a3 = progress(elapsed, 0.60)
        rx = 696
        label(draw, (rx, 218), "大模型轻量化：Laplace-LoRA", 23, color(MINT, a3), "serif_heavy")
        label(draw, (rx, 250), "Yang et al. (ICLR 2024) · 只给低秩适配器算后验", 16, color(MUTED, a3))

        # Clean vector diagram: Frozen W0 (large) + Low-rank B * A (small, with Gaussian posterior)
        def _paint_lora(d, m, s):
            # Frozen base weight W0
            d.rectangle((*m(706, 294), *m(822, 412)), fill=(22, 30, 44, int(235 * a3)), outline=(*FAINT, int(230 * a3)), width=2 * s)
            # Plus sign
            d.line((*m(842, 353), *m(864, 353)), fill=(*MUTED, int(230 * a3)), width=2 * s)
            d.line((*m(853, 342), *m(853, 364)), fill=(*MUTED, int(230 * a3)), width=2 * s)
            # Low-rank B (tall thin) & A (wide thin)
            d.rectangle((*m(884, 294), *m(912, 412)), fill=(*GOLD, int(52 * a3)), outline=(*GOLD, int(245 * a3)), width=2 * s)
            d.rectangle((*m(928, 338), *m(1044, 368)), fill=(*MINT, int(52 * a3)), outline=(*MINT, int(245 * a3)), width=2 * s)
            # Small Gaussian bell over adapter
            xs_b = np.linspace(-1.0, 1.0, 60)
            pts_b = [m(986 + xv * 52, 326 - math.exp(-3.2 * xv * xv) * 34) for xv in xs_b]
            d.line(pts_b, fill=(*VIOLET, int(245 * a3)), width=2 * s, joint="curve")

        aa_overlay(draw, (696, 282, 1060, 424), _paint_lora)
        label(draw, (750, 353), "冻结", 18, color(MUTED, a3), "sans_bold", anchor="rm")
        formula(draw, (756, 353), r"W_0", 20, color(MUTED, a3), anchor="lm")
        label(draw, (898, 353), "B", 18, color(GOLD, a3), "math_bold", anchor="mm")
        label(draw, (986, 353), "A", 18, color(MINT, a3), "math_bold", anchor="mm")
        label(draw, (986, 280), "高斯后验近似", 15, color(VIOLET, a3), "sans_bold", anchor="mm")

        formula(draw, (rx, 456), r"W = W_0 + B A, \quad \Delta w \sim N(\hat{w}_{MAP}, H^{-1})", 19, color(WHITE, a3))
        label(draw, (rx, 500), "· 微调后事后估计曲率，几乎不改原训练流程", 16, color(MUTED, a3))
        label(draw, (rx, 528), "· 采样多组适配器平均 → 显著降低校准误差", 16, color(MINT, a3), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: icl_bayes (In-Context Learning as Implicit Bayesian Inference)
# ---------------------------------------------------------------------------


def draw_icl_bayes(draw, step, elapsed, t):
    heading(draw, "少样本上下文学习：隐式贝叶斯推断")
    subheading(draw, "Xie et al. (ICLR 2022) · 权重完全冻结，前向推理暗中更新后验", "第三幕 · 大模型机制")

    hist = _icl_posterior_sim()

    # Determine active example count k smoothly
    if step == 0:
        k_float = 0.0
    elif step == 1:
        k_float = 1.0 * progress(elapsed, 0.9)
    elif step == 2:
        k_float = 1.0 + 4.0 * progress(elapsed, 4.8)
    else:
        k_float = 5.0

    k_lo = int(math.floor(ck.clamp(k_float, 0.0, 5.0)))
    k_hi = min(5, k_lo + 1)
    frac = k_float - k_lo
    probs = hist[k_lo] * (1.0 - frac) + hist[k_hi] * frac
    k_shown = int(round(k_float))

    # Top ribbon: Prompt examples arriving (with ΔW = 0 badge)
    label(draw, (90, 214), "提示词（Prompt）依次喂入示例 · 模型参数 ΔW = 0（无梯度更新）", 18, BLUE, "sans_bold")
    slot_xs = [96, 252, 408, 564, 720]
    for idx, sx in enumerate(slot_xs):
        active = (idx + 1) <= k_shown
        col = MINT if active else FAINT
        draw.line((sx, 276, sx + 132, 276), fill=col, width=3 if active else 1)
        txt = f"示例 {idx + 1}: (x{idx+1}, y{idx+1})"
        label(draw, (sx + 66, 258), txt, 16, WHITE if active else FAINT, "sans_bold" if active else "sans", anchor="mm")

    # Test query box on the right of ribbon
    draw.line((888, 276, 1054, 276), fill=GOLD, width=3)
    label(draw, (971, 258), "测试: x_test → ?", 17, GOLD, "sans_bold", anchor="mm")

    # Middle-left: Xie et al. (2022) implicit Bayesian marginalization formula
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)
    label(draw, (90, 322), "潜在任务概念 θ 的隐式贝叶斯边缘化：", 18, color(MUTED, a1))
    formula(
        draw,
        (90, 382),
        r"p(y | x, \text{prompt}) = \int p(y | x, \theta)\,p(\theta | \text{prompt})\,d\theta",
        24,
        color(WHITE, a1),
    )
    if step >= 1:
        label(draw, (90, 444), "· 预训练长文档让模型学会识别潜在主题/规则 θ", 17, color(MUTED, a1))
        label(draw, (90, 474), "· 每读入一条示例，自动乘上似然并重算后验权重", 17, color(MINT if step >= 2 else MUTED, a1))
    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (90, 526), "结论：零权重更新的前向传播，本身就是隐式贝叶斯更新", 19, color(GOLD, a3), "serif_heavy")

    # Right half: Live bar chart of posterior p(θ_c | prompt) over 4 candidate concepts
    cbox = (696, 360, 1068, 530)
    draw.line((662, 306, 662, 554), fill=FAINT, width=1)
    draw_axis(draw, cbox, y_ticks=((0.0, "0%"), (0.5, "50%"), (1.0, "100%")), y_label="", show_y=True)
    label(draw, (696, 318), f"后验 p(θ | k={k_shown} 例)", 17, MUTED, "sans_bold", anchor="lt")

    bx0, by0, bx1, by1 = cbox
    names = ["目标 θ1", "相近 θ2", "无关 θ3", "无关 θ4"]
    bar_cols = [MINT, GOLD, FAINT, FAINT]
    slot_w = (bx1 - bx0) / 4.0

    def _paint_bars(d, m, s):
        # Subtle 100% ceiling reference line so 99.8% alignment is visually crisp
        draw_dashed_line(d, m(bx0, by0), m(bx1, by0), (*FAINT, 150), width=1 * s, dash=5 * s, gap=5 * s)
        for idx, (pv, col) in enumerate(zip(probs, bar_cols)):
            x_l = bx0 + idx * slot_w + 18
            x_r = bx0 + (idx + 1) * slot_w - 18
            y_t = by1 - pv * (by1 - by0)
            d.rectangle((*m(x_l, y_t), *m(x_r, by1)), fill=(*col, 235 if idx == 0 else 185))

    aa_overlay(draw, (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6), _paint_bars)

    for idx, (pv, nm, col) in enumerate(zip(probs, names, bar_cols)):
        cx_b = bx0 + (idx + 0.5) * slot_w
        y_t = by1 - pv * (by1 - by0)
        pct_txt = f"{pv * 100:.1f}%" if pv > 0.005 else "<0.5%"
        label(draw, (cx_b, y_t - 6), pct_txt, 16, col if idx <= 1 else MUTED, "math_bold", anchor="mb")
        label(draw, (cx_b, by1 + 22), nm, 15, WHITE if idx == 0 else MUTED, "sans", anchor="ms")


# ---------------------------------------------------------------------------
# Scene 9: cancer_screening (Natural frequency tree + Sequential Bayes)
# ---------------------------------------------------------------------------


def draw_cancer_screening(draw, step, elapsed, t):
    heading(draw, "“双 99%”早筛阳性，为何九成是虚惊？")
    subheading(draw, "教学示意 · 无症状人群低患病率（0.1%）自然频率树与序贯复核", "第四幕 · 生物医药")

    # Left half: 10,000-person Natural Frequency Tree (Gigerenzer & Hoffrage 1995)
    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    label(draw, (90, 210), "灵敏度 99% · 特异度 99%（假阳性率 1%）", 18, color(BLUE, a0), "sans_bold")

    root_x, root_y = 336, 248
    sick_x, sick_y = 192, 322
    hlth_x, hlth_y = 480, 322
    tp_x, tp_y = 192, 412
    fp_x, fp_y = 480, 412

    show_branches = step >= 1
    show_leaves = step >= 2
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 2 else 0.0)
    a2 = progress(elapsed, 0.55) if step == 2 else (1.0 if step >= 3 else 0.0)

    def _paint_tree(d, m, s):
        if show_branches:
            draw_arrow_hi(d, m(root_x - 24, root_y + 18), m(sick_x + 12, sick_y - 22), (*GOLD, int(230 * a1)), width=2 * s, head_len=10 * s)
            draw_arrow_hi(d, m(root_x + 24, root_y + 18), m(hlth_x - 12, hlth_y - 22), (*MUTED, int(210 * a1)), width=2 * s, head_len=10 * s)
        if show_leaves:
            draw_arrow_hi(d, m(sick_x, sick_y + 24), m(tp_x, tp_y - 22), (*MINT, int(240 * a2)), width=3 * s, head_len=10 * s)
            draw_arrow_hi(d, m(hlth_x, hlth_y + 24), m(fp_x, fp_y - 22), (*CORAL, int(240 * a2)), width=3 * s, head_len=10 * s)

    aa_overlay(draw, (90, 238, 600, 480), _paint_tree)

    label(draw, (root_x, root_y), "10,000 名体检者", 22, color(WHITE, a0), "serif_heavy", anchor="mm")

    if show_branches:
        label(draw, (sick_x, sick_y - 6), "10 人真患病", 19, color(GOLD, a1), "sans_bold", anchor="mm")
        label(draw, (sick_x, sick_y + 15), "先验 0.1%", 15, color(MUTED, a1), anchor="mm")
        label(draw, (hlth_x, hlth_y - 6), "9,990 人健康", 19, color(WHITE, a1), "sans_bold", anchor="mm")
        label(draw, (hlth_x, hlth_y + 15), "占比 99.9%", 15, color(MUTED, a1), anchor="mm")

    if show_leaves:
        label(draw, (tp_x, tp_y - 4), "9.9 人真阳性", 20, color(MINT, a2), "sans_bold", anchor="mm")
        label(draw, (tp_x, tp_y + 18), "× 99% 检出", 15, color(MUTED, a2), anchor="mm")
        label(draw, (fp_x, fp_y - 4), "99.9 人假阳性", 20, color(CORAL, a2), "sans_bold", anchor="mm")
        label(draw, (fp_x, fp_y + 18), "× 1% 误报", 15, color(MUTED, a2), anchor="mm")

    # Bottom-left stacked bar of all 109.8 positives
    if step >= 3:
        a3 = progress(elapsed, 0.60) if step == 3 else 1.0
        bar_x0, bar_x1, bar_y0, bar_y1 = 96, 580, 502, 532
        split_x = bar_x0 + (9.9 / 109.8) * (bar_x1 - bar_x0)

        def _paint_stack(d, m, s):
            d.rectangle((*m(bar_x0, bar_y0), *m(split_x, bar_y1)), fill=(*MINT, int(245 * a3)))
            d.rectangle((*m(split_x + 2, bar_y0), *m(bar_x1, bar_y1)), fill=(*CORAL, int(230 * a3)))

        aa_overlay(draw, (bar_x0 - 4, bar_y0 - 4, bar_x1 + 4, bar_y1 + 4), _paint_stack)
        label(draw, (bar_x0, bar_y0 - 12), "总阳性 109.8 人：真阳性 9.0%  vs  假阳性 91.0%", 17, color(WHITE, a3), "sans_bold", anchor="lb")
        formula(draw, (bar_x0, 566), r"P(D | +) = \frac{9.9}{9.9 + 99.9} \approx 9.0\%", 24, color(CORAL, a3))

    # Right half: Step 3 formula breakdown -> Step 4 Sequential Bayesian confirmation
    draw.line((624, 210, 624, 574), fill=FAINT, width=1)
    rx = 656
    if step == 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (rx, 224), "为什么直觉会被骗？", 22, color(CORAL, a3), "serif_heavy")
        label(draw, (rx, 266), "基率谬误：把 P(+ | D) 当成了 P(D | +)", 18, color(WHITE, a3), "sans_bold")
        label(draw, (rx, 314), "· 罕见病健康基数极大（9,990 vs 10）", 17, color(MUTED, a3))
        label(draw, (rx, 346), "· 1% 误报乘以庞大基数，淹没真阳性", 17, color(MUTED, a3))
        label(draw, (rx, 404), "Gigerenzer & Hoffrage (1995)：", 17, color(GOLD, a3), "sans_bold")
        label(draw, (rx, 434), "把抽象条件概率改写为万人自然频率，", 16, color(MUTED, a3))
        label(draw, (rx, 460), "能大幅减少临床判断中的贝叶斯误判。", 16, color(MUTED, a3))
    elif step >= 4:
        a4 = progress(elapsed, 0.65)
        label(draw, (rx, 214), "临床破局：序贯贝叶斯更新", 23, color(MINT, a4), "serif_heavy")
        label(draw, (rx, 248), "上一次的后验，就是下一次检查的新先验", 17, color(MUTED, a4))

        steps_seq = [
            ("初筛前人群先验", 0.001, "0.1%", GOLD, 294),
            ("第 1 次初筛阳性后验", 0.0902, "9.0%", CORAL, 376),
            ("独立影像/活检二次阳性", 0.9075, "90.8%", MINT, 458),
        ]
        bar_w = 398
        for title_s, val_s, pct_s, col_s, sy in steps_seq:
            label(draw, (rx, sy), title_s, 17, color(WHITE, a4), "sans_bold")
            label(draw, (rx + bar_w, sy), pct_s, 20, color(col_s, a4), "math_bold", anchor="rt")
            # Background track + proportional fill
            track_y0, track_y1 = sy + 28, sy + 46
            fill_w = max(6.0, bar_w * val_s * a4)

            def _paint_prog(d, m, s, _y0=track_y0, _y1=track_y1, _fw=fill_w, _col=col_s):
                d.rectangle((*m(rx, _y0), *m(rx + bar_w, _y1)), fill=(22, 30, 44, 240))
                d.rectangle((*m(rx, _y0), *m(rx + _fw, _y1)), fill=(*_col, 245))

            aa_overlay(draw, (rx - 2, track_y0 - 2, rx + bar_w + 2, track_y1 + 2), _paint_prog)

        label(draw, (rx, 526), "注：二次复核须与初筛条件独立（如不同机制的影像或活检）", 15, color(MUTED, a4))
        label(draw, (rx, 552), "精准诊断 = 让独立证据一步步收紧后验", 18, color(GOLD, a4), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: takeaway (One formula, three faces)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一条公式，三种模样")
    subheading(draw, "把正则化、不确定性与临床决策收束到同一条贝叶斯法则", "全集收束")

    formula(
        draw,
        (600, 246),
        r"p(\theta | D) \propto p(D | \theta) \cdot p(\theta)",
        38,
        WHITE,
        anchor="mm",
    )

    cols = [
        (224, "01 · 正则化", GOLD, "取负对数求 MAP", "高斯先验 ⇒ L2 权重衰减", "拉普拉斯先验 ⇒ L1 稀疏"),
        (586, "02 · 不确定性", VIOLET, "保留完整后验分布", "BNN 与 Laplace-LoRA 校准", "ICL 前向隐式贝叶斯推断"),
        (948, "03 · 临床诊断", MINT, "尊重基础患病率", "自然频率识破假阳性陷阱", "独立复核序贯更新后验"),
    ]

    for idx, (cx, title_c, accent, line1, line2, line3) in enumerate(cols):
        show = step >= 1 or idx == 0
        if not show:
            continue
        a = progress(max(0.0, elapsed - idx * 0.18), 0.55) if step == 1 else 1.0
        draw.line((cx - 130, 314, cx + 130, 314), fill=color(accent, a), width=3)
        label(draw, (cx, 344), title_c, 23, color(accent, a), "serif_heavy", anchor="mm")
        label(draw, (cx, 388), line1, 19, color(WHITE, a), "sans_bold", anchor="mm")
        label(draw, (cx, 424), line2, 17, color(MUTED, a), "sans", anchor="mm")
        label(draw, (cx, 454), line3, 17, color(MUTED, a), "sans", anchor="mm")

    if step >= 2:
        a2 = progress(elapsed, 0.55)
        draw.line((180, 514, 1020, 514), fill=FAINT, width=1)
        label(
            draw,
            (600, 558),
            "数据少时先验托底，数据多时证据说话。",
            28,
            color(GOLD, a2),
            "serif_heavy",
            anchor="mm",
        )


# ---------------------------------------------------------------------------
# Scene 11: outro (Minimalist black full-screen thesis)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    label(draw, (WIDTH / 2, 246), "钟形之外", 58, color(WHITE, a0), "serif_heavy", anchor="mm")
    draw.line((WIDTH / 2 - 190, 294, WIDTH / 2 + 190, 294), fill=color(MINT, a0), width=2)
    label(
        draw,
        (WIDTH / 2, 354),
        "先验不是偏见，而是把不确定性写进方程的起点。",
        31,
        color(GOLD, a0),
        "serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.60)
        label(
            draw,
            (WIDTH / 2, 434),
            "下一集 · S2E04：香农熵与 KL 散度——给大模型套上缰绳",
            21,
            color(BLUE, a1),
            "sans_bold",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2, 492),
            "文献：Bayes & Price (1763) · Laplace (1774, 1814) · Tibshirani (1996) · Blundell (2015) · Xie (2022) · Yang (2024) · Gigerenzer (1995)",
            14,
            color(MUTED, a1),
            "sans",
            anchor="mm",
        )
        label(
            draw,
            (WIDTH / 2, 536),
            "BeyondTheBell · 第二季 第三集",
            18,
            color(MUTED, a1),
            "sans_bold",
            anchor="mm",
        )
