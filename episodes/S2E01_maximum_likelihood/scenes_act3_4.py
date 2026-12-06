"""Act 3 & Act 4 animated scenes for S2E01 (Next-Token LLM through Phylogeny, Tumor VAF & Closing)."""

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
# Cached deterministic data for Act 3 & Act 4
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _dna_alignment_snippet():
    """Deterministic 36-site visible window of a 1000-bp DNA alignment with 15% substitutions."""
    seq_a = "ACGTTAGCCGATTCGGAACTGGCTAGCATGCTAGTC"
    # 6 mismatches in 36 visible sites (~16.7%, representative of 150/1000 = 15.0% overall)
    mut_pos = {4, 11, 17, 23, 29, 34}
    alt = {"A": "G", "G": "A", "C": "T", "T": "C"}
    seq_b = "".join(alt[ch] if i in mut_pos else ch for i, ch in enumerate(seq_a))
    return seq_a, seq_b, mut_pos


@lru_cache(maxsize=1)
def _tumor_pileup_reads():
    """Deterministic schematic sequencing pileup (24 visible rows representing 46/200 = 23% VAF)."""
    rng = np.random.default_rng(2026)
    rows = []
    # Exactly 6 mutant rows out of 26 visible (~23.1%, matching 46/200 = 23.0%)
    mut_rows = {2, 6, 11, 15, 19, 23}
    for r in range(26):
        left = float(rng.uniform(0.02, 0.24))
        right = float(rng.uniform(0.76, 0.98))
        rows.append((left, right, r in mut_rows))
    return rows


# ---------------------------------------------------------------------------
# Scene 6: next_token (LLM Next-Token Prediction = Autoregressive NLL)
# ---------------------------------------------------------------------------


def draw_next_token(draw, step, elapsed, t):
    heading(draw, "下一个词预测：一份巨大的最大似然问题")
    subheading(draw, "大语言模型预训练的交叉熵，正是自回归负对数似然", "四词元分布为示意数据")

    # Top context prompt strip (x = 92..1080, y = 204..250)
    tokens = ["今", "天", "天", "气", "真"]
    tx = 92
    for tok in tokens:
        draw.rounded_rectangle((tx, 206, tx + 44, 248), radius=6, fill=(18, 28, 44), outline=FAINT, width=1)
        label(draw, (tx + 22, 227), tok, 21, WHITE, "sans_bold", anchor="mm")
        tx += 52
    label(draw, (tx + 12, 227), "→", 22, MUTED, "math", anchor="lm")
    pred_x = tx + 46
    box_col = GOLD if step >= 1 else BLUE
    draw.rounded_rectangle((pred_x, 206, pred_x + 56, 248), radius=6, fill=(28, 36, 52), outline=box_col, width=2)
    label(draw, (pred_x + 28, 227), "好" if step >= 1 else "?", 22, box_col, "sans_bold", anchor="mm")
    label(draw, (pred_x + 74, 227), "真实下一词元 y（独热向量）" if step >= 1 else "预测下一词元概率分布 q", 17, MUTED, anchor="lm")

    # Left-lower bar chart: Softmax q vs One-hot y (x = 92..570, y = 282..530)
    items = [
        ("好", 0.60, 1.0, True),
        ("冷", 0.20, 0.0, False),
        ("热", 0.10, 0.0, False),
        ("糟", 0.10, 0.0, False),
    ]
    a_bars = progress(elapsed, 0.70) if step == 0 else 1.0
    a_y = progress(elapsed, 0.60) if step == 1 else (1.0 if step >= 2 else 0.0)
    a_grad = progress(elapsed, 0.65) if step == 5 else 0.0

    bx0 = 148
    bar_max = 310

    def _paint_bars(d, m, s):
        for idx, (tok, qv, yv, is_true) in enumerate(items):
            ry = 296 + idx * 58
            # Track
            d.rounded_rectangle((*m(bx0, ry), *m(bx0 + bar_max, ry + 26)), radius=5 * s, fill=(20, 28, 42, 220))
            # Softmax q bar
            qw = bar_max * qv * a_bars
            col_bar = MINT if (is_true and step >= 1) else BLUE
            d.rounded_rectangle((*m(bx0, ry), *m(bx0 + qw, ry + 26)), radius=5 * s, fill=(*col_bar, 220))
            # One-hot target marker
            if a_y > 0.02 and is_true:
                tx_end = bx0 + bar_max
                d.rounded_rectangle(
                    (*m(bx0, ry - 4), *m(tx_end, ry + 30)),
                    radius=6 * s,
                    outline=(*GOLD, int(235 * a_y)),
                    width=2 * s,
                )
            # Step 5: gradient pull/push arrows (q - y -> update direction -(q - y))
            if a_grad > 0.02:
                gx0 = bx0 + bar_max * qv
                if is_true:
                    gx1 = gx0 + 72 * a_grad
                    draw_arrow_hi(d, m(gx0 + 6, ry + 13), m(gx1, ry + 13), (*GOLD, 240), width=3 * s, head_len=11 * s)
                else:
                    gx1 = max(bx0 + 6, gx0 - bar_max * qv * 0.75 * a_grad)
                    draw_arrow_hi(d, m(gx0, ry + 13), m(gx1, ry + 13), (*CORAL, 235), width=3 * s, head_len=10 * s)

    aa_overlay(draw, (bx0 - 8, 282, bx0 + bar_max + 92, 534), _paint_bars)

    for idx, (tok, qv, yv, is_true) in enumerate(items):
        ry = 296 + idx * 58
        label(draw, (112, ry + 13), tok, 22, GOLD if (is_true and step >= 1) else WHITE, "sans_bold", anchor="mm")
        label(draw, (bx0 + bar_max + 14, ry + 13), f"q = {qv:.2f}", 17, MINT if (is_true and step >= 1) else BLUE, "math", anchor="lm")
        if step >= 1:
            label(draw, (bx0 + bar_max + 96, ry + 13), f"y = {int(yv)}", 17, GOLD if is_true else (118, 136, 160), "math", anchor="lm")

    if step >= 1:
        label(draw, (92, 540), "交叉熵只保留正确词元那一项：", 18, MUTED)
        if step >= 2:
            a2 = progress(elapsed, 0.55) if step == 2 else 1.0
            formula(draw, (346, 549), r"-\ln(0.60) \approx 0.511\ \text{nats}", 24, color(CORAL, a2))

    # Right side: Equations for Cross-Entropy, Autoregressive Chain Rule, Gradient & Perplexity
    rx = 640
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(
            draw,
            (rx, 304),
            r"H(y, q) = -\sum_{k} y_{k}\log q_{k} = -\log q_{\text{好}}",
            24,
            color(WHITE if step <= 2 else MUTED, a1),
        )
    if step >= 3:
        a3 = progress(elapsed, 0.55) if step == 3 else 1.0
        formula(
            draw,
            (rx, 368),
            r"\log p_{\theta}(x_{1:T}) = \sum_{t=1}^{T} \log p_{\theta}(x_{t} \,|\, x_{<t})",
            24,
            color(BLUE if step == 3 else MUTED, a3),
        )
    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        formula(
            draw,
            (rx, 434),
            r"\mathcal{L}(\theta) = -\frac{1}{T}\sum_{t=1}^{T} \log p_{\theta}(x_{t} \,|\, x_{<t})",
            25,
            color(CORAL if step == 4 else WHITE, a4),
        )
        label(draw, (rx, 476), "大模型预训练目标 = 自回归模型负对数似然", 18, color(MINT, a4), "sans_bold")
    if step >= 5:
        a5 = progress(elapsed, 0.60)
        formula(
            draw,
            (rx, 540),
            r"\frac{\partial \mathcal{L}}{\partial z} = q - y, \quad \text{PPL} = e^{\mathcal{L}}",
            24,
            color(GOLD, a5),
        )
        label(draw, (rx, 582), "例如 L = ln 2 → PPL = 2（等价于每步二选一）", 17, color(MUTED, a5))


# ---------------------------------------------------------------------------
# Scene 7: scaling_law (Kaplan et al. 2020 Power Law + Entropy Floor + Shrinking KL)
# ---------------------------------------------------------------------------


def draw_scaling_law(draw, step, elapsed, t):
    heading(draw, "损失下降的曲线，就是 KL 在缩小")
    subheading(draw, "Kaplan et al. (2020) · 非嵌入参数量 N 与测试交叉熵损失", "幂律指数 ≈ 0.076（论文报告值）")

    # Left panel: Real log-log Kaplan power law L(N) = (Nc / N)^0.076
    lbox = (104, 256, 616, 468)
    lx0, ly0, lx1, ly1 = lbox
    draw_axis(
        draw,
        lbox,
        x_ticks=((0.0, "1M"), (0.25, "10M"), (0.50, "100M"), (0.75, "1B"), (1.0, "10B")),
        y_ticks=((0.0, "1.5"), (0.5, "2.8"), (1.0, "5.2")),
        y_label="测试损失（nats/token，对数轴）",
    )
    label(draw, ((lx0 + lx1) * 0.5, ly1 + 40), "非嵌入参数量 N（对数轴）", 16, MUTED, anchor="mt")

    # Real Kaplan formula parameters: Nc = 8.8e13, alpha_N = 0.076
    alpha_n = 0.076
    n_c = 8.8e13
    log_ns = np.linspace(6.0, 10.0, 160)
    losses = (n_c / (10.0 ** log_ns)) ** alpha_n
    log_l_min, log_l_max = math.log10(1.5), math.log10(5.2)

    a_curve = progress(elapsed, 0.85) if step == 1 else (1.0 if step >= 2 else progress(elapsed, 0.60) * 0.45)
    a_decade = progress(elapsed, 0.70) if step == 2 else (1.0 if step >= 3 else 0.0)

    def _paint_kaplan(d, m, s):
        to_x = lambda ln_v: lx0 + ((ln_v - 6.0) / 4.0) * (lx1 - lx0)
        to_y = lambda l_v: ly1 - ((math.log10(l_v) - log_l_min) / (log_l_max - log_l_min)) * (ly1 - ly0)
        pts = [(to_x(float(ln_v)), to_y(float(lv))) for ln_v, lv in zip(log_ns, losses)]
        n_show = max(2, int(len(pts) * a_curve))
        d.line([m(*pt) for pt in pts[:n_show]], fill=(*BLUE, 245), width=3 * s, joint="curve")

        # Highlight decade step: 10^8 -> 10^9 (x10 params => x0.84 loss => -16%)
        if a_decade > 0.02:
            l8 = (n_c / 1e8) ** alpha_n
            l9 = (n_c / 1e9) ** alpha_n
            p8 = (to_x(8.0), to_y(l8))
            p9 = (to_x(9.0), to_y(l9))
            corner = (p9[0], p8[1])
            draw_dashed_line(d, m(*p8), m(*corner), (*GOLD, int(200 * a_decade)), width=2 * s, dash=6 * s, gap=4 * s)
            draw_dashed_line(d, m(*corner), m(*p9), (*MINT, int(220 * a_decade)), width=2 * s, dash=6 * s, gap=4 * s)
            for pt in (p8, p9):
                cx, cy = m(*pt)
                d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*GOLD, int(255 * a_decade)))

    aa_overlay(draw, (lx0 - 10, ly0 - 10, lx1 + 10, ly1 + 10), _paint_kaplan)

    if step >= 1:
        formula(draw, (286, 286), r"L(N) \approx \left(\frac{N_{c}}{N}\right)^{0.076}", 24, BLUE)
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        label(draw, (104, 554), "按拟合式推算：参数 ×10 → 损失 ×0.84（约降 16%）", 18, color(MINT, a2), "sans_bold")

    # Right panel: Stacked decomposition bars L = H(p*) [GOLD floor] + KL(p* || p_theta) [CORAL shrinking cap]
    rbox = (686, 256, 1110, 468)
    rx0, ry0, rx1, ry1 = rbox
    label(draw, (rx0, 206), "交叉熵的内部结构：熵底座 + KL 散度", 21, GOLD if step >= 3 else MUTED, "sans_bold")
    label(draw, (rx0, 234), "模型越大，削薄的只是上面的 KL 散度", 16, MUTED)

    scales = [("10M", 3.30), ("100M", 2.77), ("1B", 2.33), ("10B", 1.95)]
    h_floor = 1.45  # Schematic irreducible language entropy floor
    max_bar_val = 3.85

    a_bars = progress(elapsed, 0.75) if step == 3 else (1.0 if step >= 4 else 0.40)

    def _paint_stack(d, m, s):
        draw_dashed_line(
            d,
            m(rx0, ry1 - (h_floor / max_bar_val) * (ry1 - ry0)),
            m(rx1, ry1 - (h_floor / max_bar_val) * (ry1 - ry0)),
            (*GOLD, 180),
            width=2 * s,
            dash=7 * s,
            gap=5 * s,
        )
        d.line((*m(rx0, ry1), *m(rx1, ry1)), fill=(*FAINT, 255), width=2 * s)
        bw = 62
        gap = (rx1 - rx0 - 4 * bw) / 5.0
        for idx, (lbl, total_v) in enumerate(scales):
            bx = rx0 + gap + idx * (bw + gap)
            y_h = ry1 - (h_floor / max_bar_val) * (ry1 - ry0)
            y_tot = ry1 - (total_v / max_bar_val) * (ry1 - ry0)
            # Gold uncompressible floor H(p*)
            d.rectangle((*m(bx, y_h), *m(bx + bw, ry1)), fill=(*GOLD, int(195 * a_bars)))
            # Coral shrinking KL cap
            kl_alpha = 235 if step >= 4 else int(155 * a_bars)
            d.rectangle((*m(bx, y_tot), *m(bx + bw, y_h)), fill=(*CORAL, kl_alpha))

    aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_stack)

    bw = 62
    gap = (rx1 - rx0 - 4 * bw) / 5.0
    for idx, (lbl, total_v) in enumerate(scales):
        bx = rx0 + gap + idx * (bw + gap)
        label(draw, (bx + bw / 2, ry1 + 18), lbl, 16, MUTED, "math", anchor="mt")

    # Clean legend inside right panel top-right (generous clearance above 100M bar & Little Sigma)
    label(draw, (rx1 - 6, 256), "■ KL 散度（随规模收缩）", 16, CORAL, anchor="rt")
    label(draw, (rx1 - 6, 282), "■ 语言真实熵（不可压缩底座）", 16, GOLD, anchor="rt")

    if step >= 4:
        a4 = progress(elapsed, 0.55)
        formula(draw, (rx0, 554), r"\mathcal{L}(\theta) = H(p^{*}) + \text{KL}(p^{*}\,∥\,p_{\theta})", 24, color(WHITE, a4))


# ---------------------------------------------------------------------------
# Scene 8: phylogeny (DNA Jukes-Cantor MLE + Felsenstein 1981 Pruning Tree)
# ---------------------------------------------------------------------------


def draw_phylogeny(draw, step, elapsed, t):
    heading(draw, "进化树：用最大似然给 DNA 量时间")
    subheading(draw, "Jukes-Cantor (1969) 距离校正 · Felsenstein (1981) 进化树似然", "150/1000 位点差异为示意")

    # Top DNA sequence alignment ribbon (x = 92..1090, y = 200..268)
    seq_a, seq_b, mut_pos = _dna_alignment_snippet()
    label(draw, (92, 206), "物种 A", 16, MUTED)
    label(draw, (92, 236), "物种 B", 16, MUTED)
    a_seq = progress(elapsed, 0.70) if step == 1 else 1.0
    x_start = 158
    cell_w = 25.5
    base_colors = {"A": BLUE, "T": GOLD, "C": MINT, "G": VIOLET}

    def _paint_dna(d, m, s):
        for i in range(len(seq_a)):
            cx = x_start + i * cell_w
            if i in mut_pos and step >= 1:
                d.rounded_rectangle(
                    (*m(cx - 10, 202), *m(cx + 10, 260)),
                    radius=4 * s,
                    fill=(*CORAL, int(52 * a_seq)),
                    outline=(*CORAL, int(190 * a_seq)),
                    width=1 * s,
                )

    aa_overlay(draw, (144, 198, 1094, 266), _paint_dna)

    for i, (ca, cb) in enumerate(zip(seq_a, seq_b)):
        cx = x_start + i * cell_w
        is_mut = (i in mut_pos) and (step >= 1)
        label(draw, (cx, 215), ca, 17, CORAL if is_mut else base_colors[ca], "math_bold", anchor="mm")
        label(draw, (cx, 245), cb, 17, CORAL if is_mut else base_colors[cb], "math_bold", anchor="mm")

    if step >= 1:
        label(draw, (92, 272), "全长 n = 1000 bp，差异 k = 150 处  →  表观差异比例 0.150", 17, CORAL if step <= 2 else MUTED)

    # Lower-left: Jukes-Cantor Saturation Curve p(d) = 3/4 (1 - exp(-4d/3))
    jc_box = (106, 336, 560, 520)
    jx0, jy0, jx1, jy1 = jc_box
    draw_axis(
        draw,
        jc_box,
        x_ticks=((0.0, "0"), (0.333, "0.5"), (0.667, "1.0"), (1.0, "1.5")),
        y_ticks=((0.0, "0"), (0.5, "0.4"), (0.9375, "0.75")),
        x_label="真实进化距离 d（替换/位点）",
        y_label="差异比例 p(d)",
    )

    ds = np.linspace(0.0, 1.5, 180)
    ps_jc = 0.75 * (1.0 - np.exp(-4.0 * ds / 3.0))
    d_hat = -0.75 * math.log(0.8)  # 0.16736
    p_hat = 0.15

    a_jc = progress(elapsed, 0.75) if step == 3 else (1.0 if step >= 4 else 0.50)
    a_inv = progress(elapsed, 0.75) if step == 4 else (1.0 if step >= 5 else 0.0)

    def _paint_jc(d, m, s):
        to_x = lambda dv: jx0 + (dv / 1.5) * (jx1 - jx0)
        to_y = lambda pv: jy1 - (pv / 0.80) * (jy1 - jy0)
        # Asymptote p = 0.75
        draw_dashed_line(d, m(jx0, to_y(0.75)), m(jx1, to_y(0.75)), (*FAINT, 200), width=1 * s, dash=6 * s, gap=5 * s)
        # Linear tangent p = d (no multiple hits)
        draw_dashed_line(d, m(to_x(0.0), to_y(0.0)), m(to_x(0.80), to_y(0.80)), (*MUTED, 140), width=2 * s, dash=5 * s, gap=5 * s)
        # JC curve
        pts = [(to_x(float(dv)), to_y(float(pv))) for dv, pv in zip(ds, ps_jc)]
        n_s = max(2, int(len(pts) * a_jc))
        d.line([m(*pt) for pt in pts[:n_s]], fill=(*MINT, 245), width=3 * s, joint="curve")

        # Step 4: Project p_hat = 0.15 horizontally -> curve -> drop down to d_hat = 0.167
        if a_inv > 0.02:
            px = to_x(d_hat)
            py = to_y(p_hat)
            draw_dashed_line(d, m(jx0, py), m(px, py), (*CORAL, int(210 * a_inv)), width=2 * s, dash=5 * s, gap=4 * s)
            draw_dashed_line(d, m(px, py), m(px, jy1), (*MINT, int(230 * a_inv)), width=2 * s, dash=5 * s, gap=4 * s)
            cx, cy = m(px, py)
            d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*GOLD, int(255 * a_inv)))

    aa_overlay(draw, (jx0 - 10, jy0 - 10, jx1 + 10, jy1 + 10), _paint_jc)
    label(draw, (376, 360), "饱和极限 p → 3/4", 14, MUTED)
    if step >= 4:
        a4_lbl = progress(elapsed, 0.55) if step == 4 else 1.0
        label(draw, (176, 480), "0.150 → 0.167 (+0.017)", 14, color(VIOLET, a4_lbl))

    if step >= 3:
        formula(draw, (620, 326), r"p(d) = \frac{3}{4}\left(1 - e^{-\frac{4}{3}d}\right)", 23, MINT if step == 3 else MUTED)
    if step >= 4:
        a4 = progress(elapsed, 0.55) if step == 4 else 1.0
        formula(
            draw,
            (620, 386),
            r"\hat{d} = -\frac{3}{4}\ln\left(1 - \frac{4}{3}\hat{p}\right) = -\frac{3}{4}\ln 0.8 \approx 0.167",
            22,
            color(GOLD, a4),
        )
        label(draw, (620, 424), "多出 +0.017 替换/位点 = 被多次替换盖住的演化时间", 16, color(VIOLET, a4))

    # Step 5: Unrooted Phylogenetic Tree & Felsenstein Pruning Algorithm (x = 620..1080, y = 456..580)
    if step >= 5:
        a5 = progress(elapsed, 0.70)
        label(draw, (620, 456), "10 物种无根二叉树：(2×10 − 5)!! = 2,027,025 种拓扑", 17, color(WHITE, a5), "sans_bold")
        label(draw, (620, 484), "Felsenstein (1981) 剪枝算法：逐位点算最大对数似然", 16, color(MINT, a5))
        label(draw, (620, 510), "现代主力软件：RAxML · IQ-TREE 仍以此为核心引擎", 15, color(MUTED, a5))

        # Strict 10-taxon unrooted binary tree: 10 gold leaves, 8 mint internal nodes (every internal node degree = 3)
        def _paint_tree(d, m, s):
            # 8 internal nodes (v0..v7), each strictly degree 3:
            # Spine: v1--v2--v3--v4--v5--v6, plus left cherry hub v0--v1 and right cherry hub v7--v6
            # Wait: verify degrees!
            # v0: (v1, L0, L1) -> deg 3
            # v1: (v0, v2, L2) -> deg 3
            # v2: (v1, v3, L3) -> deg 3
            # v3: (v2, v4, L4) -> deg 3
            # v4: (v3, v5, L5) -> deg 3
            # v5: (v4, v6, L6) -> deg 3
            # v6: (v5, v7, L7) -> deg 3
            # v7: (v6, L8, L9) -> deg 3
            # Total: 8 internal nodes (all deg 3), 10 leaves (all deg 1), 17 edges!
            internals = [
                (676, 572),  # v0
                (716, 572),  # v1
                (760, 572),  # v2
                (804, 572),  # v3
                (848, 572),  # v4
                (892, 572),  # v5
                (936, 572),  # v6
                (976, 572),  # v7
            ]
            leaf_edges = [
                (0, (636, 546)),  # L0
                (0, (636, 598)),  # L1
                (1, (704, 542)),  # L2
                (2, (760, 602)),  # L3
                (3, (804, 542)),  # L4
                (4, (848, 602)),  # L5
                (5, (892, 542)),  # L6
                (6, (948, 602)),  # L7
                (7, (1016, 546)), # L8
                (7, (1016, 598)), # L9
            ]
            for i in range(len(internals) - 1):
                d.line((*m(*internals[i]), *m(*internals[i + 1])), fill=(*MINT, int(235 * a5)), width=3 * s)
            for idx_v, leaf_pt in leaf_edges:
                d.line((*m(*internals[idx_v]), *m(*leaf_pt)), fill=(*BLUE, int(215 * a5)), width=2 * s)
                cx, cy = m(*leaf_pt)
                d.ellipse((cx - 4 * s, cy - 4 * s, cx + 4 * s, cy + 4 * s), fill=(*GOLD, int(245 * a5)))
            for cn in internals:
                cx, cy = m(*cn)
                d.ellipse((cx - 3.5 * s, cy - 3.5 * s, cx + 3.5 * s, cy + 3.5 * s), fill=(*MINT, int(255 * a5)))

        aa_overlay(draw, (626, 532, 1028, 614), _paint_tree)


# ---------------------------------------------------------------------------
# Scene 9: tumor_vaf (Tumor Sequencing VAF -> Purity & Likelihood Sharpness)
# ---------------------------------------------------------------------------


def draw_tumor_vaf(draw, step, elapsed, t):
    heading(draw, "肿瘤测序：峰有多尖，估计就有多准")
    subheading(draw, "二倍体杂合克隆突变位点 · 深度 200× 与 2000× 的似然曲率对比", "n = 200, k = 46 为示意数据")

    # Left side: Sequencing Read Pileup + VAF -> Purity Formulas (x = 92..540)
    p_x0, p_y0, p_x1, p_y1 = 92, 224, 520, 412
    reads = _tumor_pileup_reads()
    label(draw, (92, 200), "突变位点测序读段堆叠（46 / 200 携带突变）", 17, WHITE, "sans_bold")
    a_reads = progress(elapsed, 0.70) if step == 0 else 1.0

    def _paint_pileup(d, m, s):
        locus_x = p_x0 + 0.50 * (p_x1 - p_x0)
        draw_dashed_line(d, m(locus_x, p_y0), m(locus_x, p_y1), (*GOLD, 165), width=2 * s, dash=5 * s, gap=4 * s)
        n_vis = max(1, int(len(reads) * a_reads))
        row_h = (p_y1 - p_y0) / len(reads)
        for idx, (lf, rf, is_mut) in enumerate(reads[:n_vis]):
            ry = p_y0 + idx * row_h + row_h * 0.5
            x_a = p_x0 + lf * (p_x1 - p_x0)
            x_b = p_x0 + rf * (p_x1 - p_x0)
            col_r = CORAL if is_mut else BLUE
            d.line((*m(x_a, ry), *m(x_b, ry)), fill=(*col_r, 175 if is_mut else 115), width=max(2, int(2.2 * s)))
            if is_mut:
                cx, cy = m(locus_x, ry)
                d.ellipse((cx - 3 * s, cy - 3 * s, cx + 3 * s, cy + 3 * s), fill=(*CORAL, 255))

    aa_overlay(draw, (p_x0 - 6, p_y0 - 6, p_x1 + 6, p_y1 + 6), _paint_pileup)
    label(draw, (p_x0, 420), "蓝条：正常参考读段 (154)    红点：突变读段 (46)", 15, MUTED)

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        formula(draw, (92, 468), r"\hat{f} = \frac{k}{n} = \frac{46}{200} = 0.23", 25, color(BLUE if step == 1 else MUTED, a1))
    if step >= 2:
        a2 = progress(elapsed, 0.55) if step == 2 else 1.0
        formula(draw, (92, 528), r"f = \frac{\rho}{2}  \Rightarrow  \hat{\rho} = 2\hat{f} = 0.46", 26, color(GOLD, a2))
        label(draw, (92, 572), "二倍体杂合克隆突变最简情形（实际需校正拷贝数）", 15, MUTED)

    # Right side: Normalized Log-Likelihood Curves l(rho) - l(rho_hat) for n=200 vs n=2000
    rbox = (590, 274, 1086, 464)
    rx0, ry0, rx1, ry1 = rbox
    rhos = np.linspace(0.20, 0.76, 260)
    fs = 0.5 * rhos
    f_hat = 0.23

    def _rel_ll(n_val, k_val):
        ll = k_val * np.log(fs) + (n_val - k_val) * np.log(1.0 - fs)
        ll_max = k_val * math.log(f_hat) + (n_val - k_val) * math.log(1.0 - f_hat)
        return ll - ll_max  # <= 0, peak = 0

    ll_200 = _rel_ll(200, 46)
    ll_2000 = _rel_ll(2000, 460)
    y_floor = -10.0  # Show top 10 log-likelihood units (95% LR cutoff is -1.92)

    label(draw, (rx0, 200), "肿瘤纯度 ρ 的相对对数似然曲线", 21, MINT if step >= 5 else WHITE, "sans_bold")
    label(draw, (rx0, 228), "纵轴为相对峰值高度；95% 区间对应峰下 −1.92", 15, MUTED)
    draw_axis(
        draw,
        rbox,
        x_ticks=((0.0, "0.20"), (0.464, "0.46"), (0.821, "0.66"), (1.0, "0.76")),
        y_ticks=((0.0, "-10"), (0.5, "-5"), (0.808, "-1.92"), (1.0, "0")),
    )
    label(draw, ((rx0 + rx1) * 0.5, ry1 + 40), "肿瘤纯度 ρ（癌细胞占比）", 16, MUTED, anchor="mt")

    a_200 = progress(elapsed, 0.70) if step == 3 else (1.0 if step >= 4 else 0.0)
    a_ci = progress(elapsed, 0.65) if step == 4 else (1.0 if step >= 5 else 0.0)
    a_2000 = progress(elapsed, 0.85) if step == 5 else 0.0

    def _paint_ll(d, m, s):
        to_x = lambda rv: rx0 + ((rv - 0.20) / (0.76 - 0.20)) * (rx1 - rx0)
        to_y = lambda lv: ry1 - (ck.clamp((lv - y_floor) / (0.0 - y_floor), 0.0, 1.0)) * (ry1 - ry0)

        # Peak vertical reference rho_hat = 0.46
        px46 = to_x(0.46)
        draw_dashed_line(d, m(px46, ry0), m(px46, ry1), (*GOLD, 140), width=1 * s, dash=6 * s, gap=5 * s)

        # -1.92 cutoff line
        if a_ci > 0.02:
            yc = to_y(-1.92)
            draw_dashed_line(d, m(rx0, yc), m(rx1, yc), (*MUTED, int(165 * a_ci)), width=1 * s, dash=6 * s, gap=5 * s)

        # n = 200 broad coral curve
        if a_200 > 0.02:
            pts_200 = [(to_x(float(rv)), to_y(float(lv))) for rv, lv in zip(rhos, ll_200) if lv >= y_floor - 0.2]
            n_s = max(2, int(len(pts_200) * a_200))
            d.line([m(*pt) for pt in pts_200[:n_s]], fill=(*CORAL, 240 if step < 5 else 135), width=3 * s, joint="curve")

        # Wide 95% CI bracket for n=200: [0.343, 0.577]
        if a_ci > 0.02:
            x_lo, x_hi = to_x(0.3434), to_x(0.5766)
            yb = ry1 - 24
            d.line((*m(x_lo, yb), *m(x_hi, yb)), fill=(*CORAL, int(235 * a_ci)), width=4 * s)
            d.line((*m(x_lo, yb - 7), *m(x_lo, yb + 7)), fill=(*CORAL, int(235 * a_ci)), width=2 * s)
            d.line((*m(x_hi, yb - 7), *m(x_hi, yb + 7)), fill=(*CORAL, int(235 * a_ci)), width=2 * s)

        # n = 2000 sharp mint curve
        if a_2000 > 0.02:
            pts_2000 = [(to_x(float(rv)), to_y(float(lv))) for rv, lv in zip(rhos, ll_2000) if lv >= y_floor - 0.5]
            n_s = max(2, int(len(pts_2000) * a_2000))
            d.line([m(*pt) for pt in pts_2000[:n_s]], fill=(*MINT, 250), width=3 * s, joint="curve")
            # Tight 95% CI bracket for n=2000: [0.423, 0.497]
            x_lo2, x_hi2 = to_x(0.4231), to_x(0.4969)
            yb2 = ry1 - 48
            d.line((*m(x_lo2, yb2), *m(x_hi2, yb2)), fill=(*MINT, int(250 * a_2000)), width=4 * s)
            d.line((*m(x_lo2, yb2 - 7), *m(x_lo2, yb2 + 7)), fill=(*MINT, int(250 * a_2000)), width=2 * s)
            d.line((*m(x_hi2, yb2 - 7), *m(x_hi2, yb2 + 7)), fill=(*MINT, int(250 * a_2000)), width=2 * s)

        if a_200 > 0.5:
            cx, cy = m(px46, ry0)
            d.ellipse((cx - 5 * s, cy - 5 * s, cx + 5 * s, cy + 5 * s), fill=(*GOLD, 255))

    aa_overlay(draw, (rx0 - 10, ry0 - 10, rx1 + 10, ry1 + 10), _paint_ll)

    if step >= 4:
        label(draw, (592, 536), "深度 200×：ρ ∈ [0.34, 0.58]（缓坡 · 宽区间）", 17, CORAL)
    if step >= 5:
        a5 = progress(elapsed, 0.55)
        label(draw, (592, 566), "深度 2000×：ρ ∈ [0.42, 0.50]（尖峰 · 高精度）", 17, color(MINT, a5), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: closing (Synthesis -> S2E02 Fisher Info Teaser -> Final Maxim)
# ---------------------------------------------------------------------------


def draw_closing(draw, step, elapsed, t):
    if step <= 1:
        heading(draw, "同一把尺，跨越百年")
        subheading(draw, "从 1912 年剑桥的六页短文，到今天的 AI 与生命科学")

        pillars = [
            ("1912–1922", "费雪似然", "哪个参数最不意外", GOLD),
            ("信息论桥梁", "KL 与交叉熵", "最小化分布信息距离", BLUE),
            ("大语言模型", "下一词预测", "NLL 与规模定律", CORAL),
            ("生命科学", "DNA 与肿瘤", "进化树与纯度估计", MINT),
        ]
        n_vis = 2 if step == 0 else 4
        for idx, (tag, title, sub, tone) in enumerate(pillars[:n_vis]):
            a = progress(elapsed, 0.55) if (step == 0 or idx >= 2) else 1.0
            cx = 212 + idx * 284
            # Clean frameless accent bar + typographic column
            draw.line((cx - 95, 290, cx + 95, 290), fill=color(tone, a), width=3)
            label(draw, (cx, 266), tag, 17, color(tone, a), "sans_bold", anchor="ms")
            label(draw, (cx, 336), title, 28, color(WHITE, a), "serif_heavy", anchor="mm")
            label(draw, (cx, 382), sub, 18, color(MUTED, a), "sans", anchor="mm")

        if step == 1:
            a1 = progress(elapsed, 0.65)
            formula(
                draw,
                (640, 488),
                r"\max_{\theta}\sum_{i=1}^{n}\log p_{\theta}(x_{i})  \Leftrightarrow  \min_{\theta}\text{KL}(p^{*}\,∥\,p_{\theta})  \Leftrightarrow  \min_{\theta} H(p^{*}, p_{\theta})",
                26,
                color(MINT, a1),
                anchor="mm",
            )

    elif step == 2:
        # S2E02 Teaser: Curvature of Log-Likelihood -> Fisher Information & Cramer-Rao Lower Bound
        a2 = progress(elapsed, 0.70)
        label(draw, (640, 210), "下集预告 · S2E02", 22, color(GOLD, a2), "sans_bold", anchor="mm")
        label(draw, (640, 268), "Fisher 信息与 Cramér-Rao 下界", 40, color(WHITE, a2), "serif_heavy", anchor="mm")
        label(draw, (640, 320), "似然曲线的峰有多尖，决定了估计精度的天花板", 22, color(MUTED, a2), anchor="mm")

        # Minimalist curvature comparison icon (broad vs sharp parabola)
        xs = np.linspace(-1.0, 1.0, 120)

        def _paint_curv(d, m, s):
            cx, cy = 640, 428
            pts_flat = [(cx + float(x) * 190, cy + 52 * float(x) ** 2 - 46) for x in xs]
            pts_sharp = [(cx + float(x) * 90, cy + 105 * float(x) ** 2 - 46) for x in xs]
            d.line([m(*pt) for pt in pts_flat], fill=(*CORAL, int(190 * a2)), width=3 * s, joint="curve")
            d.line([m(*pt) for pt in pts_sharp], fill=(*MINT, int(245 * a2)), width=3 * s, joint="curve")
            px, py = m(cx, cy - 46)
            d.ellipse((px - 5 * s, py - 5 * s, px + 5 * s, py + 5 * s), fill=(*GOLD, int(255 * a2)))

        aa_overlay(draw, (420, 368, 860, 510), _paint_curv)
        formula(
            draw,
            (640, 554),
            r"\text{Var}(\hat{\theta}) \ge \frac{1}{n I(\theta)}",
            30,
            color(MINT, a2),
            anchor="mm",
        )

    else:
        # Step 3: Pure-black full-screen minimalist closing maxim
        a3 = progress(elapsed, 0.85)
        label(draw, (640, 286), "概率问：参数已知，数据会长什么样。", 34, color(BLUE, a3), "serif_heavy", anchor="mm")
        draw.line((320, 356, 960, 356), fill=color(FAINT, a3), width=1)
        label(draw, (640, 422), "似然问：数据已见，参数是什么。", 36, color(GOLD, a3), "serif_heavy", anchor="mm")
        label(draw, (640, 520), "钟形之外 · 第二季第一集 · 最大似然估计", 19, color(MUTED, a3), "sans", anchor="mm")
