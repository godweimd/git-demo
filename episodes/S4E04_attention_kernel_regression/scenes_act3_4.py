"""Act III & Act IV scene drawers for S4E04:
Attention's Statistical Truth — 1964 Nadaraya-Watson Kernel Regression Reborn.

Scenes:
  7.  attention_learnable_kernel — Learnable W_Q/W_K/W_V asymmetric semantic kernel + Multi-Head parallel kernels
  8.  kernel_trick_linear_attn   — Matrix associativity (phi(Q) phi(K)^T) V vs phi(Q)(phi(K)^T V) + 301x FLOPs curve
  9.  single_cell_gene_sentence  — Cell-as-sentence tokenization + Geneformer (Nature 2023) & scFoundation (Nat Meth 2024)
  10. grn_attention_perturbation — 12-gene cardiomyocyte GRN: Pearson (0.860) vs Attention (0.985) + in-silico rescue rank
  11. takeaway                   — 4-pillar synthesis blueprint + S4E05 preview
  12. outro                      — Pure-black closing stage with glowing kernel-attention emblem & aphorism
"""

import math
from PIL import Image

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
    colormap_attn,
    colormap_corr,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_kernel_emblem_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: Learnable Asymmetric Kernels (W_Q, W_K, W_V) & Multi-Head Attention
# ---------------------------------------------------------------------------
def draw_attention_learnable_kernel(draw, step, elapsed, t):
    heading(draw, "从固定核到可学习多头投影", size=44)
    subheading(draw, "同源方程的两大跃迁：可训练非对称核空间 + 并行多头核平滑", "Transformer 的真正威力")
    p = progress(elapsed, 0.55)

    # Left panel: Fixed Euclidean kernel vs Learned asymmetric (W_Q, W_K, W_V) projection
    lx0 = 92
    label(draw, (lx0, 224), "升级一：可学习的非对称语义核", 21, GOLD, "serif_heavy")

    if step == 0:
        label(draw, (lx0, 266), "1964 核回归：原始坐标的刚性距离", 18, MUTED, "sans_bold")
        formula(draw, (lx0, 322), r"K_h(x, x_i) = \exp\left(-\frac{||x - x_i||^2}{2h^2}\right)", 22, VIOLET)
        label(draw, (lx0, 386), "局限：高维语义并非欧氏直线远近，", 18, WHITE, "sans")
        label(draw, (lx0, 416), "且距离对称，无法刻画因果与指代方向。", 18, MUTED, "sans")
    else:
        formula(draw, (lx0, 286), r"Q = X W_Q,\quad K = X W_K,\quad V = X W_V", 21, WHITE)
        formula(draw, (lx0, 344), r"K_{\theta}(x_i, x_j) \;=\; \exp\left(\frac{(x_i W_Q)(x_j W_K)^T}{\sqrt{d_k}}\right)", 21, BLUE)

        # Asymmetric directed arc visualization for Chinese sentence: "黑猫 追上 老鼠 ， 它 很 得意"
        tokens = ["黑猫", "追上", "老鼠", "，", "它", "很", "得意"]
        txs = [118, 192, 266, 326, 386, 456, 536]
        ty_tok = 496

        def _paint_asym(d, m, s):
            # Directed strong arc: "它" (idx 4) -> "黑猫" (idx 0)
            p_src = (txs[4], ty_tok - 16)
            p_tgt = (txs[0], ty_tok - 16)
            arc_main = []
            prog_arc = p if step == 2 else 1.0
            n_pts = max(2, int(36 * prog_arc))
            for i in range(n_pts + 1):
                u = i / 36.0
                ax = p_src[0] + (p_tgt[0] - p_src[0]) * u
                ay = p_src[1] - math.sin(math.pi * u) * 68.0
                arc_main.append(m(ax, ay))
            draw_glow_polyline_hi(d, arc_main, MINT, s, width=3.0, alpha=240, glow=True)
            if prog_arc > 0.85:
                draw_arrow_hi(d, m(p_tgt[0] + 18, p_tgt[1] - 18), m(p_tgt[0] + 2, p_tgt[1] - 2), (*MINT, 245), width=max(2, int(2.4 * s)), head_len=9 * s)

            # Secondary weaker arc: "它" -> "老鼠" (idx 2)
            p_mid = (txs[2], ty_tok - 16)
            arc_sub = []
            for i in range(n_pts + 1):
                u = i / 36.0
                ax = p_src[0] + (p_mid[0] - p_src[0]) * u
                ay = p_src[1] - math.sin(math.pi * u) * 34.0
                arc_sub.append(m(ax, ay))
            d.line(arc_sub, fill=(*GOLD, 125), width=max(1, int(1.6 * s)), joint="curve")

            # Reverse weak dashed line indicating asymmetry (K(cat, it) != K(it, cat))
            if step >= 2:
                draw_dashed_line(d, m(txs[0], ty_tok + 24), m(txs[4], ty_tok + 24), (*CORAL, 165), width=max(1, int(1.5 * s)), dash=6 * s, gap=5 * s)

            # Token underline bars
            for idx_t, tx in enumerate(txs):
                col_b = MINT if idx_t in (0, 4) else FAINT
                d.line((*m(tx - 20, ty_tok + 16), *m(tx + 20, ty_tok + 16)), fill=(*col_b, 220), width=max(2, int(2.2 * s)))

        aa_overlay(draw, (86, 396, 586, 560), _paint_asym)
        for idx_t, (tok, tx) in enumerate(zip(tokens, txs)):
            col_tx = MINT if idx_t in (0, 4) else (GOLD if idx_t == 2 else WHITE)
            label(draw, (tx, ty_tok), tok, 20, col_tx, "sans_bold", anchor="mm")
        label(draw, (318, 404), "高权重指代：K(它, 黑猫) = 0.78", 15, MINT, "sans_bold", anchor="mm")
        if step >= 2:
            label(draw, (252, 540), "非对称：W_Q ≠ W_K ⇒ K(黑猫, 它) ≠ K(它, 黑猫)", 15, CORAL, "sans_bold", anchor="mm")

    # Right panel: Multi-Head Attention = Parallel Kernel Smoothers (step >= 3 spotlight, faded earlier)
    rx0 = 648
    draw.line((620, 226, 620, 580), fill=FAINT, width=1)
    mh_a = 1.0 if step >= 3 else 0.28
    label(draw, (rx0, 224), "升级二：多头注意力 = 并行多核回归", 21, color(BLUE, mh_a), "serif_heavy")
    formula(draw, (rx0, 282), r"\text{MultiHead} = \text{Concat}(\text{head}_1,\dots,\text{head}_H) W_O", 19, color(WHITE, mh_a))

    heads = [
        ("Head 1 · 窄带宽局部核", "紧盯相邻词组与短语搭配", BLUE, [0.12, 0.78, 0.08, 0.02]),
        ("Head 2 · 跨距指代核", "跨越长句追踪代词与主语", MINT, [0.74, 0.06, 0.14, 0.06]),
        ("Head 3 · 语义因果核", "捕捉深层逻辑与动作客体", GOLD, [0.18, 0.22, 0.52, 0.08]),
    ]

    def _paint_heads(d, m, s):
        for hi, (h_name, h_desc, h_col, ws) in enumerate(heads):
            yh = 342 + hi * 76
            # Subtle horizontal track
            d.line((*m(rx0, yh + 44), *m(rx0 + 428, yh + 44)), fill=(*FAINT, int(145 * mh_a)), width=max(1, int(1.2 * s)))
            # Mini glowing weight bars on right of each head row
            bx = rx0 + 266
            for wi_i, wv in enumerate(ws):
                bh = max(3.0, wv * 44.0 * (p if step == 3 else 1.0))
                d.rectangle((*m(bx + wi_i * 38, yh + 42 - bh), *m(bx + wi_i * 38 + 24, yh + 42)), fill=(*h_col, int(230 * mh_a)))

    aa_overlay(draw, (rx0 - 8, 326, 1110, 578), _paint_heads)
    for hi, (h_name, h_desc, h_col, _) in enumerate(heads):
        yh = 342 + hi * 76
        label(draw, (rx0, yh), h_name, 17, color(h_col, mh_a), "sans_bold")
        label(draw, (rx0, yh + 22), h_desc, 15, color(MUTED, mh_a), "sans")


# ---------------------------------------------------------------------------
# Scene 8: Kernel Trick & Linear Attention — Breaking the O(N^2) Wall
# ---------------------------------------------------------------------------
def draw_kernel_trick_linear_attn(draw, step, elapsed, t):
    heading(draw, "核技巧突围：突破 N² 复杂度", size=44)
    subheading(draw, "把核函数拆成特征映射内积，一次乘法结合律改写计算命运", "Katharopoulos et al. (ICML 2020)")
    p = progress(elapsed, 0.55)
    la = sim_data()["linear_attn"]
    rows = la["rows"]

    # Left panel: Matrix multiplication associativity visual block diagram
    lx0 = 92
    # Top block: Standard O(N^2 d) Bottleneck
    label(draw, (lx0, 224), "标准 Softmax 注意力：先算 N×N 矩阵", 19, CORAL, "sans_bold")
    formula(draw, (lx0, 266), r"(Q K^T)\,V \quad \Rightarrow \quad O(N^2 d)", 22, WHITE)

    def _paint_mats(d, m, s):
        # Standard big N x N red matrix wall
        y_m1 = 304
        # Q (tall thin)
        d.rectangle((*m(104, y_m1), *m(134, y_m1 + 78)), outline=(*BLUE, 210), fill=(*BLUE, 45), width=max(1, int(1.8 * s)))
        # K^T (wide thin)
        d.rectangle((*m(148, y_m1), *m(226, y_m1 + 26)), outline=(*GOLD, 210), fill=(*GOLD, 45), width=max(1, int(1.8 * s)))
        # Arrow -> N x N coral block
        draw_arrow_hi(d, m(238, y_m1 + 38), m(276, y_m1 + 38), (*CORAL, 230), width=max(2, int(2.2 * s)), head_len=9 * s)
        d.rectangle((*m(286, y_m1), *m(366, y_m1 + 78)), outline=(*CORAL, 240), fill=(*CORAL, 65), width=max(2, int(2.4 * s)))
        # V (tall thin)
        d.rectangle((*m(380, y_m1), *m(410, y_m1 + 78)), outline=(*MINT, 210), fill=(*MINT, 45), width=max(1, int(1.8 * s)))

        # Step >= 2: Linear Kernel Attention via Associativity
        if step >= 2:
            y_m2 = 492
            a2 = int(245 * p)
            # phi(Q) tall thin
            d.rectangle((*m(104, y_m2), *m(134, y_m2 + 78)), outline=(*BLUE, a2), fill=(*BLUE, int(45 * p)), width=max(1, int(1.8 * s)))
            # Bracketed (phi(K)^T V) -> tiny d x d glowing mint/violet square!
            d.rectangle((*m(152, y_m2 + 24), *m(230, y_m2 + 50)), outline=(*GOLD, a2), fill=(*GOLD, int(45 * p)), width=max(1, int(1.8 * s)))
            d.rectangle((*m(240, y_m2), *m(270, y_m2 + 78)), outline=(*MINT, a2), fill=(*MINT, int(45 * p)), width=max(1, int(1.8 * s)))
            draw_arrow_hi(d, m(282, y_m2 + 38), m(322, y_m2 + 38), (*MINT, a2), width=max(2, int(2.2 * s)), head_len=9 * s)
            # Tiny d x d summary matrix!
            d.rectangle((*m(334, y_m2 + 20), *m(370, y_m2 + 56)), outline=(*MINT, a2), fill=(*MINT, int(90 * p)), width=max(2, int(2.4 * s)))

    aa_overlay(draw, (92, 296, 430, 580), _paint_mats)
    label(draw, (326, 332), "N × N", 15, CORAL, "math_bold", anchor="mm")
    label(draw, (326, 354), "内存墙", 14, CORAL, "sans_bold", anchor="mm")
    label(draw, (426, 326), "序列翻倍", 16, CORAL, "sans_bold")
    label(draw, (426, 350), "算力暴涨 4×", 16, CORAL, "sans_bold")

    # Middle step 1: Kernel feature map factorization
    if step >= 1:
        draw.line((lx0, 398, 560, 398), fill=FAINT, width=1)
        label(draw, (lx0, 408), "核特征映射分解（Kernel Trick）：", 17, VIOLET, "sans_bold")
        formula(draw, (lx0, 446), r"K(q_i, k_j) \;\approx\; \phi(q_i)^T \phi(k_j)", 22, WHITE)

    if step >= 2:
        label(draw, (352, 530), "d×d", 15, WHITE, "math_bold", anchor="mm")
        label(draw, (388, 514), "先算 φ(K)^T V 缩成 d×d", 16, MINT, "sans_bold")
        formula(draw, (388, 550), r"\phi(Q)(\phi(K)^T V) \;\Rightarrow\; O(N d^2)", 18, MINT)

    # Right panel: Log-log FLOPs curve (N = 64 -> 32768, d = 64; kept strictly clear of sigma mascot)
    box_r = (646, 240, 1072, 480)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.0, "64"), (0.333, "512"), (0.667, "4K"), (0.916, "19.3K")],
        y_ticks=[(0.08, "1M"), (0.38, "100M"), (0.68, "10G"), (0.96, "100G")],
        x_label="序列长度 N（d = 64）",
        y_label="计算量（FLOPs，对数）",
    )

    log_n0, log_n1 = math.log10(64.0), math.log10(32768.0)
    log_f0, log_f1 = math.log10(0.4), math.log10(150000.0)  # in MFLOPs

    def to_px_la(nv, mf):
        u = (math.log10(nv) - log_n0) / (log_n1 - log_n0)
        v = (math.log10(max(0.4, mf)) - log_f0) / (log_f1 - log_f0)
        return rx0 + u * (rx1 - rx0), ry1 - v * (ry1 - ry0)

    def _paint_la(d, m, s):
        n_show = len(rows) if step >= 1 else max(2, int(len(rows) * p))
        pts_q = [m(*to_px_la(rows[i]["N"], rows[i]["quad_mflops"])) for i in range(n_show)]
        draw_glow_polyline_hi(d, pts_q, CORAL, s, width=2.8, alpha=240, glow=True)

        if step >= 2:
            n_lin = max(2, int(len(rows) * p))
            pts_l = [m(*to_px_la(rows[i]["N"], rows[i]["lin_mflops"])) for i in range(n_lin)]
            draw_glow_polyline_hi(d, pts_l, BLUE, s, width=2.8, alpha=245, glow=True)

            # Vertical marker at N = 19,264 (human transcriptome length!)
            row_gene = [r for r in rows if r["N"] == 19264][0]
            pq = to_px_la(19264, row_gene["quad_mflops"])
            pl = to_px_la(19264, row_gene["lin_mflops"])
            draw_dashed_line(d, m(*pq), m(*pl), (*GOLD, int(225 * p)), width=max(2, int(2.0 * s)), dash=6 * s, gap=4 * s)
            d.ellipse((*m(pq[0] - 5, pq[1] - 5), *m(pq[0] + 5, pq[1] + 5)), fill=(*CORAL, 245))
            d.ellipse((*m(pl[0] - 5, pl[1] - 5), *m(pl[0] + 5, pl[1] + 5)), fill=(*BLUE, 245))

    aa_overlay(draw, (636, 232, 1084, 492), _paint_la)
    label(draw, (676, 260), "标准 O(N²d)：随长度二次飙升", 15, CORAL, "sans_bold")
    if step >= 2:
        label(draw, (740, 444), "线性核 O(Nd²)：线性贴地飞行", 15, BLUE, "sans_bold")
        label(draw, (1016, 338), "N = 19,264 基因", 15, GOLD, "sans_bold", anchor="rm")
        label(draw, (1016, 362), "计算量直降 301×", 16, GOLD, "sans_bold", anchor="rm")


# ---------------------------------------------------------------------------
# Scene 9: Single-Cell as a Sentence — Geneformer & scFoundation
# ---------------------------------------------------------------------------
def draw_single_cell_gene_sentence(draw, step, elapsed, t):
    heading(draw, "细胞即句子：Geneformer 与 scFoundation", size=44)
    subheading(draw, "把每个单细胞的近两万个基因化作词元，用自注意力破译生命调控语言", "Nature (2023) · Nature Methods (2024)")
    p = progress(elapsed, 0.55)

    # Top pipeline: Single cell -> Gene tokens -> Multi-head Attention -> GRN
    def _paint_pipe(d, m, s):
        # Cell circle on left with glowing nucleus
        cx, cy = 158, 302
        d.ellipse((*m(cx - 46, cy - 46), *m(cx + 46, cy + 46)), outline=(*MINT, 220), fill=(*MINT, 28), width=max(2, int(2.2 * s)))
        d.ellipse((*m(cx - 18, cy - 18), *m(cx + 18, cy + 18)), outline=(*BLUE, 230), fill=(*BLUE, 55), width=max(1, int(1.6 * s)))
        draw_arrow_hi(d, m(214, cy), m(264, cy), (*MUTED, 210), width=max(2, int(2.0 * s)), head_len=9 * s)

        # Ranked gene sentence tokens
        gtoks = [("GATA4", GOLD, 0.96), ("NKX2-5", GOLD, 0.84), ("MYH6", BLUE, 0.72), ("TNNT2", BLUE, 0.61), ("ATP2A2", MINT, 0.45)]
        gx0 = 282
        for i, (_, gcol, expr_v) in enumerate(gtoks):
            x = gx0 + i * 108
            # Subtle expression height bar under token
            bh = expr_v * 28.0
            d.rectangle((*m(x, cy + 16), *m(x + 86, cy + 16 + bh)), fill=(*gcol, 65), outline=(*gcol, 175), width=max(1, int(1.4 * s)))
            # Attention arcs from downstream targets back to upstream TFs (step >= 1)
            if step >= 1 and i >= 2:
                tgt_x = gx0 + (0 if i != 4 else 1) * 108 + 43
                src_x = x + 43
                arc = []
                for k in range(21):
                    u = k / 20.0
                    ax = src_x + (tgt_x - src_x) * u
                    ay = cy - 18 - math.sin(math.pi * u) * (24.0 + i * 7.0)
                    arc.append(m(ax, ay))
                draw_glow_polyline_hi(d, arc, VIOLET if i == 2 else MINT, s, width=2.0, alpha=int(215 * (p if step == 1 else 1.0)), glow=False)

        draw_arrow_hi(d, m(830, cy), m(882, cy), (*MUTED, 210), width=max(2, int(2.0 * s)), head_len=9 * s)

        # Mini GRN star on far right (step >= 1)
        if step >= 1:
            nodes = [(956, 266, GOLD), (1052, 266, GOLD), (924, 336, BLUE), (1004, 344, BLUE), (1084, 336, MINT)]
            edges = [(0, 2), (0, 3), (1, 3), (1, 4), (0, 1)]
            for u, v in edges:
                d.line((*m(*nodes[u][:2]), *m(*nodes[v][:2])), fill=(*VIOLET, 195), width=max(2, int(2.0 * s)))
            for nx, ny, ncol in nodes:
                d.ellipse((*m(nx - 9, ny - 9), *m(nx + 9, ny + 9)), fill=(*ncol, 235))

    aa_overlay(draw, (92, 224, 1130, 364), _paint_pipe)
    label(draw, (158, 362), "单个细胞转录组", 16, MINT, "sans_bold", anchor="mt")
    gtoks_names = ["GATA4", "NKX2-5", "MYH6", "TNNT2", "ATP2A2"]
    for i, gn in enumerate(gtoks_names):
        col_g = GOLD if i < 2 else (BLUE if i < 4 else MINT)
        label(draw, (282 + i * 108 + 43, 300), gn, 16, col_g, "math_bold", anchor="mm")
    label(draw, (546, 362), "按基因表达构建「基因句子」→ 多头自注意力", 16, MUTED, "sans", anchor="mt")
    if step >= 1:
        label(draw, (1004, 362), "上下文基因调控网络", 16, VIOLET, "sans_bold", anchor="mt")

    # Bottom dual columns: Geneformer (2023 Nature) vs scFoundation (2024 Nature Methods)
    draw.line((92, 398, 1126, 398), fill=FAINT, width=1)

    if step >= 2:
        gf_a = p if step == 2 else 1.0
        lx = 96
        draw.line((lx - 8, 418, lx - 8, 578), fill=color(BLUE, gf_a), width=4)
        label(draw, (lx + 6, 414), "Geneformer", 26, color(BLUE, gf_a), "serif_heavy")
        label(draw, (lx + 190, 422), "Theodoris et al. · Nature 2023", 16, color(MUTED, gf_a), "sans")
        label(draw, (lx + 6, 456), "• 预训练规模：约 3,000 万（29.9M）人类单细胞", 17, color(WHITE, gf_a), "sans_bold")
        label(draw, (lx + 6, 488), "• 核心编码：相对表达排名编码（Rank-Value Encoding）", 16, color(MUTED, gf_a), "sans")
        label(draw, (lx + 6, 518), "• 临床落地：无监督习得调控层级，虚拟扰动锁定心肌病靶点", 16, color(MINT, gf_a), "sans_bold")

    if step >= 3:
        sf_a = p if step == 3 else 1.0
        rx = 602
        draw.line((rx - 8, 418, rx - 8, 578), fill=color(GOLD, sf_a), width=4)
        label(draw, (rx + 6, 414), "scFoundation", 26, color(GOLD, sf_a), "serif_heavy")
        label(draw, (rx + 206, 422), "Hao et al. · Nature Methods 2024", 16, color(MUTED, sf_a), "sans")
        label(draw, (rx + 6, 456), "• 预训练规模：超 5,000 万单细胞 · 约 1 亿参数", 17, color(WHITE, sf_a), "sans_bold")
        label(draw, (rx + 6, 488), "• 覆盖维度：19,264 个基因 · 读深感知非对称 Transformer", 16, color(MUTED, sf_a), "sans")
        label(draw, (rx + 6, 518), "• 突破能力：表达增强、药敏预测与跨状态基因扰动响应", 16, color(MINT, sf_a), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: Single-Cell GRN Attention vs Correlation & In-Silico Perturbation
# ---------------------------------------------------------------------------
def draw_grn_attention_perturbation(draw, step, elapsed, t):
    heading(draw, "基因调控网络与虚拟敲除实测", size=44)
    subheading(draw, "600 模拟心肌细胞 × 12 核心基因：戳破间接共表达假象，锁定主控靶点", "教学仿真 · 种子 20264406")
    p = progress(elapsed, 0.55)
    gr = sim_data()["grn_single_cell"]
    genes = gr["genes"]
    corr_m = gr["corr_mat"]
    attn_m = gr["attn_mat"]
    rescue = gr["rescue_ranking"]

    # Helper to paste crisp 12x12 heatmap matrix
    def _paste_heatmap(mat, cmap_fn, x0, y0, size_px, highlight_cells=()):
        n = len(mat)
        cell = size_px // n
        real_sz = cell * n
        img = Image.new("RGB", (real_sz, real_sz), INK)
        px_load = img.load()
        vmax = max(max(row) for row in mat) or 1.0
        for r in range(n):
            for c in range(n):
                val = mat[r][c] / vmax
                rgb = cmap_fn(val)
                for dy in range(cell - 1):
                    for dx in range(cell - 1):
                        px_load[c * cell + dx, r * cell + dy] = rgb
        canvas = getattr(draw, "_canvas", None)
        if canvas is not None:
            canvas.paste(img, (x0, y0))
        # Subtle grid border
        draw.rectangle((x0, y0, x0 + real_sz, y0 + real_sz), outline=FAINT, width=1)
        for (hr, hc, hcol) in highlight_cells:
            hx0 = x0 + hc * cell
            hy0 = y0 + hr * cell
            draw.rectangle((hx0, hy0, hx0 + cell - 1, hy0 + cell - 1), outline=hcol, width=2)
        return real_sz

    # Left heatmap: Pearson |r| (AUROC 0.860)
    mx1, my1, msz = 114, 258, 216
    label(draw, (mx1, 224), f"皮尔逊相关 |r|（AUROC = {gr['auroc_corr']:.3f}）", 16, CORAL, "sans_bold")
    hi_corr = [(4, 5, CORAL), (5, 4, CORAL)] if step >= 1 else []
    real_sz = _paste_heatmap(corr_m, colormap_corr, mx1, my1, msz, highlight_cells=hi_corr)
    # Minimal tick labels: TF block (0..3) vs Target block (4..11)
    label(draw, (mx1 - 8, my1 + 36), "主控 TF", 13, GOLD, "sans_bold", anchor="rm")
    label(draw, (mx1 - 8, my1 + 144), "下游靶", 13, BLUE, "sans", anchor="rm")
    label(draw, (mx1 + 36, my1 + real_sz + 14), "TF", 13, GOLD, "sans_bold", anchor="mt")
    label(draw, (mx1 + 144, my1 + real_sz + 14), "下游靶基因", 13, BLUE, "sans", anchor="mt")

    if step >= 1:
        label(draw, (mx1, my1 + real_sz + 40), f"假阳性连带：MYH6–TNNT2 = {gr['spurious_corr_myh6_tnnt2']:.3f}", 15, CORAL, "sans_bold")
        label(draw, (mx1, my1 + real_sz + 62), "下游靶互相高亮，糊成一片", 14, MUTED, "sans")

    # Middle heatmap: Contextual Self-Attention (AUROC 0.985)
    mx2 = 398
    if step >= 2:
        label(draw, (mx2, 224), f"上下文自注意力（AUROC = {gr['auroc_attn']:.3f}）", 16, MINT, "sans_bold")
        hi_attn = [(4, 0, GOLD), (4, 5, MINT)]
        _paste_heatmap(attn_m, colormap_attn, mx2, my1, msz, highlight_cells=hi_attn)
        label(draw, (mx2 + 36, my1 + real_sz + 14), "主控 TF 列点亮", 13, GOLD, "sans_bold", anchor="mt")
        label(draw, (mx2, my1 + real_sz + 40), f"锁定主控：MYH6←GATA4 = {gr['attn_myh6_gata4']:.3f}", 15, GOLD, "sans_bold")
        label(draw, (mx2, my1 + real_sz + 62), f"压制假相关：MYH6–TNNT2 = {gr['attn_myh6_tnnt2']:.3f}", 14, MINT, "sans_bold")
    else:
        label(draw, (mx2, 224), "上下文自注意力矩阵（待对比）", 16, MUTED, "sans")
        draw.rectangle((mx2, my1, mx2 + real_sz, my1 + real_sz), outline=FAINT, width=1)
        label(draw, (mx2 + real_sz // 2, my1 + real_sz // 2), "即将揭晓", 18, MUTED, "sans", anchor="mm")

    # Right panel: In-silico perturbation rescue score horizontal bar chart (step >= 3)
    rx0 = 698
    draw.line((666, 226, 666, 578), fill=FAINT, width=1)
    r_a = 1.0 if step >= 3 else 0.22
    label(draw, (rx0, 224), "虚拟扰动（In-Silico）逆转排行", 19, color(GOLD, r_a), "serif_heavy")
    label(draw, (rx0, 252), "病变态 → 健康态表型位移得分", 15, color(MUTED, r_a), "sans")

    top_items = rescue[:6] + [rescue[-1]]  # Top 6 + bottom control CPT1B (7 crisp bars, stops well above sigma mascot)
    bar_x0 = rx0 + 94
    bar_max_w = 196.0

    def _paint_rescue(d, m, s):
        for i, item in enumerate(top_items):
            yb = 290 + i * 38
            frac = item["rescue_score"] / 0.70
            bw = max(6.0, frac * bar_max_w * (p if step == 3 else 1.0))
            col_bar = GOLD if item["role"] == "TF" else BLUE
            d.rectangle((*m(bar_x0, yb), *m(bar_x0 + bw, yb + 20)), fill=(*col_bar, int(230 * r_a)))

    aa_overlay(draw, (bar_x0 - 4, 282, 1086, 566), _paint_rescue)
    for i, item in enumerate(top_items):
        yb = 290 + i * 38
        col_tx = GOLD if item["role"] == "TF" else MUTED
        label(draw, (bar_x0 - 10, yb + 10), item["gene"], 15, color(col_tx, r_a), "math_bold", anchor="rm")
        tag_r = f"{item['rescue_score']:.3f} ({item['role']})"
        lx_val = bar_x0 + max(6.0, (item["rescue_score"] / 0.70) * bar_max_w) + 10
        label(draw, (lx_val, yb + 10), tag_r, 13, color(WHITE if item["role"] == "TF" else MUTED, r_a), "sans_bold", anchor="lm")

    if step >= 3:
        label(draw, (rx0, 566), "前四名清一色锁定四大心肌主控转录因子！", 16, MINT, "sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: Four-Pillar Blueprint Takeaway + S4E05 Preview
# ---------------------------------------------------------------------------
def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图：跨世纪的平滑哲学", size=44)
    subheading(draw, "从 1964 非参数核回归到现代大模型与生命科学基础模型", "S4E04 核心脉络")
    p = progress(elapsed, 0.55)

    pillars = [
        ("01 · 1964 起源", "核回归即期望", "高斯核展开与约消\n精确等价 Softmax", GOLD),
        ("02 · √d 缩放", "统计救活梯度", "独立项方差 = d\n防独热坍缩与梯度死机", CORAL),
        ("03 · 大模型跃迁", "可学多头与线性核", "非对称语义投影\n结合律破 O(N²) 绝壁", BLUE),
        ("04 · 生命科学", "细胞即基因句子", "Geneformer & scFoundation\n精准锁定主控转录因子", MINT),
    ]
    xs = [96, 360, 624, 888]
    col_w = 236

    def _paint_pillars(d, m, s):
        for i, (_, _, _, col_p) in enumerate(pillars):
            x = xs[i]
            bar_w = col_w * min(1.0, max(0.0, p * 1.4 - i * 0.12))
            d.line((*m(x, 248), *m(x + bar_w, 248)), fill=(*col_p, 235), width=max(3, int(3.2 * s)))
            if i < 3:
                draw_arrow_hi(d, m(x + col_w - 4, 306), m(xs[i + 1] - 10, 306), (*FAINT, 195), width=max(2, int(2.0 * s)), head_len=8 * s)

    aa_overlay(draw, (84, 236, 1140, 336), _paint_pillars)
    for i, (tag, title_p, desc_p, col_p) in enumerate(pillars):
        x = xs[i]
        label(draw, (x, 260), tag, 16, col_p, "sans_bold")
        label(draw, (x, 294), title_p, 22, WHITE, "serif_heavy")
        for li, line in enumerate(desc_p.split("\n")):
            label(draw, (x, 338 + li * 28), line, 16, MUTED, "sans")

    # Core signature equation centered above preview
    draw.line((96, 424, 1080, 424), fill=FAINT, width=1)
    formula(draw, (588, 472), r"\hat{m}(x) = \sum_{i=1}^n w_i(x)\,y_i \quad\Leftrightarrow\quad \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V", 21, WHITE, anchor="mm")

    # Next episode teaser (step >= 1)
    if step >= 1:
        a_n = p
        label(draw, (96, 534), "下集预告 · S4E05", 17, color(VIOLET, a_n), "sans_bold")
        label(draw, (242, 532), "《对比学习与互信息：让图像、文字和蛋白说同一种语言》", 19, color(GOLD, a_n), "serif_heavy")
        label(draw, (242, 566), "从 InfoNCE 互信息下界到 CLIP 与跨模态生物对齐", 16, color(MUTED, a_n), "sans")


# ---------------------------------------------------------------------------
# Scene 12: Minimalist Pure-Black Outro
# ---------------------------------------------------------------------------
def draw_outro(draw, step, elapsed, t):
    p = progress(elapsed, 0.70)

    def _paint_emblem(d, m, s):
        draw_kernel_emblem_hi(d, m, s, 640, 272, rx=164, ry=88, phase=t * 0.75, alpha=p)

    aa_overlay(draw, (440, 146, 840, 360), _paint_emblem)

    label(draw, (640, 412), "“算法迭代半个世纪，", 36, color(WHITE, p), "serif_heavy", anchor="mm")
    label(draw, (640, 466), "不变的是在高维噪声中，寻找最值得信赖的邻居。”", 32, color(GOLD, p), "serif_heavy", anchor="mm")

    if step >= 1:
        a1 = progress(elapsed, 0.55)
        label(draw, (640, 540), "钟形之外  ·  BeyondTheBell", 22, color(BLUE, a1), "sans_bold", anchor="mm")
        label(draw, (640, 574), "S4E04 · Attention 的统计真相：1964 年的核回归重生", 16, color(MUTED, a1), "sans", anchor="mm")
