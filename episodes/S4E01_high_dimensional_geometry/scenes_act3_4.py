"""Act 3 & Act 4 animated scenes for S4E01 (LLM Superposition, scRNA-seq, Takeaway & Outro)."""

import math

import numpy as np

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
    draw_arrow_hi,
    draw_axis,
    draw_axis_rich,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_year_badge,
    formula,
    heading,
    label,
    progress,
    rich_label,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: llm_embedding_superposition — 4096 维 Embedding：塞下人类语义的魔法
# ---------------------------------------------------------------------------


def draw_llm_embedding_superposition(draw, step, elapsed, t):
    heading(draw, "4096 维 Embedding：塞下人类语义的魔法")
    subheading(draw, "几乎正交 × 稀疏激活：大模型叠加假说与余弦向量检索的几何基石", "第三幕 · 大模型映射")

    sp = sim_data()["superposition"]
    pent = sp["pentagon_coords"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.60)

    if step == 0:
        # Left: 4096D semantic hypersphere radiating diverse concept vectors
        cx, cy, R = 304, 392, 134
        concepts = [
            ("医学", -1.25, MINT),
            ("代码", -0.55, BLUE),
            ("量子", 0.15, VIOLET),
            ("诗词", 0.90, GOLD),
            ("蛋白", 1.70, MINT),
            ("法律", 2.45, BLUE),
            ("音乐", -2.55, GOLD),
            ("几何", -1.90, VIOLET),
        ]

        def _paint_sphere(d, m, s):
            d.ellipse((*m(cx - R, cy - R), *m(cx + R, cy + R)), outline=(*VIOLET, int(135 * a0)), width=max(2, int(2.2 * s)))
            d.ellipse((*m(cx - R * 0.62, cy - R), *m(cx + R * 0.62, cy + R)), outline=(*FAINT, int(90 * a0)), width=max(1, int(1.4 * s)))
            d.ellipse((*m(cx - R, cy - R * 0.34), *m(cx + R, cy + R * 0.34)), outline=(*FAINT, int(90 * a0)), width=max(1, int(1.4 * s)))
            for idx, (_, ang, col_rgb) in enumerate(concepts):
                ang_t = ang + 0.06 * math.sin(t * 1.1 + idx)
                px = cx + (R - 14) * math.cos(ang_t)
                py = cy + (R - 14) * math.sin(ang_t)
                draw_arrow_hi(d, m(cx, cy), m(px, py), (*col_rgb, int(230 * a0)), width=max(2, int(2.4 * s)), head_len=10 * s)

        aa_overlay(draw, (120, 232, 488, 552), _paint_sphere)
        for idx, (word, ang, col_rgb) in enumerate(concepts):
            ang_t = ang + 0.06 * math.sin(t * 1.1 + idx)
            tx = cx + (R + 22) * math.cos(ang_t)
            ty = cy + (R + 22) * math.sin(ang_t)
            label(draw, (tx, ty), word, 16, color(col_rgb, a0), role="sans_bold", anchor="mm")

        rx = 562
        label(draw, (rx, 248), "大语言模型的空间账本", 21, color(VIOLET, a0), role="sans_bold")
        draw.line((rx, 282, 1144, 282), fill=FAINT, width=1)
        label(draw, (rx, 308), "隐藏层维度：仅 4,096 维（典型 7B/8B 骨架）", 20, color(BLUE, a0), role="sans_bold")
        label(draw, (rx, 350), "却要同时塞下：", 18, color(MUTED, a0), role="sans")
        label(draw, (rx + 18, 386), "•  100,000+ 词表 Token 嵌入向量", 19, color(WHITE, a0), role="sans")
        label(draw, (rx + 18, 422), "•  数百万种跨语言、跨学科的语义概念", 19, color(WHITE, a0), role="sans")
        label(draw, (rx, 476), "特征远超坐标轴，它们凭什么不彼此撞车？", 21, color(GOLD, a0), role="sans_bold")

    elif step == 1:
        # Left: 2D regular pentagon packing 5 features (cos 72 = 0.309 high crosstalk)
        cx, cy, R = 292, 392, 116

        def _paint_pent(d, m, s):
            d.ellipse((*m(cx - R, cy - R), *m(cx + R, cy + R)), outline=(*FAINT, 190), width=max(1, int(1.6 * s)))
            pts_poly = [m(cx + R * x, cy - R * y) for x, y in pent]
            d.polygon(pts_poly, outline=(*CORAL, int(150 * a1)), width=max(1, int(1.6 * s)))
            for i, (x, y) in enumerate(pent):
                px, py = cx + R * x, cy - R * y
                col_v = GOLD if i == 0 else BLUE
                draw_arrow_hi(d, m(cx, cy), m(px, py), (*col_v, int(240 * a1)), width=max(2, int(2.8 * s)), head_len=11 * s)
            # Angle arc between feature 0 and 1 (72 deg)
            d.arc((*m(cx - 42, cy - 42), *m(cx + 42, cy + 42)), start=-90, end=-18, fill=(*CORAL, 235), width=max(2, int(2.4 * s)))

        aa_overlay(draw, (148, 250, 440, 536), _paint_pent)
        label(draw, (cx, 238), "2 维平面硬塞 5 个特征 → 正五边形", 18, color(CORAL, a1), role="sans_bold", anchor="mm")
        label(draw, (cx + 46, cy - 52), "72°", 16, CORAL, role="math_bold", anchor="mm")
        label(draw, (cx, 534), "相邻串扰 cos 72° = 0.309（严重干扰！）", 17, color(CORAL, a1), role="sans_bold", anchor="mm")

        # Right: 2022 Anthropic Toy Models of Superposition badge & intuition
        rx = 548
        draw_year_badge(
            draw,
            cx=668,
            cy=268,
            year="2022",
            title="Anthropic",
            subtitle="",
            accent=VIOLET,
            alpha=a1,
            width=220,
        )
        label(draw, (802, 248), "叠加假说（Superposition）", 21, color(VIOLET, a1), role="sans_bold")
        label(draw, (802, 278), "Elhage et al., Transformer Circuits", 15, color(MUTED, a1), role="math")

        draw.line((rx, 326, 1146, 326), fill=FAINT, width=1)
        label(draw, (rx, 348), "高维空间解锁的两大条件：", 19, color(GOLD, a1), role="sans_bold")
        label(draw, (rx, 388), "① 几乎正交方向数按维度指数爆发（远超 4,096）", 18, color(WHITE, a1), role="sans")
        label(draw, (rx, 424), "② 稀疏激活：每句话只点亮极少数语义特征", 18, color(WHITE, a1), role="sans")
        formula(draw, (rx, 482), r"h = \sum_{j \in S} c_j w_j, \quad\quad |S| \ll M \gg d", 24, color(MINT, a1), anchor="lm")
        label(draw, (rx, 530), "线性叠加 + 非线性门限 = 超容量无损读写！", 18, color(MINT, a1), role="sans_bold")

    elif step == 2:
        # Left: 4096D 4x overload simulation (M=16,384, s=8 active, SD=0.0442 vs ReLU b=0.20 vs signal=1.0)
        box = (114, 266, 614, 500)
        bx0, by0, bx1, by1 = box
        x_min, x_max = -0.35, 1.15

        def _x_ratio(v):
            return (v - x_min) / (x_max - x_min)

        draw_axis_rich(
            draw,
            box,
            x_ticks=[
                (_x_ratio(-0.20), "-0.2"),
                (_x_ratio(0.00), "0"),
                (_x_ratio(0.20), "0.20"),
                (_x_ratio(1.00), "1.0"),
            ],
            y_ticks=[(0.0, "0")],
            x_label="特征内积读出值 w_j^T h",
            y_label="分布密度（50,000 次仿真）",
        )

        def _paint_superpos(d, m, s):
            def _xm(v):
                return bx0 + (bx1 - bx0) * _x_ratio(v)

            xs = np.linspace(-0.22, 0.22, 160)
            sd = sp["interf_sd"]  # 0.0442
            ys = np.exp(-0.5 * (xs / sd) ** 2)
            raw = [(_xm(xv), by1 - (by1 - by0) * (yv * 0.70 * a2)) for xv, yv in zip(xs, ys)]
            pts = [m(px, py) for px, py in raw]
            d.polygon(pts + [m(raw[-1][0], by1), m(raw[0][0], by1)], fill=(*CORAL, int(52 * a2)))
            draw_glow_polyline_hi(d, pts, CORAL, s, width=3.0, alpha=int(245 * a2), glow=True)

            # ReLU threshold vertical dashed line at exact b = 0.20
            x_relu = _xm(0.20)
            draw_dashed_line(d, m(x_relu, by1), m(x_relu, by0 + 12), (*GOLD, 235), width=max(2, int(2.4 * s)), dash=int(7 * s), gap=int(5 * s))
            # Shaded ReLU pass region
            d.rectangle((*m(x_relu, by0 + 12), *m(bx1, by1)), fill=(*MINT, int(20 * a2)))

            # Active signal peak at exact x = 1.0
            xs_sig = np.linspace(0.84, 1.14, 90)
            ys_sig = np.exp(-0.5 * ((xs_sig - 1.0) / sd) ** 2)
            raw_s = [(_xm(xv), by1 - (by1 - by0) * (yv * 0.66 * a2)) for xv, yv in zip(xs_sig, ys_sig)]
            pts_s = [m(px, py) for px, py in raw_s]
            d.polygon(pts_s + [m(raw_s[-1][0], by1), m(raw_s[0][0], by1)], fill=(*MINT, int(56 * a2)))
            draw_glow_polyline_hi(d, pts_s, MINT, s, width=3.2, alpha=int(245 * a2), glow=True)

        aa_overlay(draw, (bx0 - 10, by0 - 12, bx1 + 10, by1 + 12), _paint_superpos)
        x_zero = bx0 + (bx1 - bx0) * _x_ratio(0.00)
        x_relu_lbl = bx0 + (bx1 - bx0) * _x_ratio(0.20)
        x_sig = bx0 + (bx1 - bx0) * _x_ratio(1.00)
        label(draw, (x_zero, by0 + 14), "未激活串扰", 15, CORAL, role="sans_bold", anchor="mm")
        label(draw, (x_zero, by0 + 36), "SD = 0.0442", 14, MUTED, role="math_bold", anchor="mm")
        label(draw, (x_relu_lbl + 10, by0 + 14), "ReLU(· − 0.20)", 15, GOLD, role="sans_bold")
        label(draw, (x_sig, by0 + 42), "激活信号", 15, MINT, role="sans_bold", anchor="mm")

        # Right: simulation summary
        rx = 660
        label(draw, (rx, 240), "4096 维 · 4 倍过载教学仿真", 21, color(VIOLET, a2), role="sans_bold")
        draw.line((rx, 274, 1146, 274), fill=FAINT, width=1)
        label(draw, (rx, 298), "空间维度 d = 4,096  |  特征数 M = 16,384", 18, color(WHITE, a2), role="sans_bold")
        label(draw, (rx, 330), "每次随机稀疏激活 s = 8 个语义特征：", 18, color(MUTED, a2), role="sans")
        formula(draw, (rx, 384), r"\text{SD}(\text{串扰}) = \sqrt{\frac{s}{d}} = \sqrt{\frac{8}{4096}} = 0.0442", 21, color(GOLD, a2), anchor="lm")
        label(draw, (rx, 444), "门限（0.20）距零点高达 4.5 倍标准差：", 18, color(WHITE, a2), role="sans")
        label(draw, (rx, 482), "50,000 次实测误触发 = 0 次（< 0.001%）", 20, color(MINT, a2), role="sans_bold")
        label(draw, (rx, 522), "线性叠加存容量，非线性门限彻底清零噪声！", 17, color(BLUE, a2), role="sans_bold")

    else:
        # Step 3: Cosine similarity & LSH / JL retrieval on hypersphere
        cx, cy, R = 296, 386, 124

        def _paint_cosine(d, m, s):
            # Hypersphere shell
            d.ellipse((*m(cx - R, cy - R), *m(cx + R, cy + R)), outline=(*VIOLET, int(195 * a3)), width=max(2, int(2.6 * s)))
            # Query vector q and close semantic match k1 vs orthogonal unrelated k2
            ang_q = -0.95
            ang_k1 = -0.68
            ang_k2 = 0.65
            pq = (cx + R * math.cos(ang_q), cy + R * math.sin(ang_q))
            pk1 = (cx + R * math.cos(ang_k1), cy + R * math.sin(ang_k1))
            pk2 = (cx + R * math.cos(ang_k2), cy + R * math.sin(ang_k2))
            draw_arrow_hi(d, m(cx, cy), m(*pq), (*GOLD, 245), width=max(3, int(3.0 * s)), head_len=11 * s)
            draw_arrow_hi(d, m(cx, cy), m(*pk1), (*MINT, 245), width=max(3, int(3.0 * s)), head_len=11 * s)
            draw_arrow_hi(d, m(cx, cy), m(*pk2), (*MUTED, 195), width=max(2, int(2.2 * s)), head_len=10 * s)
            # Small angle arc between q and k1
            d.arc((*m(cx - 56, cy - 56), *m(cx + 56, cy + 56)), start=-55, end=-39, fill=(*MINT, 240), width=max(2, int(2.6 * s)))
            # Random hyperplane LSH cut
            draw_dashed_line(d, m(cx - 134, cy - 28), m(cx + 134, cy + 28), (*BLUE, 185), width=max(2, int(1.8 * s)), dash=int(7 * s), gap=int(5 * s))

        aa_overlay(draw, (140, 236, 466, 536), _paint_cosine)
        label(draw, (cx + 76, cy - 116), "查询 q", 16, GOLD, role="sans_bold")
        label(draw, (cx + 114, cy - 78), "近义文档 k1", 16, MINT, role="sans_bold")
        label(draw, (cx + 108, cy + 88), "无关文档 k2 (≈90°)", 15, MUTED, role="sans")
        label(draw, (cx, 536), "高维肥皂泡上长度趋同，方向角即语义", 17, color(WHITE, a3), role="sans_bold", anchor="mm")

        rx = 556
        label(draw, (rx, 240), "为什么向量库与 RAG 都在用余弦相似度？", 21, color(BLUE, a3), role="sans_bold")
        draw.line((rx, 276, 1146, 276), fill=FAINT, width=1)
        formula(draw, (rx, 328), r"\cos\theta(q, k) = \frac{q^T k}{‖q‖\,‖k‖}", 26, color(GOLD, a3), anchor="lm")
        label(draw, (rx, 384), "•  剥离高维肥皂泡的半径波动，专注语义方向角", 18, color(WHITE, a3), role="sans")
        label(draw, (rx, 420), "•  随机无关文档几乎 90° 正交（cos θ ≈ 0）", 18, color(WHITE, a3), role="sans")
        label(draw, (rx, 456), "•  配合 JL 随机投影与 LSH 局部敏感哈希：", 18, color(MINT, a3), role="sans_bold")
        label(draw, (rx + 22, 490), "亿级高维文档向量，毫秒间精准保距召回！", 18, color(GOLD, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: scrna_curse — 单细胞 20,000 维空间：欧氏距离为何失灵？
# ---------------------------------------------------------------------------


def draw_scrna_curse(draw, step, elapsed, t):
    heading(draw, "单细胞 20,000 维空间：欧氏距离为何失灵？")
    subheading(draw, "百余个决定命运的标志基因，如何被近两万维噪声与 dropout 淹没？", "第四幕 · 生物医药")

    rna = sim_data()["scrna_20k"]
    dh = rna["dist_hist"]
    centers = dh["centers"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else progress(elapsed, 0.60)

    if step <= 1:
        # Left: Gene expression matrix visualization (400 immune cells x 20,000 genes)
        mx0, my0, mx1, my1 = 104, 266, 566, 488

        def _paint_matrix(d, m, s):
            # Signal strip (120 marker genes) on the far left
            sig_w = 56
            d.rectangle((*m(mx0, my0), *m(mx0 + sig_w, my1)), fill=(*MINT, int(36 * a0)), outline=(*MINT, int(235 * a0)), width=max(2, int(2.2 * s)))
            # 4 cell-type marker diagonal blocks inside signal strip
            bh = (my1 - my0) / 4.0
            bw = sig_w / 4.0
            bcols = (BLUE, MINT, GOLD, VIOLET)
            for idx, col_c in enumerate(bcols):
                x_a = mx0 + idx * bw + 2
                y_a = my0 + idx * bh + 3
                d.rectangle((*m(x_a, y_a), *m(x_a + bw - 4, y_a + bh - 6)), fill=(*col_c, int(215 * a0)))

            # Massive 19,880 background noise + dropout block
            nx0 = mx0 + sig_w + 8
            d.rectangle((*m(nx0, my0), *m(mx1, my1)), fill=(*CORAL, int(18 * a0)), outline=(*FAINT, int(210 * a0)), width=max(1, int(1.6 * s)))
            rng_m = np.random.default_rng(4019)
            for _ in range(210):
                px = rng_m.uniform(nx0 + 6, mx1 - 6)
                py = rng_m.uniform(my0 + 6, my1 - 6)
                alpha_pt = int(rng_m.integers(45, 165) * a0)
                col_pt = CORAL if rng_m.random() < 0.45 else MUTED
                d.rectangle((*m(px - 2.2, py - 2.2), *m(px + 2.2, py + 2.2)), fill=(*col_pt, alpha_pt))

        aa_overlay(draw, (94, 254, 578, 502), _paint_matrix)
        label(draw, (mx0 + 28, my0 - 16), "120 标志", 14, MINT, role="sans_bold", anchor="mm")
        label(draw, ((mx0 + 64 + mx1) / 2, my0 - 16), "19,880 个背景噪声 + 30% Dropout 基因", 15, CORAL, role="sans_bold", anchor="mm")
        label(draw, (mx0 - 8, (my0 + my1) / 2), "400\n免疫\n细胞", 15, BLUE, role="sans_bold", anchor="rm")
        label(draw, ((mx0 + mx1) / 2, my1 + 24), "人类约 20,000 个蛋白编码基因 → 每个细胞都是 20,000 维的点", 16, MUTED, role="sans", anchor="mm")

        # Right panel: scRNA intro -> squared sum decomposition
        rx = 608
        label(draw, (rx, 240), "单细胞 RNA 测序（scRNA-seq）的高维困境", 20, color(BLUE, a0), role="sans_bold")
        draw.line((rx, 274, 1152, 274), fill=FAINT, width=1)
        label(draw, (rx, 298), "四类免疫细胞：T 细胞 / B 细胞 / 单核细胞 / NK 细胞", 18, color(WHITE, a0), role="sans")
        label(draw, (rx, 330), "真正定义细胞谱系的标志基因，只有约 120 个！", 18, color(MINT, a0), role="sans_bold")

        if step == 1:
            draw.line((rx, 372, 1152, 372), fill=FAINT, width=1)
            label(draw, (rx, 392), "直接计算 20,000 维原始欧氏距离平方：", 19, color(CORAL, a1), role="sans_bold")
            formula(draw, (rx, 444), r"‖x-y‖^2 = \sum_{g=1}^{120}(x_g-y_g)^2 \;+\; \sum_{g=121}^{20000}(x_g-y_g)^2", 20, color(WHITE, a1), anchor="lm")
            label(draw, (rx + 114, 484), "真实生物信号", 15, color(MINT, a1), role="sans_bold")
            label(draw, (rx + 312, 484), "19,880 维噪声彻底淹没信号！", 15, color(CORAL, a1), role="sans_bold")
            label(draw, (rx, 524), "噪声维数的平方和，把同类与异类细胞拍成同一坨距离！", 17, color(GOLD, a1), role="sans_bold")
    else:
        # Step 2: Left metrics readout, Right overlapping same-class vs diff-class distance histograms in raw 20,000D
        lx = 94
        label(draw, (lx, 236), "400 免疫细胞 × 20,000 基因 确定性实测", 20, CORAL, role="sans_bold")
        draw.line((lx, 270, 566, 270), fill=FAINT, width=1)

        metrics = [
            ("同类 vs 异类归一化距离均值", "1.01  vs  1.01", CORAL),
            ("最远 / 最近距离比 D_{max} / D_{min}", "1.18×（严重坍塌）", GOLD),
            ("聚类轮廓系数 Silhouette", "-0.001（几乎无分离）", CORAL),
            ("10-NN 最近邻分类准确率", "惨跌至 59.8%！", CORAL),
        ]
        for idx, (k_txt, v_txt, col_m) in enumerate(metrics):
            yy = 296 + idx * 62
            rich_label(draw, (lx, yy), k_txt, 16, MUTED, role="sans", anchor="lt")
            label(draw, (lx, yy + 24), v_txt, 22, color(col_m, a2), role="sans_bold")

        # Right chart: overlapping histograms raw_same vs raw_diff
        box = (618, 266, 1094, 486)
        bx0, by0, bx1, by1 = box
        draw_axis(
            draw,
            box,
            x_ticks=[(0.0, "0.4"), (0.5, "1.0 (中位数)"), (1.0, "1.6")],
            y_ticks=[(0.0, "0")],
            x_label="原始 20,000D 归一化欧氏距离",
            y_label="细胞对分布密度",
        )

        def _paint_raw_overlap(d, m, s):
            raw_s = np.asarray(dh["raw_same"], dtype=float)
            raw_d = np.asarray(dh["raw_diff"], dtype=float)
            ym = float(max(np.max(raw_s), np.max(raw_d))) or 1.0
            for arr, col_rgb, lw in ((raw_d, CORAL, 3.0), (raw_s, MINT, 3.0)):
                pts_r = [
                    (bx0 + (bx1 - bx0) * ((cv - 0.35) / 1.30), by1 - (by1 - by0) * (vv / ym * 0.90 * a2))
                    for cv, vv in zip(centers, arr)
                ]
                pts = [m(px, py) for px, py in pts_r]
                d.polygon(pts + [m(pts_r[-1][0], by1), m(pts_r[0][0], by1)], fill=(*col_rgb, int(34 * a2)))
                draw_glow_polyline_hi(d, pts, col_rgb, s, width=lw, alpha=int(240 * a2), glow=False)

        aa_overlay(draw, (bx0 - 10, by0 - 10, bx1 + 10, by1 + 10), _paint_raw_overlap)
        label(draw, (bx0 + 18, by0 + 18), "— 同类细胞对（均值 1.01）", 15, MINT, role="sans_bold")
        label(draw, (bx0 + 18, by0 + 42), "— 异类细胞对（均值 1.01）", 15, CORAL, role="sans_bold")
        label(draw, (bx1 - 12, by0 + 26), "两条峰几乎完全重叠！", 17, GOLD, role="sans_bold", anchor="rm")


# ---------------------------------------------------------------------------
# Scene 10: scrna_pipeline_rescue — 单细胞破局三板斧：HVG → PCA → 局部邻域图
# ---------------------------------------------------------------------------


def draw_scrna_pipeline_rescue(draw, step, elapsed, t):
    heading(draw, "单细胞破局三板斧：HVG → PCA → 局部邻域图")
    subheading(draw, "Seurat / Scanpy 顶刊标准管线背后的三层高维几何智慧（Luecken & Theis 2019）", "第四幕 · 生信破局")

    rna = sim_data()["scrna_20k"]
    dh = rna["dist_hist"]
    centers = dh["centers"]
    graph = rna["graph_2d"]
    nodes = graph["nodes"]
    edges = graph["edges"]

    a0 = progress(elapsed, 0.55) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else (progress(elapsed, 0.55) if step == 1 else 1.0)
    a2 = 0.0 if step < 2 else (progress(elapsed, 0.60) if step == 2 else 1.0)
    a3 = 0.0 if step < 3 else progress(elapsed, 0.60)

    if step <= 1:
        # Left: 3-stage pipeline accuracy bar progression (Raw 59.8% -> HVG 82.5% -> PCA+kNN 97.8%)
        bars = [
            ("Raw 20,000D", 59.8, CORAL, 1.0),
            ("① HVG 2,000 基因", 82.5, GOLD, a0),
            ("②+③ PCA 10D + kNN", 97.8, MINT, a1 if step >= 1 else 0.0),
        ]
        bx0, by0, bx1, by1 = 110, 272, 578, 502

        def _paint_bars(d, m, s):
            d.line((*m(bx0, by1), *m(bx1, by1)), fill=(*FAINT, 220), width=max(2, int(2.0 * s)))
            bw = 96
            xs = [184, 344, 504]
            for (nm, pct, col_b, prog), xc in zip(bars, xs):
                if prog <= 0.02:
                    continue
                h_px = (by1 - by0) * (pct / 105.0) * prog
                d.rounded_rectangle(
                    (*m(xc - bw / 2, by1 - h_px), *m(xc + bw / 2, by1)),
                    radius=int(8 * s),
                    fill=(*col_b, int(75 * prog)),
                    outline=(*col_b, int(245 * prog)),
                    width=max(2, int(2.6 * s)),
                )

        aa_overlay(draw, (96, 256, 594, 518), _paint_bars)
        xs = [184, 344, 504]
        for (nm, pct, col_b, prog), xc in zip(bars, xs):
            if prog <= 0.05:
                continue
            h_px = (by1 - by0) * (pct / 105.0) * prog
            label(draw, (xc, by1 - h_px - 18), f"{pct:.1f}%", 21, color(col_b, prog), role="math_bold", anchor="mm")
            label(draw, (xc, by1 + 22), nm, 15, color(WHITE, prog), role="sans_bold", anchor="mm")
        label(draw, (344, 244), "10-NN 细胞分群准确率阶梯跃升", 18, BLUE, role="sans_bold", anchor="mm")

        # Right panel: step 0 HVG details; step 1 PCA distance separation histogram
        if step == 0:
            rx = 626
            label(draw, (rx, 246), "第一斧 · 高变基因筛选（HVG）", 22, color(GOLD, a0), role="sans_bold")
            draw.line((rx, 282, 1146, 282), fill=FAINT, width=1)
            label(draw, (rx, 308), "按均值-方差关系，只保留变化最剧烈的 Top 2,000 基因：", 18, color(WHITE, a0), role="sans")
            label(draw, (rx, 350), "•  一步砍掉 18,000 维背景噪声基因", 19, color(CORAL, a0), role="sans_bold")
            label(draw, (rx, 388), "•  精准捕获 84 / 120 个真实免疫谱系标志基因", 19, color(MINT, a0), role="sans_bold")
            label(draw, (rx, 426), "•  10-NN 分类准确率由 59.8% 跃升至 82.5%！", 20, color(GOLD, a0), role="sans_bold")
            label(draw, (rx, 480), "本质：先清除压垮高维平方和的无效噪声维度。", 17, color(MUTED, a0), role="sans")
        else:
            box_r = (630, 272, 1094, 482)
            rx0, ry0, rx1, ry1 = box_r
            draw_axis(
                draw,
                box_r,
                x_ticks=[(0.0, "0.4"), (0.5, "1.0"), (1.0, "1.6")],
                y_ticks=[(0.0, "0")],
                x_label="PCA 10D 归一化距离（均值 0.92 vs 1.09）",
                y_label="第二斧：PCA 压至 10 维双峰拉开！",
            )

            def _paint_pca_sep(d, m, s):
                ps = np.asarray(dh["pca_same"], dtype=float)
                pd = np.asarray(dh["pca_diff"], dtype=float)
                ym = float(max(np.max(ps), np.max(pd))) or 1.0
                for arr, col_rgb in ((pd, CORAL), (ps, MINT)):
                    pts_r = [
                        (rx0 + (rx1 - rx0) * ((cv - 0.35) / 1.30), ry1 - (ry1 - ry0) * (vv / ym * 0.88 * a1))
                        for cv, vv in zip(centers, arr)
                    ]
                    pts = [m(px, py) for px, py in pts_r]
                    d.polygon(pts + [m(pts_r[-1][0], ry1), m(pts_r[0][0], ry1)], fill=(*col_rgb, int(44 * a1)))
                    draw_glow_polyline_hi(d, pts, col_rgb, s, width=3.2, alpha=int(245 * a1), glow=True)

            aa_overlay(draw, (rx0 - 10, ry0 - 10, rx1 + 10, ry1 + 10), _paint_pca_sep)
            label(draw, (rx0 + 22, ry0 + 20), "同类 0.92", 16, MINT, role="sans_bold")
            label(draw, (rx1 - 22, ry0 + 20), "异类 1.09", 16, CORAL, role="sans_bold", anchor="rm")
            rich_label(draw, (862, 548), "D_{max}/D_{min} 恢复到 5.59×（PCA 推导见 S4E03）", 16, GOLD, role="sans_bold", anchor="mm")
    else:
        # Step 2 & 3: Left geometric rationale + stats; Right glowing 4-cluster immune kNN manifold graph!
        lx = 92
        label(draw, (lx, 236), "第三斧 · 局部 k 近邻图（kNN Graph）", 21, color(MINT, a2), role="sans_bold")
        draw.line((lx, 272, 558, 272), fill=FAINT, width=1)
        label(draw, (lx, 296), "为什么最后还要构图，而不直接算远距离？", 18, color(GOLD, a2), role="sans_bold")
        label(draw, (lx, 330), "•  弯曲生物流形上，遥远两点直线欧氏距离失真", 17, color(WHITE, a2), role="sans")
        label(draw, (lx, 362), "•  唯有极局部的 k 近邻关系依然保真可靠", 17, color(WHITE, a2), role="sans")
        label(draw, (lx, 394), "•  沿局部邻域图运行 Leiden 社团发现：", 17, color(WHITE, a2), role="sans")

        label(draw, (lx, 444), "10-NN 准确率直冲  97.8%！", 25, color(MINT, a2), role="sans_bold")
        label(draw, (lx, 484), "轮廓系数 -0.001 → +0.130  |  对比度 5.59×", 16, color(BLUE, a2), role="sans_bold")

        if step == 3:
            label(draw, (lx, 526), "T 细胞与 NK 细胞共享细胞毒基因，在图中自然毗邻！", 16, color(GOLD, a3), role="sans_bold")

        # Right: Real 160-node 4-immune-cluster kNN graph from sim_data
        gx0, gy0, gx1, gy1 = 600, 224, 1106, 516
        pad = 36
        cluster_cols = (BLUE, MINT, GOLD, VIOLET)
        cluster_names = ("T 细胞", "B 细胞", "单核细胞", "NK 细胞")

        def _gmap(nx, ny):
            px = gx0 + pad + (gx1 - gx0 - 2 * pad) * ((nx + 1.0) * 0.5)
            py = gy1 - pad - (gy1 - gy0 - 2 * pad) * ((ny + 1.0) * 0.5)
            return px, py

        prog_g = a2 if step == 2 else 1.0

        def _paint_knn_graph(d, m, s):
            # Pure borderless floating manifold on dark 3B1B stage (no card box!)
            # Draw edges
            n_edges = int(len(edges) * prog_g)
            for a_idx, b_idx, same in edges[:n_edges]:
                na, nb = nodes[a_idx], nodes[b_idx]
                p0 = _gmap(na["x"], na["y"])
                p1 = _gmap(nb["x"], nb["y"])
                col_e = cluster_cols[na["c"]] if same else MUTED
                alp_e = int((104 if same else 46) * prog_g)
                d.line((*m(*p0), *m(*p1)), fill=(*col_e, alp_e), width=max(1, int(1.3 * s)))
            # Draw nodes with subtle glow
            for nd in nodes:
                px, py = _gmap(nd["x"], nd["y"])
                col_n = cluster_cols[nd["c"]]
                rr = 4.5 if step == 3 else 3.9
                d.ellipse((*m(px - rr - 2.2, py - rr - 2.2), *m(px + rr + 2.2, py + rr + 2.2)), fill=(*col_n, int(58 * prog_g)))
                d.ellipse((*m(px - rr, py - rr), *m(px + rr, py + rr)), fill=(*col_n, int(248 * prog_g)))

        aa_overlay(draw, (gx0 - 6, gy0 - 6, gx1 + 6, gy1 + 6), _paint_knn_graph)

        # Clean legend bar directly below the manifold graph (zero overlap with clusters!)
        leg_y = gy1 + 22
        leg_xs = [656, 774, 898, 1024]
        for c_id, (cname, ccol, lx_i) in enumerate(zip(cluster_names, cluster_cols, leg_xs)):
            label(draw, (lx_i, leg_y), f"● {cname}", 16, color(ccol, prog_g), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 11: takeaway — 灾难与奇迹的一体两面：第四季蓝图
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "灾难与奇迹：同一枚硬币的两面")
    subheading(draw, "同一条测度集中律，重写了高维几何、基础大模型与生命科学", "第四季首播总结")

    a0 = progress(elapsed, 0.60) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.60)

    # Left column: Curse of Dimensionality (CORAL)
    lx = 92
    draw.line((lx, 232, 586, 232), fill=color(CORAL, a0), width=3)
    label(draw, (lx, 246), "硬币正面 · 维度灾难（Curse）", 22, color(CORAL, a0), role="sans_bold")
    curses = [
        ("高维橘子皮", "1000 维 1% 皮厚吞掉 99.996% 体积"),
        ("角球捅穿盒", "10 维中心小球半径 2.162 刺穿外盒"),
        ("高斯肥皂泡", "原点空无一物，95.5% 浮在 √d 薄膜"),
        ("欧氏距坍塌", "3000 维最远/最近仅 1.07×，原始 20kD 失灵"),
    ]
    for i, (ttl, desc) in enumerate(curses):
        yy = 292 + i * 48
        label(draw, (lx, yy), f"•  {ttl}：", 18, color(WHITE, a0), role="sans_bold")
        rich_label(draw, (lx + 136, yy + 1), desc, 16, color(MUTED, a0), role="sans", anchor="lt")

    # Right column: Blessing of Dimensionality (MINT)
    rx = 642
    draw.line((rx, 232, 1146, 232), fill=color(MINT, a0), width=3)
    label(draw, (rx, 246), "硬币背面 · 维度奇迹（Blessing）", 22, color(MINT, a0), role="sans_bold")
    blessings = [
        ("几乎两两正交", "4096 维随机夹角标准差仅 0.89°"),
        ("指数语义容量", "放宽容差即可塞下远超维度的概念"),
        ("JL 随机投影", "无需看数据，盲投保距且与原维度 d 无关"),
        ("AI 与单细胞", "大模型叠加编码 · HVG→PCA→kNN 达 97.8%"),
    ]
    for i, (ttl, desc) in enumerate(blessings):
        yy = 292 + i * 48
        label(draw, (rx, yy), f"•  {ttl}：", 18, color(WHITE, a0), role="sans_bold")
        label(draw, (rx + 148, yy + 1), desc, 16, color(MUTED, a0), role="sans")

    # Bottom bridge / Next episode teaser (Step 1) — kept safely left of mascot!
    if step == 1:
        draw.line((92, 496, 1074, 496), fill=FAINT, width=1)
        label(draw, (92, 514), "第四季《高维宇宙与基础模型》下集预告 · S4E02", 18, color(BLUE, a1), role="sans_bold")
        label(draw, (92, 546), "James-Stein 悖论：三维以上，连样本均值都不是最优的！", 24, color(GOLD, a1), role="sans_bold")
    else:
        draw.line((92, 496, 1074, 496), fill=FAINT, width=1)
        label(draw, (584, 534), "一切反直觉现象，归根结底都是高维测度集中律的必然推论", 20, color(GOLD, a0), role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 12: outro — 结语
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.70) if step == 0 else 1.0
    a1 = 0.0 if step < 1 else progress(elapsed, 0.65)

    # Minimalist pure-black epigraph centered with generous negative space
    label(draw, (640, 292), "“三维直觉让我们畏惧高维的荒原；", 36, color(WHITE, a0), role="serif_heavy", anchor="mm")
    label(draw, (640, 356), "唯有几何与概率，能看见荒原尽头的奇迹。”", 36, color(GOLD, a0), role="serif_heavy", anchor="mm")

    def _paint_rule(d, m, s):
        w = 240 * a0
        d.line((*m(640 - w, 418), *m(640 + w, 418)), fill=(*BLUE, int(190 * a0)), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (380, 408, 900, 428), _paint_rule)

    if step >= 1:
        label(draw, (640, 466), "钟形之外  ·  BeyondTheBell", 28, color(WHITE, a1), role="serif_heavy", anchor="mm")
        label(draw, (640, 506), "S4E01  高维空间的反直觉几何  ·  第四季第二集见", 19, color(BLUE, a1), role="sans_bold", anchor="mm")
