"""Act III & Act IV scene drawers for S4E05:
Contrastive Learning & Mutual Information — Teaching Images, Text, and Proteins One Language.

Scenes:
  7.  simclr_clip_architecture — SimCLR (4096 batch, 76.5%) & CLIP (400M pairs, 32,768 batch, 76.2% zero-shot)
  8.  rag_vector_retrieval     — Dense semantic retrieval + hard negatives (R@1 20.0%->98.0%, decoy 80.0%->2.0%)
  9.  bio_multimodal_bridge    — ProtST (549K), MoleculeSTM (280K+), CONCH (1.17M+) & BLEEP (H&E <-> Spatial)
  10. bio_crossmodal_sim       — 480-spot H&E <-> Spatial Transcriptomics: 12x12 heatmap + 4 marker genes r comparison
  11. takeaway                 — 4-pillar unified blueprint + S4E06 Scaling Laws teaser
  12. outro                    — Pure-black hypersphere emblem + philosophical closing quote
"""

import math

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
    colormap_sim,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_hypersphere_emblem_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: Dual-Tower Rise — From SimCLR (2020) to CLIP (2021)
# ---------------------------------------------------------------------------
def draw_simclr_clip_architecture(draw, step, elapsed, t):
    heading(draw, "双塔崛起：从 SimCLR 到 CLIP", size=42)
    subheading(draw, "用大 Batch 与对称对比学习，打通无监督视觉与跨模态零样本涌现", "Chen et al. (ICML 2020) · Radford et al. (ICML 2021)")

    p = progress(elapsed, 0.55)

    # Left half (x=84..566): SimCLR (ICML 2020)
    a_sim = p if step <= 1 else 0.90
    label(draw, (86, 218), "SimCLR · 单模态视觉自监督（2020）", 21, color(VIOLET, a_sim), "sans_bold")

    def _paint_simclr(d, m, s):
        # Source image node
        d.rounded_rectangle((*m(90, 314), *m(172, 378)), radius=8 * s, fill=(14, 24, 40, int(220 * a_sim)), outline=(*BLUE, int(220 * a_sim)), width=max(2, int(2 * s)))
        # Two augmented views
        d.rounded_rectangle((*m(222, 264), *m(318, 314)), radius=7 * s, fill=(14, 24, 40, int(210 * a_sim)), outline=(*GOLD, int(220 * a_sim)), width=max(1, int(1.8 * s)))
        d.rounded_rectangle((*m(222, 378), *m(318, 428)), radius=7 * s, fill=(14, 24, 40, int(210 * a_sim)), outline=(*GOLD, int(220 * a_sim)), width=max(1, int(1.8 * s)))
        # Shared encoder f + projection head g (generous horizontal padding)
        d.rounded_rectangle((*m(366, 264), *m(492, 314)), radius=7 * s, fill=(22, 18, 40, int(220 * a_sim)), outline=(*VIOLET, int(225 * a_sim)), width=max(1, int(1.8 * s)))
        d.rounded_rectangle((*m(366, 378), *m(492, 428)), radius=7 * s, fill=(22, 18, 40, int(220 * a_sim)), outline=(*VIOLET, int(225 * a_sim)), width=max(1, int(1.8 * s)))

        draw_arrow_hi(d, m(174, 336), m(218, 294), (*GOLD, int(210 * a_sim)), width=max(1, int(1.8 * s)), head_len=9 * s)
        draw_arrow_hi(d, m(174, 356), m(218, 398), (*GOLD, int(210 * a_sim)), width=max(1, int(1.8 * s)), head_len=9 * s)
        draw_arrow_hi(d, m(320, 289), m(362, 289), (*VIOLET, int(210 * a_sim)), width=max(1, int(1.8 * s)), head_len=9 * s)
        draw_arrow_hi(d, m(320, 403), m(362, 403), (*VIOLET, int(210 * a_sim)), width=max(1, int(1.8 * s)), head_len=9 * s)

        # Attraction double arrow between z_i and z_j
        draw_arrow_hi(d, m(524, 304), m(524, 342), (*MINT, int(235 * a_sim)), width=max(2, int(2.2 * s)), head_len=9 * s)
        draw_arrow_hi(d, m(524, 388), m(524, 350), (*MINT, int(235 * a_sim)), width=max(2, int(2.2 * s)), head_len=9 * s)
        d.line((*m(494, 289), *m(524, 289), *m(524, 306)), fill=(*MINT, int(185 * a_sim)), width=max(1, int(1.8 * s)))
        d.line((*m(494, 403), *m(524, 403), *m(524, 386)), fill=(*MINT, int(185 * a_sim)), width=max(1, int(1.8 * s)))

    aa_overlay(draw, (82, 250, 578, 444), _paint_simclr)

    label(draw, (131, 335), "无标原图", 16, color(WHITE, a_sim), "sans_bold", anchor="mm")
    label(draw, (131, 357), "x", 16, color(BLUE, a_sim), "math_bold", anchor="mm")
    label(draw, (270, 289), "裁剪增强 1", 15, color(GOLD, a_sim), "sans_bold", anchor="mm")
    label(draw, (270, 403), "色彩增强 2", 15, color(GOLD, a_sim), "sans_bold", anchor="mm")
    label(draw, (429, 289), "编码 f + 投影 g", 14, color(WHITE, a_sim), "sans_bold", anchor="mm")
    label(draw, (429, 403), "编码 f + 投影 g", 14, color(WHITE, a_sim), "sans_bold", anchor="mm")
    label(draw, (554, 336), "正对", 15, color(MINT, a_sim), "sans_bold", anchor="mm")
    label(draw, (554, 356), "拉近", 15, color(MINT, a_sim), "sans_bold", anchor="mm")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        draw.line((86, 458, 558, 458), fill=FAINT, width=1)
        label(draw, (86, 474), "关键突破：Batch = 4,096 + 非线性投影头", 18, color(GOLD, a1), "sans_bold")
        label(draw, (86, 508), "ImageNet 线性评估 76.5% Top-1", 20, color(MINT, a1), "sans_bold")
        label(draw, (86, 540), "无人工标注首次追平全监督 ResNet-50（76.5%）", 16, color(MUTED, a1), "sans")

    # Vertical divider
    draw.line((598, 218, 598, 574), fill=FAINT, width=1)

    # Right half (x=626..1116): CLIP (ICML 2021)
    if step >= 2:
        a_clip = p if step == 2 else 1.0
        label(draw, (626, 218), "CLIP · 跨模态双塔对称对齐（2021）", 21, color(BLUE, a_clip), "sans_bold")

        # Mini 4x4 symmetric CLIP matrix on right
        n_m = 4
        cell = 38
        mx0, my0 = 918, 284

        def _paint_clip(d, m, s):
            # Image tower & Text tower
            d.rounded_rectangle((*m(632, 274), *m(792, 326)), radius=8 * s, fill=(14, 26, 42, int(225 * a_clip)), outline=(*BLUE, int(230 * a_clip)), width=max(2, int(2 * s)))
            d.rounded_rectangle((*m(632, 376), *m(792, 428)), radius=8 * s, fill=(28, 24, 14, int(225 * a_clip)), outline=(*GOLD, int(230 * a_clip)), width=max(2, int(2 * s)))
            draw_arrow_hi(d, m(794, 300), m(908, 330), (*BLUE, int(220 * a_clip)), width=max(2, int(2 * s)), head_len=9 * s)
            draw_arrow_hi(d, m(794, 402), m(908, 378), (*GOLD, int(220 * a_clip)), width=max(2, int(2 * s)), head_len=9 * s)

            # 4x4 symmetric matrix
            for r in range(n_m):
                for c in range(n_m):
                    is_d = r == c
                    val = 0.94 if is_d else 0.14
                    col_c = colormap_sim(val)
                    xa, ya = mx0 + c * cell + 2, my0 + r * cell + 2
                    xb, yb = mx0 + (c + 1) * cell - 2, my0 + (r + 1) * cell - 2
                    d.rounded_rectangle((*m(xa, ya), *m(xb, yb)), radius=4 * s, fill=(*col_c, int(245 * a_clip)))
                    if is_d:
                        d.rounded_rectangle((*m(xa, ya), *m(xb, yb)), radius=4 * s, outline=(*GOLD, int(235 * a_clip)), width=max(1, int(1.8 * s)))

        aa_overlay(draw, (624, 262, 1086, 452), _paint_clip)

        label(draw, (712, 300), "图像编码器 E(I)", 16, color(BLUE, a_clip), "sans_bold", anchor="mm")
        label(draw, (712, 402), "文本编码器 E(T)", 16, color(GOLD, a_clip), "sans_bold", anchor="mm")
        label(draw, (mx0 + n_m * cell * 0.5, my0 - 18), "对称 InfoNCE (N×N)", 16, color(MINT, a_clip), "sans_bold", anchor="mm")
        label(draw, (626, 444), "4 亿图文对 · Batch = 32,768 · 可学习 τ = 0.07", 15, color(MUTED, a_clip), "sans", anchor="lm")

        if step >= 3:
            a3 = p
            draw.line((626, 464, 1106, 464), fill=FAINT, width=1)
            label(draw, (626, 478), "零样本涌现：无需一张 ImageNet 训练图", 19, color(GOLD, a3), "sans_bold")
            label(draw, (626, 510), "提示词 “a photo of a {label}” 余弦匹配", 17, color(WHITE, a3), "sans")
            label(draw, (626, 542), "ViT-L/14 零样本直达 76.2% Top-1！", 20, color(MINT, a3), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: RAG Vector Retrieval & Hard Negative Contrastive Fine-Tuning
# ---------------------------------------------------------------------------
def draw_rag_vector_retrieval(draw, step, elapsed, t):
    heading(draw, "给大模型装外脑：向量检索与 RAG", size=42)
    subheading(draw, "对比学习把同义表达拉进同一语义邻域，并用困难负样本粉碎词面陷阱", "Karpukhin et al. (DPR, EMNLP 2020)")

    p = progress(elapsed, 0.55)
    rag = sim_data()["rag_retrieval_sim"]

    # Left semantic map (x=86..588): Query vs True Synonym Passage vs Lexical Decoy
    a0 = p if step == 0 else 1.0
    label(draw, (86, 222), "语义嵌入空间如何破解“词面错位”？", 20, color(BLUE, a0), "sans_bold")

    def _paint_rag_map(d, m, s):
        # Query pill
        d.rounded_rectangle((*m(92, 336), *m(274, 412)), radius=10 * s, fill=(14, 28, 48, int(230 * a0)), outline=(*BLUE, int(235 * a0)), width=max(2, int(2.2 * s)))
        # True semantic passage (paraphrase, zero lexical overlap!)
        pull = progress(elapsed, 0.65) if step == 2 else (1.0 if step > 2 else 0.0)
        tx = 356 - 24 * pull
        d.rounded_rectangle((*m(tx, 260), *m(tx + 236, 336)), radius=10 * s, fill=(12, 34, 28, int(230 * a0)), outline=(*MINT, int(235 * a0)), width=max(2, int(2.2 * s)))
        # Lexical decoy (same keywords, wrong answer!) pushed far right-down when step >= 2
        dx = 356 + 18 * pull
        d.rounded_rectangle((*m(dx, 416), *m(dx + 236, 492)), radius=10 * s, fill=(38, 16, 18, int(225 * a0)), outline=(*CORAL, int(230 * a0)), width=max(2, int(2.0 * s)))

        # Arrows showing attraction to true paraphrase & repulsion from lexical decoy
        draw_arrow_hi(d, m(276, 358), m(tx - 4, 306), (*MINT, int((110 + 140 * pull) * a0)), width=max(2, int((1.8 + 1.4 * pull) * s)), head_len=10 * s)
        draw_dashed_line(d, m(276, 392), m(dx - 4, 448), (*CORAL, int(215 * a0)), width=max(2, int(2.0 * s)), dash=8 * s, gap=6 * s)

    aa_overlay(draw, (82, 248, 620, 510), _paint_rag_map)

    pull_t = progress(elapsed, 0.65) if step == 2 else (1.0 if step > 2 else 0.0)
    tx_t = 356 - 24 * pull_t
    dx_t = 356 + 18 * pull_t

    label(draw, (183, 360), "用户提问 q", 17, color(BLUE, a0), "sans_bold", anchor="mm")
    label(draw, (183, 388), "“抗肿瘤免疫逃逸”", 16, color(WHITE, a0), "sans", anchor="mm")

    label(draw, (tx_t + 118, 284), "真答案段落 d+（零同词）", 16, color(MINT, a0), "sans_bold", anchor="mm")
    label(draw, (tx_t + 118, 312), "“PD-L1 抑制 T 细胞杀伤”", 15, color(WHITE, a0), "sans", anchor="mm")

    label(draw, (dx_t + 118, 440), "词面陷阱 d-（难负样本）", 16, color(CORAL, a0), "sans_bold", anchor="mm")
    label(draw, (dx_t + 118, 468), "“抗肿瘤免疫疗法简史”", 15, color(MUTED, a0), "sans", anchor="mm")

    if step >= 1:
        a1 = p if step == 1 else 1.0
        label(draw, (92, 524), "对比训练秘诀：批内随机负样本 + BM25 困难负样本", 17, color(GOLD, a1), "sans_bold")
        label(draw, (92, 556), "拉近跨词表同义表达，把同词假段落强行推远", 16, color(MUTED, a1), "sans")

    # Right chart (x=668..1104): Empirical 300-doc corpus retrieval bar chart
    box = (668, 298, 1104, 512)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.18, "词面基线"), (0.50, "批内 InfoNCE"), (0.83, "+ 困难负样本")],
        y_ticks=[(0.0, "0%"), (0.50, "50%"), (1.0, "100%")],
        x_label="",
        y_label="百分比 (%)",
    )
    label(draw, (668, 212), "300 篇含干扰库实测（150 条同义查询）", 19, WHITE, "sans_bold")

    raw_m = rag["raw_lexical"]
    inb_m = rag["infonce_inbatch"]
    hrd_m = rag["infonce_hardneg"]
    groups = [
        (0.18, raw_m["recall_at_1"], raw_m["decoy_fooled_pct"], 0),
        (0.50, inb_m["recall_at_1"], inb_m["decoy_fooled_pct"], 2),
        (0.83, hrd_m["recall_at_1"], hrd_m["decoy_fooled_pct"], 2),
    ]

    def _paint_rag_bars(d, m, s):
        bw = 42
        for ratio, r1, dec, min_st in groups:
            if step < min_st:
                continue
            vis = p if step == min_st else 1.0
            cx = x0 + ratio * (x1 - x0)
            # Recall@1 bar (MINT)
            h1 = (r1 / 100.0) * (y1 - y0) * vis
            d.rounded_rectangle((*m(cx - bw - 4, y1 - h1), *m(cx - 4, y1)), radius=4 * s, fill=(*MINT, int(235 * vis)))
            # Decoy fooled bar (CORAL)
            h2 = (dec / 100.0) * (y1 - y0) * vis
            d.rounded_rectangle((*m(cx + 4, y1 - h2), *m(cx + bw + 4, y1)), radius=4 * s, fill=(*CORAL, int(225 * vis)))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_rag_bars)

    # Bar value annotations
    for ratio, r1, dec, min_st in groups:
        if step < min_st:
            continue
        vis = p if step == min_st else 1.0
        cx = x0 + ratio * (x1 - x0)
        y_r1 = y1 - (r1 / 100.0) * (y1 - y0) * vis - 16
        y_dc = y1 - (dec / 100.0) * (y1 - y0) * vis - 16
        label(draw, (cx - 25, y_r1), f"{r1:.1f}%", 15, color(MINT, vis), "sans_bold", anchor="mm")
        label(draw, (cx + 25, y_dc), f"{dec:.1f}%", 15, color(CORAL, vis), "sans_bold", anchor="mm")

    # Legend cleanly at top-right of chart with generous clearance above 98.0% bar label
    label(draw, (1104, 238), "绿：首条命中 Recall@1   红：被假段落误导", 15, MUTED, "sans", anchor="rt")
    if step >= 2:
        label(draw, (668, 566), "困难负样本：首条命中 20%→98%，误导压至 2%", 16, color(GOLD, p), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: Bio-Multimodal Foundation Models (ProtST, MoleculeSTM, CONCH, BLEEP)
# ---------------------------------------------------------------------------
def draw_bio_multimodal_bridge(draw, step, elapsed, t):
    heading(draw, "生命跨模态：蛋白、分子与病理切片", size=42)
    subheading(draw, "用同一套 InfoNCE 方程，把生命科学割裂的模态孤岛连成统一大陆", "ICML 2023 · Nat. Mach. Intell. 2023 · Nat. Med. 2024")

    p = progress(elapsed, 0.55)

    tracks = [
        {
            "min_step": 1,
            "y": 274,
            "name": "ProtST",
            "venue": "ICML 2023 Oral",
            "mod_a": "蛋白序列 (ESM)",
            "mod_b": "功能文献 (PubMedBERT)",
            "scale": "54.9 万配对",
            "cap": "自然语言零样本检索未知蛋白功能",
            "col": BLUE,
        },
        {
            "min_step": 2,
            "y": 386,
            "name": "MoleculeSTM",
            "venue": "Nat. Mach. Intell. 2023",
            "mod_a": "分子结构图",
            "mod_b": "化学与药物文本",
            "scale": "28 万+ 配对",
            "cap": "以文搜药 + 自然语言指令改药",
            "col": GOLD,
        },
        {
            "min_step": 3,
            "y": 498,
            "name": "CONCH & BLEEP",
            "venue": "Nat. Med. 2024 / NeurIPS 2023",
            "mod_a": "H&E 病理切片",
            "mod_b": "病理报告 / 空间转录组",
            "scale": "117 万+ 图文",
            "cap": "病理零样本诊断 & 看切片推空间基因",
            "col": MINT,
        },
    ]

    # Column header labels (subtle, no boxes)
    label(draw, (168, 214), "代表基础模型", 17, MUTED, "sans_bold", anchor="mm")
    label(draw, (466, 214), "跨模态对比双塔", 17, MUTED, "sans_bold", anchor="mm")
    label(draw, (910, 214), "临床与科研新范式", 17, MUTED, "sans_bold", anchor="mm")
    draw.line((86, 230, 1110, 230), fill=FAINT, width=1)

    def _paint_tracks(d, m, s):
        for tr in tracks:
            vis = 0.22 if step < tr["min_step"] else (p if step == tr["min_step"] else 1.0)
            yy = tr["y"]
            col_t = tr["col"]
            # Accent left bar
            d.line((*m(88, yy - 34), *m(88, yy + 34)), fill=(*col_t, int(240 * vis)), width=max(3, int(4.5 * s)))
            # Modality A pill & widened Modality B pill joined by glowing InfoNCE double arrow
            d.rounded_rectangle((*m(306, yy - 24), *m(444, yy + 24)), radius=8 * s, fill=(14, 22, 36, int(225 * vis)), outline=(*col_t, int(215 * vis)), width=max(1, int(1.8 * s)))
            d.rounded_rectangle((*m(500, yy - 24), *m(714, yy + 24)), radius=8 * s, fill=(14, 22, 36, int(225 * vis)), outline=(*VIOLET, int(215 * vis)), width=max(1, int(1.8 * s)))

            # Bidirectional InfoNCE link
            draw_arrow_hi(d, m(448, yy - 5), m(496, yy - 5), (*GOLD, int(235 * vis)), width=max(1, int(1.8 * s)), head_len=8 * s)
            draw_arrow_hi(d, m(496, yy + 7), m(448, yy + 7), (*GOLD, int(235 * vis)), width=max(1, int(1.8 * s)), head_len=8 * s)

            # Arrow to capability
            draw_arrow_hi(d, m(718, yy), m(754, yy), (*col_t, int(215 * vis)), width=max(2, int(2.2 * s)), head_len=9 * s)

            # Faint separator below
            if yy < 490:
                d.line((*m(88, yy + 55), *m(1106, yy + 55)), fill=(*FAINT, 130), width=max(1, int(1.0 * s)))

    aa_overlay(draw, (80, 232, 1114, 560), _paint_tracks)

    for tr in tracks:
        vis = 0.26 if step < tr["min_step"] else (p if step == tr["min_step"] else 1.0)
        yy = tr["y"]
        col_t = tr["col"]
        label(draw, (104, yy - 26), tr["name"], 22, color(col_t, vis), "sans_bold")
        label(draw, (104, yy + 4), tr["venue"], 14, color(MUTED, vis), "sans")
        label(draw, (104, yy + 24), tr["scale"], 15, color(GOLD, vis), "sans_bold")

        label(draw, (375, yy), tr["mod_a"], 15, color(WHITE, vis), "sans_bold", anchor="mm")
        label(draw, (607, yy), tr["mod_b"], 15, color(WHITE, vis), "sans_bold", anchor="mm")
        label(draw, (472, yy - 24), "InfoNCE", 13, color(GOLD, vis), "math_bold", anchor="mm")

        label(draw, (764, yy - 12), tr["cap"], 18, color(WHITE, vis), "sans_bold")
        if tr["min_step"] == 1:
            label(draw, (764, yy + 16), "同一语义空间打通序列进化与生物医学知识", 15, color(MUTED, vis), "sans")
        elif tr["min_step"] == 2:
            label(draw, (764, yy + 16), "例：按“提高水溶性”在隐空间定向编辑先导分子", 15, color(MUTED, vis), "sans")
        else:
            label(draw, (764, yy + 16), "低成本切片推理昂贵空间基因，保留组织异质性", 15, color(MUTED, vis), "sans")

    if step == 0:
        label(draw, (592, 574), "生命科学四大模态原本互不相通，对比学习首次搭起统一语义桥梁", 18, color(GOLD, p), "sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 10: Empirical Bio Simulation — H&E Pathology <-> Spatial Transcriptomics
# ---------------------------------------------------------------------------
def draw_bio_crossmodal_sim(draw, step, elapsed, t):
    heading(draw, "实测：病理切片与空间转录组对齐", size=42)
    subheading(draw, "480 肿瘤微环境空间点位 × 160 基因（35% 脱落）· BLEEP 风格双塔对比实测", "教学仿真（sim_check.py, seed=20264506）")

    p = progress(elapsed, 0.55)
    bio = sim_data()["bio_spatial_alignment"]
    mat_b = bio["before"]["heatmap_12"]
    mat_a = bio["after"]["heatmap_12"]

    # Left half (x=86..588): Side-by-side 12x12 heatmaps (Before vs After)
    n_g = 12
    cell = 17.5
    mw = int(round(n_g * cell))  # 210 px
    bx0, by0 = 104, 272
    ax0, ay0 = 356, 272

    def _paint_heatmaps(d, m, s):
        # Before alignment heatmap (always shown from step >= 0, emphasized at step 1)
        al_b = p if step == 0 else 1.0
        for r in range(n_g):
            for c in range(n_g):
                col_c = colormap_sim(mat_b[r][c])
                x_a, y_a = bx0 + c * cell, by0 + r * cell
                d.rectangle((*m(x_a + 1, y_a + 1), *m(x_a + cell - 1, y_a + cell - 1)), fill=(*col_c, int(245 * al_b)))
        d.rectangle((*m(bx0, by0), *m(bx0 + mw, by0 + mw)), outline=(*CORAL, int(190 * al_b)), width=max(1, int(1.8 * s)))

        # After alignment heatmap (animates smoothly from before -> after at step >= 2)
        blend = 0.0 if step < 2 else (p if step == 2 else 1.0)
        al_a = 0.30 if step < 2 else 1.0
        for r in range(n_g):
            for c in range(n_g):
                v = mat_b[r][c] * (1.0 - blend) + mat_a[r][c] * blend
                col_c = colormap_sim(v)
                x_a, y_a = ax0 + c * cell, ay0 + r * cell
                d.rectangle((*m(x_a + 1, y_a + 1), *m(x_a + cell - 1, y_a + cell - 1)), fill=(*col_c, int(245 * al_a)))
        d.rectangle((*m(ax0, ay0), *m(ax0 + mw, ay0 + mw)), outline=(*MINT, int(220 * al_a)), width=max(1, int(2.0 * s)))

        # 4 subtle 3x3 niche block guides on After heatmap
        if step >= 2:
            for b_idx in range(4):
                gx0 = ax0 + b_idx * 3 * cell
                gy0 = ay0 + b_idx * 3 * cell
                d.rectangle((*m(gx0, gy0), *m(gx0 + 3 * cell, gy0 + 3 * cell)), outline=(*GOLD, int(175 * blend)), width=max(1, int(1.4 * s)))

        # Arrow between Before and After
        draw_arrow_hi(d, m(bx0 + mw + 6, by0 + mw * 0.5), m(ax0 - 6, ay0 + mw * 0.5), (*GOLD, int(230 * (1.0 if step >= 2 else 0.35))), width=max(2, int(2.2 * s)), head_len=9 * s)

    aa_overlay(draw, (96, 260, 580, 496), _paint_heatmaps)

    label(draw, (bx0 + mw * 0.5, 246), "对齐前（12×12）", 18, CORAL, "sans_bold", anchor="mm")
    label(draw, (ax0 + mw * 0.5, 246), "对称 InfoNCE 对齐后", 18, MINT if step >= 2 else MUTED, "sans_bold", anchor="mm")

    # Metrics beneath heatmaps
    label(draw, (bx0 + mw * 0.5, 502), f"Recall@10 = {bio['before']['recall_at_10']:.1f}%", 17, CORAL, "sans_bold", anchor="mm")
    label(draw, (bx0 + mw * 0.5, 528), f"零样本分型 {bio['before']['zeroshot_niche_acc']:.1f}%", 15, MUTED, "sans", anchor="mm")

    al_at = p if step == 2 else (1.0 if step > 2 else 0.35)
    label(draw, (ax0 + mw * 0.5, 502), f"Recall@10 = {bio['after']['recall_at_10']:.1f}% (11.2×)", 17, color(MINT, al_at), "sans_bold", anchor="mm")
    label(draw, (ax0 + mw * 0.5, 528), f"零样本分型 {bio['after']['zeroshot_niche_acc']:.1f}%", 15, color(GOLD, al_at), "sans_bold", anchor="mm")

    label(draw, (335, 566), "4 大肿瘤微区域：肿瘤核心 · 免疫浸润 · 间质纤维 · 缺氧坏死", 15, MUTED, "sans", anchor="mm")

    # Right half (x=646..1104): Marker gene expression prediction correlation (BLEEP vs Ridge)
    box_r = (666, 286, 1104, 512)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.14, "EPCAM"), (0.38, "CD3D"), (0.62, "COL1A1"), (0.86, "VEGFA")],
        y_ticks=[(0.0, "0.0"), (0.50, "0.50"), (1.0, "1.00")],
        x_label="",
        y_label="相关系数 r",
    )
    label(draw, (666, 220), "四大经典标志基因空间表达预测", 19, WHITE if step >= 3 else MUTED, "sans_bold")

    markers = bio["marker_genes"]
    vis_r = p if step == 3 else (0.28 if step < 3 else 1.0)

    def _paint_gene_bars(d, m, s):
        bw = 26
        x_ratios = [0.14, 0.38, 0.62, 0.86]
        for ratio, mg in zip(x_ratios, markers):
            cx = rx0 + ratio * (rx1 - rx0)
            hr = mg["r_ridge"] * (ry1 - ry0) * vis_r
            hb = mg["r_bleep"] * (ry1 - ry0) * vis_r
            # Ridge linear MSE baseline (CORAL)
            d.rounded_rectangle((*m(cx - bw - 3, ry1 - hr), *m(cx - 3, ry1)), radius=4 * s, fill=(*CORAL, int(215 * vis_r)))
            # BLEEP shared-space NN prediction (MINT)
            d.rounded_rectangle((*m(cx + 3, ry1 - hb), *m(cx + bw + 3, ry1)), radius=4 * s, fill=(*MINT, int(240 * vis_r)))

    aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_gene_bars)

    x_ratios = [0.14, 0.38, 0.62, 0.86]
    for ratio, mg in zip(x_ratios, markers):
        cx = rx0 + ratio * (rx1 - rx0)
        yr_t = ry1 - mg["r_ridge"] * (ry1 - ry0) * vis_r - 14
        yb_t = ry1 - mg["r_bleep"] * (ry1 - ry0) * vis_r - 14
        label(draw, (cx - 16, yr_t), f"{mg['r_ridge']:.2f}", 14, color(CORAL, vis_r), "sans", anchor="mm")
        label(draw, (cx + 16, yb_t), f"{mg['r_bleep']:.2f}", 14, color(MINT, vis_r), "sans_bold", anchor="mm")

    label(draw, (1104, 246), "红：直接线性回归   绿：共享空间近邻(BLEEP)", 15, color(MUTED, vis_r), "sans", anchor="rt")
    if step >= 3:
        label(
            draw,
            (666, 566),
            f"平均 r：{bio['mean_marker_r_ridge']:.3f} → {bio['mean_marker_r_bleep']:.3f}（CD3D 达 0.856，全胜）",
            16,
            color(GOLD, p),
            "sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 11: Unified 4-Pillar Blueprint + S4E06 Teaser
# ---------------------------------------------------------------------------
def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图：对比学习的统一法则", size=42)
    subheading(draw, "从绕开配分函数到生命跨模态对齐：同一套统计骨架的四重演进", "钟形之外 · S4E05 全景复盘")

    p = progress(elapsed, 0.55)

    pillars = [
        ("① 2010 NCE", "绕开配分函数", "真假对比分类\nlog Z 化为标量 c\n误差仅 2.06%", BLUE),
        ("② 2018 InfoNCE", "互信息严格下界", "I(X;Y) ≥ log N - L\n超球面对齐+均匀\n防止表示坍缩", GOLD),
        ("③ AI 大模型", "温度与大 Batch", "SimCLR / CLIP\nRAG 难负样本检索\n命中 20%→98%", VIOLET),
        ("④ 生命科学", "跨模态统一语言", "ProtST / MoleculeSTM\nCONCH & BLEEP\n切片推空间基因", MINT),
    ]

    xs = [192, 442, 692, 942]
    top_y, bot_y = 248, 466

    def _paint_pillars(d, m, s):
        for idx, (_, _, _, col_p) in enumerate(pillars):
            vis = progress(elapsed - idx * 0.08, 0.45) if step == 0 else 1.0
            cx = xs[idx]
            # Minimalist 3B1B dark-stage column: glowing top color bar only, no closed box borders
            d.line((*m(cx - 88, top_y), *m(cx + 88, top_y)), fill=(*col_p, int(240 * vis)), width=max(3, int(3.4 * s)))
            if idx < 3:
                draw_arrow_hi(d, m(cx + 98, (top_y + bot_y) * 0.5), m(xs[idx + 1] - 98, (top_y + bot_y) * 0.5), (*FAINT, int(220 * vis)), width=max(2, int(2.0 * s)), head_len=9 * s)

    aa_overlay(draw, (80, 236, 1060, 480), _paint_pillars)

    for idx, (tag, title_p, body_p, col_p) in enumerate(pillars):
        vis = progress(elapsed - idx * 0.08, 0.45) if step == 0 else 1.0
        cx = xs[idx]
        label(draw, (cx, top_y + 28), tag, 18, color(col_p, vis), "sans_bold", anchor="mm")
        label(draw, (cx, top_y + 62), title_p, 21, color(WHITE, vis), "sans_bold", anchor="mm")
        for line_i, line_txt in enumerate(body_p.split("\n")):
            label(draw, (cx, top_y + 108 + line_i * 34), line_txt, 17, color(MUTED if line_i < 2 else GOLD, vis), "sans", anchor="mm")

    # Teaser for S4E06 at bottom (step >= 1)
    if step >= 1:
        a1 = p
        draw.line((98, 504, 1036, 504), fill=FAINT, width=1)
        label(draw, (98, 524), "下集预告 · S4E06", 19, color(GOLD, a1), "sans_bold")
        label(draw, (286, 524), "《大模型的 Scaling Laws：算力、数据与幂律》", 22, color(WHITE, a1), "serif_heavy")
        label(draw, (98, 560), "当模型参数、数据与算力同步放大一万倍，为什么损失曲线会服从优雅的幂律？", 17, color(MUTED, a1), "sans")


# ---------------------------------------------------------------------------
# Scene 12: Outro — Minimalist Hypersphere Emblem + Philosophical Quote
# ---------------------------------------------------------------------------
def draw_outro(draw, step, elapsed, t):
    p = progress(elapsed, 0.70)

    def _paint_emblem(d, m, s):
        draw_hypersphere_emblem_hi(d, m, s, 640, 286, r=122, phase=t * 0.32, alpha=p if step == 0 else 1.0)

    aa_overlay(draw, (460, 120, 820, 452), _paint_emblem)

    a0 = p if step == 0 else 1.0
    label(draw, (640, 456), "“表象千差万别，", 34, color(WHITE, a0), "serif_heavy", anchor="mm")
    label(draw, (640, 508), "共同的语义，终会在对比的引力中彼此认出。”", 34, color(GOLD, a0), "serif_heavy", anchor="mm")

    if step >= 1:
        a1 = p
        label(draw, (640, 568), "钟形之外  ·  BeyondTheBell  ·  S4E05", 20, color(BLUE, a1), "sans_bold", anchor="mm")
