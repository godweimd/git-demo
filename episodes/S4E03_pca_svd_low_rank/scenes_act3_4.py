"""Act III, Act IV, Takeaway, and Outro scene drawers for S4E03:
PCA, SVD & the Low-Rank World.

Scenes:
  7.  lora_intrinsic_rank      — Dense 175B update vs LoRA bottleneck BA (A~N, B=0, merge W0+BA)
  8.  lora_gpt3_and_sim        — Published GPT-3 175B Table 4 (Hu 2022) + d=64 rank-r U-curve sim
  9.  scrna_svd_mp_law         — 400x800 scRNA-seq MP bulk dome + Gavish-Donoho threshold & 5 spikes
  10. scrna_alra_gene_modules  — ALRA negative-tail mirror threshold (0.3%->95%) + V gene modules & U cells
  11. takeaway                 — Four-pillar synthesis + S4E04 Attention/Kernel Regression teaser
  12. outro                    — Pure-black stage + breathing SVD singular-axis emblem & closing quote
"""

import math
import numpy as np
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
    colormap_value,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_svd_emblem_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: LLM Fine-Tuning Bottleneck & LoRA Architecture
# ---------------------------------------------------------------------------
def draw_lora_intrinsic_rank(draw, step, elapsed, t):
    heading(draw, "大模型微调之谜与 LoRA 低秩骨架", size=44)
    subheading(draw, "冻结满秩预训练权重 W0，只把增量 ΔW 拆成两块瘦矩阵 BA", "Aghajanyan 2021 · Hu et al. 2022")

    p = progress(elapsed, 0.60)

    # Left panel: Dense Full Fine-Tuning (W0 + full d x d Delta W)
    # Right panel: LoRA Low-Rank Bypass (W0 frozen + A(r x d) -> B(d x r))
    def _paint_arch(d, m, s):
        # --- LEFT: Full Fine-Tuning Matrix ---
        lx0, ly0, lx1, ly1 = 104, 246, 326, 468
        # Giant dense square grid for Delta W (12288 x 12288)
        d.rectangle((*m(lx0, ly0), *m(lx1, ly1)), fill=(*CORAL, 36), outline=(*CORAL, 225), width=max(2, int(2.4 * s)))
        # Subtle dense matrix mesh lines
        for k in range(1, 8):
            gx = lx0 + (lx1 - lx0) * (k / 8.0)
            gy = ly0 + (ly1 - ly0) * (k / 8.0)
            d.line((*m(gx, ly0), *m(gx, ly1)), fill=(*CORAL, 55), width=max(1, int(1.0 * s)))
            d.line((*m(lx0, gy), *m(lx1, gy)), fill=(*CORAL, 55), width=max(1, int(1.0 * s)))

        # Center divider arrow (step >= 2)
        if step >= 2:
            draw_arrow_hi(d, m(368, 358), m(468, 358), (*GOLD, int(235 * (p if step == 2 else 1.0))), width=max(2, int(2.8 * s)), head_len=12 * s)

        # --- RIGHT: LoRA Dual-Path Diagram (step >= 2, dimmed preview at step 1) ---
        if step >= 1:
            ra = 0.25 if step == 1 else (p if step == 2 else 1.0)
            # Input vector x at bottom (cx = 768, y = 514) -> splits left into W0 and right into A -> B
            # Wait: keep horizontal flow left->right so vertical space stays super clean and clear of mascot!
            # Flow: Input x (512, 358) -> top branch Frozen W0 (680, 274) -> sum (+) (940, 358) -> output h (1055, 358)
            #                          -> bottom branch A (r x d) (654, 444) -> bottleneck r (744, 444) -> B (d x r) (834, 444) -> sum (+)

            # Frozen W0 block (blue outline, cool frost fill)
            wx0, wy0, wx1, wy1 = 626, 232, 856, 314
            d.rectangle((*m(wx0, wy0), *m(wx1, wy1)), fill=(*BLUE, int(26 * ra)), outline=(*BLUE, int(215 * ra)), width=max(2, int(2.2 * s)))

            # LoRA A trapezoid (down-projection d -> r)
            a_poly = [m(608, 404), m(724, 428), m(724, 464), m(608, 488)]
            d.polygon(a_poly, fill=(*BLUE, int(44 * ra)), outline=(*BLUE, int(235 * ra)))
            d.line(a_poly + [a_poly[0]], fill=(*BLUE, int(235 * ra)), width=max(2, int(2.2 * s)))

            # Bottleneck glowing r-node
            d.rectangle((*m(734, 428), *m(754, 464)), fill=(*VIOLET, int(195 * ra)), outline=(*GOLD, int(245 * ra)), width=max(2, int(2.0 * s)))

            # LoRA B trapezoid (up-projection r -> d)
            b_poly = [m(764, 428), m(880, 404), m(880, 488), m(764, 464)]
            d.polygon(b_poly, fill=(*MINT, int(44 * ra)), outline=(*MINT, int(235 * ra)))
            d.line(b_poly + [b_poly[0]], fill=(*MINT, int(235 * ra)), width=max(2, int(2.2 * s)))

            # Arrows from x -> W0 and x -> A
            px_in = (522, 358)
            d.ellipse((*m(px_in[0] - 6, px_in[1] - 6), *m(px_in[0] + 6, px_in[1] + 6)), fill=(*WHITE, int(240 * ra)))
            draw_arrow_hi(d, m(528, 352), m(620, 276), (*BLUE, int(215 * ra)), width=max(2, int(2.2 * s)), head_len=9 * s)
            draw_arrow_hi(d, m(528, 364), m(602, 444), (*MINT, int(235 * ra)), width=max(2, int(2.4 * s)), head_len=9 * s)

            # Sum circle (+)
            pc_sum = (962, 358)
            d.ellipse((*m(pc_sum[0] - 20, pc_sum[1] - 20), *m(pc_sum[0] + 20, pc_sum[1] + 20)),
                      fill=(*INK, 255), outline=(*GOLD, int(245 * ra)), width=max(2, int(2.4 * s)))
            d.line((*m(pc_sum[0] - 8, pc_sum[1]), *m(pc_sum[0] + 8, pc_sum[1])), fill=(*GOLD, int(245 * ra)), width=max(2, int(2.4 * s)))
            d.line((*m(pc_sum[0], pc_sum[1] - 8), *m(pc_sum[0], pc_sum[1] + 8)), fill=(*GOLD, int(245 * ra)), width=max(2, int(2.4 * s)))

            # Arrows from W0 -> (+) and B -> (+) and (+) -> h
            draw_arrow_hi(d, m(862, 276), m(944, 344), (*BLUE, int(215 * ra)), width=max(2, int(2.2 * s)), head_len=9 * s)
            draw_arrow_hi(d, m(886, 444), m(944, 372), (*MINT, int(235 * ra)), width=max(2, int(2.4 * s)), head_len=9 * s)
            draw_arrow_hi(d, m(986, 358), m(1062, 358), (*GOLD, int(245 * ra)), width=max(2, int(2.8 * s)), head_len=10 * s)

            # Animated pulse dot traveling along the LoRA bypass at step >= 2
            if step >= 2:
                u_p = (t * 0.65) % 1.0
                if u_p < 0.35:
                    uu = u_p / 0.35
                    qx, qy = 528 + (666 - 528) * uu, 364 + (446 - 364) * uu
                elif u_p < 0.70:
                    uu = (u_p - 0.35) / 0.35
                    qx, qy = 666 + (822 - 666) * uu, 446
                else:
                    uu = (u_p - 0.70) / 0.30
                    qx, qy = 822 + (944 - 822) * uu, 446 + (372 - 446) * uu
                d.ellipse((*m(qx - 5.5, qy - 5.5), *m(qx + 5.5, qy + 5.5)), fill=(*GOLD, 255))

    aa_overlay(draw, (88, 220, 1085, 515), _paint_arch)

    # Left annotations
    label(draw, (215, 224), "全量微调增量 ΔW", 20, CORAL, role="sans_bold", anchor="mm")
    label(draw, (215, 342), "d × d 稠密矩阵", 20, WHITE, role="sans_bold", anchor="mm")
    label(draw, (215, 372), "12,288 × 12,288", 17, GOLD, role="math_bold", anchor="mm")
    label(draw, (215, 400), "单层 1.51 亿参数", 16, CORAL, role="sans", anchor="mm")
    label(draw, (215, 494), "GPT-3 175B 全量微调", 17, WHITE, role="sans_bold", anchor="mm")
    label(draw, (215, 520), "仅优化器显存 ≈ 1.2 TB", 16, CORAL, role="sans_bold", anchor="mm")

    if step == 1:
        # Intrinsic dimension callout
        label(draw, (750, 224), "2021 Aghajanyan 等（ACL）内在维度发现", 21, GOLD, role="sans_bold", anchor="mm")
        label(draw, (750, 524), "预训练大模型越强 → 下游微调所需内在维度越低（仅数百自由度即可达 90% 效果）", 17, MINT, role="sans_bold", anchor="mm")

    if step >= 2:
        label(draw, (418, 332), "低秩拆解", 16, GOLD, role="sans_bold", anchor="mm")
        label(draw, (498, 358), "x", 24, WHITE, role="math_it", anchor="rm")
        label(draw, (1076, 358), "h", 24, GOLD, role="math_it", anchor="lm")
        label(draw, (741, 260), "预训练权重  W0", 20, BLUE, role="sans_bold", anchor="mm")
        label(draw, (741, 288), "（满秩 · 彻底冻结）", 15, MUTED, role="sans", anchor="mm")
        label(draw, (662, 446), "A (r×d)", 17, WHITE, role="math_bold", anchor="mm")
        formula(draw, (744, 412), r"r \ll d", 18, GOLD, anchor="mm")
        label(draw, (826, 446), "B (d×r)", 17, WHITE, role="math_bold", anchor="mm")
        label(draw, (744, 510), "可训练参数量：2dr ≪ d²（r=4 时单层压缩 1,536 倍！）", 17, MINT, role="sans_bold", anchor="mm")

    if step >= 3:
        # Initialization & zero-latency merge equations at bottom left/center (clear of mascot & no W_0 confusion!)
        formula(draw, (104, 574), r"A \sim \mathcal{N}(0,\sigma^2),\;\; B = 0 \;\Rightarrow\; \Delta W = BA = 0", 22, BLUE, anchor="lm")
        formula(draw, (630, 574), r"W' = W_0 + \frac{\alpha}{r} B A \quad (\text{推理零延迟})", 22, GOLD, anchor="lm")


# ---------------------------------------------------------------------------
# Scene 8: GPT-3 175B Real Benchmarks + Low-Rank Regularization Simulation
# ---------------------------------------------------------------------------
def draw_lora_gpt3_and_sim(draw, step, elapsed, t):
    heading(draw, "LoRA 实测：万倍压缩为何反超全量？", size=44)
    subheading(draw, "左：Hu et al. (ICLR 2022) GPT-3 175B 真实战绩   右：d=64 有限样本微调仿真", "Low-Rank = Structural Regularization")

    p = progress(elapsed, 0.60)
    lr = sim_data()["lora"]
    tab = lr["gpt3_table4"]
    r_res = lr["rank_results"]

    # Left panel: Published GPT-3 175B 3-benchmark comparison (Full FT vs LoRA 37.7M vs LoRA 4.7M)
    label(draw, (96, 218), "GPT-3 175B 三大榜单（Hu et al., Table 4）", 19, GOLD, role="sans_bold", anchor="lt")

    # Clean horizontal benchmark bars for 3 tasks: WikiSQL, MNLI-m, SAMSum R1
    tasks = [
        ("WikiSQL (%)", 73.8, 74.0, 73.4, 68.0, 76.0),
        ("MNLI-m (%)", 89.5, 91.6, 91.7, 86.0, 93.5),
        ("SAMSum R1", 52.0, 53.4, 53.8, 48.0, 55.5),
    ]
    # Legend above bars
    label(draw, (96, 254), "■ 全量 175.3B (100%)", 15, CORAL, role="sans_bold", anchor="lt")
    label(draw, (286, 254), "■ LoRA 37.7M (0.02%)", 15, BLUE, role="sans_bold", anchor="lt")
    label(draw, (96, 276), "■ LoRA 4.7M (0.0027% · 压缩超 37,000 倍)", 15, MINT, role="sans_bold", anchor="lt")

    bx0, bx1 = 216, 514
    bar_h = 18

    def _paint_gpt3(d, m, s):
        grow = p if step <= 1 else 1.0
        for t_idx, (tname, v_ft, v_l2, v_l1, vmin, vmax) in enumerate(tasks):
            base_y = 312 + t_idx * 88
            vals = [(v_ft, CORAL), (v_l2, BLUE), (v_l1, MINT)]
            for b_i, (val, col_b) in enumerate(vals):
                y = base_y + b_i * (bar_h + 5)
                frac = max(0.08, (val - vmin) / (vmax - vmin)) * grow
                x_end = bx0 + (bx1 - bx0) * frac
                d.rectangle((*m(bx0, y), *m(x_end, y + bar_h)), fill=(*col_b, 225))
            d.line((*m(bx0, base_y - 4), *m(bx0, base_y + 3 * (bar_h + 5) - 2)), fill=(*FAINT, 210), width=max(1, int(1.6 * s)))

    aa_overlay(draw, (204, 300, 530, 574), _paint_gpt3)

    for t_idx, (tname, v_ft, v_l2, v_l1, vmin, vmax) in enumerate(tasks):
        base_y = 312 + t_idx * 88
        label(draw, (206, base_y + 32), tname, 16, WHITE, role="sans_bold", anchor="rm")
        for b_i, (val, col_b) in enumerate(((v_ft, CORAL), (v_l2, BLUE), (v_l1, MINT))):
            y = base_y + b_i * (bar_h + 5) + bar_h * 0.5
            frac = max(0.08, (val - vmin) / (vmax - vmin))
            x_end = bx0 + (bx1 - bx0) * frac
            label(draw, (x_end + 8, y), f"{val:.1f}", 15, col_b, role="math_bold", anchor="lm")

    if step >= 1:
        label(draw, (96, 580), "仅用万分之 0.27 参数：MNLI 反超 +2.2%，摘要 +1.8", 16, MINT, role="sans_bold", anchor="lt")

    # Right panel (steps 2 & 3): Deterministic d=64, r*=4, n=180 Rank vs Test/Train MSE U-Curve
    ra = 0.28 if step < 2 else (p if step == 2 else 1.0)
    label(draw, (618, 212), "有限样本微调仿真（d=64, 真秩 r*=4, n=180）", 19, color(BLUE if step >= 2 else MUTED, ra), role="sans_bold", anchor="lt")

    # Exact log10 y-mapping: [-2.0 (0.01) to +0.65 (~4.47)], tick positions computed strictly by log10!
    ymin_l, ymax_l = -2.0, 0.65
    y_span_l = ymax_l - ymin_l
    gbox = (648, 282, 1086, 488)
    gx0, gy0, gx1, gy1 = gbox
    draw_axis(
        draw,
        gbox,
        x_ticks=[(i / (len(r_res) - 1), f"r={row['rank']}") for i, row in enumerate(r_res)],
        y_ticks=[
            (0.0, "0.01"),
            ((math.log10(0.10) - ymin_l) / y_span_l, "0.10"),
            ((math.log10(1.00) - ymin_l) / y_span_l, "1.0"),
            ((math.log10(4.00) - ymin_l) / y_span_l, "4.0"),
        ],
        x_label="LoRA 秩 r",
        y_label="MSE (对数尺度)",
    )

    def _y_log(val):
        lv = math.log10(max(0.01, float(val)))
        return gy1 - (gy1 - gy0) * ((lv - ymin_l) / y_span_l)

    def _paint_sim(d, m, s):
        n_r = len(r_res)
        pts_tr = []
        pts_te = []
        for i, row in enumerate(r_res):
            xi = gx0 + (gx1 - gx0) * (i / (n_r - 1))
            pts_tr.append(m(xi, _y_log(row["train_mse"])))
            pts_te.append(m(xi, _y_log(row["test_mse"])))

        # Train MSE curve (dashed blue, includes observation noise floor)
        for i in range(n_r - 1):
            draw_dashed_line(d, pts_tr[i], pts_tr[i + 1], (*BLUE, int(195 * ra)), width=max(2, int(2.0 * s)), dash=int(7 * s), gap=int(5 * s))

        # Test Signal MSE glowing curve (GOLD)
        draw_glow_polyline_hi(d, pts_te, GOLD, s, width=3.0, alpha=int(245 * ra), glow=(step >= 2))

        for i, row in enumerate(r_res):
            xi = gx0 + (gx1 - gx0) * (i / (n_r - 1))
            yt = _y_log(row["test_mse"])
            col_pt = MINT if row["rank"] == 4 else (CORAL if row["rank"] == 64 else GOLD)
            rad = 7.0 if row["rank"] in (4, 64) else 4.5
            d.ellipse((*m(xi - rad, yt - rad), *m(xi + rad, yt + rad)), fill=(*col_pt, int(250 * ra)))

        # Vertical highlight at optimal r=4 + clean leader lines to callouts (zero line-text collision!)
        if step >= 3:
            x4 = gx0 + (gx1 - gx0) * (2 / (n_r - 1))
            y4 = _y_log(r_res[2]["test_mse"])
            draw_dashed_line(d, m(x4, gy0), m(x4, gy1), (*MINT, 185), width=max(1, int(1.6 * s)), dash=int(6 * s), gap=int(5 * s))
            # Leader from open bottom-left callout box -> r=4 mint dot
            draw_arrow_hi(d, m(756, 456), m(x4 - 9, y4 - 1), (*MINT, 225), width=max(1, int(1.8 * s)), head_len=7 * s)
            # Leader from upper-right coral callout -> r=64 coral dot
            x64 = gx1
            y64 = _y_log(r_res[-1]["test_mse"])
            draw_arrow_hi(d, m(x64 - 22, 356), m(x64 - 3, y64 - 9), (*CORAL, 225), width=max(1, int(1.8 * s)), head_len=7 * s)

    aa_overlay(draw, (gx0 - 12, gy0 - 12, gx1 + 12, gy1 + 12), _paint_sim)

    # Clear metric definitions (noisy train vs clean signal test MSE) in open top-right area
    label(draw, (gx1 - 4, gy0 + 4), "— 无噪测试信号 MSE（先降后升）", 14, color(GOLD, ra), role="sans_bold", anchor="rt")
    label(draw, (gx1 - 4, gy0 + 24), "-- 含噪训练 MSE（单调逼近噪底）", 14, color(BLUE, ra), role="sans", anchor="rt")

    if step >= 3:
        # Placed cleanly in empty bottom-left space (below r=1, r=2 curve!)
        label(draw, (658, 430), "最优 r=4 (12.5%)", 15, MINT, role="sans_bold", anchor="lt")
        label(draw, (658, 452), "测试 MSE = 0.0182", 14, MINT, role="math_bold", anchor="lt")

        # Placed cleanly above r=64 blue/gold curves with leader arrow pointing down
        label(draw, (gx1 - 4, 332), "全量过拟合 0.0990 (5.4×)", 15, CORAL, role="sans_bold", anchor="rt")

        # Bottom summary left of mascot
        label(draw, (844, 574), "低秩约束 = 几何正则化：锁住真信号，挡住样本噪声", 17, GOLD, role="sans_bold", anchor="mm")


# ---------------------------------------------------------------------------
# Scene 9: scRNA-seq Denoising, Marchenko-Pastur Bulk & Gavish-Donoho Threshold
# ---------------------------------------------------------------------------
def draw_scrna_svd_mp_law(draw, step, elapsed, t):
    heading(draw, "单细胞矩阵去噪与 Marchenko–Pastur 边界", size=44)
    subheading(draw, "400 细胞 × 800 基因：如何靠随机矩阵理论精准切掉噪声海？", "Marchenko–Pastur 1967 · Gavish–Donoho 2014")

    p = progress(elapsed, 0.60)
    sc = sim_data()["scrna"]
    top10 = sc["top_10_singular"]
    mp_edge = sc["mp_edge"]
    gd_th = sc["gd_threshold"]
    h_x = sc["hist_centers"]
    h_y = sc["hist_counts"]
    mp_s = sc["mp_curve_s"]
    mp_pdf = sc["mp_curve_pdf"]

    # Left panel: Marchenko-Pastur noise bulk histogram + theoretical dome + GD threshold + 5 biological spikes!
    # We use a crisp split-scale visual:
    # Top-left (y = 236..412): Bulk singular value density histogram (0..26) with MP theoretical curve & GD red/gold cut!
    # Bottom-left (y = 452..578): Top-10 singular values bar chart (showing 5 towering MINT spikes vs 5 tiny CORAL noise bars!)
    hbox = (128, 232, 650, 382)
    hx0, hy0, hx1, hy1 = hbox
    s_lim = 26.0
    pdf_max = max(max(h_y), max(mp_pdf)) * 1.28

    draw_axis(
        draw,
        hbox,
        x_ticks=[(0.0, "0"), (0.25, "6.5"), (0.5, "13"), (gd_th / s_lim, "19.6"), (1.0, "26")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        y_label="噪声奇异值分布",
    )

    def _paint_mp(d, m, s):
        bw = (hx1 - hx0) / len(h_x) * 0.80
        for cx_v, cnt in zip(h_x, h_y):
            if cx_v > s_lim:
                continue
            px = hx0 + (hx1 - hx0) * (cx_v / s_lim)
            bh = (hy1 - hy0) * (cnt / pdf_max)
            d.rectangle((*m(px - bw * 0.5, hy1 - bh), *m(px + bw * 0.5, hy1)), fill=(*CORAL, 125), outline=(*CORAL, 185), width=max(1, int(1.0 * s)))

        # Theoretical MP smooth dome curve (step >= 1)
        if step >= 1:
            a_mp = p if step == 1 else 1.0
            cpts = [m(hx0 + (hx1 - hx0) * (sv / s_lim), hy1 - (hy1 - hy0) * (pv / pdf_max)) for sv, pv in zip(mp_s, mp_pdf) if sv <= s_lim]
            draw_glow_polyline_hi(d, cpts, CORAL, s, width=3.0, alpha=int(245 * a_mp), glow=True)
            # MP upper edge vertical line
            x_mp = hx0 + (hx1 - hx0) * (mp_edge / s_lim)
            draw_dashed_line(d, m(x_mp, hy0), m(x_mp, hy1), (*CORAL, int(230 * a_mp)), width=max(2, int(2.0 * s)), dash=int(6 * s), gap=int(5 * s))

        # Gavish-Donoho optimal hard threshold vertical glowing line (step >= 2)
        if step >= 2:
            a_gd = p if step == 2 else 1.0
            x_gd = hx0 + (hx1 - hx0) * (gd_th / s_lim)
            d.line((*m(x_gd, hy0 - 6), *m(x_gd, hy1)), fill=(*GOLD, int(250 * a_gd)), width=max(2, int(3.0 * s)))

    aa_overlay(draw, (hx0 - 12, hy0 - 14, hx1 + 12, hy1 + 12), _paint_mp)
    if step >= 1:
        label(draw, (hx0 + 18, hy0 - 2), "Marchenko–Pastur 理论噪声海", 16, CORAL, role="sans_bold", anchor="lt")
        x_mp = hx0 + (hx1 - hx0) * (mp_edge / s_lim)
        label(draw, (x_mp - 8, hy0 + 22), f"MP上界 {mp_edge:.1f}", 14, CORAL, role="sans_bold", anchor="rt")
    if step >= 2:
        x_gd = hx0 + (hx1 - hx0) * (gd_th / s_lim)
        label(draw, (x_gd + 8, hy0 + 22), f"GD 阈值 {gd_th:.1f}", 15, GOLD, role="sans_bold", anchor="lt")

    # Bottom-left: Top 10 singular values spectrum showing 5 towering biological spikes!
    sbox = (128, 456, 650, 574)
    sx0, sy0, sx1, sy1 = sbox
    draw_axis(
        draw,
        sbox,
        x_ticks=[((i + 0.5) / 10.0, f"σ{i + 1}") for i in range(10)],
        y_ticks=[(0.0, "0"), (0.5, "90"), (1.0, "180")],
        y_label="前 10 奇异值",
    )

    def _paint_spikes(d, m, s):
        bw = (sx1 - sx0) / 10.0 * 0.58
        for i, val in enumerate(top10):
            cx = sx0 + (sx1 - sx0) * ((i + 0.5) / 10.0)
            bh = (sy1 - sy0) * (val / 180.0)
            is_sig = i < 5
            col_b = MINT if (is_sig and step >= 2) else (BLUE if is_sig else CORAL)
            d.rectangle((*m(cx - bw * 0.5, sy1 - bh), *m(cx + bw * 0.5, sy1)), fill=(*col_b, 230))
        # Horizontal GD threshold line on spike plot
        if step >= 2:
            y_th = sy1 - (sy1 - sy0) * (gd_th / 180.0)
            draw_dashed_line(d, m(sx0, y_th), m(sx1, y_th), (*GOLD, 235), width=max(2, int(2.2 * s)), dash=int(7 * s), gap=int(5 * s))

    aa_overlay(draw, (sx0 - 12, sy0 - 12, sx1 + 12, sy1 + 12), _paint_spikes)
    if step >= 3:
        label(draw, (sx0 + 185, sy0 + 8), "5 根真实生物尖峰（4 免疫 + 1 增殖）", 15, MINT, role="sans_bold", anchor="lt")
        label(draw, (sx1 - 6, sy0 + 78), "σ6 = 16.7 落入噪声海", 15, CORAL, role="sans_bold", anchor="rt")

    # Right panel: Theoretical equations + Denoising RMSE dramatic drop (kept above y=505 on far right!)
    rx = 706
    label(draw, (rx, 224), "随机矩阵理论 · 噪声铁壁与最优截断", 20, GOLD, role="sans_bold", anchor="lt")
    formula(draw, (rx, 274), r"s_{\max}^{\text{MP}} = \sigma(√m + √n) = 16.90", 23, CORAL, anchor="lm")

    if step >= 2:
        formula(draw, (rx, 336), r"\tau^* = \omega(\beta)\cdot y_{\text{med}} = 2.172 \times 9.02 = 19.59", 21, GOLD, anchor="lm")
        label(draw, (rx, 372), "纵横比 β = m/n = 0.5，无需已知噪声标准差 σ！", 16, MUTED, role="sans", anchor="lt")

    if step >= 3:
        # Clean RMSE drop comparison bars (y = 414..500)
        label(draw, (rx, 412), "秩 5 硬阈值去噪实测（RMSE 重构误差）", 18, MINT, role="sans_bold", anchor="lt")
        raw_r, den_r = sc["mp_rmse_raw"], sc["mp_rmse_den"]
        bx_r0, bx_r1 = rx + 114, 1138

        def _paint_rmse(d, m, s):
            w_raw = (bx_r1 - bx_r0) * 0.92 * p
            w_den = (bx_r1 - bx_r0) * 0.92 * (den_r / raw_r) * p
            d.rectangle((*m(bx_r0, 446), *m(bx_r0 + w_raw, 468)), fill=(*CORAL, 215))
            d.rectangle((*m(bx_r0, 478), *m(bx_r0 + w_den, 500)), fill=(*MINT, 240))

        aa_overlay(draw, (bx_r0 - 6, 440, bx_r1 + 10, 508), _paint_rmse)
        label(draw, (bx_r0 - 10, 457), "去噪前", 16, CORAL, role="sans_bold", anchor="rm")
        label(draw, (bx_r0 - 10, 489), "秩 5 去噪", 16, MINT, role="sans_bold", anchor="rm")
        label(draw, (bx_r0 + (bx_r1 - bx_r0) * 0.92 + 8, 457), f"{raw_r:.3f}", 16, CORAL, role="math_bold", anchor="lm")
        label(draw, (bx_r0 + (bx_r1 - bx_r0) * 0.92 * (den_r / raw_r) + 10, 489), f"{den_r:.3f}  (直降 86.3%!)", 16, MINT, role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 10: ALRA Zero-Preserving Imputation & Gene Co-Expression Modules
# ---------------------------------------------------------------------------
def draw_scrna_alra_gene_modules(draw, step, elapsed, t):
    heading(draw, "ALRA 保留生物真零与基因共表达模块", size=44)
    subheading(draw, "负尾镜像阈值区分真零与脱落 · V 矩阵揭示基因模块", "Linderman et al. · Nature Communications 2022")

    p = progress(elapsed, 0.60)
    sc = sim_data()["scrna"]
    am = sc["alra_metrics"]
    z_vals = np.array(am["svd_zero_vals"])
    e_vals = np.array(am["svd_expr_vals"])
    tau = am["example_tau"]

    # Left panel: SVD distribution of marker gene (Bio Zeros centered at 0 vs Expressed cells > 0)
    # Showing negative tail -tau mirrored to +tau!
    dbox = (112, 236, 620, 418)
    dx0, dy0, dx1, dy1 = dbox
    xmin_d, xmax_d = -0.35, 1.45

    def _x_d(v):
        return dx0 + (dx1 - dx0) * ((v - xmin_d) / (xmax_d - xmin_d))

    draw_axis(
        draw,
        dbox,
        x_ticks=[((v - xmin_d) / (xmax_d - xmin_d), f"{v:.1f}") for v in (-0.3, 0.0, 0.5, 1.0, 1.4)],
        y_ticks=[(0.0, "0"), (1.0, "细胞数")],
        x_label="秩 5 SVD 重构表达值",
        y_label="基因 #12 分布",
    )

    # Smooth kernel density curves for biological zeros & expressed cells
    xs_g = np.linspace(xmin_d, xmax_d, 140)
    kde_z = np.mean(np.exp(-0.5 * ((xs_g[:, None] - z_vals[None, :]) / 0.048) ** 2), axis=1)
    kde_e = np.mean(np.exp(-0.5 * ((xs_g[:, None] - e_vals[None, :]) / 0.11) ** 2), axis=1) * 0.58
    kmax = max(float(kde_z.max()), float(kde_e.max())) * 1.28

    def _paint_alra(d, m, s):
        # 1) Subtle thresholded zero-restored zone UNDERNEATH the curves (so symmetric negative tail stays razor-sharp!)
        if step >= 2:
            a_t = p if step == 2 else 1.0
            xp_t = _x_d(tau)
            d.rectangle((*m(dx0, dy0 + 14), *m(xp_t, dy1)), fill=(*GOLD, int(18 * a_t)))

        # 2) Zero vertical axis
        x0_v = _x_d(0.0)
        d.line((*m(x0_v, dy0), *m(x0_v, dy1)), fill=(*FAINT, 210), width=max(1, int(1.6 * s)))

        # 3) Biological zero symmetric ripple curve (CORAL, drawn ON TOP with glow so negative tail is unmistakable!)
        pts_z = [m(_x_d(float(xv)), dy1 - (dy1 - dy0) * float(yv / kmax)) for xv, yv in zip(xs_g, kde_z)]
        d.polygon(pts_z + [m(dx1, dy1), m(dx0, dy1)], fill=(*CORAL, 46))
        draw_glow_polyline_hi(d, pts_z, CORAL, s, width=2.8, alpha=250, glow=True)

        # 4) True expressed cells curve (MINT)
        pts_e = [m(_x_d(float(xv)), dy1 - (dy1 - dy0) * float(yv / kmax)) for xv, yv in zip(xs_g, kde_e)]
        d.polygon(pts_e + [m(dx1, dy1), m(dx0, dy1)], fill=(*MINT, 34))
        draw_glow_polyline_hi(d, pts_e, MINT, s, width=2.8, alpha=245, glow=True)

        # 5) ALRA Mirror Threshold lines at -tau and +tau + mirror arrow (step >= 2)
        if step >= 2:
            a_t = p if step == 2 else 1.0
            xm_t = _x_d(-tau)
            xp_t = _x_d(tau)
            draw_dashed_line(d, m(xm_t, dy0 + 20), m(xm_t, dy1), (*CORAL, int(230 * a_t)), width=max(2, int(2.0 * s)), dash=int(6 * s), gap=int(5 * s))
            d.line((*m(xp_t, dy0 + 8), *m(xp_t, dy1)), fill=(*GOLD, int(250 * a_t)), width=max(2, int(3.0 * s)))
            draw_arrow_hi(d, m(xm_t + 3, dy0 + 36), m(xp_t - 4, dy0 + 36), (*GOLD, int(245 * a_t)), width=max(2, int(2.2 * s)), head_len=8 * s)

    aa_overlay(draw, (dx0 - 12, dy0 - 12, dx1 + 12, dy1 + 12), _paint_alra)
    label(draw, (_x_d(-0.33), dy0 - 2), "负尾 -τ 对称涟漪", 14, CORAL, role="sans_bold", anchor="lt")
    label(draw, (_x_d(0.95), dy0 + 34), "真实表达细胞", 15, MINT, role="sans_bold", anchor="mm")
    if step >= 2:
        label(draw, (_x_d(tau) + 8, dy0 + 10), f"镜像阈值 +τ={tau:.2f}", 15, GOLD, role="sans_bold", anchor="lt")

    # Left bottom metric comparison table (y = 496..592)
    label(draw, (112, 496), "65% 技术脱落实测对比", 17, GOLD, role="sans_bold", anchor="lt")
    cols_m = [
        ("方法", "生物真零保留", "脱落找回", "真值相关", MUTED),
        ("原始观测", "100.0%", "0.0%", f"{am['corr_raw']:.3f}", MUTED),
        ("普通秩5 SVD", f"{am['svd_bio_zero_pct']:.1f}% (崩塌)", "100.0%", f"{am['corr_svd']:.3f}", CORAL),
        ("2022 ALRA", f"{am['alra_bio_zero_pct']:.1f}%", f"{am['alra_dropout_rec_pct']:.1f}%", f"{am['corr_alra']:.3f}", MINT),
    ]
    for r_i, (m_n, bz, dr, cr, c_r) in enumerate(cols_m):
        if r_i == 2 and step < 1:
            continue
        if r_i == 3 and step < 2:
            continue
        ry = 524 + r_i * 22
        role_t = "sans_bold" if r_i in (0, 3) else "sans"
        label(draw, (112, ry), m_n, 15, c_r, role=role_t, anchor="lt")
        label(draw, (254, ry), bz, 15, c_r, role=role_t, anchor="lt")
        label(draw, (414, ry), dr, 15, c_r, role=role_t, anchor="lt")
        label(draw, (520, ry), cr, 15, c_r, role=role_t, anchor="lt")

    # Right panel (illuminates in step 3, soft preview earlier):
    # Clean generous vertical rhythm: title y=206 -> col headers y=248 -> heatmap y=262..346 -> legend y=366 -> scatter y=410..540
    ra = 0.25 if step < 3 else p
    label(draw, (682, 206), "SVD 另一半宝藏：U 分细胞 · V 找基因模块", 18, color(VIOLET if step >= 3 else MUTED, ra), role="sans_bold", anchor="lt")

    # Top-right 4x4 block loading heatmap (x = 766..1136, y = 262..346)
    bl = np.array(sc["block_loadings"])
    bmax = float(np.max(np.abs(bl))) + 1e-6
    gx0, gy0 = 766, 262
    cw, ch = 86, 19
    mod_names = ["T 受体", "细胞毒", "B 呈递", "髓系炎"]
    v_names = ["v1", "v2", "v3", "v4"]

    def _paint_vmod(d, m, s):
        for r_i in range(4):
            for c_i in range(4):
                val = float(bl[r_i, c_i]) / bmax
                x0 = gx0 + c_i * (cw + 4)
                y0 = gy0 + r_i * (ch + 3)
                if val >= 0:
                    fill_c = (*MINT, int((35 + 205 * val) * ra))
                else:
                    fill_c = (*CORAL, int((35 + 165 * abs(val)) * ra))
                d.rectangle((*m(x0, y0), *m(x0 + cw, y0 + ch)), fill=fill_c, outline=(*FAINT, int(140 * ra)), width=1)

    aa_overlay(draw, (gx0 - 6, gy0 - 6, gx0 + 4 * (cw + 4) + 6, gy0 + 4 * (ch + 3) + 6), _paint_vmod)
    for c_i, mn in enumerate(mod_names):
        label(draw, (gx0 + c_i * (cw + 4) + cw * 0.5, gy0 - 13), mn, 14, color(BLUE, ra), role="sans_bold", anchor="mm")
    for r_i, vn in enumerate(v_names):
        label(draw, (gx0 - 12, gy0 + r_i * (ch + 3) + ch * 0.5), vn, 15, color(GOLD, ra), role="math_bold", anchor="rm")

    # Bottom-right: PC1-PC2 cell scatter (y1=542 so PC1 label sits at y=586, 47px above subtitle divider!)
    pbox = (706, 412, 1072, 542)
    px0, py0, px1, py1 = pbox
    pts_pc = sc["pc_points"]
    xs_pc = [pt[0] for pt in pts_pc]
    ys_pc = [pt[1] for pt in pts_pc]
    xmin_p, xmax_p = min(xs_pc) - 2.0, max(xs_pc) + 2.0
    ymin_p, ymax_p = min(ys_pc) - 2.0, max(ys_pc) + 2.0
    cell_cols = [BLUE, GOLD, CORAL, MINT]

    draw_axis(draw, pbox, x_label="PC1 (U1)", y_label="PC2")

    def _paint_pc(d, m, s):
        for x_v, y_v, c_id in pts_pc:
            sx = px0 + (px1 - px0) * ((x_v - xmin_p) / (xmax_p - xmin_p))
            sy = py1 - (py1 - py0) * ((y_v - ymin_p) / (ymax_p - ymin_p))
            col_c = cell_cols[c_id]
            d.ellipse((*m(sx - 3.6, sy - 3.6), *m(sx + 3.6, sy + 3.6)), fill=(*col_c, int(225 * ra)))

    aa_overlay(draw, (px0 - 8, py0 - 8, px1 + 8, py1 + 8), _paint_pc)

    # Compact legend clearly positioned between heatmap (ends y=347) and scatter y_label (y=400)
    for idx, (cname, col_c) in enumerate(zip(sc["cell_names"], cell_cols)):
        label(draw, (716 + idx * 96, 368), f"● {cname}", 14, color(col_c, ra), role="sans_bold", anchor="lt")


# ---------------------------------------------------------------------------
# Scene 11: Four-Pillar Synthesis & S4E04 Teaser
# ---------------------------------------------------------------------------
def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图：低秩世界的底层秩序", size=44)
    subheading(draw, "从 1901 正交拟合到现代大模型与生命科学，一把低秩钥匙打通百年", "S4E03 Summary")

    p = progress(elapsed, 0.55)

    pillars = [
        ("01", "1901 皮尔逊", "几何直觉", ["垂直残差最小", "等价投影方差最大", "Su = λu"], BLUE),
        ("02", "SVD & E–Y", "数学皇冠", ["__FORMULA_SVD__", "旋转 · 拉伸 · 再旋转", "四行证最佳秩 k"], GOLD),
        ("03", "LoRA 微调", "大模型革命", ["冻结 W0，学瘦矩阵 BA", "万倍参数压缩", "结构正则防过拟合"], MINT),
        ("04", "单细胞生信", "生命科学", ["MP/GD 切掉噪声海", "ALRA 拉回 95% 真零", "V 揭示基因共表达"], VIOLET),
    ]

    xs = [196, 466, 736, 1006]
    w_col = 224

    def _paint_pillars(d, m, s):
        for idx, (num, _, _, _, col_p) in enumerate(pillars):
            cx = xs[idx]
            a_i = progress(elapsed - idx * 0.08, 0.35) if step == 0 else 1.0
            d.line((*m(cx - w_col * 0.48, 224), *m(cx + w_col * 0.48, 224)), fill=(*col_p, int(235 * a_i)), width=max(2, int(3.0 * s)))
            d.line((*m(cx - w_col * 0.48, 434), *m(cx + w_col * 0.48, 434)), fill=(*FAINT, int(170 * a_i)), width=max(1, int(1.3 * s)))
            if idx < 3:
                draw_arrow_hi(d, m(cx + w_col * 0.50, 329), m(xs[idx + 1] - w_col * 0.50, 329),
                              (*MUTED, int(190 * a_i)), width=max(2, int(2.0 * s)), head_len=8 * s)

    aa_overlay(draw, (76, 212, 1136, 448), _paint_pillars)

    for idx, (num, title_p, sub_p, body_lines, col_p) in enumerate(pillars):
        cx = xs[idx]
        a_i = progress(elapsed - idx * 0.08, 0.35) if step == 0 else 1.0
        label(draw, (cx, 250), num, 22, color(col_p, a_i), role="math_bold", anchor="mm")
        label(draw, (cx, 282), title_p, 22, color(WHITE, a_i), role="serif_heavy", anchor="mm")
        label(draw, (cx, 312), sub_p, 16, color(col_p, a_i), role="sans_bold", anchor="mm")
        for l_i, line_txt in enumerate(body_lines):
            ly = 348 + l_i * 27
            if line_txt == "__FORMULA_SVD__":
                formula(draw, (cx, ly), r"X = U \Sigma V^T", 17, color(MUTED, a_i), anchor="mm")
            else:
                label(draw, (cx, ly), line_txt, 16, color(MUTED, a_i), role="sans", anchor="mm")

    if step >= 1:
        a_next = p
        draw.line((180, 466, 1020, 466), fill=color(GOLD, 0.45 * a_next), width=1)
        label(draw, (600, 498), "下集预告 · S4E04《Attention 的统计真相：1964 年的核回归重生》", 22, color(GOLD, a_next), role="sans_bold", anchor="mm")
        formula(draw, (600, 558), r"\text{Attention}(Q,K,V) = \text{softmax}(Q K^T / √d) V", 25, color(BLUE, a_next), anchor="mm")


# ---------------------------------------------------------------------------
# Scene 12: Outro
# ---------------------------------------------------------------------------
def draw_outro(draw, step, elapsed, t):
    p = progress(elapsed, 0.70)
    a_emb = p if step == 0 else 1.0

    # Gentle breathing SVD ellipse emblem above closing quote
    ang = -0.32 + 0.14 * math.sin(t * 0.7)
    rx = 112.0 + 6.0 * math.sin(t * 1.1)
    ry = 48.0 - 3.0 * math.sin(t * 1.1)

    def _paint_outro(d, m, s):
        draw_svd_emblem_hi(d, m, s, 640, 266, rx, ry, ang, alpha=a_emb)

    aa_overlay(draw, (480, 160, 800, 376), _paint_outro)

    label(draw, (640, 416), "“高维表象千头万绪，", 36, color(WHITE, a_emb), role="serif_heavy", anchor="mm")
    label(draw, (640, 468), "真正的规律往往藏在极低的秩里。”", 36, color(GOLD, a_emb), role="serif_heavy", anchor="mm")

    if step >= 1:
        a_b = p
        label(draw, (640, 540), "钟形之外  ·  BeyondTheBell", 22, color(BLUE, a_b), role="sans_bold", anchor="mm")
        label(draw, (640, 574), "S4E03 · PCA、SVD 与低秩世界的奥秘", 17, color(MUTED, a_b), role="sans", anchor="mm")
