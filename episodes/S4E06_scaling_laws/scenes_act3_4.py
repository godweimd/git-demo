"""Act III & Act IV scene drawers for S4E06: Scaling Laws of Foundation Models.

Scenes:
  6. kaplan_vs_chinchilla           — 2020 Kaplan (C^0.73) vs 2022 Chinchilla (C^0.50, 20 tok/param) & Gopher showdown
  7. inference_optimal_overtraining — Total lifecycle FLOPs 6ND_tr + 2ND_inf optimal shift & Llama 3 8B (15T, 94x)
  8. data_wall_repetition           — Muennighoff effective data D' saturation (4 ep 93.1%, cap 16.39x) & Epoch AI 300T
  9. protein_scaling_esm2           — ESM-2 (8M -> 15B) perplexity drop & 3D folding emergence + Cheng 2024 diversity
 10. single_cell_scaling_bottleneck — High shot-noise floor E + redundancy plateau (5.0%) vs diverse deep (21.4%)
 11. takeaway                       — Four-pillar blueprint + S4E07 Conformal Prediction finale teaser
 12. outro                          — Pure black minimalist stage + glowing scaling envelope emblem + closing quote
"""

import math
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
    draw_dashed_line,
    draw_glow_polyline_hi,
    draw_scaling_emblem_hi,
    draw_star_hi,
    formula,
    heading,
    label,
    progress,
    sim_data,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 6: 2020 Kaplan vs 2022 Chinchilla Turnaround & Gopher Showdown
# ---------------------------------------------------------------------------
def draw_kaplan_vs_chinchilla(draw, step, elapsed, t):
    heading(draw, "Kaplan vs Chinchilla 世纪修正", size=44)
    subheading(draw, "同等算力预算下，70B 小模型如何凭 1.4T 词元反杀 280B 巨兽？", "OpenAI 2020 → DeepMind 2022")

    p = progress(elapsed, 0.55)
    kc = sim_data()["kaplan_chinchilla"]
    models = kc["models"]

    box = (114, 244, 580, 518)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "1B"), (0.333, "10B"), (0.667, "100B"), (1.0, "1T")],
        y_ticks=[(0.0, "10B"), (0.333, "100B"), (0.667, "1T"), (1.0, "10T")],
        x_label="模型参数量 N（对数）",
        y_label="训练词元量 D（对数）",
    )

    def _to_px(logN, logD):
        u = (logN - 9.0) / (12.0 - 9.0)
        v = (logD - 10.0) / (13.0 - 10.0)
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    g = models["gopher"]
    c = models["chinchilla"]
    g3 = models["gpt3"]
    gp = _to_px(g["log10_N"], g["log10_D"])
    cp = _to_px(c["log10_N"], c["log10_D"])
    g3p = _to_px(g3["log10_N"], g3["log10_D"])

    def _paint_kc(d, m, s):
        kap_pts = []
        for ln, ld in kc["kaplan_line"]:
            px, py = _to_px(ln, ld)
            if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                kap_pts.append(m(px, py))
        if len(kap_pts) >= 2:
            n_k = max(2, int(len(kap_pts) * (p if step == 0 else 1.0)))
            draw_glow_polyline_hi(d, kap_pts[:n_k], CORAL, s, width=2.8, alpha=230, glow=True)

        if step >= 2:
            ch_pts = []
            for ln, ld in kc["chinchilla_line"]:
                px, py = _to_px(ln, ld)
                if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                    ch_pts.append(m(px, py))
            if len(ch_pts) >= 2:
                n_c = max(2, int(len(ch_pts) * (p if step == 2 else 1.0)))
                draw_glow_polyline_hi(d, ch_pts[:n_c], MINT, s, width=3.0, alpha=245, glow=True)

        if step >= 1:
            mg = m(*gp)
            rr = 6.5 * s
            d.ellipse((mg[0] - rr, mg[1] - rr, mg[0] + rr, mg[1] + rr), fill=(*CORAL, 245))
            mg3 = m(*g3p)
            rr3 = 5.2 * s
            d.ellipse((mg3[0] - rr3, mg3[1] - rr3, mg3[0] + rr3, mg3[1] + rr3), fill=(*MUTED, 225))

        if step >= 3:
            p_arr = progress(elapsed - 1.5, 1.8)
            if p_arr > 0.02:
                mx_a = gp[0] + (cp[0] - gp[0]) * p_arr
                my_a = gp[1] + (cp[1] - gp[1]) * p_arr
                draw_dashed_line(d, m(*gp), m(mx_a, my_a), (*GOLD, int(225 * p_arr)), width=max(2, int(2.2 * s)), dash=6 * s, gap=4 * s)
            if p_arr > 0.75:
                draw_arrow_hi(d, m(gp[0] - 12, gp[1] - 12), m(cp[0] + 14, cp[1] + 14), (*GOLD, int(235 * p_arr)), width=max(2, int(2.4 * s)), head_len=10 * s)
            star_pulse = 10.5 + 1.4 * math.sin(t * 2.8)
            draw_star_hi(d, *m(*cp), star_pulse * s, MINT, s, alpha=int(250 * progress(elapsed - 2.6, 0.9)))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_kc)

    # Zero-overlap plot labels using crisp Cambria Math for C^{0.73}
    label(draw, (268, 492), "Kaplan (2020):", 15, CORAL, role="sans_bold", anchor="rm")
    formula(draw, (274, 492), r"N \propto C^{0.73}", 17, CORAL, anchor="lm", color_map={})
    if step >= 2:
        # Upper-left open black area well above the green line!
        label(draw, (130, 266), "Chinchilla (2022)", 15, color(MINT, p if step == 2 else 1.0), role="sans_bold", anchor="lm")
        label(draw, (130, 286), "20 tok/param", 14, color(MINT, p if step == 2 else 1.0), role="sans", anchor="lm")
    if step >= 1:
        label(draw, (g3p[0] - 4, g3p[1] + 24), "GPT-3 175B", 14, MUTED, role="sans", anchor="rm")
        label(draw, (gp[0] + 12, gp[1] + 18), "Gopher 280B", 15, WHITE, role="sans_bold", anchor="lm")
    if step >= 3:
        # Cleanly raised away from the diagonal golden dashed arrow for extra breathing room
        a_ch_lbl = progress(elapsed - 2.4, 0.8)
        if a_ch_lbl > 0.02:
            label(draw, (cp[0] + 22, cp[1] - 2), "Chinchilla 70B", 16, color(MINT, a_ch_lbl), role="sans_bold", anchor="lm")
            label(draw, (cp[0] + 74, cp[1] + 23), "同等算力！", 15, color(GOLD, a_ch_lbl), role="sans_bold", anchor="lm")

    rx = 640
    if step <= 1:
        label(draw, (rx, 238), "2020 Kaplan 配方为何算偏？", 22, CORAL, role="sans_bold")
        formula(draw, (rx, 294), r"N_{\text{opt}} \propto C^{0.73}, \quad D_{\text{opt}} \propto C^{0.27}", 28, WHITE, anchor="lm")
        label(draw, (rx, 352), "• 固定余弦学习率衰减步数过长，未对齐各训练预算", 18, MUTED)
        label(draw, (rx, 388), "• 未计入词嵌入参数，系统性高估了模型扩张权重", 18, MUTED)
        if step >= 1:
            label(draw, (rx, 438), "后果：行业竞相堆出 175B–530B 巨型欠训练模型！", 19, color(CORAL, p), role="sans_bold")
    else:
        label(draw, (rx, 224), "2022 Chinchilla 修正（Hoffmann et al.）", 21, MINT, role="sans_bold")
        label(draw, (rx, 260), "拟合 E=1.69, α=0.34, β=0.28 · 三法综合最优：", 15, MUTED, role="sans", anchor="lm")
        formula(draw, (rx + 314, 260), r"N \propto C^{0.5},\; D \propto C^{0.5}", 19, GOLD, anchor="lm")

        bar_a = p if step == 3 else 0.72
        metrics = [
            ("参数量（越小越省推理）", "280B", 1.00, "70B (省 4×)", 0.25),
            ("训练词元（越充分越强）", "0.3T", 0.214, "1.4T (多 4.7×)", 1.00),
            ("MMLU 5-shot 准确率", "60.0%", 0.78, "67.5% (+7.5)", 0.94),
        ]
        bx0 = 642
        bw_max = 266

        def _paint_bars(d, m, s):
            for idx, (_, _, r_g, _, r_c) in enumerate(metrics):
                y_top = 336 + idx * 68
                p_row = progress(elapsed - idx * 2.2, 1.1) if step == 3 else 1.0
                d.rectangle((*m(bx0, y_top), *m(bx0 + bw_max * r_g, y_top + 16)), fill=(*CORAL, int(195 * bar_a)))
                w_c = bw_max * r_c * p_row
                if w_c > 2:
                    d.rectangle((*m(bx0, y_top + 20), *m(bx0 + w_c, y_top + 36)), fill=(*MINT, int(230 * bar_a)))

        aa_overlay(draw, (bx0 - 4, 330, bx0 + bw_max + 10, 520), _paint_bars)

        for idx, (m_title, g_txt, r_g, c_txt, r_c) in enumerate(metrics):
            y_top = 336 + idx * 68
            label(draw, (bx0, y_top - 22), m_title, 16, MUTED, role="sans_bold")
            label(draw, (bx0 + bw_max * r_g + 10, y_top + 8), f"Gopher {g_txt}", 15, color(CORAL, bar_a), role="sans_bold", anchor="lm")
            label(draw, (bx0 + bw_max * r_c + 10, y_top + 28), f"Chinchilla {c_txt}", 15, color(MINT, bar_a), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 7: Beyond Chinchilla — Inference Economics & Llama 3 8B Overtraining
# ---------------------------------------------------------------------------
def draw_inference_optimal_overtraining(draw, step, elapsed, t):
    heading(draw, "超越 Chinchilla：推理经济学与过训练", size=44)
    subheading(draw, "当模型要服务亿万次推理，最优尺寸为何狠狠左移？", "总算力 = 训练 6ND + 推理 2ND")

    p = progress(elapsed, 0.55)
    inf = sim_data()["inference_econ"]
    curves = inf["curves"]
    l3 = inf["llama3_8b"]

    # EXACT log10(N) mapping in [9.0, 11.0] (1B .. 100B) with mathematically true tick positions!
    # 1B -> 0.000, 3B -> log10(3)/2 = 0.2386, 10B -> 0.5000, 30B -> 0.7386, 100B -> 1.0000
    box = (114, 246, 590, 520)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[
            (0.000, "1B"),
            (math.log10(3.0) / 2.0, "3B"),
            (0.500, "10B"),
            (math.log10(30.0) / 2.0, "30B"),
            (1.000, "100B"),
        ],
        y_ticks=[(0.0, "1e22"), (0.5, "1e24"), (1.0, "1e26")],
        x_label="模型参数量 N（对数 · 目标损失 L=2.04）",
        y_label="全生命周期总算力 (FLOPs)",
    )

    def _to_px(logN, logC):
        u = (logN - 9.0) / (11.0 - 9.0)
        v = (logC - 22.0) / (26.0 - 22.0)
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    c_cols = [MINT, BLUE, GOLD]

    def _paint_econ(d, m, s):
        n_show = 1 if step == 0 else (2 if step == 1 else 3)
        for idx in range(n_show):
            c_obj = curves[idx]
            col = c_cols[idx]
            c_prog = progress(elapsed - 0.3, 1.8) if idx == step else 1.0
            pts = []
            for ln, lc in c_obj["points"]:
                px, py = _to_px(ln, lc)
                if x0 + 2 <= px <= x1 - 2 and y0 + 2 <= py <= y1 - 2:
                    pts.append(m(px, py))
            n_p = max(2, int(len(pts) * c_prog))
            if n_p >= 2:
                draw_glow_polyline_hi(d, pts[:n_p], col, s, width=2.8, alpha=235, glow=True)
            sx, sy = _to_px(c_obj["best_log10_N"], c_obj["best_log10_C"])
            if x0 + 2 <= sx <= x1 - 2 and y0 + 2 <= sy <= y1 - 2 and c_prog > 0.55:
                st_r = (9.0 + 1.1 * math.sin(t * 2.6 + idx * 1.2)) * s
                draw_star_hi(d, *m(sx, sy), st_r, col, s, alpha=250)

        if step >= 2:
            p_ar = progress(elapsed - 3.2, 1.5)
            if p_ar > 0.02:
                p0 = _to_px(curves[0]["best_log10_N"], curves[0]["best_log10_C"])
                p2 = _to_px(curves[2]["best_log10_N"], curves[2]["best_log10_C"])
                ax_e = p0[0] + (p2[0] - p0[0]) * p_ar
                draw_arrow_hi(d, m(p0[0], 274), m(ax_e, 274), (*CORAL, int(235 * p_ar)), width=max(2, int(2.6 * s)), head_len=11 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_econ)

    if step >= 0:
        label(draw, (445, 504), "仅训练: N* = 11.0B", 14, MINT, role="sans_bold", anchor="mm")
    if step >= 1:
        label(draw, (456, 434), "10T 推理: N* = 4.0B", 14, color(BLUE, progress(elapsed - 1.2, 0.7) if step == 1 else 1.0), role="sans_bold", anchor="mm")
    if step >= 2:
        a_100 = progress(elapsed - 1.6, 0.8)
        a_sh = progress(elapsed - 3.6, 0.8)
        if a_100 > 0.02:
            label(draw, (356, 316), "100T 推理: N* = 2.5B", 14, color(GOLD, a_100), role="sans_bold", anchor="mm")
        if a_sh > 0.02:
            label(draw, (330, 256), "推理量暴涨 → 最优尺寸大幅左移", 15, color(CORAL, a_sh), role="sans_bold", anchor="mm")

    rx = 642
    label(draw, (rx, 232), "全生命周期总算力方程", 22, GOLD, role="sans_bold")
    formula(draw, (rx, 286), r"C_{\text{total}} \;=\; 6 N D_{\text{train}} \;+\; 2 N D_{\text{infer}}", 28, WHITE, anchor="lm")
    label(draw, (rx, 336), "• 训练费只付一次；每吐出一个词元都付 2N 推理费", 18, MUTED)

    draw.line((rx, 374, 1106, 374), fill=FAINT, width=1)
    label(draw, (rx, 392), "现实标杆 · Meta Llama 3 8B（2024）", 21, BLUE, role="sans_bold")

    by = 438
    bw = 442
    # Compact sliver bar so the 0.16T vs 15T (1:94) overtraining contrast is immediately visceral
    w_ch = 14.0
    p_l3_bar = progress(elapsed, 0.9) if step == 0 else 1.0
    a_l3_txt = progress(elapsed - 0.65, 0.35) if step == 0 else 1.0
    w_l3 = bw * (0.98 * p_l3_bar)

    def _paint_l3(d, m, s):
        # High-contrast deep royal translucent fills + bright semantic rims
        d.rectangle((*m(rx, by), *m(rx + w_ch, by + 22)), fill=(*MINT, 90), outline=(*MINT, 235), width=max(2, int(1.8 * s)))
        if w_l3 > 3:
            d.rectangle((*m(rx, by + 34), *m(rx + w_l3, by + 60)), fill=(24, 68, 134, 230), outline=(*BLUE, 245), width=max(2, int(2.0 * s)))

    aa_overlay(draw, (rx - 4, by - 4, rx + bw + 8, by + 66), _paint_l3)

    label(draw, (rx + w_ch + 12, by + 11), f"Chinchilla 推荐：{l3['chinchilla_tokens_T']:.2f}T 词元 (20 tok/param)", 16, MINT, role="sans_bold", anchor="lm")
    if a_l3_txt > 0.02:
        label(draw, (rx + 14, by + 47), "Llama 3 实训：15T 词元 (1,875 tok/param · 94×)", 16, color(WHITE, a_l3_txt), role="sans_bold", anchor="lm")
    if step >= 2:
        a_strat = progress(elapsed - 6.0, 0.9)
        if a_strat > 0.02:
            label(draw, (rx, 522), "策略：花一次额外训练费，压进 8B 换数亿次廉价推理", 17, color(GOLD, a_strat), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 8: High-Quality Data Wall & Multi-Epoch Repetition Saturation
# ---------------------------------------------------------------------------
def draw_data_wall_repetition(draw, step, elapsed, t):
    heading(draw, "高质量数据墙与多轮重复饱和", size=44)
    subheading(draw, "全人类公开文本约 300T 词元；把旧书翻来覆去背，天花板在哪？", "Epoch AI 2024 · Muennighoff 2023")

    p = progress(elapsed, 0.55)
    dw = sim_data()["data_wall"]
    ms = dw["milestones"]

    # Both left & right plots aligned at y=236..442 -> x_label at y=486 -> generous 38px gap before bottom block!
    box_l = (112, 236, 568, 442)
    x0, y0, x1, y1 = box_l
    draw_axis(
        draw,
        box_l,
        x_ticks=[(0.0, "1轮"), (0.24, "16轮"), (0.50, "32轮"), (1.0, "64轮")],
        y_ticks=[(0.0, "0×"), (0.5, "10×"), (1.0, "20×")],
        x_label="训练重复轮数（Epochs）",
        y_label="等效新数据倍数",
    )

    def _l_pt(ep, deff):
        u = (ep - 1.0) / (64.0 - 1.0)
        v = deff / 20.0
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    def _paint_eff(d, m, s):
        p_id0 = _l_pt(1.0, 1.0)
        p_id1 = _l_pt(20.0, 20.0)
        draw_dashed_line(d, m(*p_id0), m(*p_id1), (*MUTED, 155), width=max(1, int(1.8 * s)), dash=6 * s, gap=5 * s)

        cap_y = _l_pt(1.0, ms["asymptotic_cap"])[1]
        draw_dashed_line(d, m(x0, cap_y), m(x1, cap_y), (*CORAL, 215), width=max(2, int(2.0 * s)), dash=7 * s, gap=5 * s)

        pts = [m(*_l_pt(ep, val)) for ep, val in dw["eff_curve"]]
        frac = progress(elapsed, 2.8) if step == 2 else (0.28 + 0.12 * progress(elapsed, 2.0) if step < 2 else 1.0)
        n_s = max(2, int(len(pts) * frac))
        draw_glow_polyline_hi(d, pts[:n_s], MINT, s, width=3.2, alpha=245, glow=True)

        if step >= 2:
            p4 = m(*_l_pt(4.0, ms["ep_4_eff"]))
            rr = (5.5 + 0.8 * math.sin(t * 3.0)) * s
            d.ellipse((p4[0] - rr, p4[1] - rr, p4[0] + rr, p4[1] + rr), fill=(*GOLD, 250))
        if step >= 3 and elapsed >= 3.2:
            p64 = m(*_l_pt(64.0, ms["ep_64_eff"]))
            rr = (5.5 + 0.9 * math.sin(t * 3.0 + 1.2)) * s
            d.ellipse((p64[0] - rr, p64[1] - rr, p64[0] + rr, p64[1] + rr), fill=(*CORAL, int(250 * progress(elapsed - 3.2, 0.8))))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_eff)

    label(draw, (396, 258), f"渐近天花板 (1+R_D*) = {ms['asymptotic_cap']:.2f}×", 15, CORAL, role="sans_bold", anchor="mm")
    if step >= 2:
        label(draw, (175, 396), f"4 轮保 {ms['ep_4_retention_pct']}% 价值", 15, GOLD, role="sans_bold", anchor="lm")
    if step >= 3:
        a_64 = progress(elapsed - 3.6, 0.9)
        if a_64 > 0.02:
            label(draw, (482, 306), f"64 轮仅 {ms['ep_64_retention_pct']}% 效率", 15, color(CORAL, a_64), role="sans_bold", anchor="mm")

    # Clean formula WITHOUT '\!' (zero stray exclamation mark!)
    formula(draw, (96, 554), r"D' = U_D + U_D R_D^* \left(1 - e^{-R_D / R_D^*}\right)", 23, WHITE, anchor="lm")

    # Right half: Expanded C=1e21..1e26 & tighter y=[1.75, 2.30] so divergence pops dramatically!
    box_r = (656, 236, 1106, 442)
    rx0, ry0, rx1, ry1 = box_r
    draw_axis(
        draw,
        box_r,
        x_ticks=[(0.0, "1e21"), (0.4, "1e23"), (0.8, "1e25"), (1.0, "1e26")],
        y_ticks=[(0.0, "1.8"), (0.5, "2.05"), (1.0, "2.3")],
        x_label="算力预算 C（FLOPs）",
        y_label="测试损失 L",
    )

    def _r_pt(logC, loss_v):
        u = (logC - 21.0) / (26.0 - 21.0)
        v = (loss_v - 1.76) / (2.32 - 1.76)
        return rx0 + (rx1 - rx0) * u, ry1 - (ry1 - ry0) * v

    b_cols = [GOLD, BLUE, CORAL]

    def _paint_bend(d, m, s):
        n_c = 1 if step == 0 else (2 if step == 1 else 3)
        for idx in range(n_c):
            c_obj = dw["bending_curves"][idx]
            pts = []
            for lc, lv in c_obj["points"]:
                px, py = _r_pt(lc, lv)
                if rx0 + 2 <= px <= rx1 - 2 and ry0 + 2 <= py <= ry1 - 2:
                    pts.append(m(px, py))
            c_frac = progress(elapsed, 2.2) if (idx == 0 and step == 0) else (
                progress(elapsed - 0.6, 2.4) if (idx == 1 and step == 1) else (
                    progress(elapsed - 5.5, 2.6) if (idx == 2 and step == 3) else 1.0
                )
            )
            n_p = max(2, int(len(pts) * c_frac))
            if n_p >= 2 and c_frac > 0.02:
                draw_glow_polyline_hi(d, pts[:n_p], b_cols[idx], s, width=3.0, alpha=240, glow=(idx == 0 or idx == 2))

    aa_overlay(draw, (rx0 - 8, ry0 - 8, rx1 + 8, ry1 + 8), _paint_bend)

    # Clean top-right stacked legend in wide open black sky above the curves (zero curve crossing!)
    label(draw, (1094, 254), "— 无限新数据（理想幂律）", 14, GOLD, role="sans_bold", anchor="rm")
    if step >= 1:
        label(draw, (1094, 276), "— 1T 唯一词元（轻度弯曲）", 14, BLUE, role="sans_bold", anchor="rm")
    if step >= 2:
        label(draw, (1094, 298), "— 100B 唯一词元（撞墙变平！）", 14, CORAL, role="sans_bold", anchor="rm")

    # Generous 38px vertical margin below x_label (y=486 -> y=524)!
    if step >= 1:
        a_ep = p if step == 1 else 1.0
        draw.line((656, 512, 1086, 512), fill=FAINT, width=1)
        label(draw, (656, 524), "Epoch AI (ICML 2024) 全球公开文本估算：", 17, color(CORAL, a_ep), role="sans_bold")
        label(draw, (656, 556), "有效存量约 300T 词元 · 预计 2026–2032 逼近耗尽", 17, color(WHITE, a_ep))


# ---------------------------------------------------------------------------
# Scene 9: Act IV — Protein Foundation Model Scaling (ESM-2 & Cheng 2024)
# ---------------------------------------------------------------------------
def draw_protein_scaling_esm2(draw, step, elapsed, t):
    heading(draw, "进化尺度上的幂律：蛋白质大模型 ESM-2", size=44)
    subheading(draw, "纯序列缩放 2,000 倍，原子级 3D 折叠能力如何凭空涌现？", "Science 2023 · NeurIPS 2024")

    p = progress(elapsed, 0.55)
    bio = sim_data()["bio_scaling"]
    scales = bio["esm2_scales"]
    pub = bio["protein_published"]

    box = (114, 246, 594, 514)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "8M"), (0.20, "35M"), (0.39, "150M"), (0.59, "650M"), (0.79, "3B"), (1.0, "15B")],
        y_ticks=[(0.0, "3"), (0.5, "8"), (1.0, "14")],
        x_label="ESM-2 参数量（对数尺度）",
        y_label="氨基酸掩码困惑度 (PPL)",
    )

    def _to_px(logN, ppl):
        u = (logN - 6.903) / (10.176 - 6.903)
        v = (ppl - 2.5) / (14.2 - 2.5)
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    zx0 = _to_px(9.15, 14.0)[0]

    def _paint_esm(d, m, s):
        # 1) DRAW BACKGROUND EMERGENCE SHADING FIRST (low alpha so curve & dots pop cleanly on top!)
        if step >= 2:
            sh_p = progress(elapsed, 1.8) if step == 2 else 1.0
            d.rectangle((*m(zx0, y0 + 4), *m(zx0 + (x1 - zx0) * sh_p, y1 - 2)), fill=(*MINT, int(26 * sh_p)))
            draw_dashed_line(d, m(zx0, y0 + 4), m(zx0, y0 + 4 + (y1 - y0 - 4) * sh_p), (*MINT, int(195 * sh_p)), width=max(1, int(1.8 * s)), dash=6 * s, gap=4 * s)

        # 2) DRAW CURVE & SCATTER DOTS ON TOP OF SHADING (proper z-order!)
        pts = [m(*_to_px(item["log10_N"], item["ppl_schematic"])) for item in scales]
        frac = progress(elapsed, 3.2) if step == 1 else (0.35 * progress(elapsed, 1.8) if step == 0 else 1.0)
        n_s = max(2, int(len(pts) * max(0.34, frac)))
        draw_glow_polyline_hi(d, pts[:n_s], VIOLET, s, width=3.2, alpha=250, glow=True)
        for idx in range(n_s):
            px, py = pts[idx]
            rr = 6.0 * s
            col_d = GOLD if idx >= 4 else BLUE
            # Soft breathing outer halo for 3B & 15B emergence dots
            if idx >= 4:
                h_scale = 1.65 + 0.30 * math.sin(t * 2.8 + idx)
                d.ellipse((px - rr * h_scale, py - rr * h_scale, px + rr * h_scale, py + rr * h_scale), fill=(*GOLD, 68))
            d.ellipse((px - rr, py - rr, px + rr, py + rr), fill=(*col_d, 255))

        # Crisp pointer line connecting "15B: PPL ≈ 3.6" directly to the 15B gold dot
        if step >= 1 and n_s >= len(scales):
            p15 = _to_px(scales[-1]["log10_N"], scales[-1]["ppl_schematic"])
            d.line((*m(p15[0] - 12, p15[1] - 32), *m(p15[0] - 2, p15[1] - 10)), fill=(*GOLD, 210), width=max(1, int(1.6 * s)))

    # Expand overlay box slightly to the right (+14px) so the 15B dot & glow are NEVER clipped!
    aa_overlay(draw, (x0 - 12, y0 - 12, x1 + 16, y1 + 12), _paint_esm)

    label(draw, (148, 286), "8M: PPL ≈ 12.7", 15, BLUE, role="sans_bold", anchor="lm")
    if step >= 1:
        a_15 = progress(elapsed - 2.6, 0.8) if step == 1 else 1.0
        if a_15 > 0.02:
            p15 = _to_px(scales[-1]["log10_N"], scales[-1]["ppl_schematic"])
            label(draw, (p15[0] + 10, p15[1] - 44), "15B: PPL ≈ 3.6", 15, color(GOLD, a_15), role="sans_bold", anchor="rm")
    if step >= 2:
        a_em = progress(elapsed - 0.8, 0.9) if step == 2 else 1.0
        label(draw, ((zx0 + x1) * 0.5, 272), "原子级 3D 涌现区", 14, color(MINT, a_em), role="sans_bold", anchor="mm")

    rx = 642
    a2_hdr = progress(elapsed - 1.0, 0.9) if step == 2 else (1.0 if step > 2 else 0.35)
    a2_tm = progress(elapsed - 4.8, 1.0) if step == 2 else (1.0 if step > 2 else 0.25)
    a2_meta = progress(elapsed - 8.5, 1.0) if step == 2 else (1.0 if step > 2 else 0.20)
    label(draw, (rx, 234), "ESMFold (3B) 单序列三维折叠战绩", 21, color(MINT, a2_hdr), role="sans_bold")
    label(draw, (rx, 272), "ESM-2 纯序列预训练主干 · 推理跳过多序列比对 (MSA)", 16, color(MUTED, a2_hdr))

    draw.line((rx, 306, rx, 368), fill=color(GOLD, a2_tm), width=4)
    label(draw, (rx + 18, 308), f"CAMEO TM-score：{pub['esmfold_3b_cameo_tm']:.2f}", 21, color(GOLD, a2_tm), role="sans_bold")
    label(draw, (rx + 312, 308), f"CASP14：{pub['esmfold_3b_casp14_tm']:.2f}", 21, color(BLUE, a2_tm), role="sans_bold")
    label(draw, (rx + 18, 344), f"单序列加速数十倍，绘制超 {pub['metagenomic_structures_M']}M 宏基因组蛋白结构", 16, color(WHITE, a2_meta))

    if step >= 3:
        a3_0 = progress(elapsed, 0.8)
        a3_1 = progress(elapsed - 2.2, 0.9)
        a3_2 = progress(elapsed - 6.0, 0.9)
        a3_3 = progress(elapsed - 9.8, 0.9)
        draw.line((rx, 396, rx + (1106 - rx) * a3_0, 396), fill=FAINT, width=1)
        label(draw, (rx, 414), "Cheng et al. (NeurIPS 2024 Spotlight) 计算最优验证", 19, color(VIOLET, a3_0), role="sans_bold")
        if a3_1 > 0.02:
            label(draw, (rx, 448), f"• 跨度 3.5M–10.7B 训练 {pub['cheng_2024_models']}+ 模型 · 纳入 {pub['cheng_2024_seqs_M']}M 宏基因组序列", 16, color(WHITE, a3_1))
        if a3_2 > 0.02:
            label(draw, (rx, 480), "• 盲目重复 UniRef 标准库 → 掩码模型 (MLM) 迅速过拟合", 16, color(CORAL, a3_2))
        if a3_3 > 0.02:
            label(draw, (rx, 512), "• 扩充进化序列多样性 → 计算最优幂律斜线重新笔直延伸", 16, color(MINT, a3_3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 10: Single-Cell Foundation Models — Shot-Noise Floor E & Redundancy Bottleneck
# ---------------------------------------------------------------------------
def draw_single_cell_scaling_bottleneck(draw, step, elapsed, t):
    heading(draw, "亿级单细胞模型：为何撞上噪声底板？", size=44)
    subheading(draw, "把 100 万细胞扩到 1 亿，为何下游指标常常早早变平？", "信噪比底板 E · 有效状态多样性")

    p = progress(elapsed, 0.55)
    sc = sim_data()["bio_scaling"]["single_cell_sim"]

    box = (114, 246, 594, 518)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "10k"), (0.25, "100k"), (0.5, "1M"), (0.75, "10M"), (1.0, "100M")],
        y_ticks=[(0.0, "0.1"), (0.5, "0.8"), (1.0, "1.5")],
        x_label="细胞数量（对数尺度，1万 → 1亿）",
        y_label="预训练重建损失 L（示意仿真）",
    )

    def _to_px(logC, loss_v):
        u = (logC - 4.0) / (8.0 - 4.0)
        v = (loss_v - 0.10) / (1.50 - 0.10)
        return x0 + (x1 - x0) * u, y1 - (y1 - y0) * v

    fy = _to_px(4.0, sc["E_shot_floor"])[1]

    def _paint_sc(d, m, s):
        if step >= 1:
            fl_p = progress(elapsed, 2.0) if step == 1 else 1.0
            draw_dashed_line(d, m(x0, fy), m(x0 + (x1 - x0) * fl_p, fy), (*CORAL, int(195 * fl_p)), width=max(1, int(1.8 * s)), dash=6 * s, gap=4 * s)

        ref_pts = [m(*_to_px(lc, lv)) for lc, lv in sc["clean_ref"]]
        draw_glow_polyline_hi(d, ref_pts, BLUE, s, width=2.4, alpha=185, glow=False)

        red_pts = [m(*_to_px(lc, lv)) for lc, lv in sc["redundant_noisy"]]
        n_r = max(2, int(len(red_pts) * (progress(elapsed, 2.4) if step == 0 else 1.0)))
        draw_glow_polyline_hi(d, red_pts[:n_r], CORAL, s, width=3.2, alpha=245, glow=True)

        if step >= 3:
            div_pts = [m(*_to_px(lc, lv)) for lc, lv in sc["diverse_deep"]]
            n_d = max(2, int(len(div_pts) * progress(elapsed - 2.6, 2.8)))
            if n_d >= 2 and elapsed >= 2.6:
                draw_glow_polyline_hi(d, div_pts[:n_d], MINT, s, width=3.2, alpha=245, glow=True)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_sc)

    # Compute exact right-end pixel y of every curve so ZERO text touches ANY curve!
    y_red_end = _to_px(*sc["redundant_noisy"][-1])[1]
    y_div_end = _to_px(*sc["diverse_deep"][-1])[1]
    y_ref_end = _to_px(*sc["clean_ref"][-1])[1]

    label(draw, (586, y_red_end - 24), "高噪高冗余单细胞（早早变平）", 15, CORAL, role="sans_bold", anchor="rm")
    if step >= 1:
        label(draw, (586, fy + 15), f"散粒噪声底板 E = {sc['E_shot_floor']:.2f}", 14, color(CORAL, progress(elapsed - 1.2, 0.8) if step == 1 else 1.0), role="sans_bold", anchor="rm")
    if step >= 3:
        a_div_lbl = progress(elapsed - 4.8, 0.8)
        if a_div_lbl > 0.02:
            label(draw, (586, (y_div_end + y_ref_end) * 0.5 - 3), "深测序 + 扰动", 14, color(MINT, a_div_lbl), role="sans_bold", anchor="rm")
    label(draw, (586, min(y1 - 8, y_ref_end + 19)), "干净文本参考", 14, BLUE, role="sans_bold", anchor="rm")

    rx = 642
    label(draw, (rx, 232), "生统诊断：单细胞缩放的两大瓶颈", 21, GOLD, role="sans_bold")

    a1 = progress(elapsed, 0.9) if step == 1 else (1.0 if step > 1 else 0.40)
    draw.line((rx, 274, rx, 324), fill=color(CORAL, a1), width=4)
    label(draw, (rx + 16, 274), "① 不可约底板 E 被测序噪声大幅抬高", 18, color(CORAL, a1), role="sans_bold")
    label(draw, (rx + 16, 302), "UMI 捕获脱落与泊松散粒噪声限制可预测上限", 15, color(MUTED, a1))

    a2 = progress(elapsed, 0.9) if step == 2 else (1.0 if step > 2 else 0.35)
    draw.line((rx, 340, rx, 390), fill=color(VIOLET, a2), width=4)
    label(draw, (rx + 16, 340), "② 海量细胞高度重复，有效多样性迅速饱和", 18, color(VIOLET, a2), role="sans_bold")
    label(draw, (rx + 16, 368), "千万级常规 PBMC 宛如把同一段文本反复刷轮", 15, color(MUTED, a2))

    if step >= 3:
        p_b_hdr = progress(elapsed - 0.8, 0.8)
        p_b_red = progress(elapsed - 3.2, 1.2)
        p_b_div = progress(elapsed - 6.8, 1.4)
        draw.line((rx, 408, rx + (1076 - rx) * p_b_hdr, 408), fill=FAINT, width=1)
        if p_b_hdr > 0.02:
            label(draw, (rx, 420), "仿真对照：细胞量暴增 100×（100 万 → 1 亿）损失降幅", 16, color(WHITE, p_b_hdr), role="sans_bold")
        by = 454
        bw_max = 204
        w_red = bw_max * (sc["red_1m_to_100m_drop_pct"] / 25.0) * p_b_red
        w_div = bw_max * (sc["div_1m_to_100m_drop_pct"] / 25.0) * p_b_div

        def _paint_drop(d, m, s):
            if w_red > 2:
                d.rectangle((*m(rx, by), *m(rx + w_red, by + 20)), fill=(*CORAL, 110), outline=(*CORAL, 240), width=max(2, int(1.8 * s)))
            if w_div > 2:
                d.rectangle((*m(rx, by + 30), *m(rx + w_div, by + 50)), fill=(*MINT, 110), outline=(*MINT, 245), width=max(2, int(1.8 * s)))

        aa_overlay(draw, (rx - 4, by - 4, rx + bw_max + 8, by + 58), _paint_drop)
        if p_b_red > 0.2:
            label(draw, (rx + w_red + 12, by + 10), f"高噪冗余：仅降 {sc['red_1m_to_100m_drop_pct']}%", 16, color(CORAL, p_b_red), role="sans_bold", anchor="lm")
        if p_b_div > 0.2:
            label(draw, (rx + w_div + 12, by + 40), f"深测序+扰动：大降 {sc['div_1m_to_100m_drop_pct']}% (4×+)", 16, color(MINT, p_b_div), role="sans_bold", anchor="lm")


# ---------------------------------------------------------------------------
# Scene 11: Four-Pillar Blueprint & S4E07 Series Finale Teaser
# ---------------------------------------------------------------------------
def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图：算力、数据与秩序的边界", size=44)
    subheading(draw, "从齐夫重尾谱到蛋白质与单细胞基础模型，全系于同一条方程", "BeyondTheBell · S4E06")

    p = progress(elapsed, 0.75)
    pillars = [
        ("01 幂律起源", "重尾特征谱 + 流形维数", "尾积分证出误差服从幂律", "1935 齐夫 · 1951 香农", VIOLET),
        ("02 最优分配", "拉格朗日黄金平衡式", "算力约束下参数与词元等比", "2022 Chinchilla 70B", GOLD),
        ("03 现实修正", "推理经济与数据墙", "过训练换推理；4 轮后趋饱和", "Llama 3 · Epoch AI", BLUE),
        ("04 生命科学", "蛋白涌现与细胞底板", "ESM-2 涌现 3D；单细胞重信噪", "Science 2023 · scFM", MINT),
    ]

    xs = [92, 368, 644, 920]
    pillar_starts = [0.6, 4.2, 8.0, 11.4]
    for idx, (tag, title_p, line1, line2, col) in enumerate(pillars):
        pi = progress(elapsed - pillar_starts[idx], 1.1) if step == 0 else 1.0
        if pi <= 0.02:
            continue
        x = xs[idx]
        draw.line((x, 232, x + 230 * pi, 232), fill=color(col, pi), width=3)
        label(draw, (x, 248), tag, 17, color(col, pi), role="sans_bold")
        label(draw, (x, 282), title_p, 21, color(WHITE, pi), role="sans_bold")
        label(draw, (x, 322), line1, 16, color(MUTED, pi))
        label(draw, (x, 350), line2, 15, color(col, pi * 0.85))

    a_eq = progress(elapsed - 14.5, 1.1) if step == 0 else 1.0
    if a_eq > 0.02:
        formula(draw, (600, 428), r"L(N, D) \;=\; E \;+\; \frac{A}{N^\alpha} \;+\; \frac{B}{D^\beta}, \quad C \approx 6ND", 28, color(GOLD, a_eq), anchor="mm")

    if step >= 1:
        a_t1 = progress(elapsed, 0.9)
        a_t2 = progress(elapsed - 3.0, 0.9)
        draw.line((92, 480, 92 + (1080 - 92) * a_t1, 480), fill=FAINT, width=1)
        label(draw, (92, 498), "下集 · 全系列终章 S4E07 预告", 18, color(CORAL, a_t1), role="sans_bold")
        if a_t2 > 0.02:
            label(draw, (92, 530), "《给 AI 加上“我不知道”：共形预测（Conformal Prediction）》", 24, color(WHITE, a_t2), role="sans_bold")
            label(draw, (92, 566), "有限样本分布无关置信保证：高风险医疗决策何时必须移交人类医生？", 17, color(MUTED, a_t2))


# ---------------------------------------------------------------------------
# Scene 12: Outro — Minimalist Black Stage + Glowing Scaling Envelope Emblem
# ---------------------------------------------------------------------------
def draw_outro(draw, step, elapsed, t):
    # Continuous non-flashing emblem & closing quote across both outro beats!
    a_main = progress(elapsed, 0.75) if step == 0 else 1.0
    a_sub = progress(elapsed, 0.65) if step >= 1 else 0.0

    def _paint_emblem(d, m, s):
        draw_scaling_emblem_hi(d, m, s, 640, 268, 168, 86, phase=t * 1.15, alpha=a_main)

    aa_overlay(draw, (440, 155, 840, 382), _paint_emblem)

    label(draw, (640, 422), "“堆砌规模并不是盲目的暴力，", 34, color(WHITE, a_main), role="serif_heavy", anchor="mm")
    label(draw, (640, 474), "真正决定天花板的，是数据里尚未被读懂的秩序。”", 34, color(GOLD, a_main), role="serif_heavy", anchor="mm")

    if step >= 1 and a_sub > 0.02:
        label(draw, (640, 544), "钟形之外 BeyondTheBell · S4E06 · 感谢观看", 20, color(MUTED, a_sub), role="sans", anchor="mm")
