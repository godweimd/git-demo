"""Act 3 & Act 4 animated scenes for S3E02 (AI SOTA Snooping, RNA-seq Volcano, GWAS Manhattan, Outro)."""

import numpy as np

import cinekit as ck

from .sim_check import (
    ai_benchmark_snooping_sim,
    gwas_manhattan_sim,
    rnaseq_volcano_sim,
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
    draw_dashed_line,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 8: ai_benchmarks (50-Benchmark SOTA Snooping + 100-HP Winner's Curse)
# ---------------------------------------------------------------------------


def draw_ai_benchmarks(draw, step, elapsed, t):
    heading(draw, "AI 多榜单刷 SOTA 与胜者诅咒")
    subheading(draw, "10,000 次零提升空模拟：新模型与基线完全相同，却频频“显著 SOTA”", "第三幕 · 现代 AI 映射")

    ai = ai_benchmark_snooping_sim()
    demo_z = ai["demo_z"]
    demo_p = ai["demo_p"]

    box = (112, 282, 678, 538)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "1"), (0.25, "13"), (0.50, "25"), (0.75, "38"), (1.0, "50")],
        y_ticks=[(0.0, "-3"), (0.5, "0"), (1.0, "+3")],
        x_label="50 个独立公开榜单（真实增益 = 0）",
        y_label="检验统计量 Z",
    )

    label(draw, (112, 212), "空模型 50 榜单实测：随机噪声即可跨过 ±1.96", 18, WHITE, role="sans_bold")

    bh_active = step >= 3
    bh_fade = progress(elapsed, 0.7) if step == 3 else 0.0

    def _paint_50_bars(d, m_fn, s):
        y_mid = 0.5 * (y0 + y1)
        d.line((*m_fn(x0, y_mid), *m_fn(x1, y_mid)), fill=(*FAINT, 210), width=max(1, int(1.4 * s)))
        y_hi = y_mid - (1.96 / 3.0) * (y_mid - y0)
        y_lo = y_mid + (1.96 / 3.0) * (y1 - y_mid)
        draw_dashed_line(d, m_fn(x0, y_hi), m_fn(x1, y_hi), (*CORAL, 195), width=max(1, int(1.8 * s)), dash=8 * s, gap=6 * s)
        draw_dashed_line(d, m_fn(x0, y_lo), m_fn(x1, y_lo), (*CORAL, 145), width=max(1, int(1.4 * s)), dash=8 * s, gap=6 * s)

        if bh_active:
            y_bh = y_mid - (2.88 / 3.0) * (y_mid - y0)
            draw_dashed_line(
                d,
                m_fn(x0, y_bh),
                m_fn(x1, y_bh),
                (*MINT, int(235 * bh_fade)),
                width=max(2, int(2.2 * s)),
                dash=6 * s,
                gap=4 * s,
            )

        bw = (x1 - x0) / 50.0
        rev_n = int(round(50 * progress(elapsed, 0.9))) if step == 0 else 50
        for i in range(rev_n):
            zv = float(np.clip(demo_z[i], -2.85, 2.85))
            is_raw_fp = float(demo_p[i]) < 0.05
            bx0 = x0 + i * bw + 1.8
            bx1 = x0 + (i + 1) * bw - 1.8
            by = y_mid - (zv / 3.0) * (y_mid - y0)
            top_y, bot_y = min(by, y_mid), max(by, y_mid)
            if is_raw_fp:
                if bh_active:
                    col = tuple(round(a + (b - a) * bh_fade) for a, b in zip(CORAL, FAINT))
                    alp = int(240 - 110 * bh_fade)
                else:
                    col = CORAL
                    alp = 240
            else:
                col = BLUE
                alp = 135
            d.rectangle((*m_fn(bx0, top_y), *m_fn(bx1, bot_y)), fill=(*col, alp))

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint_50_bars)

    y_mid = 0.5 * (y0 + y1)
    y_hi = y_mid - (1.96 / 3.0) * (y_mid - y0)
    label(draw, (x1 - 4, y_hi - 16), "未校正 ±1.96 (p=0.05)", 14, CORAL, role="sans", anchor="rm")
    if bh_active:
        # Place cleanly right-aligned above the right half of the plot, completely clear of title & Y label!
        label(draw, (x1 - 4, y0 - 12), "BH 校正后：0 个假 SOTA 通过！", 16, color(MINT, bh_fade), role="sans_bold", anchor="rb")

    rx = 724
    a1 = progress(elapsed, 0.55) if step == 1 else (1.0 if step >= 1 else 0.35)
    label(draw, (rx, 224), "10,000 次 50 榜单空模拟统计", 19, color(WHITE, a1), role="sans_bold")
    draw.line((rx, 254, 1148, 254), fill=FAINT, width=1)

    label(draw, (rx, 274), "至少刷出 1 个假 SOTA", 17, color(MUTED, a1), role="sans")
    label(draw, (1146, 270), f"{ai['empirical_any_fp']*100:.1f}%", 28, color(CORAL, a1), role="math_bold", anchor="rt")

    label(draw, (rx, 318), "平均每次白捡假榜单", 17, color(MUTED, a1), role="sans")
    label(draw, (1146, 314), f"{ai['mean_fp_count']:.2f} 个", 24, color(GOLD, a1), role="sans_bold", anchor="rt")

    if step >= 2:
        a2 = progress(elapsed, 0.6) if step == 2 else 1.0
        draw.line((rx, 358, 1148, 358), fill=FAINT, width=1)
        label(draw, (rx, 372), "100 组零增益超参数海选（胜者诅咒）", 18, color(GOLD, a2), role="sans_bold")

        bx0 = rx + 128
        bw_max = 228
        by1 = 414
        label(draw, (rx, by1 + 8), "验证集挑最优", 16, color(WHITE, a2), role="sans", anchor="lm")
        w_val = bw_max * (ai["hp_best_val"] / 2.8) * a2
        draw.rectangle((bx0, by1 - 2, bx0 + w_val, by1 + 18), fill=(*CORAL, 225))
        label(draw, (bx0 + w_val + 10, by1 + 8), f"+{ai['hp_best_val']:.2f}%", 17, color(CORAL, a2), role="math_bold", anchor="lm")

        by2 = 452
        label(draw, (rx, by2 + 8), "独立测试集", 16, color(MUTED, a2), role="sans", anchor="lm")
        w_tst = max(6, bw_max * (ai["hp_best_test"] / 2.8) * a2)
        draw.rectangle((bx0, by2 - 2, bx0 + w_tst, by2 + 18), fill=(*BLUE, 215))
        label(draw, (bx0 + w_tst + 10, by2 + 8), f"+{ai['hp_best_test']:.2f}%", 17, color(BLUE, a2), role="math_bold", anchor="lm")

    if step >= 3:
        a3 = progress(elapsed, 0.65)
        draw.line((rx, 492, 1106, 492), fill=color(MINT, a3 * 0.7), width=1)
        label(draw, (rx, 506), "施加 BH-FDR (q = 0.05) 校正后：", 17, color(MINT, a3), role="sans_bold")
        bh_pct = ai["bh_any_fp_rate"] * 100.0 + 1e-9
        label(draw, (rx, 538), f"假 SOTA 误报率  92.3% → {bh_pct:.1f}%", 20, color(MINT, a3), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: rnaseq_volcano (20,000-gene RNA-seq volcano plot: Raw vs Bonf vs BH)
# ---------------------------------------------------------------------------


def draw_rnaseq_volcano(draw, step, elapsed, t):
    heading(draw, "20,000 基因转录组火山图")
    subheading(draw, "教学仿真：19,500 个纯噪声基因 + 500 个真实差异表达基因", "第四幕 · 生物医药主场")

    rna = rnaseq_volcano_sim()
    lfc = rna["lfc"]
    nlp = rna["neg_log10_p"]
    is_true = rna["is_true"]
    raw_mask = rna["raw_mask"]
    bonf_mask = rna["bonf_mask"]
    bh_mask = rna["bh_mask"]

    box = (112, 248, 686, 540)
    x0, y0, x1, y1 = box
    draw_axis(
        draw,
        box,
        x_ticks=[(0.0, "-3"), (0.25, "-1.5"), (0.5, "0"), (0.75, "+1.5"), (1.0, "+3")],
        y_ticks=[(0.0, "0"), (3.0 / 14.0, "3"), (6.0 / 14.0, "6"), (10.0 / 14.0, "10"), (1.0, "14")],
        x_label="",
        y_label="",
    )
    formula(draw, (x0, y0 - 16), "-log_{10}(p)", 18, fill=MUTED, anchor="lb")
    formula(draw, (x1, y1 + 48), "表达差异倍数 log_2 FC", 17, fill=MUTED, anchor="rm")

    y_lim = 14.0
    x_lim = 3.0

    def _paint_volcano(d, m_fn, s):
        idx_sig = np.where(raw_mask | is_true)[0]
        idx_bg = np.where(~raw_mask & ~is_true)[0][::6]

        for i in idx_bg:
            xv = float(np.clip(lfc[i], -x_lim, x_lim))
            yv = float(np.clip(nlp[i], 0.0, y_lim))
            px = x0 + (xv + x_lim) / (2.0 * x_lim) * (x1 - x0)
            py = y1 - (yv / y_lim) * (y1 - y0)
            p = m_fn(px, py)
            r = 1.6 * s
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*FAINT, 115))

        for i in idx_sig:
            xv = float(np.clip(lfc[i], -x_lim, x_lim))
            yv = float(np.clip(nlp[i], 0.0, y_lim - 0.15))
            px = x0 + (xv + x_lim) / (2.0 * x_lim) * (x1 - x0)
            py = y1 - (yv / y_lim) * (y1 - y0)
            p = m_fn(px, py)
            tr = bool(is_true[i])

            if step == 0:
                col = MINT if tr else BLUE
                alp = 180 if tr else 90
                r = 2.1 * s if tr else 1.6 * s
            elif step == 1:
                if raw_mask[i]:
                    col = MINT if tr else CORAL
                    alp = 215 if not tr else 210
                    r = 2.2 * s
                else:
                    col = FAINT
                    alp = 95
                    r = 1.6 * s
            elif step == 2:
                if bonf_mask[i]:
                    col = GOLD
                    alp = 240
                    r = 2.4 * s
                elif tr:
                    col = BLUE
                    alp = 135
                    r = 2.0 * s
                else:
                    col = FAINT
                    alp = 75
                    r = 1.5 * s
            else:
                if bh_mask[i]:
                    col = MINT if tr else CORAL
                    alp = 235
                    r = 2.3 * s
                elif tr:
                    col = BLUE
                    alp = 120
                    r = 1.8 * s
                else:
                    col = FAINT
                    alp = 75
                    r = 1.5 * s
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*col, alp))

        y_raw = y1 - (1.301 / y_lim) * (y1 - y0)
        y_bh = y1 - (rna["bh_neg_log10"] / y_lim) * (y1 - y0)
        y_bonf = y1 - (rna["bonf_neg_log10"] / y_lim) * (y1 - y0)

        if step >= 1:
            draw_dashed_line(d, m_fn(x0, y_raw), m_fn(x1, y_raw), (*CORAL, 220 if step == 1 else 120), width=max(1, int(2.0 * s)), dash=8 * s, gap=5 * s)
        if step >= 2:
            draw_dashed_line(d, m_fn(x0, y_bonf), m_fn(x1, y_bonf), (*GOLD, 235 if step == 2 else 145), width=max(1, int(2.0 * s)), dash=8 * s, gap=5 * s)
        if step >= 3:
            a3 = progress(elapsed, 0.55)
            d.line((*m_fn(x0, y_bh), *m_fn(x1, y_bh)), fill=(*MINT, int(245 * a3)), width=max(2, int(2.6 * s)))

    aa_overlay(draw, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), _paint_volcano, scale=2)

    if step >= 1:
        y_raw = y1 - (1.301 / y_lim) * (y1 - y0)
        label(draw, (x1 - 6, y_raw - 13), "p = 0.05", 14, CORAL, role="math_bold", anchor="rm")
    if step >= 2:
        y_bonf = y1 - (rna["bonf_neg_log10"] / y_lim) * (y1 - y0)
        formula(draw, (x1 - 6, y_bonf - 14), "Bonf 2.5×10^{-6}", 14, fill=GOLD, anchor="rm")
    if step >= 3:
        y_bh = y1 - (rna["bh_neg_log10"] / y_lim) * (y1 - y0)
        label(draw, (x1 - 6, y_bh - 14), "BH q = 0.05", 15, MINT, role="math_bold", anchor="rm")

    # Right column: Scoreboard for Raw / Bonferroni / BH (compact spacing for ample bottom clearance)
    rx = 724
    label(draw, (rx, 212), "三套筛选标准成绩单（共 500 真基因）", 19, WHITE, role="sans_bold")
    draw.line((rx, 242, 1146, 242), fill=FAINT, width=1)

    cards = [
        (1, "① 原始 p < 0.05（未校正）", rna["raw"], CORAL, "名单三分之二是噪声！"),
        (2, "② Bonferroni（p < 2.5×10^{-6}）", rna["bonf"], GOLD, "零假货，但漏掉 57.8% 真基因"),
        (3, "③ BH-FDR（q = 0.05）", rna["bh"], MINT, "召回近乎翻倍，假货锁在 4.9%"),
    ]
    for req_step, title, info, col, note in cards:
        idx = req_step - 1
        cy = 258 + idx * 98
        if step < req_step:
            a = 0.22
        elif step == req_step:
            a = progress(elapsed, 0.55)
        else:
            a = 0.86 if req_step < 3 else 1.0

        formula(draw, (rx, cy + 10), title, 18, fill=color(col, a), anchor="lm")
        stat_line = f"宣布 {info['R']}  |  真 {info['S']}（召回 {info['recall']*100:.1f}%） |  假 {info['V']}"
        label(draw, (rx, cy + 28), stat_line, 16, color(WHITE, a), role="sans")

        bx0, bw = rx, 242
        by = cy + 54
        s_frac = info["S"] / max(1, info["R"])
        v_frac = info["V"] / max(1, info["R"])
        w_s = bw * s_frac * a
        w_v = bw * v_frac * a
        if w_s > 1:
            draw.rectangle((bx0, by, bx0 + w_s, by + 11), fill=(*MINT, int(230 * a)))
        if w_v > 1:
            draw.rectangle((bx0 + w_s, by, bx0 + w_s + w_v, by + 11), fill=(*CORAL, int(230 * a)))
        label(draw, (bx0 + bw + 12, by + 5), f"FDP {info['fdp']*100:.1f}%", 16, color(col, a), role="math_bold", anchor="lm")
        if step == req_step or (step == 3 and req_step == 3):
            label(draw, (rx, cy + 72), note, 14, color(MUTED, a), role="sans")


# ---------------------------------------------------------------------------
# Scene 10: gwas_manhattan (22-chromosome Manhattan plot + 5e-8 line + Dual-Track Rule)
# ---------------------------------------------------------------------------


def draw_gwas_manhattan(draw, step, elapsed, t):
    heading(draw, "GWAS 百万 SNP 与全基因组显著红线")
    subheading(draw, "为什么全基因组关联研究仍坚守 Bonferroni？探索与确证的黄金双轨", "第四幕 · 基因与临床")

    gw = gwas_manhattan_sim()
    box = (112, 232, 1146, 422)
    x0, y0, x1, y1 = box
    y_max = 14.5

    chr_ticks = [
        (float(gw["chr_centers"][c]), str(c + 1))
        for c in (0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 18, 21)
    ]
    draw_axis(
        draw,
        box,
        x_ticks=chr_ticks,
        y_ticks=[(0.0, "0"), (5.0 / y_max, "5"), (7.301 / y_max, "7.3"), (12.0 / y_max, "12")],
        x_label="人类常染色体（1 — 22）",
        y_label="",
    )
    formula(draw, (x0, y0 - 14), "-log_{10}(p)", 17, fill=MUTED, anchor="lb")

    sweep = progress(elapsed, 1.1) if step == 0 else 1.0

    def _paint_manhattan(d, m_fn, s):
        bg_x, bg_y, bg_c = gw["bg_x"], gw["bg_y"], gw["bg_chr"]
        for i in range(len(bg_x)):
            if bg_x[i] > sweep:
                continue
            px = x0 + float(bg_x[i]) * (x1 - x0)
            py = y1 - min(float(bg_y[i]), y_max) / y_max * (y1 - y0)
            col = BLUE if (int(bg_c[i]) % 2 == 0) else MUTED
            p = m_fn(px, py)
            r = 1.6 * s
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*col, 130))

        pk_x, pk_y = gw["peak_x"], gw["peak_y"]
        for i in range(len(pk_x)):
            if pk_x[i] > sweep:
                continue
            px = x0 + float(pk_x[i]) * (x1 - x0)
            py = y1 - min(float(pk_y[i]), y_max) / y_max * (y1 - y0)
            above = float(pk_y[i]) >= gw["gwas_line"]
            col = MINT if above else GOLD
            p = m_fn(px, py)
            r = (2.4 if above else 1.9) * s
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=(*col, 240 if above else 175))

        y_sugg = y1 - (gw["sugg_line"] / y_max) * (y1 - y0)
        y_gwas = y1 - (gw["gwas_line"] / y_max) * (y1 - y0)
        draw_dashed_line(d, m_fn(x0, y_sugg), m_fn(x1, y_sugg), (*FAINT, 185), width=max(1, int(1.4 * s)), dash=6 * s, gap=6 * s)
        d.line((*m_fn(x0, y_gwas), *m_fn(x1, y_gwas)), fill=(*CORAL, 240), width=max(2, int(2.4 * s)))

    aa_overlay(draw, (x0 - 6, y0 - 6, x1 + 6, y1 + 6), _paint_manhattan, scale=2)

    # Place red-line callout cleanly in open valley above chr8..chr14 (x in [580, 910], zero collision with chr6 or chr16 peaks!)
    y_gwas = y1 - (gw["gwas_line"] / y_max) * (y1 - y0)
    formula(draw, (746, y_gwas - 18), "显著红线  p = 5×10^{-8}  (-log_{10}p = 7.30)", 16, fill=CORAL, anchor="mm")

    by = 482
    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        label(draw, (112, by), "Pe'er et al. (2008, Genetic Epidemiology)", 17, color(GOLD, a1), role="sans_bold")
        formula(draw, (112, by + 40), "m_{eff} ≈ 10^6   →   α' = 0.05 / 10^6 = 5×10^{-8}", 23, fill=color(WHITE, a1), anchor="lm")
        label(draw, (112, by + 76), "连锁不平衡（LD）下全基因组等价约一百万独立检验", 16, color(MUTED, a1), role="sans")

    if step >= 2:
        a2 = progress(elapsed, 0.60)
        draw.line((648, by - 4, 648, by + 96), fill=FAINT, width=1)
        label(draw, (674, by), "生物统计黄金双轨法则", 18, color(VIOLET, a2), role="sans_bold")
        label(draw, (674, by + 34), "● 探索筛选（RNA-seq / eQTL / 多指标）→ 用 FDR", 16, color(MINT, a2), role="sans_bold")
        label(draw, (674, by + 64), "● 确证认定（GWAS 位点 / FDA 主终点）→ 守 FWER", 16, color(CORAL, a2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 11: takeaway (One Blueprint, Three Worlds + Next Episode S3E03 Teaser)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "同一套多重检验数学，横跨统计理论、AI 评测与生命科学", "全集总结")

    cols = [
        (
            "数理基石",
            BLUE,
            [
                ("prefix_formula", "·  FWER = ", "1 - (1 - α)^m"),
                ("text", "·  Bonferroni：并集界锁死 α/m", ""),
                ("text", "·  BH-FDR：阶梯斜线 (k/m)·q", ""),
                ("text", "·  留一法四行消元：FDR ≤ q", ""),
            ],
        ),
        (
            "AI 与大模型",
            GOLD,
            [
                ("text", "·  50 榜单零提升 → 92.3% 假 SOTA", ""),
                ("text", "·  100 组超参海选 → 胜者诅咒", ""),
                ("text", "·  多指标平台区分主/探索指标", ""),
                ("text", "·  BH 校正将假 SOTA 压回 5.2%", ""),
            ],
        ),
        (
            "生物医药主场",
            MINT,
            [
                ("text", "·  死三文鱼 fMRI：16 亮点归零", ""),
                ("text", "·  20,000 基因火山图：BH 召回 77%", ""),
                ("prefix_formula", "·  GWAS 百万 SNP：", "5×10^{-8} 红线"),
                ("text", "·  探索用 FDR · 确证守 FWER", ""),
            ],
        ),
    ]

    xs = [96, 458, 820]
    a0 = progress(elapsed, 0.65) if step == 0 else 1.0
    for (title, col, bullets), cx in zip(cols, xs):
        label(draw, (cx, 232), title, 25, color(col, a0), role="sans_bold")
        draw.line((cx, 268, cx + 318, 268), fill=color(col, a0 * 0.75), width=2)
        for i, (kind, line, tail_expr) in enumerate(bullets):
            line_col = color(WHITE if i == 3 else MUTED, a0)
            y_row = 294 + i * 44
            if kind == "prefix_formula":
                label(draw, (cx, y_row), line, 18, line_col, role="sans")
                w_pre = draw.textlength(line, font=ck.get_font("sans", 18))
                formula(draw, (cx + w_pre, y_row + 10), tail_expr, 18, fill=line_col, anchor="lm")
            else:
                label(draw, (cx, y_row), line, 18, line_col, role="sans")

    if step >= 1:
        a1 = progress(elapsed, 0.65)
        draw.line((96, 496, 1106, 496), fill=FAINT, width=1)
        label(draw, (96, 516), "下集预告 · S3E03", 18, color(VIOLET, a1), role="sans_bold")
        label(
            draw,
            (96, 548),
            "回归与逻辑回归：从高尔顿的身高“向平庸回归”，到现代大模型输出层的 softmax",
            22,
            color(WHITE, a1),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 12: outro (Pure-black minimalist philosophical closing line)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.9) if step == 0 else 1.0
    label(
        draw,
        (640, 292),
        "把望远镜扫过整片星空，总会有几颗噪点恰好闪烁；",
        33,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(
        draw,
        (640, 356),
        "多重检验校正，是分辨星辰与幻觉的滤光片。",
        35,
        color(MINT, a0),
        role="serif_heavy",
        anchor="mm",
    )
    draw.line((460, 412, 820, 412), fill=color(FAINT, a0), width=1)

    if step >= 1:
        a1 = progress(elapsed, 0.75)
        label(
            draw,
            (640, 456),
            "钟形之外  ·  BeyondTheBell  ·  S3E02",
            22,
            color(MUTED, a1),
            role="math_bold",
            anchor="mm",
        )
