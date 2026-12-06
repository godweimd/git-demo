"""Act 3 & Act 4 animated scenes for S3E05 (Bagging/OOB, LLM Eval, ROC-AUC, Felsenstein Phylo, Takeaway, Outro)."""

import math

import numpy as np

from .sim_check import (
    bagging_oob_simulation,
    biomarker_roc_bootstrap,
    llm_paired_eval_sim,
    phylo_bootstrap_sim,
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
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    draw_histogram_hi,
    formula,
    heading,
    label,
    progress,
    subheading,
)


# ---------------------------------------------------------------------------
# Scene 7: bagging_rf_oob (Single Deep Tree vs Bagging, OOB Curve & RF Variance)
# ---------------------------------------------------------------------------


def draw_bagging_rf_oob(draw, step, elapsed, t):
    heading(draw, "Bagging、随机森林与免费袋外误差")
    subheading(draw, "左：单棵深树剧烈震荡 vs 80 棵自助树平均 ｜ 右：36.8% 免费 OOB 误差紧贴测试误差", "第三幕 · 机器学习")

    bag = bagging_oob_simulation()
    x_tr, y_tr = bag["x_tr"], bag["y_tr"]
    x_te = bag["x_te"]
    y_clean = bag["y_te_clean"]
    y_single = bag["single_pred"]
    y_bag = bag["bag_pred"]

    # Left: 1D noisy sine regression (x in [0, 2pi], y in [-2.2, 2.2])
    lx0, ly0, lx1, ly1 = 104, 236, 586, 536
    draw_axis(
        draw,
        (lx0, ly0, lx1, ly1),
        x_ticks=[(0.0, "0"), (0.5, "π"), (1.0, "2π")],
        y_ticks=[(0.0, "-2"), (0.5, "0"), (1.0, "+2")],
        x_label="输入特征 x",
        y_label="回归预测（单树 MSE 0.561 → 集成 0.418）",
    )

    def _map_xy(xv, yv):
        px = lx0 + (lx1 - lx0) * (xv / (2.0 * math.pi))
        py = ly1 - (ly1 - ly0) * ((yv + 2.2) / 4.4)
        return px, max(ly0, min(ly1, py))

    rev_bag = progress(elapsed, 0.80) if step == 1 else (1.0 if step >= 1 else 0.0)

    def _paint_reg(d, m, s):
        # Training scatter points
        for xv, yv in zip(x_tr, y_tr):
            px, py = _map_xy(xv, yv)
            d.ellipse((*m(px - 3.0, py - 3.0), *m(px + 3.0, py + 3.0)), fill=(*MUTED, 145))

        # True sine curve (Blue dashed)
        pts_true = [m(*_map_xy(xv, yv)) for xv, yv in zip(x_te, y_clean)]
        for a, b in zip(pts_true[:-1:3], pts_true[1::3]):
            d.line((*a, *b), fill=(*BLUE, 185), width=max(2, int(2.0 * s)))

        # Single unpruned CART tree (Coral jagged)
        alpha_s = 235 if step == 0 else 115
        pts_s = [m(*_map_xy(xv, yv)) for xv, yv in zip(x_te, y_single)]
        d.line(pts_s, fill=(*CORAL, alpha_s), width=max(2, int(2.2 * s)))

        # Bagged 80-tree average (Mint smooth)
        if step >= 1 and rev_bag > 0.02:
            n_show = max(2, int(len(x_te) * rev_bag))
            pts_b = [m(*_map_xy(x_te[i], y_bag[i])) for i in range(n_show)]
            d.line(pts_b, fill=(*MINT, 250), width=max(2, int(3.4 * s)))

    aa_overlay(draw, (lx0 - 6, ly0 - 6, lx1 + 6, ly1 + 6), _paint_reg)
    label(draw, (lx1 - 4, ly0 + 6), "— 单棵深树（MSE 0.561）", 14, CORAL, role="sans_bold", anchor="rt")
    if step >= 1:
        label(draw, (lx1 - 4, ly0 + 28), "— 80 棵 Bagging（MSE 0.418）", 14, MINT, role="sans_bold", anchor="rt")
    label(draw, (lx1 - 4, ly0 + 50), "-- 真实信号 sin(x)", 14, BLUE, role="sans", anchor="rt")

    # Right top: OOB MSE vs Independent Test MSE convergence curve (B = 1..80, MSE in [0.35, 0.90])
    rx0, ry0, rx1, ry1 = 648, 236, 1084, 404
    draw_axis(
        draw,
        (rx0, ry0, rx1, ry1),
        x_ticks=[(0.0, "1"), (0.5, "40"), (1.0, "80 棵树")],
        y_ticks=[(0.0, "0.35"), (0.5, "0.60"), (1.0, "0.85")],
        y_label="免费袋外误差 OOB vs 独立测试 MSE",
    )

    if step >= 2:
        rev_c = progress(elapsed, 0.80) if step == 2 else 1.0
        bs = bag["bs"]
        oob_c = bag["oob_mse_curve"]
        tst_c = bag["test_mse_curve"]
        n_c = max(2, int(len(bs) * rev_c))

        def _paint_oob(d, m, s):
            def _pts(arr):
                out = []
                for i in range(n_c):
                    px = rx0 + (rx1 - rx0) * ((bs[i] - 1.0) / 79.0)
                    py = ry1 - (ry1 - ry0) * max(0.0, min(1.0, (arr[i] - 0.35) / 0.50))
                    out.append(m(px, py))
                return out

            d.line(_pts(tst_c), fill=(*BLUE, 235), width=max(2, int(2.6 * s)))
            d.line(_pts(oob_c), fill=(*GOLD, 245), width=max(2, int(2.8 * s)))

        aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_oob)
        label(draw, (rx1 - 4, ry0 + 6), "— 免费 OOB MSE (0.448 · 36.3% 袋外)", 14, GOLD, role="sans_bold", anchor="rt")
        label(draw, (rx1 - 4, ry0 + 28), "— 独立测试 MSE (0.418)", 14, BLUE, role="sans_bold", anchor="rt")
    else:
        label(draw, (rx0 + 18, ry0 + 66), "每棵树有放回重抽训练集 → 平均留出 36.8% 袋外样本", 16, MUTED, role="sans")

    # Right bottom: Random Forest variance reduction formula
    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx0, 444, 1110, 444), fill=FAINT, width=1)
        label(draw, (rx0, 458), "2001 Breiman 随机森林：随机挑特征子集压低 ρ", 18, color(MINT, a3), role="sans_bold")
        formula(
            draw,
            (rx0 + 6, 514),
            r"Var\left(\frac{1}{B}\sum_{b=1}^{B} f_b\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2",
            23,
            color(WHITE, a3),
        )
        label(draw, (rx0 + 6, 558), "Bagging 消去第二项；随机特征压低第一项相关性 ρ！", 15, color(GOLD, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 8: llm_eval_resampling (Paired Bootstrap F1 & Paired Permutation on N=500)
# ---------------------------------------------------------------------------


def draw_llm_eval_resampling(draw, step, elapsed, t):
    heading(draw, "大模型评测：复杂指标与配对重抽样")
    subheading(draw, "F1 / BLEU / Pass@k 没有解析方差公式：用 500 题配对重抽样识破榜单虚涨", "第三幕 · 大模型评测")

    llm = llm_paired_eval_sim()
    obs_pp = llm["obs_delta"] * 100.0
    boot_pp = llm["boot_deltas"] * 100.0
    lo_pp, hi_pp = llm["ci_delta"][0] * 100.0, llm["ci_delta"][1] * 100.0

    # Left: Paired Bootstrap delta-F1 histogram (-6pp to +8pp)
    px0, py0, px1, py1 = 108, 240, 616, 534
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "-6%"), (6 / 14, "0%"), (10 / 14, "+4%"), (1.0, "+8%")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        x_label="模型 B - 模型 A 的 F1 差值（百分点）",
        y_label="500 题配对 Bootstrap 分布（B = 2,000）",
    )

    rev_h = progress(elapsed, 0.75) if step == 1 else (1.0 if step >= 1 else 0.0)

    def _paint_llm(d, m, s):
        x0_line = px0 + (px1 - px0) * (6.0 / 14.0)
        draw_dashed_line(d, m(x0_line, py0), m(x0_line, py1), (*MUTED, 195), width=max(1, int(1.8 * s)), dash=int(7 * s), gap=int(5 * s))

        if rev_h > 0.02:
            draw_histogram_hi(
                d,
                boot_pp,
                (px0, py0, px1, py1),
                xmin=-6.0,
                xmax=8.0,
                bins=34,
                m=m,
                s=s,
                base_fill=(*VIOLET, 185),
                highlight_fn=lambda v: v < lo_pp or v > hi_pp,
                highlight_fill=(*FAINT, 170),
                reveal=rev_h,
            )
            # 95% CI boundaries & observed delta stop cleanly below top-right legend
            y_top_l = py0 + 54
            for qv in (lo_pp, hi_pp):
                qx = px0 + (px1 - px0) * ((qv + 6.0) / 14.0)
                d.line((*m(qx, y_top_l), *m(qx, py1)), fill=(*GOLD, 240), width=max(2, int(2.4 * s)))
            # Observed delta (+1.15pp)
            ox = px0 + (px1 - px0) * ((obs_pp + 6.0) / 14.0)
            d.line((*m(ox, y_top_l), *m(ox, py1)), fill=(*CORAL, 250), width=max(2, int(2.8 * s)))

    aa_overlay(draw, (px0 - 6, py0 - 6, px1 + 6, py1 + 6), _paint_llm)
    if step >= 1:
        label(draw, (px1 - 4, py0 + 8), "实测差值 +1.15%（红线）", 14, CORAL, role="sans_bold", anchor="rt")
        label(draw, (px1 - 4, py0 + 30), "95% CI (-2.04%, +4.13%) 横跨 0！", 14, GOLD, role="sans_bold", anchor="rt")

    # Right: Benchmark summary & Paired vs Unpaired SE contrast
    rx = 662
    a0 = progress(elapsed, 0.50) if step == 0 else 1.0
    label(draw, (rx, 224), "非均值复杂指标的统计困境", 20, color(WHITE, a0), role="sans_bold")
    draw.line((rx, 256, 1136, 256), fill=FAINT, width=1)
    label(draw, (rx, 272), "模型 A：F1 = 82.60%   vs   模型 B：F1 = 83.75%", 18, color(BLUE, a0), role="sans_bold")
    label(draw, (rx, 304), "表面领先 +1.15 个百分点，能宣称 SOTA 吗？", 17, color(MUTED, a0), role="sans")

    if step >= 1:
        a1 = progress(elapsed, 0.55) if step == 1 else 1.0
        draw.line((rx, 342, 1136, 342), fill=FAINT, width=1)
        label(draw, (rx, 358), "配对重抽样诊断结果（N = 500 题）：", 18, color(CORAL, a1), role="sans_bold")
        label(draw, (rx + 8, 390), "配对 Bootstrap 95% CI：(-2.04%, +4.13%) → 跨 0", 16, color(GOLD, a1), role="sans_bold")
        label(draw, (rx + 8, 418), "配对置换检验（随机互换 A/B）：p = 0.512 → 不显著", 16, color(CORAL, a1), role="sans")

    if step >= 2:
        a2 = progress(elapsed, 0.55)
        draw.line((rx, 456, 1136, 456), fill=FAINT, width=1)
        label(draw, (rx, 472), "为什么必须“按题号成对重抽”？", 18, color(MINT, a2), role="sans_bold")
        label(draw, (rx + 8, 504), "非配对独立重抽 SE = 2.69%（混入题目难易方差）", 15, color(MUTED, a2), role="sans")
        label(draw, (rx + 8, 532), "按题号配对重抽 SE = 1.59%（标准误压低 41%！）", 17, color(MINT, a2), role="sans_bold")


# ---------------------------------------------------------------------------
# Scene 9: biomarker_roc_auc (Stratified Bootstrap ROC Band + AUC CI vs DeLong)
# ---------------------------------------------------------------------------


def draw_biomarker_roc_auc(draw, step, elapsed, t):
    heading(draw, "肿瘤早筛：ROC 曲线与 AUC 置信带")
    subheading(draw, "左：240 例队列 ROC 曲线与分层 Bootstrap 95% 置信带 ｜ 右：AUC 分布吻合 DeLong 法", "第四幕 · 生物医药主场")

    roc = biomarker_roc_bootstrap()
    fpr, tpr = roc["fpr"], roc["tpr"]
    fg, t_lo, t_hi = roc["fpr_grid"], roc["tpr_lo"], roc["tpr_hi"]
    aucs = roc["boot_aucs"]
    lo_a, hi_a = roc["auc_ci"]

    # Left: ROC curve + stratified bootstrap 95% band (square aspect)
    lx0, ly0, lx1, ly1 = 116, 232, 488, 536
    draw_axis(
        draw,
        (lx0, ly0, lx1, ly1),
        x_ticks=[(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")],
        y_ticks=[(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")],
        x_label="假阳性率 FPR（1 - 特异度）",
        y_label="灵敏度 TPR（100 阳 + 140 阴）",
    )

    rev_roc = progress(elapsed, 0.80) if step == 0 else 1.0
    a_band = progress(elapsed, 0.65) if step == 2 else (1.0 if step >= 2 else 0.0)

    def _paint_roc(d, m, s):
        # Diagonal random-guess line
        draw_dashed_line(d, m(lx0, ly1), m(lx1, ly0), (*FAINT, 195), width=max(1, int(1.6 * s)), dash=int(7 * s), gap=int(5 * s))

        # Stratified 95% ROC confidence band (Violet translucent)
        if a_band > 0.02:
            top_pts = [m(lx0 + (lx1 - lx0) * fv, ly1 - (ly1 - ly0) * hv) for fv, hv in zip(fg, t_hi)]
            bot_pts = [m(lx0 + (lx1 - lx0) * fv, ly1 - (ly1 - ly0) * lv) for fv, lv in zip(fg, t_lo)]
            d.polygon(top_pts + list(reversed(bot_pts)), fill=(*VIOLET, int(68 * a_band)))
            d.line(top_pts, fill=(*VIOLET, int(190 * a_band)), width=max(1, int(1.6 * s)))
            d.line(bot_pts, fill=(*VIOLET, int(190 * a_band)), width=max(1, int(1.6 * s)))

        # Main empirical ROC curve (Mint)
        n_show = max(2, int(len(fpr) * rev_roc))
        pts = [m(lx0 + (lx1 - lx0) * fpr[i], ly1 - (ly1 - ly0) * tpr[i]) for i in range(n_show)]
        d.line(pts, fill=(*MINT, 255), width=max(2, int(3.2 * s)))

    aa_overlay(draw, (lx0 - 6, ly0 - 6, lx1 + 6, ly1 + 6), _paint_roc)
    label(draw, (lx1 - 8, ly1 - 44), "实测 AUC = 0.870", 17, MINT, role="math_bold", anchor="rb")
    if step >= 2:
        label(draw, (lx1 - 8, ly1 - 18), "阴影：分层 95% 置信带", 14, VIOLET, role="sans_bold", anchor="rb")

    # Right top: B=2,000 Bootstrap AUC histogram (0.76..0.96)
    rx0, ry0, rx1, ry1 = 566, 236, 1084, 396
    draw_axis(
        draw,
        (rx0, ry0, rx1, ry1),
        x_ticks=[(0.0, "0.76"), (0.25, "0.81"), (0.5, "0.86"), (0.75, "0.91"), (1.0, "0.96")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        y_label="分层 Bootstrap AUC 分布（B = 2,000）",
    )

    if step >= 2:
        rev_h = progress(elapsed, 0.75) if step == 2 else 1.0

        def _paint_auc_hist(d, m, s):
            draw_histogram_hi(
                d,
                aucs,
                (rx0, ry0, rx1, ry1),
                xmin=0.76,
                xmax=0.96,
                bins=32,
                m=m,
                s=s,
                base_fill=(*MINT, 190),
                highlight_fn=lambda v: v < lo_a or v > hi_a,
                highlight_fill=(*FAINT, 175),
                reveal=rev_h,
            )
            for qv in (lo_a, hi_a):
                qx = rx0 + (rx1 - rx0) * ((qv - 0.76) / 0.20)
                d.line((*m(qx, ry0), *m(qx, ry1)), fill=(*GOLD, 245), width=max(2, int(2.4 * s)))

        aa_overlay(draw, (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6), _paint_auc_hist)
    else:
        a1 = progress(elapsed, 0.50) if step == 1 else 1.0
        label(draw, (rx0 + 14, ry0 + 48), "分层重抽样策略：阳性组 100 例组内有放回重抽", 17, color(MINT, a1), role="sans_bold")
        label(draw, (rx0 + 14, ry0 + 82), "阴性组 140 例组内有放回重抽 → 严守队列患病结构", 16, color(WHITE, a1), role="sans")

    # Right bottom: Comparison with DeLong & clinical advantages
    if step >= 2:
        a2 = progress(elapsed, 0.50) if step == 2 else 1.0
        draw.line((rx0, 434, 1110, 434), fill=FAINT, width=1)
        label(draw, (rx0, 448), "分层 Bootstrap 95% CI：(0.822, 0.915) · SE = 0.024", 18, color(GOLD, a2), role="sans_bold")
        label(draw, (rx0, 480), "DeLong 解析法 95% CI：(0.824, 0.917) · SE = 0.024", 17, color(BLUE, a2), role="sans")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        draw.line((rx0, 514, 1110, 514), fill=FAINT, width=1)
        label(draw, (rx0, 528), "临床审批杀手锏：特定 95% 特异度下的灵敏度 CI 与多指标", 15, color(WHITE, a3), role="sans_bold")
        label(draw, (rx0, 554), "增量 ΔAUC，解析法无解，分层配对自助法数行代码搞定！", 15, color(VIOLET, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 10: felsenstein_phylo (Felsenstein 1985 DNA Column Resampling -> Tree Support)
# ---------------------------------------------------------------------------


def draw_felsenstein_phylo(draw, step, elapsed, t):
    heading(draw, "进化树分支上的数字：Felsenstein 1985")
    subheading(draw, "左：有放回重抽 DNA 序列比对位点列 ｜ 右：1,000 棵重抽样进化树统计分支重现率", "第四幕 · 进化生物学奇迹")

    phy = phylo_bootstrap_sim()
    seqs = phy["seqs"]  # shape (5, 200)
    sup_ab = phy["support_ab"]
    sup_cd = phy["support_cd"]
    sup_abcd = phy["support_abcd"]

    # Left: DNA multi-sequence alignment matrix (display first 20 informative-looking columns)
    mx0, my0 = 114, 244
    n_cols = 20
    cw, ch = 18, 28
    base_chars = ("A", "C", "G", "T")
    base_cols = (MINT, BLUE, GOLD, CORAL)
    taxa = ("物种 A", "物种 B", "物种 C", "物种 D", "外群 E")

    label(draw, (mx0, my0 - 18), "原始 DNA 比对矩阵（5 物种 × L = 200 位点列）", 16, MUTED, role="sans", anchor="lb")

    a1 = progress(elapsed, 0.65) if step == 1 else (1.0 if step >= 1 else 0.75)
    # Highlight moving sampled columns in step >= 2
    hi_cols = {2, 5, 9, 13, 17} if step < 2 else {(int(t * 5) + k * 4) % n_cols for k in range(5)}

    def _paint_dna(d, m, s):
        for r in range(5):
            ry = my0 + r * (ch + 4)
            for c in range(n_cols):
                cx = mx0 + c * (cw + 2)
                b = int(seqs[r, c])
                col = base_cols[b]
                al = 140 if (step >= 2 and c in hi_cols) else 65
                d.rounded_rectangle(
                    (*m(cx, ry), *m(cx + cw, ry + ch)),
                    radius=int(3 * s),
                    fill=(*col, int(al * a1)),
                    outline=(*col, int(195 * a1)) if (step >= 2 and c in hi_cols) else None,
                    width=max(1, int(1.4 * s)),
                )
        # Highlight a sampled column bracket in step >= 2
        if step >= 2:
            sc_idx = int(t * 3.0) % n_cols
            bx = mx0 + sc_idx * (cw + 2)
            d.rounded_rectangle(
                (*m(bx - 2, my0 - 4), *m(bx + cw + 2, my0 + 5 * (ch + 4))),
                radius=int(4 * s),
                outline=(*GOLD, 240),
                width=max(2, int(2.2 * s)),
            )

    aa_overlay(draw, (mx0 - 8, my0 - 10, mx0 + n_cols * (cw + 2) + 8, my0 + 5 * (ch + 4) + 10), _paint_dna)

    for r, name in enumerate(taxa):
        ry = my0 + r * (ch + 4) + ch * 0.5
        label(draw, (mx0 - 10, ry), name, 14, WHITE, role="sans", anchor="rm")
        for c in range(n_cols):
            cx = mx0 + c * (cw + 2) + cw * 0.5
            b = int(seqs[r, c])
            label(draw, (cx, ry), base_chars[b], 13, base_cols[b], role="math_bold", anchor="mm")

    # Resampling workflow summary under alignment matrix
    if step >= 1:
        a_info = progress(elapsed, 0.50) if step == 1 else 1.0
        label(draw, (mx0, 424), "1985 Felsenstein 核心洞见：", 17, color(GOLD, a_info), role="sans_bold")
        label(draw, (mx0, 454), "把每个碱基位点列（共 L = 200 列）当成独立样本！", 15, color(WHITE, a_info), role="sans")
    if step >= 2:
        a2 = progress(elapsed, 0.50) if step == 2 else 1.0
        label(draw, (mx0, 488), "① 有放回重抽 200 列 → 拼出新比对矩阵", 15, color(VIOLET, a2), role="sans_bold")
        label(draw, (mx0, 514), "② 重建 1,000 棵 Bootstrap 进化树", 15, color(MINT, a2), role="sans_bold")
        label(draw, (mx0, 540), "③ 统计每个演化分支重现的百分比 = 分支支持率", 15, color(GOLD, a2), role="sans_bold")

    # Right: Consensus Phylogenetic Tree with verified Bootstrap Support values
    tx0, tx1 = 626, 1020
    ty_tips = [256, 314, 376, 434, 496]  # A, B, C, D, E
    x_root = 648
    x_abcd = 724
    x_ab = 856
    x_cd = 816
    x_end = 992

    y_ab = 0.5 * (ty_tips[0] + ty_tips[1])
    y_cd = 0.5 * (ty_tips[2] + ty_tips[3])
    y_abcd = 0.5 * (y_ab + y_cd)
    y_root = 0.5 * (y_abcd + ty_tips[4])

    a_tree = progress(elapsed, 0.65) if step == 0 else 1.0

    def _paint_tree(d, m, s):
        lw = max(2, int(3.0 * s))
        # Root stem
        d.line((*m(x_root - 28, y_root), *m(x_root, y_root)), fill=(*MUTED, int(230 * a_tree)), width=lw)
        d.line((*m(x_root, y_abcd), *m(x_root, ty_tips[4])), fill=(*BLUE, int(235 * a_tree)), width=lw)
        d.line((*m(x_root, ty_tips[4]), *m(x_end, ty_tips[4])), fill=(*BLUE, int(235 * a_tree)), width=lw)

        # (A,B,C,D) main trunk
        c_main = GOLD if step >= 3 else BLUE
        d.line((*m(x_root, y_abcd), *m(x_abcd, y_abcd)), fill=(*c_main, int(245 * a_tree)), width=lw)
        d.line((*m(x_abcd, y_ab), *m(x_abcd, y_cd)), fill=(*c_main, int(235 * a_tree)), width=lw)

        # (A,B) strong clade (Mint)
        c_ab = MINT if step >= 3 else BLUE
        d.line((*m(x_abcd, y_ab), *m(x_ab, y_ab)), fill=(*c_ab, int(250 * a_tree)), width=lw)
        d.line((*m(x_ab, ty_tips[0]), *m(x_ab, ty_tips[1])), fill=(*c_ab, int(250 * a_tree)), width=lw)
        d.line((*m(x_ab, ty_tips[0]), *m(x_end, ty_tips[0])), fill=(*c_ab, int(250 * a_tree)), width=lw)
        d.line((*m(x_ab, ty_tips[1]), *m(x_end, ty_tips[1])), fill=(*c_ab, int(250 * a_tree)), width=lw)

        # (C,D) weak rapid-radiation clade (Coral dashed warning at step 3)
        c_cd = CORAL if step >= 3 else BLUE
        d.line((*m(x_abcd, y_cd), *m(x_cd, y_cd)), fill=(*c_cd, int(245 * a_tree)), width=lw)
        d.line((*m(x_cd, ty_tips[2]), *m(x_cd, ty_tips[3])), fill=(*c_cd, int(245 * a_tree)), width=lw)
        d.line((*m(x_cd, ty_tips[2]), *m(x_end, ty_tips[2])), fill=(*c_cd, int(245 * a_tree)), width=lw)
        d.line((*m(x_cd, ty_tips[3]), *m(x_end, ty_tips[3])), fill=(*c_cd, int(245 * a_tree)), width=lw)

        # Node dots
        for nx, ny, nc in ((x_ab, y_ab, c_ab), (x_cd, y_cd, c_cd), (x_abcd, y_abcd, c_main)):
            d.ellipse((*m(nx - 6, ny - 6), *m(nx + 6, ny + 6)), fill=(*nc, int(255 * a_tree)))

    aa_overlay(draw, (612, 224, 1040, 520), _paint_tree)

    for tip_y, name in zip(ty_tips, taxa):
        label(draw, (x_end + 12, tip_y), name, 16, WHITE, role="sans_bold", anchor="lm")

    # Bootstrap support percentages at internal nodes
    if step == 0 or step >= 3:
        a_sup = progress(elapsed, 0.55) if step in (0, 3) else 1.0
        lbl_ab = "100%" if step >= 3 else "98?"
        lbl_abcd = f"{sup_abcd:.1f}%" if step >= 3 else "90?"
        lbl_cd = f"{sup_cd:.1f}%" if step >= 3 else "55?"
        label(draw, (x_ab - 10, y_ab - 16), lbl_ab, 20, color(MINT, a_sup), role="math_bold", anchor="rb")
        label(draw, (x_abcd - 6, y_abcd - 16), lbl_abcd, 19, color(GOLD, a_sup), role="math_bold", anchor="rb")
        label(draw, (x_cd - 8, y_cd + 16), lbl_cd, 20, color(CORAL, a_sup), role="math_bold", anchor="rt")

    if step >= 3:
        a3 = progress(elapsed, 0.55)
        label(draw, (612, 532), f"实算 1,000 棵树：(A,B) {sup_ab:.0f}% · 主干 {sup_abcd:.1f}% 稳健", 15, color(MINT, a3), role="sans_bold")
        label(draw, (612, 558), f"(C,D) 仅 {sup_cd:.1f}%：快速辐射短枝证据尚弱，慎下结论！", 14, color(CORAL, a3), role="sans")


# ---------------------------------------------------------------------------
# Scene 11: takeaway (One Blueprint, Three Worlds + S3E06 Teaser)
# ---------------------------------------------------------------------------


def draw_takeaway(draw, step, elapsed, t):
    heading(draw, "一张蓝图，三个世界")
    subheading(draw, "从 1935 费雪置换与 1979 埃弗隆自助法，到随机森林、大模型评测与进化树", "全集总结")

    cols = [
        (
            96,
            BLUE,
            "数学基石",
            [
                "1935 费雪：无放回置换造 H0 零分布",
                "1979 埃弗隆：F_n 插件 → 有放回重抽",
                "袋外极限：(1 - 1/n)^n → e^-1 ≈ 36.8%",
                "失效红线：极值、极小样本与相关性",
            ],
        ),
        (
            446,
            GOLD,
            "AI 与大模型",
            [
                "Bagging：自助树平均大幅压低方差",
                "免费 OOB：36.8% 袋外紧贴测试误差",
                "随机森林：随机特征压低树间相关 ρ",
                "配对重抽样：F1/Pass@k 诚实评测",
            ],
        ),
        (
            796,
            MINT,
            "生物医药主场",
            [
                "肿瘤早筛：分层自助 ROC 95% 置信带",
                "AUC 区间 0.822–0.915 吻合 DeLong",
                "1985 Felsenstein：重抽 DNA 位点列",
                "进化树分支数字 = 千棵树重现率",
            ],
        ),
    ]

    a0 = progress(elapsed, 0.60) if step == 0 else 1.0
    for cx, col, title, items in cols:
        label(draw, (cx, 232), title, 25, color(col, a0), role="sans_bold")
        draw.line((cx, 270, cx + 310, 270), fill=col, width=2)
        for idx, line in enumerate(items):
            label(draw, (cx, 294 + idx * 44), line, 17, color(WHITE if idx % 2 == 0 else MUTED, a0), role="sans")

    if step >= 1:
        a1 = progress(elapsed, 0.55)
        draw.line((96, 488, 1086, 488), fill=FAINT, width=1)
        label(draw, (96, 512), "下一集预告 · S3E06", 19, color(VIOLET, a1), role="sans_bold")
        label(
            draw,
            (96, 544),
            "《因果推断与辛普森悖论：相关绝非因果》—— 当混杂因素悄悄逆转全局结论",
            20,
            color(WHITE, a1),
            role="sans_bold",
        )


# ---------------------------------------------------------------------------
# Scene 12: outro (Minimalist Pure-Black Philosophical Closing)
# ---------------------------------------------------------------------------


def draw_outro(draw, step, elapsed, t):
    a0 = progress(elapsed, 0.70) if step == 0 else 1.0
    label(
        draw,
        (640, 286),
        "不必幻想无限次重来，",
        40,
        color(WHITE, a0),
        role="serif_heavy",
        anchor="mm",
    )
    label(
        draw,
        (640, 354),
        "只要诚实对待手头的数据，它自己就会告诉你结论有多稳固。",
        31,
        color(GOLD, a0),
        role="serif_heavy",
        anchor="mm",
    )

    if step >= 1:
        a1 = progress(elapsed, 0.60)
        draw.line((440, 434, 840, 434), fill=FAINT, width=1)
        label(
            draw,
            (640, 474),
            "钟形之外  ·  BeyondTheBell  ·  S3E05",
            22,
            color(MUTED, a1),
            role="sans",
            anchor="mm",
        )
