"""Cinematic 3B1B dark-stage drawings for S5E05 (Nonparametric Hypothesis Tests)."""

from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from cinekit.episode import (
    BLUE, CORAL, FAINT, GOLD, MINT, MUTED, VIOLET, WHITE,
    aa_overlay, color, draw_arrow_hi, draw_dashed_line, formula, label, paste_portrait, progress,
)
from cinekit.easing import clamp

from .sim_check import (
    AI_GOF_CHI2, AI_GOF_EXP, AI_GOF_LABELS, AI_GOF_OBS, AI_GOF_P,
    AI_PERM_EXT, AI_PERM_P, AI_PERM_TOTAL, AI_SCORES_A, AI_SCORES_B,
    AI_U_A, AI_U_TOTAL, AI_W_A, AI_W_B, AI_WIN_PROB,
    CONTROL_CHANGES, GOF_CHI2, GOF_CRIT, GOF_DEV, GOF_EXP, GOF_OBS,
    GOF_P_CHI2, GOF_P_EXACT, GOF_PROBS, GOF_SHORT, GOF_TERMS,
    LOW, LOW_CHANGES, OUTLIER_DIFF, OUTLIER_LOW, OUTLIER_VAR_L,
    OUTLIER_WELCH_P, OUTLIER_WELCH_SE, OUTLIER_WELCH_T,
    PAIRED_P, PERM_COUNTS, PERM_EXTREME_2S, PERM_EXTREME_HIGH, PERM_EXTREME_LOW,
    PERM_P_EXACT, PERM_TOTAL, POOLED_ITEMS, POOLED_RANKS, SAMPLE_SHUFFLES,
    SIGN_NEG, SIGN_P_2S, SIGN_POS, SIGNED_RANK_ITEMS, SR_EXTREME_2S,
    SR_MEAN, SR_P_EXACT, SR_W_MINUS, SR_W_PLUS,
    U_CTRL, U_LOW, U_MAX, W_CTRL, W_LOW, W_MEAN, W_P_NORM, W_SD_TIE, W_Z_TIE,
    WELCH_P, WELCH_T, chi2_df2_pdf,
)

PEARSON = Path(__file__).resolve().parents[1] / "S5E02_point_estimation" / "assets" / "pearson_1910.jpg"

SEMANTIC = {
    "O": GOLD, "E": BLUE, "X": GOLD, "W": GOLD, "U": GOLD,
    "p": MINT, "α": CORAL, "χ": GOLD, "D": GOLD, "L": GOLD, "C": BLUE,
    "A": GOLD, "B": BLUE, "z": BLUE, "t": CORAL, "s": CORAL,
}


def math_tx(draw, x, y, expr, size=32, fill=WHITE, anchor="lm"):
    formula(draw, (x, y), expr, size, fill, anchor=anchor, color_map=SEMANTIC)


def title(draw, text, subtitle=None):
    label(draw, (88, 108), text, 44, WHITE, "serif_heavy")
    if subtitle:
        label(draw, (90, 166), subtitle, 20, MUTED, "sans")


def footer(draw, text, fill=MUTED):
    label(draw, (90, 578), text, 21, fill, "sans")


def dot(draw, x, y, r, fill, outline=None, width=2):
    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=width)


def fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        s = f"{int(round(v))}"
    else:
        s = f"{v:.1f}"
    return s.replace("-", "−")


def line_axis(draw, left, right, y, low, high, ticks, tick_fmt=None):
    def px(v):
        return left + (v - low) / (high - low) * (right - left)

    draw.line((left, y, right, y), fill=FAINT, width=2)
    for val in ticks:
        x = px(val)
        draw.line((x, y - 5, x, y + 6), fill=MUTED, width=2)
        txt = tick_fmt(val) if tick_fmt else f"{val:g}".replace("-", "−")
        label(draw, (x, y + 22), txt, 18, MUTED, "math", "mm")
    return px


def draw_bar_pair(draw, cx, base_y, max_h, max_val, exp_v, obs_v, cat_name, reveal=1.0, show_diff=False, highlight=0.0):
    """Draw side-by-side expected (hollow/muted BLUE) and observed (solid GOLD) bars."""
    bw = 54
    gap = 10
    h_exp = max_h * (exp_v / max_val)
    h_obs = max_h * (obs_v / max_val) * reveal
    ex0, ex1 = cx - bw - gap / 2, cx - gap / 2
    ox0, ox1 = cx + gap / 2, cx + bw + gap / 2

    if highlight > 0.02:
        top_y = base_y - max(h_exp, h_obs) - 36
        draw.rectangle(
            (ex0 - 10, top_y, ox1 + 10, base_y + 44),
            fill=color(GOLD, 0.07 * highlight),
            outline=color(GOLD, 0.45 * highlight),
            width=2,
        )

    # Expected bar (soft blue fill + crisp outline)
    draw.rectangle((ex0, base_y - h_exp, ex1, base_y), fill=color(BLUE, 0.22 + 0.14 * highlight), outline=BLUE, width=2)
    label(draw, ((ex0 + ex1) / 2, base_y - h_exp - 18), f"E={exp_v}", 19, BLUE, "math_bold", "mm")

    # Observed bar (gold fill)
    if h_obs > 1:
        draw.rectangle((ox0, base_y - h_obs, ox1, base_y), fill=color(GOLD, min(1.0, 0.78 + 0.18 * highlight)), outline=WHITE if highlight > 0.4 else GOLD, width=2)
    if reveal > 0.35:
        label(draw, ((ox0 + ox1) / 2, base_y - h_obs - 18), f"O={obs_v}", 19, GOLD, "math_bold", "mm")

    label(draw, (cx, base_y + 26), cat_name, 22, GOLD if highlight > 0.4 else WHITE, "sans_bold", "mm")

    if show_diff and obs_v != exp_v:
        diff = obs_v - exp_v
        dy_top = base_y - max(h_exp, h_obs) - 44
        tint = CORAL if diff < 0 else MINT
        sign = "+" if diff > 0 else "−"
        label(draw, (cx, dy_top), f"{sign}{abs(diff)}", 24, tint, "math_bold", "mm")
        # Clean dimension bracket outside the observed bar (never overlaps O= label)
        y_e = base_y - h_exp
        y_o = base_y - h_obs
        bx = ox1 + 9
        draw_dashed_line(draw, (ex1 + 2, y_e), (bx + 4, y_e), color(BLUE, 0.72), width=2, dash=4, gap=4)
        draw.line((ox1 + 2, y_o, bx + 4, y_o), fill=tint, width=2)
        draw.line((bx, y_e, bx, y_o), fill=tint, width=3)


# ---------------------------------------------------------------------------
# Scene 1: hook (5 steps: 0..4)
# ---------------------------------------------------------------------------

def hook(draw, step, elapsed, t):
    if step == 4:
        # Clean cinematic title card
        q0 = progress(elapsed, 0.7)
        q1 = progress(elapsed - 0.3, 0.7)
        label(draw, (92, 166), "数频数、排个名", 68, color(WHITE, q0), "serif_heavy")
        label(draw, (92, 260), "分别能检验什么？", 58, color(GOLD, q1), "serif_heavy")
        label(draw, (95, 364), "非参数假设检验  /  从样本到结论 · 第五集", 22, MUTED, "sans")
        # Two crisp preview motifs below
        q2 = progress(elapsed - 0.55, 0.7)
        if q2 > 0.05:
            # Motif 1: Goodness-of-fit mini bars
            bx0, by0 = 96, 520
            for i, (e, o) in enumerate(zip(GOF_EXP, GOF_OBS)):
                x = bx0 + i * 64
                draw.rectangle((x, by0 - e * 4.5, x + 22, by0), fill=color(BLUE, 0.28 * q2), outline=color(BLUE, q2), width=2)
                draw.rectangle((x + 26, by0 - o * 4.5 * q2, x + 48, by0), fill=color(GOLD, 0.75 * q2), outline=color(GOLD, q2), width=2)
            label(draw, (96, 540), "§9.1 拟合优度  (6,12,6) vs (3,12,9)", 19, color(BLUE, q2), "sans")

            # Motif 2: Rank-sum mini tiles
            rx0, ry0 = 540, 488
            for i, item in enumerate(POOLED_ITEMS):
                tx = rx0 + i * 44
                tint = GOLD if item["group"] == "L" else BLUE
                dot(draw, tx, ry0, 9, color(tint, 0.85 * q2))
                label(draw, (tx, ry0 + 24), fmt_num(item["rank"]), 14, color(MUTED, q2), "math", "mm")
            label(draw, (540, 540), "§9.2 秩和检验  合并平均秩 1 .. 12", 19, color(GOLD, q2), "sans")
        return

    if step == 3:
        title(draw, "脱离正态假设时，换哪把尺子？", "从参数检验走向非参数检验")
        q = progress(elapsed, 0.85)
        # Left column: Parametric S5E04
        label(draw, (112, 232), "上一集 · 参数检验 (S5E04)", 26, MUTED, "sans_bold")
        # Bell curve miniature
        xs = np.linspace(-3.2, 3.2, 100)
        ys = np.exp(-0.5 * xs * xs)
        pts = [(112 + (x + 3.2) / 6.4 * 360, 396 - y * 102) for x, y in zip(xs, ys)]
        def _bell(d, m, s):
            d.polygon([m(112, 396), *(m(*p) for p in pts), m(472, 396)], fill=(*BLUE, 48))
            d.line([m(*p) for p in pts], fill=(*BLUE, 210), width=2 * s, joint="curve")
        aa_overlay(draw, (104, 286, 480, 404), _bell, scale=2)
        draw.line((112, 396, 472, 396), fill=FAINT, width=2)
        label(draw, (112, 424), "依赖正态分布 · 比较均值与方差", 21, MUTED, "sans")
        label(draw, (112, 464), "遇到类别计数或极端异常值时失灵", 21, CORAL, "sans")

        # Divider arrow
        draw_arrow_hi(draw, (518, 360), (596, 360), color(GOLD, q), width=3, head_len=14)

        # Right column: Nonparametric S5E05
        label(draw, (636, 232), "本集 · 非参数假设检验", 28, GOLD, "sans_bold")
        # Branch 1: Counts
        draw.line((636, 304, 1110, 304), fill=FAINT, width=1)
        label(draw, (636, 326), "1. 数频数  →  拟合优度检验", 26, WHITE, "sans_bold")
        label(draw, (664, 366), "核对观察频数与理论模型是否一致", 20, BLUE, "sans")
        # Branch 2: Ranks
        draw.line((636, 420, 1110, 420), fill=FAINT, width=1)
        label(draw, (636, 442), "2. 排个名  →  秩和检验与符号秩", 26, WHITE, "sans_bold")
        label(draw, (664, 482), "用名次替代原始数值，不假定钟形曲线", 20, MINT, "sans")
        footer(draw, "两条路线：类别频数看卡方，排序名次看置换。", GOLD)
        return

    if step == 2:
        title(draw, "给频数表造一把尺子", "1900 · Karl Pearson / Philosophical Magazine")
        q = progress(elapsed, 0.75)
        paste_portrait(draw, PEARSON, 236, 364, width=182, height=220, alpha=q, ring_color=GOLD, centering=(0.5, 0.32))
        label(draw, (236, 496), "卡尔·皮尔逊 · 1910", 19, WHITE, "sans_bold", "mm")
        label(draw, (236, 524), "1900 年提出卡方拟合优度检验", 17, MUTED, "sans", "mm")

        # Right side: compact 3-bar visual + Pearson chi2 formula preview
        bx_list = (552, 756, 960)
        for bx, cat, e, o in zip(bx_list, GOF_SHORT, GOF_EXP, GOF_OBS):
            draw_bar_pair(draw, bx, 412, 134, 14, e, o, cat, reveal=1.0, show_diff=True)
        draw.line((462, 412, 1060, 412), fill=FAINT, width=2)
        math_tx(draw, 756, 518, r"X^2=\sum \frac{(O_i-E_i)^2}{E_i}", 34, GOLD, anchor="mm")
        footer(draw, "把整张频数表的偏差，合成一个可度量的统计量。", BLUE)
        return

    # Steps 0 & 1: Opening hook bar comparison
    title(draw, "观察频数对不上模型", "24 位受试者按预设界线的变化等级 · 虚构教学算例")
    reveal = progress(elapsed - 0.2, 1.0) if step == 0 else 1.0
    base_y = 472
    draw.line((130, base_y, 790, base_y), fill=FAINT, width=2)
    for idx, (cx, cat, e, o) in enumerate(zip((240, 460, 680), GOF_SHORT, GOF_EXP, GOF_OBS)):
        hl = 0.0
        if step == 0 and elapsed > 2.0:
            # Gently sweep highlight across the 3 grade columns during narration
            center_t = 3.2 + idx * 2.4
            hl = math.exp(-((elapsed - center_t) / 1.15) ** 2)
        elif step == 1 and idx in (0, 2):
            hl = 0.55 + 0.35 * math.sin(t * 2.6 + idx * 1.5)
        draw_bar_pair(draw, cx, base_y, 210, 14, e, o, cat, reveal=reveal, show_diff=(step >= 1), highlight=hl)

    # Right side legend & question
    draw.rectangle((860, 250, 886, 274), fill=color(BLUE, 0.22), outline=BLUE, width=2)
    label(draw, (900, 262), "理论期望 E = (6, 12, 6)", 22, BLUE, "sans", "lm")
    draw.rectangle((860, 298, 886, 322), fill=color(GOLD, 0.78), outline=GOLD, width=2)
    label(draw, (900, 310), "实际观察 O = (3, 12, 9)", 22, GOLD, "sans", "lm")

    if step == 1:
        q = progress(elapsed, 0.7)
        label(draw, (860, 386), "下降 −3，上升 +3", 28, color(CORAL, q), "sans_bold")
        label(draw, (860, 434), "是抽样碰巧的起伏，", 24, color(WHITE, q), "sans")
        label(draw, (860, 470), "还是理论模型错了？", 24, color(GOLD, q), "sans_bold")
    footer(draw, "总人数固定为 n = 24，三档分别计数。" if step == 0 else "肉眼感觉偏了，需要一把客观的概率尺子。", MUTED if step == 0 else GOLD)


# ---------------------------------------------------------------------------
# Scene 2: gof_calc (7 steps: 0..6)
# ---------------------------------------------------------------------------

def gof_calc(draw, step, elapsed, t):
    if step == 0:
        title(draw, "先划定等级，再看数据", "预先确定的三档变化界线 · 避免事后凑分界")
        px = line_axis(draw, 110, 1130, 405, -7, 7, [-6, -4, -2, 0, 2, 4, 6])
        q = progress(elapsed, 0.85)
        x_lo, x_hi = px(-2), px(2)
        # Shaded grade bands above axis
        draw.rectangle((110, 264, x_lo, 403), fill=color(BLUE, 0.14 * q))
        draw.rectangle((x_lo, 264, x_hi, 403), fill=color(MUTED, 0.12 * q))
        draw.rectangle((x_hi, 264, 1130, 403), fill=color(GOLD, 0.14 * q))
        draw_dashed_line(draw, (x_lo, 244), (x_lo, 405), WHITE, width=2, dash=6, gap=5)
        draw_dashed_line(draw, (x_hi, 244), (x_hi, 405), WHITE, width=2, dash=6, gap=5)

        label(draw, ((110 + x_lo) / 2, 312), "下降", 34, BLUE, "serif_heavy", "mm")
        label(draw, ((110 + x_lo) / 2, 356), "变化 < −2", 22, WHITE, "sans", "mm")

        label(draw, ((x_lo + x_hi) / 2, 312), "持平", 34, WHITE, "serif_heavy", "mm")
        label(draw, ((x_lo + x_hi) / 2, 356), "−2 ≤ 变化 ≤ +2", 22, MUTED, "sans", "mm")

        label(draw, ((x_hi + 1130) / 2, 312), "上升", 34, GOLD, "serif_heavy", "mm")
        label(draw, ((x_hi + 1130) / 2, 356), "变化 > +2", 22, WHITE, "sans", "mm")

        label(draw, (90, 488), "关键纪律：类别划分必须在看到观测数据之前写死。", 24, MINT, "sans_bold")
        footer(draw, "接着给定零假设下的理论类别概率。", MUTED)
        return

    title(draw, "手算 Pearson 拟合优度统计量", "§9.1  ·  固定概率 (0.25, 0.50, 0.25)，n = 24")

    # Left clean hairline table (x = 92 .. 680)
    cols = [
        (132, "档位", WHITE),
        (246, "p₀", MUTED),
        (348, "期望 E", BLUE),
    ]
    if step >= 2:
        cols.extend([
            (448, "观察 O", GOLD),
            (548, "O − E", CORAL),
        ])
    if step >= 5:
        cols.append((656, "(O−E)²/E", GOLD))

    # Header row
    for cx, name, tint in cols:
        if name == "p₀":
            math_tx(draw, cx, 236, "p_0", 24, tint, anchor="mm")
        elif name == "(O−E)²/E":
            math_tx(draw, cx, 236, r"(O-E)^2/E", 20, tint, anchor="mm")
        else:
            label(draw, (cx, 236), name, 21, tint, "sans_bold", "mm")
    draw.line((90, 260, 712 if step >= 5 else 610, 260), fill=FAINT, width=2)

    for i in range(3):
        ry = 308 + i * 66
        q_row = progress(elapsed - i * 0.14, 0.55) if step in (1, 2, 5) else 1.0
        label(draw, (132, ry), GOF_SHORT[i], 24, WHITE, "sans_bold", "mm")
        label(draw, (246, ry), f"{GOF_PROBS[i]:.2f}", 24, color(MUTED, q_row), "math", "mm")
        label(draw, (348, ry), str(GOF_EXP[i]), 28, color(BLUE, q_row), "math_bold", "mm")
        if step >= 2:
            label(draw, (448, ry), str(GOF_OBS[i]), 28, color(GOLD, q_row), "math_bold", "mm")
            d_val = GOF_DEV[i]
            dtint = CORAL if d_val < 0 else (MINT if d_val > 0 else MUTED)
            dstr = f"{d_val:+d}".replace("-", "−") if d_val != 0 else "0"
            label(draw, (548, ry), dstr, 26, color(dtint, q_row), "math_bold", "mm")
        if step >= 5:
            t_val = GOF_TERMS[i]
            label(draw, (656, ry), f"{t_val:.1f}" if t_val > 0 else "0", 28, color(GOLD, q_row), "math_bold", "mm")
        draw.line((90, ry + 34, 712 if step >= 5 else 610, ry + 34), fill=(26, 36, 52), width=1)

    # Totals row
    ty = 504
    label(draw, (132, ty), "合计", 22, MUTED, "sans_bold", "mm")
    label(draw, (246, ty), "1.00", 22, MUTED, "math", "mm")
    label(draw, (348, ty), "24", 24, BLUE, "math_bold", "mm")
    if step >= 2:
        label(draw, (448, ty), "24", 24, GOLD, "math_bold", "mm")
        label(draw, (548, ty), "0", 24, WHITE, "math_bold", "mm")
    if step >= 5:
        label(draw, (656, ty), "3.0", 28, GOLD, "math_bold", "mm")

    # Right explanatory panel (x = 755 .. 1185)
    if step == 1:
        label(draw, (760, 272), "期望频数计算", 26, BLUE, "sans_bold")
        math_tx(draw, 760, 336, r"E_i = n \cdot p_{i0}", 36, BLUE)
        label(draw, (760, 404), "24 × 0.25 = 6", 24, WHITE, "math")
        label(draw, (760, 444), "24 × 0.50 = 12", 24, WHITE, "math")
        label(draw, (760, 484), "24 × 0.25 = 6", 24, WHITE, "math")
        footer(draw, "零假设固定三档比例，直接乘以总人数 24。", BLUE)
    elif step == 2:
        label(draw, (760, 266), "偏差直接相加会抵消", 25, CORAL, "sans_bold")
        math_tx(draw, 760, 332, r"(-3) + 0 + (+3) = 0", 30, WHITE)
        label(draw, (760, 402), "把每一项偏差先平方：", 23, MUTED, "sans")
        math_tx(draw, 760, 456, r"(-3)^2=9,\quad 0^2=0,\quad 3^2=9", 26, GOLD)
        footer(draw, "平方消去正负号，接下来考虑每档的基数大小。", GOLD)
    elif step == 3:
        q = progress(elapsed, 0.9)
        label(draw, (756, 252), "为什么要除以期望 E ?", 26, GOLD, "sans_bold")
        # Visual 1: 3 / 6 = 50%
        label(draw, (756, 314), "期望 6，偏差 3  (相对波动 50%)", 20, WHITE, "sans")
        draw.rectangle((756, 344, 1086, 368), fill=(26, 36, 52), outline=FAINT, width=1)
        draw.rectangle((756, 344, 756 + 330 * 0.50 * q, 368), fill=CORAL)
        label(draw, (1100, 356), "3²/6 = 1.5", 20, CORAL, "math_bold", "lm")
        # Visual 2: 3 / 600 = 0.5%
        label(draw, (756, 412), "期望 600，偏差 3  (相对波动 0.5%)", 20, MUTED, "sans")
        draw.rectangle((756, 442, 1086, 466), fill=(26, 36, 52), outline=FAINT, width=1)
        draw.rectangle((756, 442, 756 + max(4, 330 * 0.015 * q), 466), fill=MINT)
        label(draw, (1100, 454), "3²/600 = 0.015", 19, MINT, "math", "lm")
        footer(draw, "除以期望频数，把不同基数的偏差放到同一尺度上。", BLUE)
    elif step == 4:
        q = progress(elapsed, 0.85)
        label(draw, (748, 246), "两类情形看穿本质 (k = 2)", 25, MINT, "sans_bold")
        math_tx(draw, 748, 318, r"\frac{(O_1-np)^2}{np}+\frac{(O_2-n(1-p))^2}{n(1-p)}", 24, WHITE)
        math_tx(draw, 748, 404, r"=\frac{(O_1-np)^2}{np(1-p)} = Z^2 \sim \chi^2_1", 29, color(GOLD, q))
        label(draw, (748, 474), "分母恰好合成二项方差 np(1−p)", 21, MINT, "sans")
        footer(draw, "这就是为什么分母写期望 E，而不是二项方差 E(1−p)。", MINT)
    elif step == 5:
        label(draw, (758, 256), "逐档累加：", 26, GOLD, "sans_bold")
        math_tx(draw, 758, 330, r"\frac{(-3)^2}{6}+\frac{0^2}{12}+\frac{3^2}{6}", 32, WHITE)
        math_tx(draw, 758, 422, r"= 1.5 + 0 + 1.5 = 3", 34, GOLD)
        footer(draw, "上升与下降两档各贡献 1.5，总计恰好为 3。", GOLD)
    elif step == 6:
        label(draw, (758, 248), "Pearson 拟合优度统计量", 26, WHITE, "sans_bold")
        math_tx(draw, 758, 336, r"X^2 = \sum_{i=1}^{k}\frac{(O_i-E_i)^2}{E_i}", 34, WHITE)
        label(draw, (758, 424), "本例观测值", 22, MUTED, "sans")
        math_tx(draw, 910, 444, r"X^2 = 3", 58, GOLD, anchor="lm")
        footer(draw, "统计量 X² = 3 到底算大还是算小？下一幕找参照分布。", GOLD)


# ---------------------------------------------------------------------------
# Scene 3: gof_chi2 (8 steps: 0..7)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _chi2_curve_pts(left, right, base_y, height, xmax=11.0):
    xs = np.linspace(0.0, xmax, 220)
    ys = chi2_df2_pdf(xs)
    ymax = 0.5  # exact peak at x=0 for df=2
    return tuple((left + x / xmax * (right - left), base_y - y / ymax * height) for x, y in zip(xs, ys))


def draw_chi2_plot(draw, left, right, base_y, height, xmax=11.0, crit=None, obs=None, shade_from=None, shade_tint=CORAL, reveal=1.0):
    pts = _chi2_curve_pts(left, right, base_y, height, xmax)
    n_vis = max(2, int(len(pts) * clamp(reveal, 0.0, 1.0)))
    vis_pts = pts[:n_vis]

    def px(x):
        return left + x / xmax * (right - left)

    def paint(d, m, s):
        # Soft fill under full curve
        d.polygon([m(left, base_y), *(m(*pt) for pt in vis_pts), m(vis_pts[-1][0], base_y)], fill=(*BLUE, 44))
        # Tail shading
        if shade_from is not None and reveal > 0.95:
            sx = px(shade_from)
            tail = [pt for pt in pts if pt[0] >= sx]
            if tail:
                d.polygon([m(tail[0][0], base_y), *(m(*pt) for pt in tail), m(right, base_y)], fill=(*shade_tint, 130))
                d.line([m(*pt) for pt in tail], fill=(*shade_tint, 255), width=3 * s)
        # Main curve
        d.line([m(*pt) for pt in vis_pts], fill=(*WHITE, 235), width=3 * s, joint="curve")
        # Vertical markers
        if crit is not None:
            cx = px(crit)
            cy = base_y - (0.5 * math.exp(-0.5 * crit)) / 0.5 * height
            d.line((m(cx, base_y), m(cx, cy - 36)), fill=(*CORAL, 240), width=2 * s)
        if obs is not None:
            ox = px(obs)
            oy = base_y - (0.5 * math.exp(-0.5 * obs)) / 0.5 * height
            d.line((m(ox, base_y), m(ox, oy - 36)), fill=(*GOLD, 255), width=3 * s)

    aa_overlay(draw, (left - 10, base_y - height - 44, right + 10, base_y + 10), paint, scale=2)
    return line_axis(draw, left, right, base_y, 0, xmax, [0, 2, 4, 6, 8, 10])


def gof_chi2(draw, step, elapsed, t):
    if step in (0, 1):
        title(draw, "为什么自由度是 k − 1 = 2 ？", "总人数锁定为 n = 24  ·  三项偏差不能各自独立")
        # Three deviation bars on a balance rail
        q = progress(elapsed, 0.85)
        wiggle = 1.4 * math.sin(t * 2.2) if step == 0 else 0.0
        d1 = -3.0 + wiggle
        d2 = 0.0 - wiggle * 0.6
        d3 = -(d1 + d2)
        xs = (250, 560, 870)
        rail_y = 370
        draw.line((130, rail_y, 1010, rail_y), fill=FAINT, width=2)
        for idx, (cx, name, val) in enumerate(zip(xs, GOF_SHORT, (d1, d2, d3))):
            bh = val * 22
            locked = (idx == 2)
            tint = CORAL if locked else (BLUE if idx == 0 else GOLD)
            y0, y1 = min(rail_y, rail_y - bh), max(rail_y, rail_y - bh)
            draw.rectangle((cx - 46, y0, cx + 46, y1), fill=color(tint, 0.65), outline=tint, width=2)
            label(draw, (cx, 250), f"{name} (O−E)", 22, WHITE, "sans_bold", "mm")
            label(draw, (cx, 282), fmt_num(round(val, 1)) if step == 0 else fmt_num(GOF_DEV[idx]), 28, tint, "math_bold", "mm")
            tag = "由前两项锁定" if locked else "可自由变动"
            label(draw, (cx, 454), tag, 19, CORAL if locked else MINT, "sans_bold" if locked else "sans", "mm")

        if step == 0:
            math_tx(draw, 560, 514, r"(O_1-E_1)+(O_2-E_2)+(O_3-E_3)=0", 28, WHITE, anchor="mm")
            footer(draw, "前两档一旦确定，第三档的偏差就自动锁死。", GOLD)
        else:
            math_tx(draw, 250, 518, r"df = k - 1 = 3 - 1 = 2", 34, color(GOLD, q), anchor="lm")
            label(draw, (700, 518), "若从样本估计 r 个参数：df = k − 1 − r", 21, MUTED, "sans", "lm")
            footer(draw, "本例概率 (0.25, 0.50, 0.25) 预先给定，r = 0，所以 df = 2。", BLUE)
        return

    if step == 7:
        title(draw, "从分档频数，回到连续数值", "粗分三档丢失档内顺序  →  下一节用秩和检验")
        q = progress(elapsed, 1.1)
        # Top: 3 coarse bins fading out
        bx_list = (220, 460, 700)
        for bx, cat, o in zip(bx_list, GOF_SHORT, GOF_OBS):
            a = 1.0 - 0.55 * q
            draw.rectangle((bx - 64, 240, bx + 64, 320), fill=color(GOLD, 0.14 * a), outline=color(GOLD, a), width=2)
            label(draw, (bx, 270), cat, 22, color(WHITE, a), "sans_bold", "mm")
            label(draw, (bx, 300), f"{o} 人", 20, color(GOLD, a), "sans", "mm")
        # Arrow down to continuous 12 dots
        draw_arrow_hi(draw, (460, 336), (460, 392), GOLD, width=3, head_len=12)
        px = line_axis(draw, 140, 1080, 472, -7, 8, [-6, -4, -2, 0, 2, 4, 6, 8])
        for v in CONTROL_CHANGES:
            dot(draw, px(v), 444, 7, color(BLUE, q))
        for v in LOW_CHANGES:
            dot(draw, px(v), 418, 7, color(GOLD, q))
        label(draw, (820, 268), "拟合优度：检类别频数", 23, BLUE, "sans_bold")
        label(draw, (820, 312), "秩和检验：比两组连续/有序值", 23, GOLD, "sans_bold")
        footer(draw, "如何不依赖正态假设，直接比较两组连续观测？", GOLD)
        return

    # Steps 2..6: chi2(df=2) density curve
    title(draw, "卡方分布与单侧右尾检验", "自由度 df = 2  ·  右偏指数衰减密度")
    reveal = progress(elapsed, 1.1) if step == 2 else 1.0
    crit = GOF_CRIT if step >= 4 else None
    obs = GOF_CHI2 if step >= 4 else None
    shade_from = None
    shade_tint = CORAL
    if step == 4:
        shade_from = GOF_CRIT
        shade_tint = CORAL
    elif step >= 5:
        shade_from = GOF_CHI2
        shade_tint = GOLD if step == 5 else CORAL

    px = draw_chi2_plot(draw, 110, 1110, 480, 232, xmax=11.0, crit=crit, obs=obs, shade_from=shade_from, shade_tint=shade_tint, reveal=reveal)

    if step == 2:
        label(draw, (650, 232), "近似条件：各档期望频数均 ≥ 5", 23, MINT, "sans_bold")
        for i, e in enumerate(GOF_EXP):
            label(draw, (650 + i * 145, 272), f"E{i+1} = {e} ≥ 5", 21, BLUE, "math")
        footer(draw, "当各档期望足够大，零假设下 X² 近似服从自由度 2 的卡方分布。", BLUE)
    elif step == 3:
        span = 360 * progress(elapsed, 1.0)
        draw_arrow_hi(draw, (340, 268), (340 + span, 268), CORAL, width=4, head_len=14)
        label(draw, (340, 224), "平方项非负 → 任何偏离只往右推 (单侧右尾)", 24, CORAL, "sans_bold")
        footer(draw, "拟合优度检验只在右尾设立拒绝域。", CORAL)
    elif step >= 4:
        # Crit label cleanly beside low tail curve (well below top-right readout)
        cx = px(GOF_CRIT)
        label(draw, (cx + 12, 392), "α = 0.05 临界点", 18, CORAL, "sans", "lm")
        label(draw, (cx + 12, 420), "5.991", 26, CORAL, "math_bold", "lm")
        # Obs marker label
        ox = px(GOF_CHI2)
        dot(draw, ox, 480, 7, GOLD, WHITE)
        label(draw, (ox, 274), "观测 X² = 3.0", 24, GOLD, "sans_bold", "mm")
        if step == 4:
            footer(draw, "观测值 3.0 落在临界点 5.991 左侧。", GOLD)
        elif step == 5:
            math_tx(draw, 690, 232, r"p = e^{-3/2} \approx 0.2231", 38, GOLD, anchor="lm")
            label(draw, (690, 278), "df = 2 时右尾面积恰好有闭式解", 20, MUTED, "sans")
            footer(draw, "零假设下，至少偏离到 3.0 的概率约 22.3%。", GOLD)
        elif step == 6:
            label(draw, (690, 214), "卡方近似   p = 0.2231", 26, GOLD, "sans_bold")
            label(draw, (690, 256), "精确多项   p = 0.2493", 26, MINT, "sans_bold")
            label(draw, (690, 302), "两者均 > 0.05  ·  本次不拒绝 H0", 22, WHITE, "sans")
            footer(draw, "观察频数 (3, 12, 9) 仍在随机抽样波动范围内。", MINT)


# ---------------------------------------------------------------------------
# Scene 4: rank_merge (9 steps: 0..8)
# ---------------------------------------------------------------------------

def rank_merge(draw, step, elapsed, t):
    if step == 0:
        title(draw, "回到同一张试验表", "54 人虚构三中心试验  ·  取出中心 1 独立两组")
        for row in range(3):
            y = 310 + row * 82
            label(draw, (104, y), f"中心 {row + 1}", 24, WHITE if row == 0 else MUTED, "sans_bold" if row == 0 else "sans", "lm")
            for col_i, tint in enumerate((BLUE, GOLD, MINT)):
                for i in range(6):
                    x = 314 + col_i * 282 + i * 28
                    p = progress(elapsed - (col_i * 6 + i) * 0.05, 0.65)
                    active = (row == 0 and col_i < 2)
                    dot(draw, x, y + (1 - p) * 14, 7, color(tint, p * (1.0 if active else 0.30)))
        for x, txt, tint in [(384, "对照", BLUE), (666, "低剂量", GOLD), (948, "高剂量", MINT)]:
            label(draw, (x, 238), txt, 24, tint, "sans_bold", "mm")
        footer(draw, "中心 1 · 独立对照 6 人 (蓝) vs 独立低剂量 6 人 (金)", GOLD)
        return

    if step == 1:
        title(draw, "两独立组的 12 个个人变化", "每人仍是「随访 − 基线」 · 沿用 S5E04 数据")
        px = line_axis(draw, 236, 1126, 480, -7, 8, [-6, -4, -2, 0, 2, 4, 6, 8])
        draw_dashed_line(draw, (px(0), 238), (px(0), 480), FAINT, width=2, dash=6, gap=6)
        q = progress(elapsed, 0.8)
        # Gold Low-dose row
        label(draw, (96, 304), "低剂量 (6人)", 23, GOLD, "sans_bold", "lm")
        for i, v in enumerate(LOW_CHANGES):
            x = px(v)
            dot(draw, x, 304, 9, color(GOLD, q), WHITE if q > 0.7 else None)
            label(draw, (x, 274), fmt_num(v), 20, GOLD, "math_bold", "mm")
        # Blue Control row
        label(draw, (96, 396), "对照组 (6人)", 23, BLUE, "sans_bold", "lm")
        seen = {}
        for i, v in enumerate(CONTROL_CHANGES):
            seen[v] = seen.get(v, 0) + 1
            dy = -12 if seen[v] == 2 else (12 if CONTROL_CHANGES.count(v) == 2 else 0)
            x = px(v)
            dot(draw, x, 396 + dy, 9, color(BLUE, q), WHITE if q > 0.7 else None)
            if seen[v] == 1:
                label(draw, (x, 434), fmt_num(v), 20, BLUE, "math_bold", "mm")
        footer(draw, "对照组：−6, −4, −4, −3, −1, 0  |  低剂量：−3, −1, 1, 3, 5, 7", MUTED)
        return

    if step == 7:
        # 6x6 Mann-Whitney pairwise win matrix
        title(draw, "U 统计量的直觉：36 对跨组单挑", "低剂量 6 人 × 对照 6 人  ·  谁比谁更大？")
        gx0, gy0 = 200, 252
        cell = 44
        q = progress(elapsed, 0.9)
        # Column headers (Control)
        label(draw, (gx0 + 3 * cell, gy0 - 38), "对照组 (蓝)", 20, BLUE, "sans_bold", "mm")
        for j, cv in enumerate(CONTROL_CHANGES):
            label(draw, (gx0 + j * cell + cell / 2, gy0 - 14), fmt_num(cv), 18, BLUE, "math_bold", "mm")
        # Row headers (Low-dose)
        label(draw, (108, gy0 + 3 * cell), "低剂量", 20, GOLD, "sans_bold", "mm")
        wins = ties = losses = 0
        for i, lv in enumerate(LOW_CHANGES):
            ry = gy0 + i * cell
            label(draw, (gx0 - 20, ry + cell / 2), fmt_num(lv), 18, GOLD, "math_bold", "rm")
            for j, cv in enumerate(CONTROL_CHANGES):
                cx = gx0 + j * cell
                if lv > cv:
                    wins += 1
                    fill, sym, st = color(GOLD, 0.65 * q), "1", WHITE
                elif lv == cv:
                    ties += 1
                    fill, sym, st = color(VIOLET, 0.65 * q), "½", WHITE
                else:
                    losses += 1
                    fill, sym, st = color(BLUE, 0.25 * q), "0", MUTED
                draw.rectangle((cx + 3, ry + 3, cx + cell - 3, ry + cell - 3), fill=fill, outline=(36, 48, 68), width=1)
                label(draw, (cx + cell / 2, ry + cell / 2), sym, 18, st, "math_bold", "mm")

        # Right side summary
        rx = 556
        label(draw, (rx, 254), "每一格代表一次跨组比较：", 24, WHITE, "sans_bold")
        label(draw, (rx, 304), f"低剂量胜 (金) ：{wins} 对  →  +{wins}", 24, GOLD, "sans_bold")
        label(draw, (rx, 348), f"两值相等 (紫) ：{ties} 对  →  +{ties * 0.5:.1f}", 24, VIOLET, "sans_bold")
        label(draw, (rx, 392), f"对照组胜 (蓝) ：{losses} 对  →  +0", 24, BLUE, "sans")
        draw.line((rx, 434, 1110, 434), fill=FAINT, width=2)
        math_tx(draw, rx, 482, r"U_L = 31 + 2\times 0.5 = 32 \quad (32/36 = 88.9\%)", 30, GOLD)
        footer(draw, "秩和 W 与 Mann-Whitney U 严格一一对应，度量低剂量胜出的比例。", MINT)
        return

    if step == 8:
        title(draw, "W = 53 离随机中心偏了 14", "总秩和恒为 78  ·  两组各占一半时中心为 39")
        px = line_axis(draw, 120, 1100, 396, 20, 58, [21, 25, 30, 35, 39, 45, 50, 53, 57])
        draw_dashed_line(draw, (px(W_MEAN), 252), (px(W_MEAN), 396), WHITE, width=2, dash=6, gap=5)
        label(draw, (px(W_MEAN), 234), "随机中心 E[W] = 39", 22, WHITE, "sans_bold", "mm")
        q = progress(elapsed, 0.9)
        x_end = px(W_MEAN + (W_LOW - W_MEAN) * q)
        draw_arrow_hi(draw, (px(W_MEAN) + 6, 332), (x_end - 4, 332), GOLD, width=4, head_len=14)
        label(draw, (px((W_MEAN + W_LOW) / 2), 302), "+14", 30, GOLD, "math_bold", "mm")
        dot(draw, px(W_LOW), 396, 10, GOLD, WHITE)
        label(draw, (px(W_LOW), 456), "观测 W = 53", 24, GOLD, "sans_bold", "mm")
        dot(draw, px(W_CTRL), 396, 9, BLUE, WHITE)
        label(draw, (px(W_CTRL), 456), "对照 W = 25", 22, BLUE, "sans", "mm")
        footer(draw, "不假定正态曲线，下一幕直接用标签交换算出精确零分布。", GOLD)
        return

    # Steps 2..6: Unified 12-slot rank merging, ties, rank sums, and U equivalence
    subtitles = {
        2: "1945 · Frank Wilcoxon  ·  遮住组别，将 12 个观测混合升序排列",
        3: "用名次 1 .. 12 取代原始数值，压缩不均匀间距",
        4: "相同数值称为「结」，平分所占名次得到平均秩",
        5: "恢复组别颜色，把同组名次各自加总",
        6: "1947 · Mann & Whitney  ·  秩和与 U 统计量的等价换算",
    }
    title(draw, "两组混排与合并平均秩" if step <= 4 else "按组求秩和与 U 统计量", subtitles[step])

    q = progress(elapsed, 0.95)
    x0 = 122
    dx = 88
    slot_y = 336

    # Draw 12 slots
    for i, item in enumerate(POOLED_ITEMS):
        tx = x0 + i * dx
        # Animate from split rows (y=280/392) to unified slot_y in step 2
        if step == 2:
            y_start = 278 if item["group"] == "L" else 394
            cy = y_start + (slot_y - y_start) * q
            tint = color(WHITE, 0.85) if q > 0.55 else (GOLD if item["group"] == "L" else BLUE)
        elif step in (3, 4):
            cy = slot_y
            tint = VIOLET if (step == 4 and item["tied"]) else WHITE
        else:
            cy = slot_y
            tint = GOLD if item["group"] == "L" else BLUE

        # Value above
        label(draw, (tx, cy - 42), fmt_num(item["value"]), 22, color(WHITE, 0.92), "math_bold", "mm")
        # Tile circle
        dot(draw, tx, cy, 18, color(tint, 0.28), tint, width=2)
        if step >= 5:
            label(draw, (tx, cy), "低" if item["group"] == "L" else "对", 17, tint, "sans_bold", "mm")
        else:
            label(draw, (tx, cy), str(item["pos"]), 17, WHITE, "math", "mm")

        # Rank number below
        if step == 3:
            label(draw, (tx, cy + 44), str(item["pos"]), 23, color(GOLD, q), "math_bold", "mm")
        elif step >= 4:
            r_tint = VIOLET if (step == 4 and item["tied"]) else (tint if step >= 5 else WHITE)
            label(draw, (tx, cy + 44), fmt_num(item["rank"]), 23, r_tint, "math_bold", "mm")

    # Tie brackets in step 4
    if step == 4:
        for pair_idx, (a, b, rtxt) in enumerate(((1, 2, "2.5"), (3, 4, "4.5"), (5, 6, "6.5"))):
            xa, xb = x0 + a * dx, x0 + b * dx
            by = slot_y + 66
            draw.line((xa, by, xa, by + 10, xb, by + 10, xb, by), fill=VIOLET, width=2)
            label(draw, ((xa + xb) / 2, by + 28), f"平分 → {rtxt}", 18, VIOLET, "sans_bold", "mm")
        footer(draw, "同值结：−4 占 (2,3) 得 2.5；−3 占 (4,5) 得 4.5；−1 占 (6,7) 得 6.5。", VIOLET)
    elif step == 2:
        footer(draw, "先不看谁属于哪一组，把全部 12 个变化值从小到大排成一排。", MUTED)
    elif step == 3:
        footer(draw, "原始数值被替换成顺序名次（秩），总和 1+2+…+12 = 78。", GOLD)
    elif step == 5:
        math_tx(draw, 102, 464, r"W_L = 4.5+6.5+9+10+11+12 = 53", 30, GOLD)
        math_tx(draw, 102, 514, r"W_C = 1+2.5+2.5+4.5+6.5+8 = 25", 30, BLUE)
        math_tx(draw, 790, 488, r"W_L + W_C = 78", 32, WHITE, anchor="lm")
        footer(draw, "金色低剂量组多落在右半边，秩和达到 53。", GOLD)
    elif step == 6:
        math_tx(draw, 102, 466, r"U_L = W_L - \frac{n_L(n_L+1)}{2} = 53 - 21 = 32", 31, GOLD)
        math_tx(draw, 102, 520, r"U_C = 25 - 21 = 4, \quad U_L + U_C = 36", 29, BLUE)
        footer(draw, "减掉最小可能秩和 1+2+3+4+5+6 = 21，即得 Mann-Whitney U。", BLUE)


# ---------------------------------------------------------------------------
# Scene 5: perm_null (8 steps: 0..7)
# ---------------------------------------------------------------------------

def draw_perm_hist(draw, left, right, base_y, height, highlight_w=None, tail_cut=None, overlay_norm=False, reveal=1.0, active_w=None):
    w_min, w_max = 20.5, 57.5
    max_cnt = max(PERM_COUNTS.values())

    def px(w):
        return left + (w - w_min) / (w_max - w_min) * (right - left)

    def paint(d, m, s):
        bw = (right - left) / (w_max - w_min) * 0.21
        for w, cnt in PERM_COUNTS.items():
            cx = px(w)
            bh = (cnt / max_cnt) * height * reveal
            if tail_cut is not None and abs(w - W_MEAN) >= tail_cut - 1e-9:
                tint = CORAL
                alpha = 225
            elif active_w is not None and abs(w - active_w) < 0.25:
                tint = GOLD
                alpha = 245
            else:
                tint = BLUE
                alpha = 165
            d.rectangle((*m(cx - bw, base_y - bh), *m(cx + bw, base_y)), fill=(*tint, alpha))

        # Overlay tie-corrected normal curve matched to discrete mass peak
        if overlay_norm:
            ws = np.linspace(w_min, w_max, 180)
            pdf = np.exp(-0.5 * ((ws - W_MEAN) / W_SD_TIE) ** 2)
            pts = [(px(w), base_y - float(p) * height * 0.94) for w, p in zip(ws, pdf)]
            d.line([m(*pt) for pt in pts], fill=(*GOLD, 240), width=3 * s, joint="curve")

    aa_overlay(draw, (left - 6, base_y - height - 20, right + 6, base_y + 6), paint, scale=2)
    line_axis(draw, left, right, base_y, w_min, w_max, [21, 25, 30, 35, 39, 45, 50, 53, 57])
    return px


def perm_null(draw, step, elapsed, t):
    title(draw, "标签交换，生成精确零分布", "固定 12 个合并秩  ·  6 张金色标签的 C(12, 6) = 924 种分配")

    # Top strip: 12 fixed rank tiles (steps 0..3)
    if step <= 3:
        x0, dx, ty = 122, 88, 266
        if step == 3:
            idx = int(elapsed * 2.8) % len(SAMPLE_SHUFFLES)
            gold_set = set(SAMPLE_SHUFFLES[idx])
            cur_w = sum(POOLED_RANKS[i] for i in gold_set)
        else:
            gold_set = {i for i, item in enumerate(POOLED_ITEMS) if item["group"] == "L"}
            cur_w = W_LOW

        for i, r in enumerate(POOLED_RANKS):
            tx = x0 + i * dx
            is_g = i in gold_set
            tint = GOLD if is_g else BLUE
            if step == 0:
                float_y = math.sin(t * 2.5 + i * 0.6) * 5
                dot(draw, tx, ty + float_y, 18, color(tint, 0.25), tint, width=2)
                label(draw, (tx, ty + float_y), fmt_num(r), 18, WHITE, "math_bold", "mm")
            else:
                dot(draw, tx, ty, 18, color(tint, 0.34 if is_g else 0.18), tint, width=2)
                label(draw, (tx, ty), fmt_num(r), 18, WHITE, "math_bold", "mm")

        if step == 0:
            label(draw, (110, 354), "零假设 H0：两组来自同一分布，标签与数值无关", 26, WHITE, "sans_bold")
            label(draw, (110, 404), "谁拿到金色、谁拿到蓝色，等价于随机抽签。", 23, MUTED, "sans")
            footer(draw, "12 个名次原地不动，只需要数清标签有多少种分配方式。", GOLD)
        elif step == 1:
            math_tx(draw, 118, 412, r"\binom{12}{6} = \frac{12!}{6!\,6!} = 924", 52, GOLD)
            label(draw, (718, 392), "种等可能的分组标签", 28, WHITE, "sans_bold")
            label(draw, (718, 434), "每一种都对应一个模拟秩和 W*", 22, MUTED, "sans")
            footer(draw, "不需要正态假设，直接由随机分组定义零分布。", BLUE)
        elif step == 2:
            # Connection to S5E04 Lady Tasting Tea & S3E05 Permutation Test
            label(draw, (116, 366), "S5E04 · 女士品茶", 25, BLUE, "sans_bold")
            math_tx(draw, 116, 422, r"\binom{8}{4} = 70", 40, BLUE)
            draw_arrow_hi(draw, (400, 414), (508, 414), GOLD, width=3, head_len=14)
            label(draw, (550, 366), "S5E05 · 秩和检验置换", 25, GOLD, "sans_bold")
            math_tx(draw, 550, 422, r"\binom{12}{6} = 924", 40, GOLD)
            label(draw, (116, 496), "同源思想：接 S3E05 置换检验，直接枚举零假设下的全部随机分配。", 22, MINT, "sans")
            footer(draw, "下面把标签反复洗牌，看 924 个模拟秩和叠出什么形状。", GOLD)
        elif step == 3:
            label(draw, (108, 326), f"当前随机洗牌秩和  W* = {fmt_num(cur_w)}", 24, GOLD, "sans_bold")
            draw_perm_hist(draw, 110, 1080, 502, 132, reveal=clamp(0.25 + elapsed * 0.14, 0.25, 0.92), active_w=cur_w)
            footer(draw, "每次随机分配 6 张金色标签，就在下方落出一个模拟秩和。", GOLD)
        return

    # Steps 4..7: Full exact permutation histogram
    reveal = progress(elapsed, 0.9) if step == 4 else 1.0
    tail_cut = None
    if step == 5:
        q = progress(elapsed, 1.0)
        tail_cut = 14.0 if q > 0.35 else None
    elif step >= 6:
        tail_cut = 14.0

    px = draw_perm_hist(
        draw, 110, 1090, 490, 230,
        tail_cut=tail_cut,
        overlay_norm=(step == 7),
        reveal=reveal,
    )
    # Center symmetry line at 39
    draw_dashed_line(draw, (px(W_MEAN), 236), (px(W_MEAN), 490), WHITE, width=2, dash=6, gap=6)
    label(draw, (px(W_MEAN), 220), "中心 39", 19, WHITE, "sans_bold", "mm")

    if step == 4:
        label(draw, (116, 236), "924 种分配的精确零分布", 25, BLUE, "sans_bold")
        label(draw, (116, 272), "以 39 为轴左右完全对称", 21, MUTED, "sans")
        footer(draw, "绝大多数随机分组落在 30 到 48 之间。", BLUE)
    elif step >= 5:
        for w_mark, txt in ((W_CTRL, "25"), (W_LOW, "53")):
            mx = px(w_mark)
            draw.line((mx, 368, mx, 490), fill=CORAL, width=2)
            dot(draw, mx, 490, 7, CORAL, WHITE)
        label(draw, (px(W_CTRL) - 10, 396), f"左尾 {PERM_EXTREME_LOW} 种", 20, CORAL, "sans_bold", "rm")
        label(draw, (px(W_LOW) + 10, 396), f"右尾 {PERM_EXTREME_HIGH} 种", 20, CORAL, "sans_bold", "lm")

        if step == 5:
            label(draw, (114, 232), "双侧极端：W ≤ 25 或 W ≥ 53", 25, CORAL, "sans_bold")
            label(draw, (114, 272), f"共 {PERM_EXTREME_LOW} + {PERM_EXTREME_HIGH} = {PERM_EXTREME_2S} / {PERM_TOTAL}", 24, WHITE, "math_bold")
            footer(draw, "924 种等可能分配中，只有 22 种至少像我们一样极端。", CORAL)
        elif step == 6:
            math_tx(draw, 114, 244, r"p = \frac{22}{924} \approx 0.0238 < 0.05", 35, MINT)
            label(draw, (114, 294), "拒绝零假设 · 两组秩分布存在显著差异", 21, MINT, "sans_bold")
            footer(draw, "无需正态分布假设，精确置换直接给出 p = 0.0238。", MINT)
        elif step == 7:
            label(draw, (112, 216), "大样本平秩校正正态近似", 23, GOLD, "sans_bold")
            math_tx(draw, 112, 294, r"z = \frac{53-39}{6.212} \approx 2.254", 28, GOLD)
            label(draw, (760, 224), f"精确置换  p = {PERM_P_EXACT:.4f}", 23, MINT, "sans_bold")
            label(draw, (760, 268), f"正态近似  p = {W_P_NORM:.4f}", 23, GOLD, "sans_bold")
            footer(draw, "样本量增大时，带平秩校正的正态曲线与精确直方图高度贴合。", GOLD)


# ---------------------------------------------------------------------------
# Scene 6: robustness (7 steps: 0..6)
# ---------------------------------------------------------------------------

def robustness(draw, step, elapsed, t):
    if step in (5, 6):
        title(draw, "稳健的边界：秩和检验究竟检验什么？", "检验对象不是简单等于「两组均值相等」")
        q = progress(elapsed, 0.85)
        # Left illustration: shifted identical shapes -> median shift
        xs = np.linspace(-3.5, 4.5, 140)
        y1 = np.exp(-0.5 * ((xs + 0.6) / 1.0) ** 2)
        y2 = np.exp(-0.5 * ((xs - 0.9) / 1.0) ** 2)
        # Right illustration: same median (0), different skew/spread
        y3 = np.exp(-0.5 * (xs / 0.55) ** 2)
        y4 = np.where(xs >= -0.4, 0.72 * np.exp(-0.55 * (xs + 0.4)), 0.72 * np.exp(2.2 * (xs + 0.4)))

        def _plot_pair(x0, x1, by, h, ya, yb, col_a, col_b):
            def _p(d, m, s):
                pa = [(x0 + (x + 3.5) / 8.0 * (x1 - x0), by - v * h) for x, v in zip(xs, ya)]
                pb = [(x0 + (x + 3.5) / 8.0 * (x1 - x0), by - v * h) for x, v in zip(xs, yb)]
                d.polygon([m(x0, by), *(m(*pt) for pt in pa), m(x1, by)], fill=(*col_a, 50))
                d.polygon([m(x0, by), *(m(*pt) for pt in pb), m(x1, by)], fill=(*col_b, 50))
                d.line([m(*pt) for pt in pa], fill=(*col_a, 230), width=2 * s, joint="curve")
                d.line([m(*pt) for pt in pb], fill=(*col_b, 230), width=2 * s, joint="curve")
            aa_overlay(draw, (x0 - 4, by - h - 10, x1 + 4, by + 6), _p, scale=2)
            draw.line((x0, by, x1, by), fill=FAINT, width=2)

        _plot_pair(104, 540, 404, 126, y1, y2, BLUE, GOLD)
        label(draw, (104, 236), "情形 A · 形状相近，整体平移", 24, MINT, "sans_bold")
        label(draw, (104, 424), "秩和检验直接对应「中位数之差」", 21, WHITE, "sans")

        _plot_pair(640, 1100, 404, 126, y3, y4, BLUE, CORAL)
        label(draw, (640, 236), "情形 B · 分布形状迥异", 24, CORAL, "sans_bold")
        label(draw, (640, 424), "即使中位数相同，秩和也可能显著", 21, MUTED, "sans")

        # Centered universal stochastic-dominance target spanning both panels
        draw.line((104, 466, 1100, 466), fill=(26, 36, 52), width=1)
        label(draw, (376, 506), "通用检验目标：", 21, MUTED, "sans_bold", "rm")
        math_tx(draw, 646, 506, r"P(X_L > X_C) + \frac{1}{2}P(X_L = X_C) \neq 0.5", 30, color(GOLD, q), anchor="mm")
        footer(draw, "严谨表述：零假设为两组分布相同，检验对随机占优敏感。", GOLD if step == 5 else MINT)
        return

    # Steps 0..4: Live outlier drag stress test (+7 -> +37)
    title(draw, "一颗异常值，测出两种尺子的差别", "压测实验：将 C1-L06 从 +7 拖到极端值 +37")

    drag = 0.0 if step == 0 else (progress(elapsed, 1.8) if step == 1 else 1.0)
    cur_max_val = 7.0 + 30.0 * drag
    axis_hi = 10.0 + 30.0 * drag
    ticks = [-6, 0, 7] if drag < 0.15 else [-6, 0, 10, 20, 30, 37]
    px = line_axis(draw, 140, 1110, 294, -8, axis_hi, ticks)

    # Control dots (BLUE) cleanly lifted above the axis (y=294)
    seen_c = {}
    for v in CONTROL_CHANGES:
        k = seen_c.get(v, 0)
        seen_c[v] = k + 1
        dy = -9 if k == 1 else (3 if CONTROL_CHANGES.count(v) == 2 else -2)
        dot(draw, px(v), 275 + dy, 6, BLUE)
    # Low-dose first 5 dots (GOLD)
    for v in LOW_CHANGES[:-1]:
        dot(draw, px(v), 246, 7, GOLD)
    # Dragged 6th dot (C1-L06) with subtle breathing halo when stressed
    x_orig = px(7.0)
    x_cur = px(cur_max_val)
    if drag > 0.02:
        draw.line((x_orig, 246, x_cur, 246), fill=CORAL, width=3)
    if step >= 2:
        pulse_r = 15 + 4.5 * math.sin(t * 3.0)
        halo_tint = MINT if step == 4 else CORAL
        dot(draw, x_cur, 246, pulse_r, color(halo_tint, 0.14), color(halo_tint, 0.55), width=2)
    dot(draw, x_cur, 246, 10, CORAL if drag > 0.2 else GOLD, WHITE)
    label(draw, (x_cur, 218), f"+{cur_max_val:.0f}", 24, CORAL if drag > 0.2 else GOLD, "math_bold", "mm")
    label(draw, (140, 218), "C1-L06 拖动" if drag > 0.05 else "原始 12 位参与者", 20, MUTED, "sans", "lm")

    # Split comparison below (y = 354 .. 555)
    draw.line((620, 356, 620, 544), fill=FAINT, width=2)

    # Left: Welch t-test
    cur_var = 14.0 + (OUTLIER_VAR_L - 14.0) * drag
    cur_se = 1.770 + (OUTLIER_WELCH_SE - 1.770) * drag
    cur_t = WELCH_T + (OUTLIER_WELCH_T - WELCH_T) * drag
    cur_p = WELCH_P + (OUTLIER_WELCH_P - WELCH_P) * drag
    bad = (step >= 2 and drag > 0.5)
    pulse = 0.5 + 0.5 * math.sin(t * 3.2)

    if step in (2, 3):
        bar_y0, bar_y1 = (408, 480) if step == 2 else (490, 532)
        draw.rectangle((86, bar_y0, 92, bar_y1), fill=color(CORAL, 0.65 + 0.35 * pulse))

    label(draw, (104, 366), "Welch t 检验 (S5E04)", 26, CORAL if bad else BLUE, "sans_bold")
    label(draw, (104, 414), f"低剂量方差 s² = {cur_var:.1f}", 23, CORAL if step >= 2 else WHITE, "sans_bold" if step == 2 else "sans")
    label(draw, (104, 452), f"组间标准误 SE = {cur_se:.3f}", 23, CORAL if step >= 2 else WHITE, "sans_bold" if step == 2 else "sans")
    label(draw, (104, 496), f"t = {cur_t:.3f}    p = {cur_p:.4f}", 28, CORAL if step >= 3 else MINT, "math_bold")
    if step >= 3:
        q_bad = progress(elapsed - 0.5, 0.7) if step == 3 else 1.0
        label(draw, (430, 498), "被异常值淹没!", 22, color(CORAL, q_bad), "sans_bold")

    # Right: Wilcoxon Rank-Sum
    hl_right = (step == 4)
    if hl_right:
        # Step through rank -> W -> p during step 4 narration
        focus_idx = 0 if elapsed < 3.6 else (1 if elapsed < 6.8 else 2)
        fy0, fy1 = ((408, 444), (446, 482), (490, 532))[focus_idx]
        draw.rectangle((644, fy0, 650, fy1), fill=color(MINT, 0.65 + 0.35 * pulse))
    label(draw, (662, 366), "Wilcoxon 秩和检验 (本集)", 26, MINT if hl_right else GOLD, "sans_bold")
    label(draw, (662, 414), "C1-L06 的合并名次：始终第 12 名", 23, MINT if hl_right else WHITE, "sans_bold" if hl_right else "sans")
    label(draw, (662, 452), f"低剂量秩和 W = {W_LOW:.0f} (不变)", 23, GOLD, "sans_bold" if (hl_right and elapsed >= 3.6) else "sans")
    label(draw, (662, 496), f"精确双侧 p = {PERM_P_EXACT:.4f}", 28, MINT, "math_bold")
    if step == 4:
        q_ok = progress(elapsed - 0.8, 0.7)
        label(draw, (966, 498), "稳如磐石", 22, color(MINT, q_ok), "sans_bold")

    msgs = {
        0: "原始数据下，两种检验的 p 值都在 0.02 左右。",
        1: "保持其余 11 人不动，仅把 C1-L06 拖向极端异常值 +37。",
        2: "平方离差对极端值极敏感：方差从 14 炸到 224，SE 暴涨 3.5 倍。",
        3: "Welch 检验 p 值跳成 0.1639，原本显著的组间差消失了。",
        4: "压缩成名次后，+7、+37 还是 +370 都是第 12 名，秩和 p 值不变。",
    }
    footer(draw, msgs[step], CORAL if step in (2, 3) else MINT if step == 4 else MUTED)


# ---------------------------------------------------------------------------
# Scene 7: paired_hint (8 steps: 0..7)
# ---------------------------------------------------------------------------

def paired_hint(draw, step, elapsed, t):
    if step == 7:
        title(draw, "设计决定置换机制", "同样是不靠正态分布，独立与配对的抽签完全不同")
        draw.line((624, 240, 624, 520), fill=FAINT, width=2)

        # Left: Independent 2-sample
        label(draw, (106, 250), "两独立样本 · 秩和检验", 28, GOLD, "sans_bold")
        label(draw, (106, 308), "1. 全部观测合并排秩", 23, WHITE, "sans")
        label(draw, (106, 350), "2. 零假设下交换组别标签", 23, WHITE, "sans")
        math_tx(draw, 106, 434, r"\binom{N}{n_1} = \binom{12}{6} = 924", 36, GOLD)
        label(draw, (106, 492), "问：两组分布是否不同？", 21, MUTED, "sans")

        # Right: Paired
        label(draw, (674, 250), "配对样本 · 符号秩检验", 28, MINT, "sans_bold")
        label(draw, (674, 308), "1. 同一个体先算「随访 − 基线」", 23, WHITE, "sans")
        label(draw, (674, 350), "2. 按 |D| 排秩，零假设下翻转正负号", 23, WHITE, "sans")
        math_tx(draw, 674, 434, r"2^n = 2^6 = 64", 36, MINT)
        label(draw, (674, 492), "问：个人差值是否关于 0 对称？", 21, MUTED, "sans")

        footer(draw, "永远先问清数据是怎么收集的，再选统计方法。", GOLD)
        return

    if step in (0, 1):
        title(draw, "配对数据，绝不能拆成两组混排", "§9.3  ·  低剂量组 6 位参与者的基线与随访")
        for x, txt in [(126, "编号"), (292, "基线"), (472, "随访"), (626, "差值 D")]:
            label(draw, (x, 228), txt, 20, MUTED, "sans_bold", "mm")
        q = progress(elapsed, 0.85)
        for i, (pid, b, f) in enumerate(LOW):
            y = 274 + i * 44
            d = f - b
            tint = GOLD if d > 0 else BLUE
            label(draw, (126, y), pid, 19, MUTED, "sans", "mm")
            label(draw, (292, y), str(b), 24, WHITE, "math", "mm")
            draw.line((326, y, 438, y), fill=color(tint, 0.72), width=2)
            label(draw, (472, y), str(f), 24, WHITE, "math", "mm")
            if step == 1:
                label(draw, (626, y), f"{d:+d}".replace("-", "−"), 25, color(tint, q), "math_bold", "mm")

        # Right callout
        if step == 0:
            label(draw, (720, 290), "基线 6 个数  +  随访 6 个数", 24, WHITE, "sans_bold")
            label(draw, (720, 338), "能直接混排做秩和检验吗？", 25, CORAL, "sans_bold")
            label(draw, (720, 398), "同一个人两次测量存在强相关！", 22, MUTED, "sans")
            footer(draw, "拆成两个独立组会破坏独立性前提。", CORAL)
        else:
            label(draw, (720, 276), "×  不可拆成两独立组", 26, CORAL, "sans_bold")
            label(draw, (720, 336), "✓  先在同一个人内部做差", 26, MINT, "sans_bold")
            math_tx(draw, 720, 404, r"D_i = \text{随访}_i - \text{基线}_i", 28, GOLD)
            label(draw, (720, 464), "6 对观测 → 6 个独立差值", 22, WHITE, "sans")
            footer(draw, "不管参数还是非参数，配对设计的第 1 步都是形成个人差值。", MINT)
        return

    # Steps 2..6: Sign Test & Wilcoxon Signed-Rank Test on LOW_CHANGES
    title(draw, "配对非参数：符号检验与符号秩", "低剂量组 6 个差值：−3, −1, +1, +3, +5, +7")

    if step == 2:
        px = line_axis(draw, 140, 1080, 392, -6, 8, [-4, -3, -1, 0, 1, 3, 5, 7])
        draw_dashed_line(draw, (px(0), 258), (px(0), 392), WHITE, width=2, dash=6, gap=5)
        for v in LOW_CHANGES:
            tint = GOLD if v > 0 else BLUE
            dot(draw, px(v), 356, 10, tint, WHITE)
            label(draw, (px(v), 322), f"{v:+d}".replace("-", "−"), 24, tint, "math_bold", "mm")
        label(draw, (140, 474), "若不愿假设差值服从正态分布，教材 §9.3 给出两条路：", 23, WHITE, "sans")
        label(draw, (140, 514), "1. 符号检验 (只看正负)     2. Wilcoxon 符号秩检验 (保留绝对值排序)", 22, MINT, "sans_bold")
        footer(draw, "先看最朴素的符号检验。", MUTED)
        return

    if step == 3:
        label(draw, (104, 232), "方法 1 · 符号检验 (Sign Test)", 27, BLUE, "sans_bold")
        for i, v in enumerate(LOW_CHANGES):
            cx = 152 + i * 94
            pos = v > 0
            tint = GOLD if pos else BLUE
            dot(draw, cx, 326, 26, color(tint, 0.25), tint, width=2)
            label(draw, (cx, 326), "+" if pos else "−", 36, tint, "math_bold", "mm")
            label(draw, (cx, 376), f"{v:+d}".replace("-", "−"), 19, MUTED, "math", "mm")
        label(draw, (104, 434), f"正号 {SIGN_POS} 个，负号 {SIGN_NEG} 个", 26, WHITE, "sans_bold")
        label(draw, (104, 478), f"Binomial(6, 0.5) 双侧 p = 44/64 = {SIGN_P_2S:.4f}", 23, BLUE, "sans")

        # Mini Binomial(6, 0.5) bar chart on right
        bx0, by0 = 740, 470
        probs = [math.comb(6, k) / 64.0 for k in range(7)]
        for k, pr in enumerate(probs):
            bh = pr / max(probs) * 165
            ext = (abs(k - 3) >= 1)
            draw.rectangle((bx0 + k * 52, by0 - bh, bx0 + k * 52 + 34, by0), fill=color(CORAL if ext else BLUE, 0.72))
            label(draw, (bx0 + k * 52 + 17, by0 + 20), str(k), 18, MUTED, "math", "mm")
        draw.line((bx0 - 10, by0, bx0 + 365, by0), fill=FAINT, width=2)
        label(draw, (bx0 + 176, 268), "只看正负号，信息损失较大", 21, MUTED, "sans", "mm")
        footer(draw, "符号检验把 +7 和 +1 当成一样，效能偏低。", MUTED)
        return

    # Steps 4, 5, 6: Wilcoxon Signed-Rank Test
    label(draw, (102, 224), "方法 2 · Wilcoxon 符号秩检验", 27, MINT, "sans_bold")
    # 6 columns sorted by |D|: (-1, +1, -3, +3, +5, +7)
    x0, dx = 152, 102
    label(draw, (96, 286), "|D|", 20, MUTED, "math", "rm")
    label(draw, (96, 342), "平均秩", 18, MUTED, "sans", "rm")
    label(draw, (96, 404), "带符号秩", 18, MUTED, "sans", "rm")

    q = progress(elapsed, 0.85)
    for i, item in enumerate(SIGNED_RANK_ITEMS):
        cx = x0 + i * dx
        pos = (item["group"] == "+")
        tint = GOLD if pos else BLUE
        label(draw, (cx, 286), str(int(item["value"])), 24, WHITE, "math_bold", "mm")
        label(draw, (cx, 342), fmt_num(item["rank"]), 23, VIOLET if item["tied"] else WHITE, "math", "mm")
        # Signed rank
        sgn = "+" if pos else "−"
        if step == 5:
            # Flip signs animation preview on step 5
            flip_seed = int(elapsed * 2.5)
            bit = ((flip_seed + i * 3) % 2 == 0) if elapsed > 1.2 else pos
            ftint = GOLD if bit else BLUE
            fsgn = "+" if bit else "−"
            dot(draw, cx, 404, 24, color(ftint, 0.25), ftint, width=2)
            label(draw, (cx, 404), f"{fsgn}{fmt_num(item['rank'])}", 19, ftint, "math_bold", "mm")
        else:
            dot(draw, cx, 404, 24, color(tint, 0.28 * q), tint, width=2)
            label(draw, (cx, 404), f"{sgn}{fmt_num(item['rank'])}", 19, tint, "math_bold", "mm")

    if step == 4:
        label(draw, (104, 478), "先按绝对值 |D| 排平均秩 (1.5, 1.5, 3.5, 3.5, 5, 6)，再贴回正负号。", 22, GOLD, "sans")
        footer(draw, "既不用正态假设，又保留了差值大小的排序信息。", GOLD)
    elif step == 5:
        math_tx(draw, 770, 282, r"W^+ = 1.5+3.5+5+6 = 16", 27, GOLD)
        math_tx(draw, 770, 336, r"W^- = 1.5+3.5 = 5", 27, BLUE)
        math_tx(draw, 770, 404, r"2^6 = 64", 44, MINT)
        label(draw, (944, 404), "种等可能翻号", 22, WHITE, "sans_bold", "lm")
        footer(draw, "零假设关于 0 对称时，每个差值的正负号可独立翻转。", MINT)
    elif step == 6:
        math_tx(draw, 760, 266, r"p = \frac{22}{64} \approx 0.3438", 38, MINT)
        label(draw, (760, 332), "符号秩检验：p = 0.3438", 23, MINT, "sans_bold")
        label(draw, (760, 374), f"S5E04 配对 t：p = {PAIRED_P:.4f}", 23, BLUE, "sans")
        label(draw, (760, 416), f"符号检验：p = {SIGN_P_2S:.4f}", 23, MUTED, "sans")
        label(draw, (760, 466), "三种配对检验结论一致：不拒绝 H0", 21, WHITE, "sans_bold")
        footer(draw, "样本量仅 6 人时，非参数与参数配对检验都指向不拒绝零假设。", GOLD)


# ---------------------------------------------------------------------------
# Scene 8: ai_contrast (8 steps: 0..7)
# ---------------------------------------------------------------------------

def ai_contrast(draw, step, elapsed, t):
    if step == 0:
        title(draw, "AI 评测里的两把非参数尺子", "教学示意数据  ·  类别漂移监控 vs 人工有序打分")
        draw.line((628, 244, 628, 520), fill=FAINT, width=2)
        label(draw, (108, 264), "场景一 · 输出类别频数", 28, BLUE, "sans_bold")
        label(draw, (108, 322), "直接回答 / 追问澄清 / 拒答", 23, WHITE, "sans")
        label(draw, (108, 368), "提示词更新后，输出比例是否漂移？", 21, MUTED, "sans")
        label(draw, (108, 434), "→  Pearson 拟合优度检验", 24, GOLD, "sans_bold")

        label(draw, (674, 264), "场景二 · 人工 1–5 分评级", 28, GOLD, "sans_bold")
        label(draw, (674, 322), "模型甲 vs 模型乙 (各 8 条独立回答)", 23, WHITE, "sans")
        label(draw, (674, 368), "有序非等距、大量平分，不宜硬算均值", 21, MUTED, "sans")
        label(draw, (674, 434), "→  Wilcoxon 秩和检验", 24, MINT, "sans_bold")
        footer(draw, "先看大模型安全提示词更新后的输出类别漂移。", MUTED)
        return

    if step in (1, 2, 3):
        title(draw, "AI 对照 1 · 输出类别频数监控", "n = 100 条独立测试样本  ·  虚构评测数据")
        reveal = 0.0 if step == 1 else (progress(elapsed, 0.9) if step == 2 else 1.0)
        base_y = 472
        draw.line((104, base_y, 676, base_y), fill=FAINT, width=2)
        for cx, cat, e, o in zip((204, 390, 576), AI_GOF_LABELS, AI_GOF_EXP, AI_GOF_OBS):
            draw_bar_pair(draw, cx, base_y, 200, 56, e, o, cat, reveal=reveal, show_diff=(step >= 2))

        if step == 1:
            label(draw, (728, 262), "上线前基准分布 (固定 H0)", 25, BLUE, "sans_bold")
            label(draw, (728, 314), "直接回答  50%  →  E = 50", 22, WHITE, "sans")
            label(draw, (728, 356), "追问澄清  35%  →  E = 35", 22, WHITE, "sans")
            label(draw, (728, 398), "安全拒答  15%  →  E = 15", 22, WHITE, "sans")
            footer(draw, "100 条独立测试下，三类期望频数全部远大于 5。", BLUE)
        elif step == 2:
            label(draw, (728, 262), "微调安全提示词后观察值", 25, GOLD, "sans_bold")
            label(draw, (728, 314), "直接回答：50 → 36  (−14)", 22, CORAL, "sans")
            label(draw, (728, 356), "追问澄清：35 → 40  (+5)", 22, MINT, "sans")
            label(draw, (728, 398), "安全拒答：15 → 24  (+9)", 22, GOLD, "sans")
            footer(draw, "拒答明显增加，用 Pearson 卡方检验判断是否显著漂移。", GOLD)
        elif step == 3:
            # Mini chi2(2) curve on right (x=720..1140)
            px_ai = draw_chi2_plot(draw, 720, 1140, 470, 145, xmax=12.0, crit=GOF_CRIT, obs=AI_GOF_CHI2, shade_from=GOF_CRIT, shade_tint=CORAL)
            label(draw, (px_ai(GOF_CRIT), 408), "5.991", 17, CORAL, "math_bold", "mm")
            label(draw, (px_ai(AI_GOF_CHI2), 408), "10.03", 17, GOLD, "math_bold", "mm")
            math_tx(draw, 722, 236, r"X^2 = \frac{14^2}{50}+\frac{5^2}{35}+\frac{9^2}{15} \approx 10.034", 24, GOLD)
            label(draw, (722, 286), f"df = 2   ·   p = {AI_GOF_P:.4f} < 0.05", 24, CORAL, "sans_bold")
            footer(draw, "观测值 10.034 远超临界点 5.991，确认输出分布显著漂移。", CORAL)
        return

    # Steps 4..7: AI ordinal human ratings (1-5 stars) & monotone invariance
    title(draw, "AI 对照 2 · 人工 1–5 分有序评级", "两模型各 8 条独立回答  ·  有序、非等距且多平分")

    # Animate nonlinear monotone rescaling in step 7!
    morph = progress(elapsed, 1.4) if step == 7 else 0.0
    raw_ticks = [1, 2, 3, 4, 5]
    warped_pos = [1.0, 1.8, 3.2, 4.4, 5.0]
    warped_lbl = ["0", "20", "55", "85", "100"]

    def map_score(s_val):
        idx = int(s_val) - 1
        return raw_ticks[idx] + (warped_pos[idx] - raw_ticks[idx]) * morph

    left_x, right_x = 180, 1080
    axis_y = 434

    def sx(v):
        return left_x + (v - 0.6) / 4.8 * (right_x - left_x)

    draw.line((left_x, axis_y, right_x, axis_y), fill=FAINT, width=2)
    for idx, rt in enumerate(raw_ticks):
        x = sx(map_score(rt))
        draw.line((x, axis_y - 5, x, axis_y + 6), fill=MUTED, width=2)
        txt = f"{rt} 分" if morph < 0.5 else f"{warped_lbl[idx]} 分"
        label(draw, (x, axis_y + 24), txt, 19, GOLD if morph > 0.5 else MUTED, "sans_bold" if morph > 0.5 else "sans", "mm")

    # Stacked dots symmetrically centered over each tick for Model A (GOLD) and Model B (BLUE)
    label(draw, (96, 314), "模型甲", 23, GOLD, "sans_bold", "lm")
    label(draw, (96, 384), "模型乙", 23, BLUE, "sans_bold", "lm")
    tot_a = {v: AI_SCORES_A.count(v) for v in set(AI_SCORES_A)}
    cnt_a = {}
    for v in AI_SCORES_A:
        k = cnt_a.get(v, 0)
        cnt_a[v] = k + 1
        x = sx(map_score(v)) + (k - (tot_a[v] - 1) / 2.0) * 20
        dot(draw, x, 314, 9, GOLD, WHITE)
    tot_b = {v: AI_SCORES_B.count(v) for v in set(AI_SCORES_B)}
    cnt_b = {}
    for v in AI_SCORES_B:
        k = cnt_b.get(v, 0)
        cnt_b[v] = k + 1
        x = sx(map_score(v)) + (k - (tot_b[v] - 1) / 2.0) * 20
        dot(draw, x, 384, 9, BLUE, WHITE)

    if step == 4:
        label(draw, (180, 236), "1→2 分 与 4→5 分未必等距，且大量打平，不宜硬套 t 检验", 23, WHITE, "sans")
        footer(draw, "把 16 条独立评分合并排秩，平分自动取平均秩。", MUTED)
    elif step == 5:
        label(draw, (180, 246), "合并平均秩：模型甲", 24, WHITE, "sans_bold", "lm")
        math_tx(draw, 412, 246, rf"W_A = {AI_W_A:.0f}", 28, GOLD, anchor="lm")
        label(draw, (544, 246), "vs   模型乙", 24, WHITE, "sans_bold", "lm")
        math_tx(draw, 686, 246, rf"W_B = {AI_W_B:.0f}", 28, BLUE, anchor="lm")
        label(draw, (180, 496), "同分结：1分(秩1) · 2分(秩3.5) · 3分(秩8) · 4分(秩12.5) · 5分(秩15.5)", 20, VIOLET, "sans")
        footer(draw, "全部 16 条评分秩和恒为 136，模型甲拿到 88。", GOLD)
    elif step == 6:
        # Clean dominance bar
        bx0, bx1, by = 180, 740, 250
        w_gold = (bx1 - bx0) * AI_WIN_PROB
        draw.rectangle((bx0, by - 14, bx0 + w_gold, by + 14), fill=GOLD)
        draw.rectangle((bx0 + w_gold, by - 14, bx1, by + 14), fill=color(BLUE, 0.55))
        label(draw, (bx0 + w_gold / 2, by), f"U = {AI_U_A:.0f}/{AI_U_TOTAL} (81.2%)", 19, (8, 12, 20), "sans_bold", "mm")
        label(draw, (770, by), f"精确双侧 p = {AI_PERM_P:.4f}", 27, MINT, "sans_bold", "lm")
        label(draw, (180, 496), f"在 C(16,8) = {AI_PERM_TOTAL:,} 种分配中，极端占 {AI_PERM_EXT} 种 (< 0.05)", 21, MINT, "sans")
        footer(draw, "模型甲在跨模型成对比较里胜率折合 81.2%，精确 p = 0.0452。", MINT)
    elif step == 7:
        label(draw, (180, 246), "将 1–5 分非线性重标定为 0–100 分：", 23, GOLD, "sans_bold", "lm")
        math_tx(draw, 588, 246, r"W_A = 88,\quad p = 0.0452", 26, MINT, anchor="lm")
        label(draw, (860, 246), "（完全不变）", 22, MINT, "sans_bold", "lm")
        label(draw, (180, 496), "只要保持大小顺序，任意单调打分变换都不会改变秩和检验结果。", 22, WHITE, "sans")
        footer(draw, "单调不变性，是秩和检验特别适合人工有序评分的核心原因。", MINT)


# ---------------------------------------------------------------------------
# Scene 9: outro (6 steps: 0..5)
# ---------------------------------------------------------------------------

def outro(draw, step, elapsed, t):
    if step == 5:
        q = progress(elapsed, 0.8)
        label(draw, (640, 276), "数据不必服从钟形", 58, color(WHITE, q), "serif_heavy", "mm")
        label(draw, (640, 362), "证据依然有章可循", 58, color(GOLD, q), "serif_heavy", "mm")
        label(draw, (640, 444), "钟形之外  ·  S5E05 非参数假设检验", 22, MUTED, "sans", "mm")
        return

    if step == 4:
        title(draw, "下一集 · 当三组同时登场", "S5E06  ·  方差分析与多重比较 (第 10 章)")
        q = progress(elapsed, 0.85)
        groups = [(280, "对照", BLUE, -3), (580, "低剂量", GOLD, 2), (880, "高剂量", MINT, 6)]
        for cx, name, tint, lvl in groups:
            cy = 390 - lvl * 12
            label(draw, (cx, 250), name, 28, tint, "sans_bold", "mm")
            for k in range(6):
                dot(draw, cx - 50 + k * 20, cy + ((k % 3) - 1) * 16, 7, color(tint, 0.82 * q))
        # Pairwise comparison arcs
        for xa, xb, ay in ((320, 540, 466), (620, 840, 466), (320, 840, 514)):
            draw_dashed_line(draw, (xa, ay), (xb, ay), color(CORAL, q), width=2, dash=6, gap=5)
            label(draw, ((xa + xb) / 2, ay - 16), "两两比较？", 18, color(CORAL, q), "sans", "mm")
        footer(draw, "总体 F 显著之后，到底哪几组有差异？我们下一集见。", GOLD)
        return

    # Steps 0..3: Unified Decision Roadmap (S5E04 + S5E05)
    title(draw, "一张选尺路线图", "参数检验 (S5E04)  ×  非参数检验 (S5E05)")
    rows = [
        ("类别频数", "核对观察频数与固定理论比例", "Pearson 卡方拟合优度", BLUE),
        ("独立两组", "正态看均值差  |  偏态、异常值或有序分", "Welch t   /   Wilcoxon 秩和", GOLD),
        ("配对数据", "同人/同题先做差，绝不拆成独立两组", "配对 t   /   符号与符号秩", MINT),
    ]
    for i, (tag, cond, method, tint) in enumerate(rows[:min(step + 1, 3)]):
        ry = 266 + i * 86
        q = progress(elapsed, 0.65) if i == step else 1.0
        active = (i == step)
        pulse = 0.72 + 0.28 * math.sin(t * 2.8) if active else 1.0
        if active:
            draw.rectangle((86, ry - 22, 92, ry + 22), fill=color(tint, q * pulse))
            draw.rectangle((742, ry - 22, 1110, ry + 22), fill=color(tint, 0.09 * q * pulse))
        draw.line((96, ry + 42, 1110, ry + 42), fill=color(tint, 0.35) if active else (26, 36, 52), width=1)
        label(draw, (100, ry), tag, 26, color(tint, q), "sans_bold", "lm")
        label(draw, (260, ry), cond, 22, color(WHITE, q if active else 0.88), "sans", "lm")
        label(draw, (756, ry), method, 23, color(tint, q * (1.0 if not active else (0.85 + 0.15 * pulse))), "sans_bold", "lm")

    if step >= 3:
        q = progress(elapsed, 0.7)
        label(draw, (100, 524), "共同主线：写清零假设  →  认清数据结构  →  在零假设下量出罕见度", 24, color(GOLD, q), "sans_bold")
    footer(draw, "先看清数据类型与抽样设计，再选对应的统计尺子。", BLUE)
