"""Cinematic stage drawings for the four acts of S5E04."""

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from cinekit.episode import (
    BLUE, CORAL, FAINT, GOLD, MINT, MUTED, WHITE,
    aa_overlay, color, draw_arrow_hi, draw_dashed_line, formula, label, paste_portrait, progress,
)

from ..S5E03_confidence_intervals.sim_check import _t_pdf
from .sim_check import (
    CONTROL_CHANGES, CONTROL_MEAN, DIFF, LOW, LOW_CHANGES, LOW_MEAN, PAIRED_CI,
    PAIRED_CRIT, PAIRED_P, PAIRED_T, TEA_CHOICES, WELCH_CI, WELCH_DF, WELCH_P, WELCH_T,
)

FISHER = Path(__file__).resolve().parents[1] / "S5E02_point_estimation" / "assets" / "fisher.jpg"
SEMANTIC = {"D": GOLD, "L": GOLD, "C": BLUE, "t": GOLD, "s": CORAL, "p": MINT, "α": CORAL, "μ": GOLD}
X_VALUES = np.linspace(-5.25, 5.25, 181)
Y_VALUES = _t_pdf(X_VALUES, 5)
TEA_ORDERS = tuple(combinations(range(8), 4))


def math(draw, x, y, expression, size=34, fill=WHITE, anchor="lm"):
    formula(draw, (x, y), expression, size, fill, anchor=anchor, color_map=SEMANTIC)


def title(draw, text, subtitle=None):
    label(draw, (88, 111), text, 46, WHITE, "serif_heavy")
    if subtitle:
        label(draw, (91, 180), subtitle, 20, MUTED)


def footer(draw, text, fill=MUTED):
    label(draw, (91, 578), text, 21, fill)


def dot(draw, x, y, radius, fill, outline=None):
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=2)


def line_chart(draw, left, right, y, low, high, ticks):
    """Draw an annotated axis and return its coordinate transformation."""
    def px(value):
        return left + (value - low) / (high - low) * (right - left)

    draw.line((left, y, right, y), fill=FAINT, width=2)
    for value in ticks:
        x = px(value)
        draw.line((x, y - 4, x, y + 5), fill=MUTED)
        label(draw, (x, y + 20), f"{value:g}".replace("-", "−"), 19, MUTED, "math", "mm")
    return px


def interval(draw, px, y, lo, hi, value, tint, reveal=1.0):
    x0, x1, mx = px(lo), px(hi), px(value)
    a, b = mx + (x0 - mx) * reveal, mx + (x1 - mx) * reveal
    draw.line((a, y, b, y), fill=color(tint, 0.24), width=12)
    draw.line((a, y, b, y), fill=tint, width=3)
    for x in (a, b):
        draw.line((x, y - 9, x, y + 9), fill=tint, width=2)
    dot(draw, mx, y, 8, tint, WHITE)


def cups(draw, step, elapsed):
    light = {0, 3, 5, 6}
    choices = TEA_ORDERS[min(TEA_CHOICES - 1, int(elapsed * 9))] if step == 2 else light

    def paint(d, m, s):
        for index in range(8):
            target = 735 + (index % 4) * 118
            q = progress(elapsed - 0.085 * index, 0.62) if step == 0 else 1
            x = target + 88 * (1 - q)
            y = 285 + (index // 4) * 130 + 38 * (1 - q)
            tint = GOLD if index in light else BLUE
            if step < 2:
                tint = (181, 163, 137)
            rim = color(tint, 0.9 * q)
            d.ellipse((*m(x - 48, y - 48), *m(x + 48, y + 48)), fill=(17, 18, 26), outline=color(rim, 0.36), width=s)
            d.ellipse((*m(x + 24, y - 10), *m(x + 43, y + 10)), outline=rim, width=3 * s)
            d.ellipse((*m(x - 34, y - 34), *m(x + 34, y + 34)), fill=color(tint, 0.12), outline=rim, width=2 * s)
            d.ellipse((*m(x - 27, y - 27), *m(x + 27, y + 27)), outline=color(rim, 0.48), width=s)
            for j in range(3):
                radius = 10 + 5 * j
                angle = 22 + j * 42 + index * 19
                d.arc((*m(x - radius, y - radius), *m(x + radius, y + radius)), angle, angle + 118,
                      fill=color(rim, 0.56 - j * 0.07), width=s)
            if step >= 2 and index in choices:
                d.ellipse((*m(x - 4, y - 4), *m(x + 4, y + 4)), fill=WHITE)

    aa_overlay(draw, (680, 216, 1252, 492), paint, scale=2)


def tea(draw, step, elapsed, t):
    if step == 5:
        label(draw, (91, 174), "试验组变了", 73, WHITE, "serif_heavy")
        label(draw, (91, 270), "怎样判断它和对照组有差异？", 54, GOLD, "serif_heavy")
        label(draw, (94, 384), "参数假设检验  /  从样本到结论", 22, MUTED)
        for i, value in enumerate(LOW_CHANGES):
            x = 97 + i * 151
            y = 494 + 18 * (1 - progress(elapsed - i * 0.09, 0.56))
            dot(draw, x, y, 5, GOLD)
            label(draw, (x + 19, y), f"{value:+d}".replace("-", "−"), 31, GOLD, "math", "lm")
        return

    if step == 4:
        title(draw, "从数结果，到量面积", "离散的杯位组合  →  连续统计量")
        q = progress(elapsed - 3.1, 2.9)
        for i in range(TEA_CHOICES):
            col, row = i % 14, i // 14
            x0, y0 = 111 + col * 74, 283 + row * 42
            x1 = 110 + (i + 0.5) / TEA_CHOICES * 1020
            z = (x1 - 620) / 124
            y1 = 478 - 212 * float(_t_pdf(np.array(z), 5)) / Y_VALUES.max()
            dot(draw, x0 + (x1 - x0) * q, y0 + (y1 - y0) * q, 5 - 2.6 * q,
                color(GOLD if i == 0 else BLUE, 0.96 - 0.48 * q))
        if q > 0.97:
            density(draw, 106, 1135, 480, 212, PAIRED_T if elapsed >= 8.2 else 0)
        footer(draw, "先写零假设，再找出能衡量证据的参照分布。", BLUE)
        return

    title(draw, "八杯茶，七十种组合", "1935  ·  R. A. Fisher  /  The Design of Experiments")
    cups(draw, step, elapsed)
    if step <= 1:
        label(draw, (92, 279), "先放奶？", 54, GOLD, "serif_heavy")
        label(draw, (92, 372), "先倒茶？", 54, BLUE, "serif_heavy")
        if step == 1:
            paste_portrait(draw, FISHER, 534, 379, width=154, height=214, centering=(0.5, 0.34))
            label(draw, (534, 505), "费雪 · 约 1913", 16, MUTED, anchor="mm")
        footer(draw, "四杯先奶，四杯先茶。尝过之后，选出四杯。")
    else:
        label(draw, (93, 264), f"{TEA_CHOICES}", 118, GOLD, "math_bold")
        label(draw, (101, 410), "种等可能的四杯组合", 25, MUTED)
        if step >= 3:
            label(draw, (98, 463), "全中概率  1/70", 39, WHITE, "sans_bold")
            for i in range(TEA_CHOICES):
                x = 103 + i % 35 * 13
                y = 529 + i // 35 * 12
                dot(draw, x, y, 3, GOLD if i == 0 else FAINT)
        footer(draw, "先规定零假设下，什么样的结果算极端。", BLUE)
        label(draw, (735, 498), "金 · 先奶", 19, GOLD)
        label(draw, (899, 498), "蓝 · 先茶", 19, BLUE)


def null(draw, step, elapsed, t):
    title(draw, "从零开始提问", "中心 1 · 低剂量组自身的平均变化")
    math(draw, 112, 258, r"H_0:\quad\mu_D=0", 54, GOLD)
    if step >= 1:
        math(draw, 650, 258, r"H_1:\quad\mu_D\neq0", 54, BLUE)
    px = line_chart(draw, 101, 1130, 354, -5, 5, [-4, -2, 0, 2, 4])
    dot(draw, px(0), 354, 9, WHITE)
    if step >= 2:
        span = 344 * progress(elapsed, 1.1) if step == 2 else 344
        draw_arrow_hi(draw, (px(0) - 20, 324), (px(0) - 20 - span, 324), GOLD, width=3, head_len=12)
        draw_arrow_hi(draw, (px(0) + 20, 324), (px(0) + 20 + span, 324), BLUE, width=3, head_len=12)
    if step >= 3:
        label(draw, (104, 428), "预设 α = 0.05", 35, CORAL, "sans_bold")
    if step >= 4:
        label(draw, (104, 502), "第一类错误：零假设为真，却拒绝", 23, MUTED)
        label(draw, (624, 502), "第二类错误：存在真实差异，却未拒绝", 23, MUTED)
    if step == 5:
        footer(draw, "把抽样波动量成单位，才能判断观察值离零有多远。", GOLD)


def paired(draw, step, elapsed, t):
    title(draw, "每条线只连一个人", "同一参与者  ·  基线与随访  /  虚构教学数据")
    for x, text in [(105, "编号"), (315, "基线"), (525, "随访"), (690, "差值")]:
        label(draw, (x, 234), text, 21, MUTED, anchor="mm")
    for i, (identifier, baseline, followup) in enumerate(LOW):
        y = 278 + 43 * i
        d = followup - baseline
        q = progress(elapsed - i * 0.12, 0.85) if step == 0 else 1
        tint = GOLD if d > 0 else BLUE
        label(draw, (105, y), identifier, 20, MUTED, "sans", "mm")
        label(draw, (315, y), str(baseline), 25, WHITE, "math", "mm")
        end_y = y - d * 1.15
        draw.line((350, y, 350 + 139 * q, y + (end_y - y) * q), fill=color(tint, 0.68), width=2)
        label(draw, (525, end_y), str(followup), 25, color(WHITE, q), "math", "mm")
        if step >= 1 or i == 0:
            label(draw, (690, y), f"{d:+d}".replace("-", "−"), 25, tint, "math_bold", "mm")
    draw.line((762, 222, 762, 526), fill=FAINT)
    if step >= 1:
        label(draw, (810, 235), "6 对 → 6 个差值", 24, GOLD, "sans_bold")
    if step >= 2:
        math(draw, 810, 310, r"\bar{D}=12/6=2", 37)
        math(draw, 810, 360, r"s_D^2=70/5=14", 37)
    if step >= 3:
        math(draw, 810, 418, r"\sqrt{14/6}\approx1.528", 37)
    if step >= 4:
        math(draw, 810, 496, r"t=\frac{2-0}{SE}\approx1.309", 36, GOLD)
    if step >= 5:
        footer(draw, "模型条件 · 参与者的差值独立同分布且服从正态", BLUE)


@lru_cache(maxsize=24)
def _density_points(left, right, baseline, height):
    width = right - left
    return tuple((left + (x + 5.25) / 10.5 * width, baseline - y * height / Y_VALUES.max())
                 for x, y in zip(X_VALUES, Y_VALUES))


def density(draw, left, right, baseline, height, threshold, *, axes=True, rejection=False, trace=1, both=True):
    pts = _density_points(left, right, baseline, height)
    scale = (right - left) / 10.5
    mid = (left + right) / 2
    cutoff = threshold * scale
    tails = ([], []) if threshold <= 0 else (
        [pt for pt in pts if both and pt[0] <= mid - cutoff],
        [pt for pt in pts if pt[0] >= mid + cutoff],
    )

    def paint(d, m, s):
        line = [m(*pt) for pt in pts[:2 + round((len(pts) - 2) * trace)]]
        d.polygon([m(left, baseline), *line, (line[-1][0], m(right, baseline)[1])], fill=(28, 51, 77, 94))
        for tail in tails:
            if tail:
                poly = [m(tail[0][0], baseline), *(m(*pt) for pt in tail), m(tail[-1][0], baseline)]
                d.polygon(poly, fill=(*CORAL, 95 if rejection else 149))
                d.line([m(*pt) for pt in tail], fill=(*CORAL, 255), width=3 * s)
        d.line(line, fill=(*GOLD, 39), width=9 * s, joint="curve")
        d.line(line, fill=(*WHITE, 225), width=2 * s, joint="curve")
        if threshold > 0:
            for x in ((mid - cutoff, mid + cutoff) if both else (mid + cutoff,)):
                curve_y = baseline - height * float(_t_pdf(np.array(threshold), 5)) / Y_VALUES.max()
                d.line((m(x, baseline), m(x, curve_y - 12)), fill=(*CORAL, 255), width=2 * s)

    aa_overlay(draw, (left - 4, baseline - height - 23, right + 4, baseline + 5), paint, scale=2)
    if axes:
        line_chart(draw, left, right, baseline, -5.25, 5.25, [-5, 0, 5])
    return mid - cutoff, mid + cutoff


def tails(draw, step, elapsed, t):
    title(draw, "极端程度，就是两块面积", "零假设成立时  ·  自由度 5 的 t 分布")
    q = progress(elapsed - 0.5, 2.7)
    if step == 0:
        value = 0
    elif step == 1:
        value = 0.25 + (PAIRED_T - 0.25) * q
    elif step < 4:
        value = PAIRED_T
    elif step == 4:
        value = PAIRED_T + (PAIRED_CRIT - PAIRED_T) * q
    else:
        value = PAIRED_CRIT
    both = step != 1 or elapsed >= 7.3
    trace = progress(elapsed - 0.85, 2.9) if step == 0 else 1
    left, right = density(draw, 104, 1140, 483, 233, value, rejection=step >= 4, trace=trace, both=both)
    if step >= 1 and value >= 0.60:
        markers = [(left, "−"), (right, "+")] if both else [(right, "+")]
        for x, sign in markers:
            label(draw, (x, 510), f"{sign}{value:.3f}", 22, CORAL, "math_bold", "mm")
    if step >= 2:
        if step < 4:
            label(draw, (102, 238), "双侧 p", 22, MUTED)
            label(draw, (102, 275), f"{PAIRED_P:.4f}", 54, CORAL, "math_bold")
        elif step >= 4:
            label(draw, (102, 238), "预设 α", 22, MUTED)
            label(draw, (102, 275), "0.0500", 54, CORAL, "math_bold")
    if step >= 5:
        x = 622 + PAIRED_T * (1036 / 10.5)
        dot(draw, x, 483, 7, GOLD, WHITE)
        label(draw, (x, 454), "1.309", 23, GOLD, "math_bold", "mm")
    messages = {
        2: "零假设下，与观测一样极端或更极端的概率",
        3: "给定零假设，计算统计量落入双尾的概率。",
        4: "左右拒绝域各占 2.5%。",
        5: "观测值落在两条临界线之间 · 本次不拒绝零假设",
        6: "把同一个检验用在每个候选均值上，就会画出一个区间。",
    }
    if step in messages:
        footer(draw, messages[step], GOLD)


def duality(draw, step, elapsed, t):
    title(draw, "把一条检验反解成区间", "同一个 t 参考分布  ·  双侧 5% 与 95% 区间")
    equations = (
        r"T(\mu_0)=\frac{\bar{D}-\mu_0}{SE}",
        r"\left|\frac{\bar{D}-\mu_0}{SE}\right|\le c",
        r"|\bar{D}-\mu_0|\le c\cdot SE",
        r"\bar{D}-c\cdot SE\le\mu_0\le\bar{D}+c\cdot SE",
    )
    for i, rhs in enumerate(equations[:step + 1]):
        y = 252 + 77 * i
        math(draw, 102, y, rhs, 35, GOLD if i == min(step, 3) else MUTED)
    px = line_chart(draw, 665, 1130, 470, -4, 8, [-4, 0, 4, 8])
    zx = px(0)
    draw_dashed_line(draw, (zx, 247), (zx, 470), FAINT, width=2, dash=5, gap=5)
    if step == 0:
        candidate = 2 * progress(elapsed - 4, 1.9) + 4 * progress(elapsed - 8.5, 2.0)
        x = px(candidate)
        draw.line((x, 412, x, 470), fill=GOLD, width=2)
        dot(draw, x, 430, 7, GOLD, WHITE)
        math(draw, x, 385, rf"\mu_0={candidate:.1f}", 29, GOLD, "mm")
    if step >= 4:
        interval(draw, px, 363, *PAIRED_CI, LOW_MEAN, GOLD, progress(elapsed, 1.1) if step == 4 else 1)
        label(draw, (px(LOW_MEAN), 296), "[−1.927, 5.927]", 36, GOLD, "math_bold", "mm")
    if step >= 5:
        for i, candidate in enumerate((0, 1, 6)):
            x = px(candidate)
            fill = MINT if candidate <= PAIRED_CI[1] else CORAL
            q = progress(elapsed - i * 0.55, 0.85) if step == 5 else 1
            if q > 0:
                dot(draw, x, 369 + 61 * q, 6, color(fill, q))
                label(draw, (x, 445), str(candidate), 18, color(fill, q), "math_bold", "mm")
        label(draw, (716, 509), "区间内：0、1", 20, MINT)
        label(draw, (960, 509), "区间外：6", 20, CORAL)
    footer(draw, "临界倍数 c = 2.571  ·  候选均值沿数轴移动", BLUE)


def groups(draw, step, elapsed, t):
    if step == 0:
        title(draw, "回到同一张试验表", "虚构教学试验  ·  每中心 3 组，每组 6 人")
        for row in range(3):
            y = 316 + row * 83
            label(draw, (103, y), f"中心 {row + 1}", 24, WHITE if row == 0 else MUTED, anchor="lm")
            for column, tint in enumerate((BLUE, GOLD, MINT)):
                for i in range(6):
                    x = 311 + column * 284 + i * 28
                    p = progress(elapsed - (column * 6 + i) * 0.08, 0.8)
                    dot(draw, x, y + (1 - p) * 16, 7, color(tint, p * (1 if row == 0 and column < 2 else 0.42)))
        for x, text, tint in [(382, "对照", BLUE), (666, "低剂量", GOLD), (950, "高剂量", MINT)]:
            label(draw, (x, 243), text, 24, tint, "sans_bold", "mm")
        footer(draw, "中心 1 · 比较低剂量 6 人与对照 6 人")
        return
    title(draw, "现在比较两个均值", "每个点是一位参与者的「随访 − 基线」")
    px = line_chart(draw, 237, 1124, 489, -7, 8, [-6, -4, -2, 0, 2, 4, 6, 8])
    draw_dashed_line(draw, (px(0), 249), (px(0), 489), FAINT, width=2, dash=5, gap=7)
    shift = 5 * progress(elapsed, 1.6) if step == 4 else 5 * (1 - progress(elapsed, 1.6)) if step == 5 else 0
    for y, tint, samples, avg, offset, name in (
        (301, GOLD, LOW_CHANGES, LOW_MEAN, 0, "低剂量"),
        (400, BLUE, CONTROL_CHANGES, CONTROL_MEAN, shift, "对照组"),
    ):
        label(draw, (93, y), name, 23, tint, "sans_bold", "lm")
        for i, point in enumerate(samples):
            x = px(point + offset)
            dot(draw, x, y - 8 + (i % 2) * 16, 7, color(tint, 0.42))
        if step >= 2:
            x = px(avg + offset)
            draw.line((x, y - 27, x, y + 27), fill=tint, width=3)
            dot(draw, x, y, 8, tint, WHITE)
            label(draw, (x, y - 44 if tint == GOLD else y + 46), f"{avg + offset:+.0f}".replace("-", "−"),
                  31, tint, "math_bold", "mm")
    if step >= 3:
        xa, xb = px(CONTROL_MEAN + shift), px(LOW_MEAN)
        draw.line((xa, 354, xb, 354), fill=WHITE, width=2)
        for x in (xa, xb):
            draw.line((x, 347, x, 361), fill=WHITE, width=2)
        label(draw, ((xa + xb) / 2, 338), f"差 {DIFF - shift:.0f}", 21, WHITE, "sans_bold", "mm")
    footer(draw, "假想情形 · 移动对照组，组间差随之改变" if step == 4 else
           "目标参数 · 低剂量平均变化 − 对照平均变化", BLUE)


def welch(draw, step, elapsed, t):
    title(draw, "两组波动，如何合成？", "Welch t 检验  ·  独立样本  /  各组有自己的方差")
    if step < 4:
        math(draw, 98, 256, r"Var(\bar{D}_L-\bar{D}_C)=Var(\bar{D}_L)+Var(\bar{D}_C)-2Cov(\bar{D}_L,\bar{D}_C)", 31)
        label(draw, (690, 299), "组间独立 → 协方差为 0", 23, MINT)
    if step in (1, 2, 3):
        math(draw, 101, 383, r"SE=\sqrt{\frac{s_L^2}{n_L}+\frac{s_C^2}{n_C}}", 45)
        x = 690
        gold_w = 278 * progress(elapsed, 1.0) if step == 1 else 278
        blue_w = 95 * progress(elapsed - 0.45, 1.0) if step == 1 else 95
        for w, tint, yy, text in [(gold_w, GOLD, 366, "低剂量  14/6"), (blue_w, BLUE, 424, "对照  4.8/6")]:
            draw.line((x, yy, x + w, yy), fill=tint, width=8)
            label(draw, (x, yy - 24), text, 21, tint, anchor="lm")
    if step in (2, 3):
        math(draw, 101, 479, r"SE=\sqrt{14/6+4.8/6}\approx1.770", 40)
    if step == 3:
        math(draw, 694, 510, r"t=\frac{5-0}{SE}\approx2.825", 37, GOLD)
    if step >= 4:
        math(draw, 103, 263, r"a=s_L^2/n_L,\quad b=s_C^2/n_C", 36)
        math(draw, 103, 372, r"\nu=\frac{(a+b)^2}{a^2/(n_L-1)+b^2/(n_C-1)}", 44)
        label(draw, (105, 480), "近似自由度", 22, MUTED)
        label(draw, (105, 520), f"{WELCH_DF:.3f}", 46, BLUE, "math_bold")
    if step >= 5:
        label(draw, (769, 240), "两组均值差 · 双侧 p", 24, MINT)
        label(draw, (769, 277), f"{WELCH_P:.4f}", 58, MINT, "math_bold")
    if step >= 6:
        px = line_chart(draw, 644, 1128, 476, -2, 10, [0, 5, 10])
        draw_dashed_line(draw, (px(0), 364), (px(0), 476), FAINT, width=2, dash=5, gap=5)
        interval(draw, px, 430, *WELCH_CI, DIFF, MINT, progress(elapsed, 1.1) if step == 6 else 1)
        label(draw, (px(DIFF), 385), "[0.924, 9.076]", 26, MINT, "math_bold", "mm")
    if step == 7:
        footer(draw, f"组内 t = {PAIRED_T:.3f}   /   组间 t = {WELCH_T:.3f} · 比较对象不同", GOLD)


def benchmark(draw, step, elapsed, t):
    title(draw, "题号决定能否配对", "AI 评测示意  ·  模型甲与模型乙")
    same = step < 3 or step >= 5
    x1, x2 = 192, 696
    label(draw, (x1, 243), "模型甲", 25, GOLD, "sans_bold", "mm")
    label(draw, (x2, 243), "模型乙", 25, BLUE, "sans_bold", "mm")
    for i in range(4):
        y = 310 + i * 60
        dot(draw, x1, y, 7, GOLD)
        dot(draw, x2, y, 7, BLUE)
        label(draw, (x1 - 18, y), f"Q{i+1:02d}", 22, GOLD, "math", "rm")
        label(draw, (x2 + 18, y), f"Q{(i + 1 if same else i + 5):02d}", 22, BLUE, "math", "lm")
        if same:
            p = progress(elapsed - 0.22 * i, 1.1) if step in (0, 5) else 1
            draw.line((x1 + 14, y, x1 + 14 + (x2 - x1 - 28) * p, y), fill=color(GOLD, 0.18 + 0.22 * p), width=2)
            if step in (1, 2):
                label(draw, ((x2 + x1) / 2, y - 11), "同题配对", 19, MUTED, anchor="mm")
                phase = (elapsed - i * 0.22) % 5.0
                if phase < 1.3:
                    q = progress(phase, 1.3)
                    dot(draw, x1 + 15 + (x2 - x1 - 30) * q, y, 3,
                        color(GOLD, 1 - abs(2 * q - 1), FAINT))
    if step < 5:
        label(draw, (830, 300), "同一批题" if same else "独立抽题", 39, WHITE, "serif_heavy")
        label(draw, (831, 376), "先按同题做差" if same else "分别计算两组均值", 24, GOLD if same else BLUE)
        if step == 2:
            label(draw, (831, 430), "保留协方差项", 22, MUTED)
        elif step == 4:
            label(draw, (831, 430), "保留题号与逐题得分", 22, MUTED)
    else:
        label(draw, (830, 290), "Koehn · 2004", 34, WHITE, "math_bold")
        label(draw, (831, 366), "同一批测试句", 24, GOLD)
        label(draw, (831, 413), "配对 Bootstrap 比较 BLEU", 22, MUTED)
    if step == 0:
        footer(draw, "题目是连接两模型得分的观测单位。", BLUE)


def outro(draw, step, elapsed, t):
    if step >= 3:
        label(draw, (643, 275), "先说清谁和谁比较", 62, GOLD, "serif_heavy", "mm")
        label(draw, (643, 382), "下一集  /  非参数假设检验", 25, MUTED, anchor="mm")
        return
    title(draw, "同一条零线，两种问题", "中心 1  ·  95% 区间  /  单位为指标变化量")
    px = line_chart(draw, 455, 1139, 509, -4, 10, [-4, -2, 0, 2, 4, 6, 8, 10])
    x = px(0)
    draw_dashed_line(draw, (x, 245), (x, 509), WHITE, width=2, dash=6, gap=7)
    for y, txt, p, ci, avg, tint in [
        (314, "低剂量组自身平均变化", PAIRED_P, PAIRED_CI, LOW_MEAN, GOLD),
        (430, "低剂量相对对照的变化差", WELCH_P, WELCH_CI, DIFF, MINT),
    ]:
        label(draw, (94, y - 12), txt, 24, tint, "sans_bold", "lm")
        label(draw, (95, y + 23), f"p = {p:.4f}", 23, MUTED, "math", "lm")
        interval(draw, px, y, *ci, avg, tint, progress(elapsed, 1.4) if step == 0 else 1)
        label(draw, (px(avg), y - 34), f"[{ci[0]:.3f}, {ci[1]:.3f}]".replace("-", "−"),
              23, tint, "math", "mm")
    if step >= 1:
        footer(draw, "报告的是比较对象、估计、区间与模型条件。", BLUE)
