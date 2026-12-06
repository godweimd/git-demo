"""Animate and export the full CineKit S1E03 episode."""

import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

import cinekit as ck

from .episode_audio import WORK
from .historical_story import draw_history, historical_background
from .render_preview import (
    BLUE, CORAL, FAINT, GOLD, INK, MUTED, WHITE, HEIGHT, WIDTH,
    aa_overlay, color, draw_axis, draw_coins, draw_function, draw_histogram, draw_score,
    draw_variance, draw_zoom, formula, heading, label, progress, render_scene_frame, stage,
)

HERE = Path(__file__).resolve().parent


def equations(draw, entries, active, x=90, y=280, spacing=75, size=38, elapsed=None):
    for index, entry in enumerate(entries[:active + 1]):
        if index == active:
            fill = color(WHITE, progress(elapsed, 0.42)) if elapsed is not None else WHITE
        else:
            fill = MUTED
        formula(draw, (x, y + spacing * index), entry, size, fill)


def bell(draw, box, low=-4, high=4, shade=None, fill=GOLD, sigma=1, alpha=1.0):
    if alpha <= 0.01:
        return
    x0, y0, x1, y1 = box
    def xy(z):
        return (x0 + (z - low) * (x1 - x0) / (high - low),
                y1 - (y1 - y0) * math.exp(-0.5 * (z / sigma) ** 2))
    zs = np.linspace(low, high, 141)
    pts = [xy(z) for z in zs]

    def _paint(d, m, s):
        if shade is not None:
            left, right = shade
            area = [m(*xy(z)) for z in np.linspace(left, right, 81)]
            d.polygon([(area[0][0], m(0, y1)[1]), *area, (area[-1][0], m(0, y1)[1])],
                      fill=(*fill, round(70 * alpha)))
        d.line([m(px, py) for px, py in pts], fill=(*fill, round(255 * alpha)), width=3 * s, joint="curve")

    aa_overlay(draw, (x0 - 6, y0 - 8, x1 + 6, y1 + 6), _paint)


def score(draw, step, elapsed):
    if step == 0 and elapsed >= 3.0:
        draw_score(draw, 1, elapsed - 3.0)
    else:
        draw_score(draw, step, elapsed)
        if step == 1:
            a = progress(elapsed, 0.55)
            label(draw, (640, 514), "净差 6 题，就能让排名交换", 28, color(MUTED, a), anchor="mm")


def coins(draw, step, elapsed):
    if step == 0:
        heading(draw, "每轮只记一个正面比例")
        label(draw, (88, 191), "单轮示例 · 每轮抛 10 次", 22, MUTED)
        label(draw, (1077, 216), "每轮抛", 22, MUTED, anchor="mt")
        label(draw, (1077, 260), "10", 66, BLUE, "math_bold", "mt")
        label(draw, (1077, 343), "次公平硬币", 21, MUTED, anchor="mt")
        box = (112, 244, 914, 517)
        x0, y0, x1, y1 = box
        draw.line(((x0 + x1) / 2, y0, (x0 + x1) / 2, y1), fill=(97, 78, 58), width=1)
        draw_axis(draw, box, ((0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")))
        for idx in range(10):
            opacity = progress(elapsed - idx * 0.13)
            cx, cy = (1009 + (idx % 5) * 34, 406 + (idx // 5) * 36)
            fill = GOLD if idx < 6 else BLUE
            draw.ellipse((cx - 12, cy - 12, cx + 12, cy + 12),
                         outline=color(fill, opacity), width=2)
            if idx < 6:
                draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=color(fill, opacity))
        label(draw, (1077, 476), "单轮示例：6/10", 19, MUTED, anchor="mt")
        dot_a = progress(elapsed - 1.5, 0.6)
        if dot_a > 0:
            px = x0 + (x1 - x0) * 0.60
            py = ck.lerp(420, y1 - 8, dot_a)
            draw.line((px, 462, px, y1), fill=color(GOLD, dot_a * 0.6), width=2)
            draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=color(GOLD, dot_a))
            label(draw, (px, 452), "60%", 23, color(GOLD, dot_a), "math_bold", "mb")
        return
    draw_coins(draw, (0, 0, 1, 2, 2)[step], elapsed if step != 4 else elapsed + 1.1)
    if step == 4:
        a = progress(elapsed, 0.55)
        mx = (112 + 914) / 2
        draw.line((mx - 44, 240, mx + 44, 240), fill=color(CORAL, a), width=2)
        draw.line((mx - 44, 232, mx - 44, 248), fill=color(CORAL, a), width=2)
        draw.line((mx + 44, 232, mx + 44, 248), fill=color(CORAL, a), width=2)
        label(draw, (mx, 224), "这团点有多宽？", 21, color(CORAL, a), anchor="mb")


def variance(draw, step, elapsed):
    draw_variance(draw, (0, 0, 2, 2, 3, 4, 6)[step], elapsed + (0.7 if step == 3 else 0))
    if step == 0:
        formula(draw, (534, 355), r"\mu=\frac{0+1}{2}=\frac12", 36)
        formula(draw, (534, 450), r"\sigma^2=\frac12(0-\frac12)^2+\frac12(1-\frac12)^2=\frac14", 35)
    if step == 3:
        label(draw, (535, 464), "红色格子：每次误差各自的平方", 23, CORAL)


@lru_cache(maxsize=1)
def skew_data():
    rng = np.random.default_rng(863)
    return rng.exponential(size=12000), rng.gamma(30, 1/30, size=12000)


def zoom(draw, step, elapsed):
    if step in (0, 1, 3):
        draw_zoom(draw, 2 if step == 3 else step, elapsed)
        return
    if step == 2:
        heading(draw, "换刻度以后，均值变成什么？")
        formula(draw, (96, 285), r"Z_n=\frac{\bar X_n-\mu}{\sigma/\sqrt{n}}", 52)
        formula(draw, (396, 276), r"=\frac{\sqrt{n}}{n}\sum_{j=1}^{n}\frac{X_j-\mu}{\sigma}", 52)
        if elapsed >= 1.5:
            a = progress(elapsed - 1.5, 0.45)
            formula(draw, (818, 297), r"=\frac{1}{\sqrt{n}}\sum_{j=1}^{n}Y_j", 52, color(GOLD, a))
        draw.line((95, 396, 1120, 396), fill=FAINT)
        formula(draw, (108, 470), r"Y_j=\frac{X_j-\mu}{\sigma}", 45)
        formula(draw, (478, 470), r"\mathbb E[Y_j]=0", 43, GOLD)
        formula(draw, (817, 470), r"\mathbb E[Y_j^2]=1", 43, CORAL)
        return
    heading(draw, "换一种数据，钟形还在吗？")
    raw, mean = skew_data()
    left, right = (88, 276, 512, 522), (602, 276, 1026, 522)
    raw_density, _ = np.histogram(raw, np.linspace(0, 6, 29), density=True)
    mean_density, _ = np.histogram((mean - 1) * math.sqrt(30), np.linspace(-4, 4, 27), density=True)
    label(draw, (88, 222), "单次观测 · 右偏", 25, BLUE)
    label(draw, (602, 222), "30 次观测的标准化均值", 25, BLUE)
    draw_histogram(draw, left, raw_density, 1.02, progress(elapsed, 0.75), center_line=False)
    draw_histogram(draw, right, mean_density, 0.46, progress(elapsed - 0.55, 1.2))
    bell(draw, (602, 310, 1026, 522), shade=None, fill=GOLD, alpha=progress(elapsed - 1))
    draw_axis(draw, left, ((0, "0"), (1/3, "2"), (2/3, "4"), (1, "6")))
    draw_axis(draw, right, ((0, "−4"), (0.5, "0"), (1, "4")))


def function(draw, step, elapsed):
    if step <= 2:
        draw_function(draw, min(step, 1), elapsed + (2.0 if step == 2 else 0))
        return
    heading(draw, "独立性让求和变成连乘")
    formula(draw, (94, 224), r"Z_n=\frac{Y_1+\cdots+Y_n}{\sqrt{n}}", 36)
    entries = [
        r"\phi_{Z_n}(t)=\mathbb E[e^{i(t/\sqrt{n})(Y_1+\cdots+Y_n)}]",
        r"=\mathbb E[\prod_{j=1}^{n} e^{i(t/\sqrt{n})Y_j}]",
        r"=\prod_{j=1}^{n}\mathbb E[e^{i(t/\sqrt{n})Y_j}]",
        r"=[\phi_Y(t/\sqrt{n})]^n",
    ]
    count = 1 if step == 3 else (2 if step == 4 and elapsed < 2.8 else 3)
    equations(draw, entries, count, x=94, y=318, spacing=68, size=34, elapsed=elapsed)
    labels = ("指数法则", "独立性", "同分布")
    for i in range(count):
        label(draw, (912, 386 + i * 68), labels[i], 22, GOLD if i == count - 1 else MUTED)
    label(draw, (97, 594), "条件：观测独立同分布，方差有限且大于零", 19, MUTED)


def taylor(draw, step, elapsed):
    heading(draw, "看特征函数在零点附近怎样变化")
    if step <= 3:
        box = (114, 270, 520, 516)
        draw_axis(draw, box, ((0, "−1.5"), (0.5, "0"), (1, "1.5")))
        draw.line((317, 255, 317, 516), fill=FAINT)
        points = [(114 + i * 406 / 140, 516 - 209 * math.cos(-1.5 + 3 * i / 140))
                  for i in range(141)]
        def _paint_cos(d, m, s):
            d.line([m(px, py) for px, py in points], fill=(*BLUE, 255), width=3 * s, joint="curve")
            cx, cy = m(317, 307)
            r = 6 * s
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*GOLD, 255))
        aa_overlay(draw, (108, 264, 526, 522), _paint_cos)
        label(draw, (114, 216), "公平硬币特征函数示意 · cos u", 20, MUTED)
        entries = [
            r"\phi_Y(u)=\mathbb E[e^{iuY}]",
            r"\phi_Y(0)=\mathbb E[1]=1",
            r"\phi_Y'(0)=i\,\mathbb E[Y]=0",
            r"\phi_Y''(0)=i^2\mathbb E[Y^2]=-1",
        ]
        equations(draw, entries, step, x=610, y=272, spacing=76, size=39, elapsed=elapsed)
        return
    if step <= 5:
        label(draw, (92, 200), "弦长不超过弧长", 25, BLUE)
        formula(draw, (94, 268), r"|e^{iv}-1|\le |v|", 50, GOLD)
        formula(draw, (94, 380), r"\left|\frac{e^{i(u+h)Y}-e^{iuY}}{h}\right|\le |Y|", 43)
        if step == 5:
            a = progress(elapsed, 0.45)
            formula(draw, (94, 514),
                    r"\left|\frac{iYe^{i(u+h)Y}-iYe^{iuY}}{h}\right|\le Y^2", 41, color(WHITE, a))
            label(draw, (810, 333), "两条上界均可积", 26, color(BLUE, a))
            label(draw, (810, 391), "支配收敛允许交换", 22, color(MUTED, a))
            label(draw, (810, 428), "差商的极限与期望", 22, color(MUTED, a))
        return
    label(draw, (93, 214), "泰勒公式 · 到二阶为止", 24, BLUE)
    formula(draw, (95, 323),
            r"\phi_Y(u)=\phi_Y(0)+\phi_Y'(0)u+\frac{1}{2}\phi_Y''(0)u^2+r(u)", 46)
    formula(draw, (95, 436), r"=1-\frac{u^2}{2}+r(u)", 58, GOLD)
    formula(draw, (661, 436), r"\frac{r(u)}{u^2}\to0", 49)
    label(draw, (658, 503), "余项比 u² 的量级更小", 21, MUTED)


def limit(draw, step, elapsed):
    heading(draw, "n 次方怎样变成指数？")
    if step <= 2:
        entries = [
            r"\phi_{Z_n}(t)=\left[1-\frac{t^2}{2n}+r(t/\sqrt{n})\right]^n",
            r"a_n=-\frac{t^2}{2n}+r(t/\sqrt{n}),\quad (1+a_n)^n=e^{\,n\log(1+a_n)}",
            r"n r(t/\sqrt{n})=t^2\frac{r(t/\sqrt{n})}{(t/\sqrt{n})^2}\to0",
        ]
        equations(draw, entries, step, x=95, y=266, spacing=110, size=44, elapsed=elapsed)
        if step == 2:
            label(draw, (780, 539), "固定 t；t = 0 时直接成立", 21, MUTED)
        return
    entries = [
        r"\log(1+a_n)=a_n+O(|a_n|^2)",
        r"n a_n\to-\frac{t^2}{2},\quad n|a_n|^2=\frac{|na_n|^2}{n}\to0",
        r"n\log(1+a_n)\to-\frac{t^2}{2}",
        r"\phi_{Z_n}(t)\to e^{-t^2/2}",
    ]
    visible = 1 if step == 3 and elapsed > 3 else (0 if step == 3 else (2 if step == 4 and elapsed < 3 else 3))
    equations(draw, entries, visible, x=98, y=254, spacing=95, size=44)
    if visible >= 2:
        label(draw, (740, 434), "主项保留，两个余项都趋于零", 21, GOLD)
    if step == 5:
        label(draw, (740, 498), "下一步：确认这个极限对应的分布", 20, MUTED)


def gaussian(draw, step, elapsed):
    heading(draw, "为什么这个指数对应钟形？")
    if step <= 2:
        box = (104, 300, 572, 518)
        bell(draw, box, shade=(-4, 4) if step >= 1 else None)
        draw_axis(draw, box, ((0, "−4"), (0.5, "0"), (1, "+4")))
        formula(draw, (632, 260), r"g(x)=\frac{1}{\sqrt{2\pi}}e^{-x^2/2}", 44)
        formula(draw, (632, 369), r"\psi(t)=\int e^{itx}g(x)\,dx", 43)
        if step >= 1:
            formula(draw, (632, 462), r"\psi(0)=\int g(x)\,dx=1", 43, GOLD)
        if step == 2:
            formula(draw, (632, 543), r"\psi'(t)=\int ix\,e^{itx}g(x)\,dx", 38)
        label(draw, (104, 228), "标准正态密度", 24, GOLD)
        label(draw, (104, 570), "积分覆盖整条实数轴", 20, MUTED)
        return
    if step <= 4:
        equations(draw, [
            r"g'(x)=-xg(x)",
            r"\psi'(t)=\int ix\,e^{itx}g(x)\,dx=-i\int e^{itx}g'(x)\,dx",
            r"=-i[e^{itx}g(x)]_{-\infty}^{+\infty}+i(it)\int e^{itx}g(x)\,dx",
            r"=-t\,\psi(t)",
        ], 1 if step == 3 else (2 if elapsed < 3.9 else 3),
            x=99, y=246, spacing=98, size=43)
        if step == 4:
            label(draw, (825, 456), "两端的密度趋于 0", 24, GOLD)
        return
    if step <= 6:
        equations(draw, [
            r"\psi'(t)+t\psi(t)=0",
            r"\frac{d}{dt}[e^{t^2/2}\psi(t)]=e^{t^2/2}(\psi'(t)+t\psi(t))=0",
            r"e^{t^2/2}\psi(t)=\psi(0)=1",
            r"\psi(t)=e^{-t^2/2}",
        ], 2 if step == 5 else 3, x=97, y=248, spacing=95, size=45, elapsed=elapsed)
        return
    box = (100, 269, 616, 528)
    bell(draw, box, shade=(-1.25, 1.4) if step == 8 else None)
    draw_axis(draw, box, ((0.344, "a"), (0.5, "0"), (0.675, "b")))
    formula(draw, (664, 286), r"\phi_{Z_n}(t)\to\psi(t)", 48)
    label(draw, (667, 344), "莱维连续性定理", 24, BLUE)
    formula(draw, (664, 418), r"Z_n\to N(0,1)", 51, GOLD)
    label(draw, (669, 466), "依分布收敛", 21, MUTED)
    if step == 8:
        a = progress(elapsed, 0.5)
        formula(draw, (664, 536), r"P(a\le Z_n\le b)\to\int_a^b g(x)\,dx", 33, color(WHITE, a))


def pairing(draw, step, elapsed):
    heading(draw, "先把同一道题配起来")
    x, y, w, h = 126, 278, 174, 85
    label(draw, (88, 192), "1,000 道题 · 同一批 · 示意数据", 23, MUTED)
    label(draw, (x + w / 2, y - 40), "B 答对", 23, BLUE, anchor="mm")
    label(draw, (x + 1.5 * w, y - 40), "B 答错", 23, BLUE, anchor="mm")
    label(draw, (x - 19, y + h / 2), "A 对", 20, MUTED, anchor="rm")
    label(draw, (x - 19, y + 1.5 * h), "A 错", 20, MUTED, anchor="rm")
    for index, (number, difference) in enumerate(((750, 0), (50, -1), (56, 1), (144, 0))):
        row, col = divmod(index, 2)
        bx, by = x + col * w, y + row * h
        highlighted = step >= 1 and difference != 0
        tone = BLUE if difference == 1 else CORAL if difference else MUTED
        draw.rectangle((bx, by, bx + w - 5, by + h - 5), fill=color(tone, 0.13 if highlighted else 0.06),
                       outline=color(tone, 0.45 if highlighted else 0.24))
        label(draw, (bx + 23, by + 18), str(number), 33, tone if highlighted else WHITE, "math_bold")
        d_lbl = "D = +1" if difference > 0 else ("D = −1" if difference < 0 else "D = 0")
        label(draw, (bx + w - 17, by + h - 18), d_lbl, 18, MUTED, "math", "rb")
    label(draw, (x, 484), "作答结果不同的两格决定分差", 19, MUTED)
    draw.line((504, 228, 504, 573), fill=FAINT)
    formula(draw, (546, 250), r"D_j=B_j-A_j", 43)
    if step >= 1:
        formula(draw, (546, 325), r"\sum D_j=56-50=6,\quad \sum D_j^2=56+50=106", 32)
    if step == 2:
        formula(draw, (546, 433), r"\bar D=\frac6{1000}=0.006", 47, GOLD)
    if step >= 3:
        formula(draw, (546, 413), r"s_D^2=\frac{\sum D_j^2-n\bar D^2}{n-1}", 40)
    if step == 4:
        formula(draw, (546, 519), r"n\sigma_D^2-n\,Var(\bar D)=(n-1)\sigma_D^2", 34, GOLD)
    if step >= 5:
        a = progress(elapsed, 0.45)
        formula(draw, (546, 529), r"\frac{s_D}{\sqrt{1000}}=\sqrt{\frac{106-1000(0.006)^2}{999\cdot1000}}\approx0.01030", 29, color(GOLD, a))


def slutsky(draw, step, elapsed):
    heading(draw, "为什么能换成样本标准差？")
    if step == 0:
        a = progress(elapsed, 0.45)
        label(draw, (97, 212), "中心极限定理需要总体标准差", 24, MUTED)
        formula(draw, (97, 326), r"\frac{\bar D-\delta}{\sigma_D/\sqrt{n}}\to N(0,1)", 54, color(WHITE, a))
        label(draw, (99, 444), "总体标准差未知 — 手里只有这一批题", 24, color(CORAL, a))
        label(draw, (99, 492), "能否用样本标准差替换它？", 23, color(BLUE, progress(elapsed - 1.2, 0.5)))
        return
    if step <= 3:
        formula(draw, (97, 242), r"s_D^2=\frac{n}{n-1}\left(\frac1n\sum D_j^2-\bar D^2\right)", 52)
        if step >= 2:
            label(draw, (99, 348), "大数定律分别作用在两列", 24, BLUE)
            formula(draw, (102, 432), r"\frac1n\sum D_j^2\to\mathbb E[D_j^2]", 46)
            formula(draw, (680, 432), r"\bar D\to\delta", 48, GOLD)
        if step == 3:
            a = progress(elapsed, 0.45)
            formula(draw, (103, 558), r"s_D^2\to\mathbb E[D_j^2]-\delta^2=\sigma_D^2", 42, color(WHITE, a))
        return
    label(draw, (96, 227), "同一个抽样误差，两种标准差", 24, MUTED)
    formula(draw, (99, 346),
            r"\frac{\bar D-\delta}{s_D/\sqrt n}=\frac{\bar D-\delta}{\sigma_D/\sqrt n}\cdot\frac{\sigma_D}{s_D}", 56)
    draw.line((372, 424, 372, 442), fill=BLUE, width=2)
    label(draw, (372, 450), "中心极限定理", 22, BLUE, anchor="mt")
    draw.line((518, 424, 518, 442), fill=GOLD, width=2)
    label(draw, (538, 450), "倍率趋近 1", 22, GOLD, anchor="mt")
    if step == 5:
        a = progress(elapsed, 0.45)
        formula(draw, (100, 547), r"T_n\to N(0,1)", 53, color(GOLD, a))
        label(draw, (463, 534), "斯卢茨基定理 · 依分布收敛", 24, color(MUTED, a))


def interval(draw, step, elapsed):
    heading(draw, "从钟形面积反解置信区间")
    if step <= 2:
        box = (106, 286, 594, 502)
        bell(draw, box, shade=(-1.96, 1.96))
        draw_axis(draw, box, ((0.255, "−1.96"), (0.5, "0"), (0.745, "+1.96")))
        label(draw, (351, 420), "95%", 31, GOLD, "math_bold", "mm")
        label(draw, (183, 464), "2.5%", 21, BLUE, "math", "mm")
        label(draw, (519, 464), "2.5%", 21, BLUE, "math", "mm")
        label(draw, (109, 211), "标准正态的中央面积", 23, MUTED)
        equations(draw, [
            r"\Phi(1.96)\approx0.975",
            r"-1.96\le\frac{\bar D-\delta}{s_D/\sqrt n}\le1.96",
            r"\bar D-1.96\,\frac{s_D}{\sqrt n}\le\delta\le\bar D+1.96\,\frac{s_D}{\sqrt n}",
        ], step, x=638, y=278, spacing=127, size=32, elapsed=elapsed)
        return
    x0, x1, y = 120, 1020, 526
    middle = (x0 + x1) / 2
    def px(value):
        return middle + value * (x1 - x0) / 8
    if step == 5:
        for i, (left, right) in enumerate(((-2.5, 0.78), (-1.7, 1.4), (0.2, 2.8), (-2.15, 0.75), (-1.25, 1.75), (-0.55, 2.1))):
            yy = 252 + 41 * i
            tone = CORAL if left > 0 else BLUE
            if elapsed > i * 0.65:
                draw.line((px(left), yy, px(right), yy), fill=tone, width=3)
                draw.ellipse((px((left + right) / 2) - 4, yy - 4,
                              px((left + right) / 2) + 4, yy + 4), fill=tone)
        label(draw, (106, 191), "反复抽样的覆盖示意 · 金线表示固定真值", 23, MUTED)
        draw.line((middle, 221, middle, y), fill=GOLD, width=2)
    else:
        formula(draw, (101, 244), r"0.006\pm1.96(0.010299)\approx[-0.0142,\,0.0262]", 44)
        label(draw, (105, 325), "把比例换回百分点", 22, MUTED)
        a = progress(elapsed, 1.15) if step == 3 else 1
        left, right = px(ck.lerp(0.6, -1.42, a)), px(ck.lerp(0.6, 2.62, a))
        draw.line((middle, 390, middle, y), fill=CORAL if step == 4 else FAINT, width=2)
        draw.line((left, 464, right, 464), fill=BLUE, width=4)
        for p, text in ((left, "−1.42"), (right, "+2.62")):
            draw.line((p, 451, p, 477), fill=BLUE, width=3)
            label(draw, (p, 425), text, 24, color(BLUE, a), "math", "mm")
        draw.ellipse((px(0.6) - 6, 458, px(0.6) + 6, 470), fill=GOLD)
    draw_axis(draw, (x0, 394, x1, y),
              ((0, "−4"), (0.25, "−2"), (0.5, "0"), (0.75, "+2"), (1, "+4")))
    label(draw, (1020, 568), "百分点", 19, MUTED, anchor="rt")


def clinic(draw, step, elapsed):
    heading(draw, "把一道题换成一位患者")
    label(draw, (90, 192), "六分钟步行距离 · 回顾性肺康复研究", 23, MUTED)
    label(draw, (1128, 193), "Enfield 等 · 2010", 19, MUTED, anchor="rt")
    if step <= 1:
        mid = progress(elapsed, 1.3) if step == 1 else 0.0
        left_x, right_x, track_y = 260, 880, 412
        # Minimalist 3B1B geometric paired-patient corridor diagram (3x antialiased)
        def _paint_paired(d, m, s):
            # Subtle hospital-corridor distance ruler with meter marks
            d.line((*m(160, track_y), *m(980, track_y)), fill=(*FAINT, 255), width=2 * s)
            for tx in range(200, 961, 80):
                d.line((*m(tx, track_y - 6), *m(tx, track_y + 6)), fill=(*FAINT, 220), width=1 * s)
            # Clean minimalist geometric bust icons (no crude stick figures)
            for cx, tone in ((left_x, BLUE), (right_x, GOLD)):
                hx, hy = m(cx, 326)
                hr = 14 * s
                d.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(*tone, 235))
                # Rounded shoulder arch
                sx0, sy0 = m(cx - 26, 346)
                sx1, sy1 = m(cx + 26, 398)
                d.pieslice((sx0, sy0, sx1, sy1), 180, 360, fill=(*tone, 215))
                # Drop stem to corridor axis
                d.line((*m(cx, 380), *m(cx, track_y)), fill=(*tone, 150), width=2 * s)
                px, py = m(cx, track_y)
                dr = 7 * s
                d.ellipse((px - dr, py - dr, px + dr, py + dr), fill=(*tone, 255))
            # Paired trajectory arc connecting pre -> post for the same patient
            if mid > 0.01:
                x_end = ck.lerp(left_x + 12, right_x - 12, mid)
                d.line((*m(left_x + 12, track_y), *m(x_end, track_y)), fill=(*GOLD, 255), width=4 * s)
                ax, ay = m(x_end, track_y)
                d.polygon([(ax, ay), (ax - 12 * s, ay - 7 * s), (ax - 12 * s, ay + 7 * s)], fill=(*GOLD, 255))
        aa_overlay(draw, (140, 290, 1000, 440), _paint_paired)
        label(draw, (left_x, 266), "康复前 · 6 分钟步行", 23, BLUE, anchor="mm")
        label(draw, (right_x, 266), "康复后 · 6 分钟步行", 23, GOLD, anchor="mm")
        if mid > 0.05:
            label(draw, ((left_x + right_x) / 2, 376), "同一位患者的个人变化量", 23, color(GOLD, mid), anchor="mm")
        label(draw, ((left_x + right_x) / 2, 510), "815 名重度慢阻肺患者", 31, BLUE, "sans_bold", "mm")
        return
    label(draw, (102, 263), "论文报告值", 22, MUTED)
    label(draw, (100, 309), "+86.4 m", 76, GOLD, "math_bold")
    label(draw, (103, 418), "平均变化", 23, MUTED)
    x0, x1, y = 490, 1025, 467
    def meter(value):
        return x0 + (x1 - x0) * (value - 75) / 20
    draw_axis(draw, (x0, 340, x1, y), tuple(((m - 75) / 20, str(m)) for m in (75, 80, 85, 90, 95)))
    draw.line((meter(81.5), 410, meter(91.3), 410), fill=BLUE, width=4)
    for value in (81.5, 91.3):
        x = meter(value)
        draw.line((x, 397, x, 423), fill=BLUE, width=2)
        label(draw, (x, 367), str(value), 25, BLUE, "math", "mm")
    x = meter(86.4)
    draw.ellipse((x - 7, 403, x + 7, 417), fill=GOLD)
    label(draw, (1025, 515), "米", 19, MUTED, anchor="rt")
    if step >= 3:
        label(draw, (102, 522), "线性混合效应模型", 21, BLUE)
    if step == 4:
        a = progress(elapsed, 0.45)
        label(draw, (490, 553), "前后变化的归因还取决于研究设计", 23, color(GOLD, a))


def outro(draw, step, elapsed):
    label(draw, (640, 244), "钟形之外", 81, WHITE, "serif_heavy", "mm")
    label(draw, (640, 322), "把区间放回数字旁边", 35, GOLD, "serif", "mm")
    if step == 1:
        a = progress(elapsed, 0.5)
        label(draw, (640, 397), "DE MOIVRE (1733) · NORRIS, PROBABILITY AND MEASURE",
              19, color(MUTED, a), "math", "mm")
        label(draw, (640, 436), "PEYRARD ET AL. (ACL, 2021) · ENFIELD ET AL. (2010)",
              19, color(MUTED, a), "math", "mm")


TITLES = {
    "history": "从黑罐到钟形", "score": "AI 榜单", "coins": "重复抽样", "variance": "均值的方差",
    "zoom": "标准化", "function": "特征函数", "taylor": "零点附近", "limit": "指数极限",
    "gaussian": "正态分布", "pairing": "逐题配对", "slutsky": "估计标准误",
    "interval": "置信区间", "clinic": "六分钟步行距离", "outro": "结语",
}

DRAWERS = {
    "history": draw_history, "score": score, "coins": coins, "variance": variance, "zoom": zoom,
    "function": function, "taylor": taylor, "limit": limit, "gaussian": gaussian,
    "pairing": pairing, "slutsky": slutsky, "interval": interval, "clinic": clinic, "outro": outro,
}


def episode_background(scene, step, elapsed):
    return historical_background(step, elapsed) if scene == "history" else stage().copy()


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS, episode_background)


def export_with_chapters(video, segments, duration):
    starts = [(cue["scene"], round(cue["start"] * 1000)) for cue in segments if cue["step"] == 0]
    starts[0] = (starts[0][0], 0)
    ends = [ms for _, ms in starts[1:]] + [round(duration * 1000)]
    metadata = WORK / "chapters.ffmeta"
    entries = [
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle={TITLES[scene]}\n"
        for (scene, start), end in zip(starts, ends)
    ]
    metadata.write_text(";FFMETADATA1\n" + "".join(entries), encoding="utf-8")
    out = HERE / "S1E03_中心极限定理_历史故事版.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(metadata),
         "-map", "0:v", "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
         "-c", "copy", "-movflags", "+faststart", str(out)],
        check=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--history-stills", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((WORK / "audio_manifest.json").read_text(encoding="utf-8"))
    duration = manifest["total_duration"]
    segments = manifest["segments"]
    context = {"segments": segments, "starts": [s["start"] for s in segments], "duration": duration}
    if args.history_stills:
        beats = [(cue["id"], cue["start"] + min(5.7, cue["duration"] * 0.77)) for cue in segments
                 if cue["scene"] == "history" or cue["step"] == 0 and cue["scene"] == "score"]
        print(ck.render_previews(render_frame, beats, WORK / "history_stills", context=context, thumb_size=(480, 270)))
        return
    if args.stills:
        representative = (7, 2, 3, 6, 4, 5, 6, 5, 8, 5, 5, 4, 4, 1)
        by_id = {(cue["scene"], cue["step"]): cue for cue in segments}
        beats = [(scene, by_id[(scene, step)]["start"] + min(by_id[(scene, step)]["duration"] * 0.78, max(2.4, by_id[(scene, step)]["duration"] - 0.35)))
                 for scene, step in zip(DRAWERS, representative)]
        print(ck.render_previews(render_frame, beats, WORK / "stills", context=context, thumb_size=(480, 270)))
        return
    video = ck.render_video(
        f"{HERE.name}.render_episode:render_frame", duration,
        WORK / "episode.mp4",
        work_dir=WORK / "video", audio_path=WORK / "soundtrack.m4a", audio_codec="copy",
        context=context, width=WIDTH, height=HEIGHT, fps=24, crf=17, preset="veryfast",
        workers=8, resume=False, search_dirs=[HERE.parents[1], HERE.parent],
    )
    print(export_with_chapters(video, segments, duration))


if __name__ == "__main__":
    main()
