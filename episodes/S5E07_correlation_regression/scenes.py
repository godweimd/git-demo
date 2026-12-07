"""Cinematic 3B1B dark-stage drawings for S5E07 (Correlation & Regression Analysis)."""

import math
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from cinekit.easing import clamp, smoothstep
from cinekit.episode import (
    BLUE, CORAL, FAINT, GOLD, INK, MINT, MUTED, VIOLET, WHITE,
    aa_overlay, color, draw_arrow_hi, draw_axis, draw_dashed_line, formula, label, paste_portrait, progress,
)

from .sim_check import (
    AI_AT_75, AI_POINTS, AI_REG, ALL_54, ARM_SUMMARY, CONTROL_18,
    DIAG_CURVE_E, DIAG_FITTED, DIAG_FUNNEL_E, GALTON_PTS, GALTON_REG,
    HIGH_18, LOW_18, LOW_AT_50, LOW_AT_62, LOW_REG, LOW_REG_YX,
    MLR_ADJ, MLR_INTER, MLR_UNADJ, NONLIN_X, NONLIN_Y,
)

GALTON = Path(__file__).resolve().parent / "assets" / "galton.jpg"

SEMANTIC: Dict[str, Tuple[int, int, int]] = {
    "r": MINT,
    "R": MINT,
    "β": GOLD,
    "x": BLUE,
    "X": BLUE,
    "y": GOLD,
    "Y": GOLD,
    "e": CORAL,
    "ε": CORAL,
    "σ": CORAL,
    "s": CORAL,
    "t": BLUE,
    "μ": BLUE,
    "α": CORAL,
    "ρ": MINT,
}


def math_tx(draw, x: float, y: float, expr: str, size: int = 30, fill=WHITE, anchor: str = "lm"):
    return formula(draw, (x, y), expr, size, fill, anchor=anchor, color_map=SEMANTIC)


def title(draw, text: str, subtitle: str = ""):
    label(draw, (86, 106), text, 42, WHITE, "serif_heavy")
    if subtitle:
        label(draw, (88, 160), subtitle, 20, MUTED, "sans")


def footer(draw, text: str, fill=MUTED):
    label(draw, (88, 592), text, 20, fill, "sans")


def make_mapper(box: Tuple[float, float, float, float], x_lim: Tuple[float, float], y_lim: Tuple[float, float]):
    x0, y0, x1, y1 = box
    xa, xb = x_lim
    ya, yb = y_lim

    def to_px(vx: float, vy: float) -> Tuple[float, float]:
        px = x0 + (vx - xa) / (xb - xa) * (x1 - x0)
        py = y1 - (vy - ya) / (yb - ya) * (y1 - y0)
        return px, py

    return to_px


def draw_scatter_points(
    draw,
    box: Tuple[float, float, float, float],
    pts: Sequence[Tuple[float, float]],
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    fill=GOLD,
    radius: float = 5.5,
    reveal: float = 1.0,
    highlight_first: int = 0,
    point_colors=None,
) -> None:
    to_px = make_mapper(box, x_lim, y_lim)
    n = len(pts)
    n_show = int(round(clamp(reveal, 0.0, 1.0) * n))

    def _paint(d, m, s):
        for i in range(n_show):
            vx, vy = pts[i]
            px, py = m(*to_px(vx, vy))
            c = point_colors[i] if point_colors is not None else fill
            r = radius * s
            d.ellipse((px - r, py - r, px + r, py + r), fill=(*c, 228))
            if i < highlight_first:
                rr = (radius + 3.2) * s
                d.ellipse((px - rr, py - rr, px + rr, py + rr), outline=(*WHITE, 235), width=max(2, int(2.2 * s)))

    aa_overlay(draw, (box[0] - 16, box[1] - 16, box[2] + 16, box[3] + 16), _paint)


def draw_reg_line(
    draw,
    box: Tuple[float, float, float, float],
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    b0: float,
    b1: float,
    x_span: Tuple[float, float],
    line_color=GOLD,
    width: int = 3,
    reveal: float = 1.0,
    dashed: bool = False,
) -> None:
    to_px = make_mapper(box, x_lim, y_lim)
    xs0, xs1 = x_span
    xs_end = xs0 + (xs1 - xs0) * clamp(reveal, 0.0, 1.0)
    if xs_end <= xs0 + 1e-6:
        return
    p0 = to_px(xs0, b0 + b1 * xs0)
    p1 = to_px(xs_end, b0 + b1 * xs_end)

    def _paint(d, m, s):
        q0, q1 = m(*p0), m(*p1)
        if dashed:
            draw_dashed_line(d, q0, q1, (*line_color, 210), width=width * s, dash=10 * s, gap=7 * s)
        else:
            d.line((*q0, *q1), fill=(*line_color, 240), width=width * s)

    aa_overlay(draw, (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8), _paint)


def draw_band(
    draw,
    box: Tuple[float, float, float, float],
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    reg: Dict,
    x_span: Tuple[float, float],
    kind: str,
    fill_col: Tuple[int, int, int],
    fill_alpha: int = 52,
    edge_alpha: int = 215,
    reveal: float = 1.0,
) -> None:
    """Draw smooth 95% CI or PI ribbon over x_span."""
    if reveal <= 0.02:
        return
    to_px = make_mapper(box, x_lim, y_lim)
    xs = np.linspace(x_span[0], x_span[0] + (x_span[1] - x_span[0]) * clamp(reveal, 0.0, 1.0), 64)
    upper = []
    lower = []
    for xv in xs:
        iv = reg["intervals_at"](float(xv))
        lo, hi = iv["ci"] if kind == "ci" else iv["pi"]
        upper.append(to_px(float(xv), clamp(hi, y_lim[0], y_lim[1])))
        lower.append(to_px(float(xv), clamp(lo, y_lim[0], y_lim[1])))

    def _paint(d, m, s):
        up_s = [m(px, py) for px, py in upper]
        lo_s = [m(px, py) for px, py in lower]
        poly = up_s + list(reversed(lo_s))
        if len(poly) >= 6:
            d.polygon(poly, fill=(*fill_col, int(fill_alpha * clamp(reveal, 0.0, 1.0))))
        if len(up_s) >= 2:
            d.line(up_s, fill=(*fill_col, int(edge_alpha * clamp(reveal, 0.0, 1.0))), width=2 * s)
            d.line(lo_s, fill=(*fill_col, int(edge_alpha * clamp(reveal, 0.0, 1.0))), width=2 * s)

    aa_overlay(draw, (box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6), _paint)


def draw_t_curve(
    draw,
    box: Tuple[float, float, float, float],
    df: int,
    t_crit: float,
    t_obs: float = None,
    reveal: float = 1.0,
) -> None:
    x0, y0, x1, y1 = box
    x_lim = (-4.2, 4.2)
    log_c = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)

    def pdf(u: float) -> float:
        return math.exp(log_c - 0.5 * (df + 1.0) * math.log1p((u * u) / df))

    peak = pdf(0.0)
    to_px = make_mapper(box, x_lim, (0.0, peak * 1.18))
    xs = np.linspace(x_lim[0], x_lim[1], 160)

    def _paint(d, m, s):
        # Central 95% fill
        mid_xs = xs[(xs >= -t_crit) & (xs <= t_crit)]
        if len(mid_xs) >= 2:
            poly = [m(*to_px(float(mid_xs[0]), 0.0))] + [m(*to_px(float(u), pdf(float(u)))) for u in mid_xs] + [m(*to_px(float(mid_xs[-1]), 0.0))]
            d.polygon(poly, fill=(*BLUE, int(52 * reveal)))
        # Left & right 2.5% tail fills
        for side in (xs[xs <= -t_crit], xs[xs >= t_crit]):
            if len(side) >= 2:
                poly = [m(*to_px(float(side[0]), 0.0))] + [m(*to_px(float(u), pdf(float(u)))) for u in side] + [m(*to_px(float(side[-1]), 0.0))]
                d.polygon(poly, fill=(*CORAL, int(115 * reveal)))
        # Curve outline
        pts = [m(*to_px(float(u), pdf(float(u)))) for u in xs]
        d.line(pts, fill=(*WHITE, 238), width=3 * s)
        # Critical vertical lines
        for tc in (-t_crit, t_crit):
            p_bot = m(*to_px(tc, 0.0))
            p_top = m(*to_px(tc, pdf(tc)))
            draw_dashed_line(d, p_bot, p_top, (*CORAL, 220), width=2 * s, dash=6 * s, gap=5 * s)

    aa_overlay(draw, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), _paint)
    draw_axis(
        draw,
        box,
        x_ticks=[
            ((-3.0 - x_lim[0]) / (x_lim[1] - x_lim[0]), "−3"),
            ((-t_crit - x_lim[0]) / (x_lim[1] - x_lim[0]), f"−{t_crit:.2f}"),
            ((0.0 - x_lim[0]) / (x_lim[1] - x_lim[0]), "0"),
            ((t_crit - x_lim[0]) / (x_lim[1] - x_lim[0]), f"+{t_crit:.2f}"),
            ((3.0 - x_lim[0]) / (x_lim[1] - x_lim[0]), "+3"),
        ],
        show_y=False,
    )
    label(draw, to_px(0.0, peak * 0.45), "95%", 26, BLUE, "math_bold", "mm")
    label(draw, to_px(-3.25, peak * 0.16), "2.5%", 16, CORAL, "math_bold", "mm")
    label(draw, to_px(3.25, peak * 0.16), "2.5%", 16, CORAL, "math_bold", "mm")
    if t_obs is not None:
        # Show right-pointing arrow off-scale since t_obs = 10.402 >> 4.2
        py_mid = (y0 + y1) * 0.5 - 6
        draw_arrow_hi(draw, (x1 - 72, py_mid), (x1 - 4, py_mid), MINT, width=3, head_len=12)
        label(draw, (x1 - 6, py_mid - 36), f"观测 t = {t_obs:.3f}", 19, MINT, "sans_bold", "rm")
        label(draw, (x1 - 6, py_mid - 14), "远超临界值", 16, MUTED, "sans", "rm")


def draw_interval_bar(
    draw,
    x_left: float,
    x_right: float,
    y: float,
    v_lim: Tuple[float, float],
    lo: float,
    est: float,
    hi: float,
    bar_col: Tuple[int, int, int],
    height: int = 12,
    reveal: float = 1.0,
) -> None:
    va, vb = v_lim

    def vx(v: float) -> float:
        return x_left + (v - va) / (vb - va) * (x_right - x_left)

    cx = vx(est)
    lx = cx - (cx - vx(lo)) * clamp(reveal, 0.0, 1.0)
    rx = cx + (vx(hi) - cx) * clamp(reveal, 0.0, 1.0)
    draw.line((lx, y, rx, y), fill=bar_col, width=4)
    draw.line((lx, y - height, lx, y + height), fill=bar_col, width=3)
    draw.line((rx, y - height, rx, y + height), fill=bar_col, width=3)
    draw.ellipse((cx - 6, y - 6, cx + 6, y + 6), fill=WHITE, outline=bar_col, width=2)


# ---------------------------------------------------------------------------
# Scene 1: hook (5 steps: 0..4)
# ---------------------------------------------------------------------------

def hook(draw, step, elapsed, t):
    if step == 4:
        q0 = progress(elapsed, 0.65)
        q1 = progress(elapsed - 0.28, 0.65)
        q2 = progress(elapsed - 0.52, 0.70)
        label(draw, (90, 146), "相关有多强，", 66, color(WHITE, q0), "serif_heavy")
        label(draw, (90, 238), "回归线又能预测多准？", 58, color(GOLD, q1), "serif_heavy")
        label(draw, (92, 336), "相关分析与回归分析  /  从样本到结论 · 第七集", 22, MUTED, "sans")

        if q2 > 0.04:
            # Left motif: 4-quadrant scatter + r
            mb1 = (94, 412, 434, 548)
            draw.line((94, 480, 434, 480), fill=color(FAINT, q2), width=1)
            draw.line((264, 412, 264, 548), fill=color(FAINT, q2), width=1)
            draw_scatter_points(draw, mb1, list(zip(LOW_REG["x"], LOW_REG["y"])), (36, 68), (38, 68), fill=MINT, radius=4.2, reveal=q2)
            label(draw, (94, 562), "§11.1 皮尔逊相关  r = 0.933", 19, color(MINT, q2), "sans")

            # Right motif: Regression line + CI/PI bands
            mb2 = (520, 412, 920, 548)
            draw_band(draw, mb2, (36, 68), (36, 72), LOW_REG, (38.5, 65.0), "pi", CORAL, fill_alpha=38, edge_alpha=155, reveal=q2)
            draw_band(draw, mb2, (36, 68), (36, 72), LOW_REG, (38.5, 65.0), "ci", BLUE, fill_alpha=68, edge_alpha=210, reveal=q2)
            draw_reg_line(draw, mb2, (36, 68), (36, 72), LOW_REG["b0"], LOW_REG["b1"], (38.5, 65.0), GOLD, width=3, reveal=q2)
            label(draw, (520, 562), "§11.2 回归斜率与均值 / 个体双区间", 19, color(GOLD, q2), "sans")
        return

    if step in (0, 1):
        title(draw, "1886 · 高尔顿的亲子身高散点图", "205 对中亲父母 × 928 名成年子女（教学复现示意云）")
        box = (112, 224, 622, 508)
        x_lim = (62.4, 74.2)
        y_lim = (61.2, 74.6)
        draw_axis(
            draw,
            box,
            x_ticks=[((v - x_lim[0]) / (x_lim[1] - x_lim[0]), lbl) for v, lbl in ((65.0, "65"), (68.3, "68.3"), (72.0, "72"))],
            y_ticks=[((v - y_lim[0]) / (y_lim[1] - y_lim[0]), lbl) for v, lbl in ((65.0, "65"), (68.3, "68.3"), (72.0, "72"))],
            x_label="中亲身高 (英寸)",
            y_label="子女身高 (英寸)",
        )
        q = progress(elapsed, 0.9)
        in_pts = [(mx, cy) for mx, cy in GALTON_PTS if x_lim[0] + 0.35 <= mx <= x_lim[1] - 0.3 and y_lim[0] + 0.8 <= cy <= y_lim[1] - 0.35]
        draw_scatter_points(draw, box, in_pts, x_lim, y_lim, fill=BLUE, radius=3.5, reveal=q if step == 0 else 1.0)
        # 45-degree y = x dashed line
        draw_reg_line(draw, box, x_lim, y_lim, 0.0, 1.0, (63.4, 73.2), MUTED, width=2, reveal=1.0, dashed=True)
        # Galton regression line (slope ~ 2/3)
        reg_rev = q if step == 1 else smoothstep(0.4, 1.0, q)
        draw_reg_line(draw, box, x_lim, y_lim, GALTON_REG["b0"], GALTON_REG["b1"], (63.4, 73.4), GOLD, width=3, reveal=reg_rev)
        to_px = make_mapper(box, x_lim, y_lim)
        label(draw, to_px(69.2, 73.7), "45° 等高线", 16, MUTED, "sans", "rm")
        if reg_rev > 0.4:
            label(draw, to_px(73.8, 67.6), "回归线 (斜率 ≈ 2/3)", 17, GOLD, "sans_bold", "rm")

        # Archival portrait of Galton on right
        paste_portrait(draw, GALTON, 916, 304, width=184, height=218, ring_color=GOLD)
        label(draw, (916, 434), "弗朗西斯·高尔顿 (1822–1911)", 22, WHITE, "sans_bold", "mm")
        label(draw, (916, 464), "Francis Galton · 1886 年《向平庸回归》", 17, MUTED, "sans", "mm")
        if step == 1:
            q1 = progress(elapsed, 0.7)
            label(draw, (690, 514), "极高父母的子女均值略低，极矮则略高", 21, color(GOLD, q1), "sans_bold")
            footer(draw, "「回归」最初描述的正是斜率小于 1 的统计拉回现象")
        else:
            footer(draw, "高尔顿用一张散点图，把“相关”与“回归”同时带进统计学")
        return

    # step 2 or 3: transition to 54-person trial Low-dose arm (n=18)
    title(draw, "回到 54 人虚构临床试验 · 低剂量组", "3 中心合计 18 位参与者（高亮：前几集熟悉的中心 1 六人）")
    box = (112, 224, 650, 508)
    x_lim, y_lim = (36.0, 68.0), (38.0, 68.0)
    draw_axis(
        draw,
        box,
        x_ticks=[((v - 36) / 32, str(v)) for v in (40, 48, 56, 64)],
        y_ticks=[((v - 38) / 30, str(v)) for v in (42, 50, 58, 66)],
        x_label="基线指标 X",
        y_label="随访指标 Y",
    )
    q = progress(elapsed, 0.85)
    pts_low = [(r[3], r[4]) for r in LOW_18]
    draw_scatter_points(draw, box, pts_low, x_lim, y_lim, fill=GOLD, radius=6.0, reveal=q if step == 2 else 1.0, highlight_first=6)
    label(draw, (132, 232), "白环标记：中心 1 六人 (C1-L01 ~ C1-L06)", 17, WHITE, "sans")

    # Right column
    if step == 2:
        label(draw, (704, 234), "低剂量组完整 18 人", 26, GOLD, "sans_bold")
        label(draw, (704, 276), "横轴 X：入组基线（39 ~ 64）", 21, BLUE, "sans")
        label(draw, (704, 314), "纵轴 Y：随访测量（42 ~ 64）", 21, GOLD, "sans")
        label(draw, (704, 366), "基线越高，随访往往也越高", 22, WHITE, "sans_bold")
        label(draw, (704, 404), "但同一基线附近，个体仍有明显起伏", 20, MUTED, "sans")
    else:
        q3 = progress(elapsed, 0.7)
        label(draw, (704, 232), "一张散点图，两个不同的问题", 25, WHITE, "sans_bold")
        draw.line((704, 276, 1152, 276), fill=FAINT, width=1)
        label(draw, (704, 302), "问题 1 · 相关分析 (§11.1)", 22, color(MINT, q3), "sans_bold")
        label(draw, (704, 336), "两列数字贴得多紧？有无量纲尺子？", 20, color(WHITE, q3), "sans")
        q3b = progress(elapsed - 0.35, 0.7)
        label(draw, (704, 402), "问题 2 · 回归预测 (§11.2)", 22, color(GOLD, q3b), "sans_bold")
        label(draw, (704, 436), "画好直线后，均值与个体各能预测多准？", 20, color(WHITE, q3b), "sans")
    footer(draw, "同一张试验表，从均值比较走进连续变量的相关与预测")


# ---------------------------------------------------------------------------
# Scene 2: pearson_r (7 steps: 0..6)
# ---------------------------------------------------------------------------

def pearson_r(draw, step, elapsed, t):
    if step == 6:
        title(draw, "皮尔逊相关系数 r 的两条硬边界", "只测线性紧密度 · 不自动推出因果关系")
        q = progress(elapsed, 0.8)
        # Left panel: symmetric parabola with exact r = 0
        box = (112, 224, 588, 514)
        x_lim, y_lim = (-7.2, 7.2), (-5.0, 8.2)
        draw_axis(
            draw,
            box,
            x_ticks=[(0.08, "−6"), (0.5, "0"), (0.92, "+6")],
            y_ticks=[(0.12, "−4"), (0.38, "0"), (0.88, "+6")],
            x_label="X",
            y_label="Y",
        )
        to_px = make_mapper(box, x_lim, y_lim)
        xs = np.linspace(-6.0, 6.0, 80)

        def _paint_curve(d, m, s):
            cpts = [m(*to_px(float(u), 0.28 * u * u - 3.5)) for u in xs]
            d.line(cpts, fill=(*MINT, int(190 * q)), width=3 * s)

        aa_overlay(draw, (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8), _paint_curve)
        draw_scatter_points(draw, box, list(zip(NONLIN_X, NONLIN_Y)), x_lim, y_lim, fill=MINT, radius=5.5, reveal=q)
        label(draw, (350, 248), "对称二次曲线：r = 0.000", 24, CORAL, "sans_bold", "mm")
        label(draw, (350, 280), "强非线性规律，皮尔逊 r 却完全看不见", 18, MUTED, "sans", "mm")

        # Right panel: Confounding DAG Z -> X, Z -> Y
        label(draw, (910, 238), "相关不等于因果", 26, GOLD, "sans_bold", "mm")
        zx, zy = 910, 316
        xx, xy = 770, 446
        yx, yy = 1050, 446

        def _paint_dag(d, m, s):
            for (cx, cy), col in (((zx, zy), CORAL), ((xx, xy), BLUE), ((yx, yy), GOLD)):
                p = m(cx, cy)
                rr = 32 * s
                d.ellipse((p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr), fill=(*color(col, 0.24), 235), outline=(*col, 240), width=2 * s)
            draw_arrow_hi(d, m(zx - 22, zy + 24), m(xx + 24, xy - 24), (*CORAL, 230), width=3 * s, head_len=13 * s)
            draw_arrow_hi(d, m(zx + 22, zy + 24), m(yx - 24, yy - 24), (*CORAL, 230), width=3 * s, head_len=13 * s)
            draw_dashed_line(d, m(xx + 36, xy), m(yx - 36, yy), (*MUTED, 190), width=2 * s, dash=8 * s, gap=6 * s)

        aa_overlay(draw, (710, 265, 1110, 505), _paint_dag)
        label(draw, (zx, zy), "Z", 26, CORAL, "math_bold", "mm")
        label(draw, (xx, xy), "X", 26, BLUE, "math_bold", "mm")
        label(draw, (yx, yy), "Y", 26, GOLD, "math_bold", "mm")
        label(draw, (910, 272), "共同混杂因素", 17, CORAL, "sans", "mm")
        label(draw, (910, 428), "表面相关", 16, MUTED, "sans", "mm")
        label(draw, (910, 496), "相关 ≠ 因果（见 S3E06）", 20, WHITE, "sans_bold", "mm")
        footer(draw, "画散点图永远是第一步：先看形态，再读相关系数")
        return

    title(draw, "§11.1 皮尔逊相关系数与散点几何", "以样本均值中心划出四象限，将离差积和无量纲化")
    box = (112, 224, 622, 508)
    x_lim, y_lim = (36.0, 68.0), (38.0, 68.0)
    draw_axis(
        draw,
        box,
        x_ticks=[((v - 36) / 32, str(v)) for v in (40, 48, 56, 64)],
        y_ticks=[((v - 38) / 30, str(v)) for v in (42, 50, 58, 66)],
        x_label="基线 X",
        y_label="随访 Y",
    )
    to_px = make_mapper(box, x_lim, y_lim)
    cx, cy = to_px(LOW_REG["xbar"], LOW_REG["ybar"])

    # Mean crosshair
    q = progress(elapsed, 0.65)
    draw_dashed_line(draw, (cx, box[1]), (cx, box[3]), BLUE, width=2, dash=7, gap=5)
    draw_dashed_line(draw, (box[0], cy), (box[2], cy), GOLD, width=2, dash=7, gap=5)
    math_tx(draw, cx + 6, box[1] + 16, r"\bar{x} = 50.67", size=17, fill=BLUE, anchor="lm")
    math_tx(draw, box[2] - 6, cy - 16, r"\bar{y} = 53.0", size=17, fill=GOLD, anchor="rm")

    # Quadrant signs (placed in open areas clear of points)
    if step >= 1:
        a1 = q if step == 1 else 1.0
        label(draw, to_px(56.2, 64.5), "+ 同向", 19, color(MINT, a1), "sans_bold", "mm")
        label(draw, to_px(47.2, 41.2), "+ 同向", 19, color(MINT, a1), "sans_bold", "mm")
        label(draw, to_px(41.5, 63.5), "− 反向", 18, color(CORAL, a1), "sans_bold", "mm")
        label(draw, to_px(57.8, 42.2), "− 反向", 18, color(CORAL, a1), "sans_bold", "mm")

    pts = list(zip(LOW_REG["x"], LOW_REG["y"]))
    if step >= 1:
        pcols = [MINT if (xv - LOW_REG["xbar"]) * (yv - LOW_REG["ybar"]) >= 0 else CORAL for xv, yv in pts]
    else:
        pcols = [GOLD] * len(pts)
    draw_scatter_points(draw, box, pts, x_lim, y_lim, radius=6.0, reveal=1.0, point_colors=pcols)
    # Mark centroid
    draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=WHITE, outline=INK, width=2)

    # Right derivation stack (well-spaced vertically, clear of mascot at x>1090, y>505)
    rx = 668
    label(draw, (rx, 208), "均值中心  (50.67, 53.00)", 21, WHITE, "sans_bold")
    if step >= 1:
        math_tx(draw, rx, 250, r"(x_i - \bar{x})(y_i - \bar{y})", size=25)
        label(draw, (rx + 250, 250), "一三象限为正", 18, MINT, "sans", "lm")
    if step >= 2:
        math_tx(draw, rx, 294, r"L_{xy} = \sum (x_i-\bar{x})(y_i-\bar{y}) = 768", size=23)
        label(draw, (rx, 326), "Lxx = 930，Lyy = 728（均带原始单位）", 17, MUTED, "sans")
    if step >= 3:
        math_tx(draw, rx, 404, r"r = \frac{L_{xy}}{\sqrt{L_{xx} L_{yy}}}", size=28)
        if step >= 4:
            math_tx(draw, rx + 160, 404, r"= \frac{768}{\sqrt{930 \times 728}} = 0.9334", size=24, fill=MINT)
    if step >= 4:
        label(draw, (rx, 468), "几何本质：中心化向量夹角余弦  r = cos θ ∈ [−1, 1]", 18, BLUE, "sans_bold")
    if step >= 5:
        math_tx(draw, rx, 522, r"H_0:\rho=0 \Rightarrow t = r\frac{\sqrt{n-2}}{\sqrt{1-r^2}} = 10.40", size=22, fill=GOLD)
        footer(draw, "自由度 df = n − 2 = 16，双侧 p < 0.0001（二元正态假设下）", MINT)
    else:
        footer(draw, "1895 年皮尔逊将协方差标准化，得到无量纲相关系数 r")


# ---------------------------------------------------------------------------
# Scene 3: ols_slope (7 steps: 0..6)
# ---------------------------------------------------------------------------

def ols_slope(draw, step, elapsed, t):
    title(draw, "§11.2 一元线性回归：最小二乘与斜率桥梁", "由极小化纵向残差平方和，导出斜率与 r 的精确关系")
    box = (112, 224, 622, 508)
    x_lim, y_lim = (36.0, 68.0), (38.0, 68.0)
    draw_axis(
        draw,
        box,
        x_ticks=[((v - 36) / 32, str(v)) for v in (40, 48, 56, 64)],
        y_ticks=[((v - 38) / 30, str(v)) for v in (42, 50, 58, 66)],
        x_label="基线 X",
        y_label="随访 Y",
    )
    to_px = make_mapper(box, x_lim, y_lim)
    pts = list(zip(LOW_REG["x"], LOW_REG["y"]))
    q = progress(elapsed, 0.8)

    # Candidate line wobbling into OLS on step 2
    if step == 2:
        wobble = 0.24 * math.sin(elapsed * 2.8) * (1.0 - smoothstep(0.4, 3.2, elapsed))
        b1_cur = LOW_REG["b1"] + wobble
        b0_cur = LOW_REG["ybar"] - b1_cur * LOW_REG["xbar"]
    else:
        b1_cur, b0_cur = LOW_REG["b1"], LOW_REG["b0"]

    # Draw vertical residual drops on step 2
    if step == 2:
        def _paint_res(d, m, s):
            for xv, yv in pts:
                yhat = b0_cur + b1_cur * xv
                p_obs = m(*to_px(xv, yv))
                p_fit = m(*to_px(xv, yhat))
                d.line((*p_obs, *p_fit), fill=(*CORAL, 200), width=2 * s)
                side = abs(p_obs[1] - p_fit[1])
                if side > 3 * s:
                    y_top = min(p_obs[1], p_fit[1])
                    d.rectangle((p_obs[0], y_top, p_obs[0] + side, y_top + side), fill=(*CORAL, 30), outline=(*CORAL, 110), width=s)

        aa_overlay(draw, (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8), _paint_res)

    # Regression line from step 2 onward
    if step >= 2:
        draw_reg_line(draw, box, x_lim, y_lim, b0_cur, b1_cur, (38.0, 65.5), GOLD, width=3, reveal=1.0)

    # Step 6: also draw swapped regression (X on Y) projected onto (X, Y) plane!
    if step == 6:
        # X_hat = a_x + b_xy * Y  =>  Y = (X - a_x) / b_xy
        b_xy = LOW_REG_YX["b1"]  # 1.0549
        inv_slope = 1.0 / b_xy   # 0.9479
        inv_b0 = LOW_REG["ybar"] - inv_slope * LOW_REG["xbar"]
        draw_reg_line(draw, box, x_lim, y_lim, inv_b0, inv_slope, (38.5, 65.0), BLUE, width=2, reveal=q, dashed=True)
        label(draw, to_px(56.5, 65.8), "X 对 Y 回归线（虚线）", 16, BLUE, "sans_bold", "rm")
        label(draw, to_px(66.5, 51.0), "Y 对 X 回归线（实线）", 16, GOLD, "sans_bold", "rm")

    draw_scatter_points(draw, box, pts, x_lim, y_lim, fill=GOLD, radius=5.6, reveal=1.0)

    # Centroid & slope triangle on steps 3..5
    if step in (3, 4, 5):
        cx, cy = to_px(LOW_REG["xbar"], LOW_REG["ybar"])
        draw.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=WHITE, outline=GOLD, width=2)
        if step >= 4:
            p_a = to_px(46.0, LOW_REG["b0"] + LOW_REG["b1"] * 46.0)
            p_b = to_px(56.0, LOW_REG["b0"] + LOW_REG["b1"] * 46.0)
            p_c = to_px(56.0, LOW_REG["b0"] + LOW_REG["b1"] * 56.0)
            draw.line((*p_a, *p_b, *p_c), fill=MINT, width=2)
            label(draw, ((p_a[0] + p_b[0]) * 0.5, p_b[1] + 16), "ΔX = +10", 16, BLUE, "math_bold", "mm")
            math_tx(draw, p_c[0] + 8, (p_b[1] + p_c[1]) * 0.5, r"\Delta\hat{y} = +8.26", size=17, fill=MINT, anchor="lm")

    # Right equation panel
    rx = 668
    if step >= 1:
        math_tx(draw, rx, 224, r"Y_i = \beta_0 + \beta_1 x_i + \varepsilon_i, \quad \varepsilon_i \sim N(0,\sigma^2)", size=24)
    if step >= 2:
        math_tx(draw, rx, 274, r"\min\; Q = \sum (y_i - \beta_0 - \beta_1 x_i)^2", size=24, fill=CORAL)
    if step >= 3:
        math_tx(draw, rx, 336, r"\hat{\beta}_1 = \frac{L_{xy}}{L_{xx}}, \quad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}", size=27)
    if step >= 4:
        math_tx(draw, rx, 396, r"\hat{y} = 11.16 + 0.826\, x", size=28, fill=GOLD)
    if step == 5:
        draw.line((rx, 434, 1152, 434), fill=FAINT, width=1)
        math_tx(draw, rx, 474, r"\hat{\beta}_1 = r \cdot \frac{s_y}{s_x} = 0.9334 \times \frac{6.544}{7.396} = 0.826", size=25, fill=MINT)
        footer(draw, "r 是无量纲紧密度，乘以 sy / sx 把原始量纲还给斜率", MINT)
    elif step == 6:
        draw.line((rx, 430, 1152, 430), fill=FAINT, width=1)
        label(draw, (rx, 444), "SST = SSR + SSE ：728 = 634.2 + 93.8", 19, WHITE, "sans_bold")
        # Stacked variance bar
        bx0, bx1, by0, by1 = rx, 1084, 478, 502
        frac = LOW_REG["r2"]
        xm = bx0 + (bx1 - bx0) * frac
        draw.rectangle((bx0, by0, xm, by1), fill=color(MINT, 0.72), outline=MINT, width=2)
        draw.rectangle((xm, by0, bx1, by1), fill=color(CORAL, 0.65), outline=CORAL, width=2)
        label(draw, ((bx0 + xm) * 0.5, (by0 + by1) * 0.5), "R² = r² = 87.1%", 16, INK, "sans_bold", "mm")
        label(draw, (rx, 514), "0.826 × 1.055 = 0.871 = r²（互换 X, Y 并非倒数）", 17, BLUE, "sans")
        footer(draw, "一元回归里决定系数 R² 恰好等于皮尔逊相关系数的平方")
    else:
        footer(draw, "最小二乘直线必然穿过样本重心 (50.67, 53.00)")


# ---------------------------------------------------------------------------
# Scene 4: slope_ci (7 steps: 0..6)
# ---------------------------------------------------------------------------

def slope_ci(draw, step, elapsed, t):
    title(draw, "残差方差与斜率的 t 置信区间", "先用 SSE/(n−2) 估计误差方差，再给斜率套上 t 枢轴量")
    q = progress(elapsed, 0.75)

    if step <= 3:
        box = (112, 224, 608, 508)
        x_lim, y_lim = (36.0, 68.0), (38.0, 68.0)
        draw_axis(
            draw,
            box,
            x_ticks=[((v - 36) / 32, str(v)) for v in (40, 48, 56, 64)],
            y_ticks=[((v - 38) / 30, str(v)) for v in (42, 50, 58, 66)],
            x_label="基线 X",
            y_label="随访 Y",
        )
        to_px = make_mapper(box, x_lim, y_lim)
        draw_reg_line(draw, box, x_lim, y_lim, LOW_REG["b0"], LOW_REG["b1"], (38.0, 65.5), GOLD, width=3)

        # Residual vertical bars
        n_res = len(LOW_18) if step >= 2 else int(round(q * len(LOW_18)))
        def _paint_e(d, m, s):
            for i in range(n_res):
                xv, yv, yh = LOW_REG["x"][i], LOW_REG["y"][i], LOW_REG["yhat"][i]
                p0 = m(*to_px(xv, yv))
                p1 = m(*to_px(xv, yh))
                d.line((*p0, *p1), fill=(*CORAL, 225), width=3 * s)

        if step >= 1:
            aa_overlay(draw, (box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8), _paint_e)
        draw_scatter_points(draw, box, list(zip(LOW_REG["x"], LOW_REG["y"])), x_lim, y_lim, fill=GOLD, radius=5.5)

        rx = 652
        label(draw, (rx, 218), "点估计：斜率 = 0.826（还会抽样波动）", 21, GOLD, "sans_bold")
        if step >= 1:
            math_tx(draw, rx, 274, r"e_i = y_i - \hat{y}_i, \quad \text{SSE} = \sum e_i^2 = 93.78", size=24)
        if step >= 2:
            label(draw, (rx, 326), "两条正规方程锁死 2 个自由度：", 19, WHITE, "sans_bold")
            math_tx(draw, rx, 366, r"\sum e_i = 0, \quad \sum x_i e_i = 0 \;\Rightarrow\; df = n - 2 = 16", size=22, fill=BLUE)
        if step >= 3:
            math_tx(draw, rx, 442, r"s_e^2 = \frac{\text{SSE}}{n - 2} = \frac{93.78}{16} = 5.861", size=26)
            math_tx(draw, rx, 502, r"s_e = \sqrt{5.861} = 2.421", size=26, fill=CORAL)
        footer(draw, "估计截距与斜率消耗 2 个自由度，故残差方差除以 n − 2")
        return

    # Steps 4..6: Left panel shows t_16 curve; Right panel shows SE(b1), t-test, 95% CI
    box = (108, 226, 616, 494)
    draw_t_curve(draw, box, df=16, t_crit=LOW_REG["t_crit"], t_obs=LOW_REG["t_b1"] if step >= 5 else None, reveal=1.0)
    label(draw, (362, 206), "Student-t 分布（df = n − 2 = 16）", 21, BLUE, "sans_bold", "mm")

    rx = 660
    math_tx(draw, rx, 238, r"\text{SE}(\hat{\beta}_1) = \frac{s_e}{\sqrt{L_{xx}}} = \frac{2.421}{\sqrt{930}} = 0.0794", size=24)
    label(draw, (rx, 286), "基线跨度 Lxx 越大，杠杆臂越稳，斜率标准误越小", 17, MUTED, "sans")

    if step >= 5:
        math_tx(draw, rx, 348, r"T = \frac{\hat{\beta}_1 - \beta_1}{\text{SE}(\hat{\beta}_1)} \sim t_{16}, \quad t = 10.402", size=24, fill=MINT)
        label(draw, (rx, 396), "与相关系数检验 t 完全等价（p < 0.0001）", 17, MUTED, "sans")

    if step >= 6:
        math_tx(draw, rx, 444, r"0.826 \pm 2.120 \times 0.0794 = [0.658,\; 0.994]", size=24, fill=GOLD)
        # Clean horizontal slope CI bar on [0, 1.2]
        bx0, bx1, by = rx, 1084, 496
        draw.line((bx0, by, bx1, by), fill=FAINT, width=2)
        for v, txt in ((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")):
            px = bx0 + (v / 1.2) * (bx1 - bx0)
            draw.line((px, by - 5, px, by + 5), fill=MUTED, width=2)
            label(draw, (px, by + 22), txt, 16, MUTED, "math", "mm")
        draw_interval_bar(draw, bx0, bx1, by, (0.0, 1.2), LOW_REG["ci_b1"][0], LOW_REG["b1"], LOW_REG["ci_b1"][1], GOLD, height=11, reveal=q)
        footer(draw, "斜率 95% 置信区间 [0.658, 0.994] 远大于 0 且小于 1", GOLD)
    else:
        footer(draw, "接 S5E03：小样本未知方差，用自由度 n − 2 的 t 临界值 2.120 而非 1.96")


# ---------------------------------------------------------------------------
# Scene 5: ci_vs_pi (8 steps: 0..7)
# ---------------------------------------------------------------------------

def ci_vs_pi(draw, step, elapsed, t):
    title(draw, "同一横坐标 x0：均值响应区间 vs 新个体预测区间", "根号里多出的那一个 “1 +”，决定群体均线与单人波动的鸿沟")
    box = (108, 224, 636, 508)
    x_lim = (36.0, 82.0) if step == 7 else (36.0, 68.0)
    y_lim = (36.0, 78.0) if step == 7 else (36.0, 72.0)
    draw_axis(
        draw,
        box,
        x_ticks=[((v - x_lim[0]) / (x_lim[1] - x_lim[0]), str(v)) for v in ((40, 52, 64, 76) if step == 7 else (40, 48, 56, 64))],
        y_ticks=[((v - y_lim[0]) / (y_lim[1] - y_lim[0]), str(v)) for v in (40, 50, 60, 70)],
        x_label="基线 X",
        y_label="随访 Y",
    )
    to_px = make_mapper(box, x_lim, y_lim)
    q = progress(elapsed, 0.85)

    # Outer PI band (step >= 3)
    if step >= 3:
        draw_band(draw, box, x_lim, y_lim, LOW_REG, (38.5, 65.0), "pi", CORAL, fill_alpha=42, edge_alpha=215, reveal=q if step == 3 else 1.0)
    # Inner CI band (step >= 1)
    if step >= 1:
        draw_band(draw, box, x_lim, y_lim, LOW_REG, (38.5, 65.0), "ci", BLUE, fill_alpha=72, edge_alpha=235, reveal=q if step == 1 else 1.0)

    # Regression line + scatter
    draw_reg_line(draw, box, x_lim, y_lim, LOW_REG["b0"], LOW_REG["b1"], (38.5, 65.0), GOLD, width=3)
    draw_scatter_points(draw, box, list(zip(LOW_REG["x"], LOW_REG["y"])), x_lim, y_lim, fill=GOLD, radius=4.8)

    # Extrapolation warning zone on step 7
    if step == 7:
        x_cut, _ = to_px(64.0, y_lim[0])
        draw.rectangle((x_cut, box[1], box[2], box[3]), fill=color(CORAL, 0.14))
        draw_dashed_line(draw, (x_cut, box[1]), (x_cut, box[3]), CORAL, width=2, dash=7, gap=5)
        draw_reg_line(draw, box, x_lim, y_lim, LOW_REG["b0"], LOW_REG["b1"], (64.0, 80.0), CORAL, width=2, reveal=q, dashed=True)
        label(draw, ((x_cut + box[2]) * 0.5, box[3] - 78), "样本外外推区", 18, CORAL, "sans_bold", "mm")
        label(draw, ((x_cut + box[2]) * 0.5, box[3] - 50), "直线假设未验证！", 16, MUTED, "sans", "mm")
    else:
        # Probe x0 = 50 (steps 0..5) or x0 = 62 (step 6)
        x0_val = 62.0 if step == 6 else 50.0
        iv = LOW_AT_62 if step == 6 else LOW_AT_50
        px0, py_hat = to_px(x0_val, iv["yhat"])
        draw_dashed_line(draw, (px0, box[3]), (px0, box[1] + 32), WHITE, width=1, dash=5, gap=5)
        # Draw PI vertical caliper & CI vertical caliper at x0
        if step >= 3:
            _, p_pi_lo = to_px(x0_val, iv["pi"][0])
            _, p_pi_hi = to_px(x0_val, iv["pi"][1])
            draw.line((px0 + 8, p_pi_lo, px0 + 8, p_pi_hi), fill=CORAL, width=4)
            draw.line((px0 + 2, p_pi_lo, px0 + 14, p_pi_lo), fill=CORAL, width=3)
            draw.line((px0 + 2, p_pi_hi, px0 + 14, p_pi_hi), fill=CORAL, width=3)
        if step >= 1:
            _, p_ci_lo = to_px(x0_val, iv["ci"][0])
            _, p_ci_hi = to_px(x0_val, iv["ci"][1])
            draw.line((px0 - 8, p_ci_lo, px0 - 8, p_ci_hi), fill=BLUE, width=4)
            draw.line((px0 - 14, p_ci_lo, px0 - 2, p_ci_lo), fill=BLUE, width=3)
            draw.line((px0 - 14, p_ci_hi, px0 - 2, p_ci_hi), fill=BLUE, width=3)
        draw.ellipse((px0 - 6, py_hat - 6, px0 + 6, py_hat + 6), fill=WHITE, outline=GOLD, width=2)
        math_tx(draw, px0, box[1] + 14, f"x_0 = {int(x0_val)}", size=18, fill=WHITE, anchor="mm")

    # Right formula & comparison column (generous vertical clearance for tall radicals; clear of mascot)
    rx = 668
    label(draw, (rx, 198), "① 群体均值响应（95% 置信区间 CI）", 20, BLUE, "sans_bold")
    if step >= 2:
        math_tx(draw, rx, 274, r"\hat{y}_0 \pm t_{16}\, s_e \sqrt{\frac{1}{n} + \frac{(x_0-\bar{x})^2}{L_{xx}}}", size=21, fill=BLUE)
    else:
        label(draw, (rx, 240), "仅含回归线本身（截距与斜率）的估计误差", 18, MUTED, "sans")

    if step >= 3:
        draw.line((rx, 318, 1170, 318), fill=FAINT, width=1)
        label(draw, (rx, 326), "② 单个新个体（95% 预测区间 PI）", 20, CORAL, "sans_bold")
    if step >= 4:
        math_tx(draw, rx, 402, r"\hat{y}_0 \pm t_{16}\, s_e \sqrt{1 + \frac{1}{n} + \frac{(x_0-\bar{x})^2}{L_{xx}}}", size=21, fill=CORAL)
        label(draw, (rx + 108, 444), "↑ 多出新个体独立误差 Var(ε) = σ²", 17, CORAL, "sans_bold")

    if step == 5:
        draw.line((rx, 470, 1084, 470), fill=FAINT, width=1)
        label(draw, (rx, 480), "x0 = 50（点预测 52.45）：", 18, GOLD, "sans_bold")
        label(draw, (rx, 506), "均值 CI：[51.23, 53.66]  (±1.21)", 18, BLUE, "sans_bold")
        label(draw, (rx, 532), "个体 PI：[47.18, 57.72]  (±5.27，宽 4.3 倍)", 18, CORAL, "sans_bold")
    elif step == 6:
        draw.line((rx, 470, 1084, 470), fill=FAINT, width=1)
        label(draw, (rx, 480), "x0 = 62（远离中心，杠杆变大）：", 18, GOLD, "sans_bold")
        label(draw, (rx, 506), "均值 CI：[60.10, 64.62]  (±2.26)", 18, BLUE, "sans_bold")
        label(draw, (rx, 532), "个体 PI：[56.75, 67.97]  (±5.61)", 18, CORAL, "sans_bold")
    elif step == 7:
        draw.line((rx, 470, 1084, 470), fill=FAINT, width=1)
        label(draw, (rx, 480), "n → ∞ 时：均值带缩成细线", 18, BLUE, "sans")
        label(draw, (rx, 506), "但个体预测带永不窄于 ±1.96σ", 18, CORAL, "sans_bold")
        label(draw, (rx, 532), "且样本区间 [39, 64] 外禁止盲目外推", 18, GOLD, "sans_bold")

    footer(draw, "同一横坐标下，预测单人永远比估计群体均值宽得多")


# ---------------------------------------------------------------------------
# Scene 6: residuals_bio (6 steps: 0..5)
# ---------------------------------------------------------------------------

def residuals_bio(draw, step, elapsed, t):
    q = progress(elapsed, 0.8)

    if step in (0, 1):
        title(draw, "生统落地：出报告前的残差体检", "低剂量组 18 位参与者：观测值减拟合值（残差 e）对拟合值")
        box = (112, 224, 650, 508)
        x_lim, y_lim = (41.0, 66.0), (-7.0, 7.0)
        draw_axis(
            draw,
            box,
            x_ticks=[((v - 41) / 25, str(v)) for v in (45, 50, 55, 60, 65)],
            y_ticks=[((v + 7) / 14, f"{v:+d}".replace("-", "−") if v != 0 else "0") for v in (-6, -3, 0, 3, 6)],
            x_label="拟合随访值",
            y_label="残差 e",
        )
        to_px = make_mapper(box, x_lim, y_lim)
        _, y_zero = to_px(41.0, 0.0)
        draw.line((box[0], y_zero, box[2], y_zero), fill=WHITE, width=2)
        for mult in (-2.0, 2.0):
            _, y_g = to_px(41.0, mult * LOW_REG["se"])
            draw_dashed_line(draw, (box[0], y_g), (box[2], y_g), color(CORAL, 0.65), width=2, dash=7, gap=6)
        label(draw, (box[2] - 6, to_px(65.0, 2.0 * LOW_REG["se"])[1] - 12), "+2 se (+4.84)", 15, CORAL, "math", "rb")
        label(draw, (box[2] - 6, to_px(65.0, -2.0 * LOW_REG["se"])[1] + 14), "−2 se (−4.84)", 15, CORAL, "math", "rt")

        res_pts = list(zip(LOW_REG["yhat"], LOW_REG["resid"]))
        draw_scatter_points(draw, box, res_pts, x_lim, y_lim, fill=GOLD, radius=6.0, reveal=q if step == 0 else 1.0, highlight_first=6)

        rx = 690
        label(draw, (rx, 224), "本例残差体检清单", 25, MINT, "sans_bold")
        checks = [
            ("1. 围绕零线随机分布", "均值严格为 0，无系统偏置"),
            ("2. 未见明显拱形弯曲", "线性结构基本成立"),
            ("3. 左右振幅大致均匀", "等方差假设无明显违背"),
            ("4. 最大 |e| = 5.10 (2.11 se)", "未见失控强影响离群点"),
        ]
        n_c = len(checks) if step == 1 else 2
        for i in range(n_c):
            head, desc = checks[i]
            yy = 276 + i * 64
            label(draw, (rx, yy), head, 21, WHITE, "sans_bold")
            label(draw, (rx + 18, yy + 28), desc, 17, MUTED, "sans")
        footer(draw, "不能只看 R² 高就放行，残差图决定直线假设能否成立")
        return

    if step == 2:
        title(draw, "残差图上的两类常见红灯", "对照健康残差，一眼识别非线性与异方差")
        cols = [
            ("健康残差（本例）", MINT, list(zip(LOW_REG["yhat"], LOW_REG["resid"])), "随机散落零线上下"),
            ("红灯 1 · 拱形弯曲", CORAL, list(zip(DIAG_FITTED, DIAG_CURVE_E)), "真实关系非线性，需改模型"),
            ("红灯 2 · 喇叭口", GOLD, list(zip(DIAG_FITTED, DIAG_FUNNEL_E)), "方差随拟合值增大，SE 失真"),
        ]
        for idx, (head, col, pts, note) in enumerate(cols):
            bx0 = 96 + idx * 372
            bx1 = bx0 + 322
            box = (bx0, 246, bx1, 456)
            label(draw, ((bx0 + bx1) * 0.5, 224), head, 22, col, "sans_bold", "mm")
            draw.line((bx0, 351, bx1, 351), fill=FAINT, width=2)
            draw.rectangle(box, outline=color(col, 0.55), width=2)
            max_e = max(7.4, max(abs(pv[1]) for pv in pts) * 1.18)
            draw_scatter_points(draw, box, pts, (40.0, 66.0), (-max_e, max_e), fill=col, radius=4.8, reveal=q)
            label(draw, ((bx0 + bx1) * 0.5, 480), note, 18, MUTED, "sans", "mm")
        footer(draw, "一旦看到弯曲或喇叭口，套用常规线性区间公式就会误导结论")
        return

    # Steps 3..5: Who does the clinical prediction target?
    title(draw, "临床解读：必须说明预测针对哪类参与者", "同为低剂量组基线 X = 50，两张区间回答完全不同的临床问题")
    # Two clean columns (left BLUE, right CORAL), strictly above y=500 on right
    lx, rx = 96, 650
    draw.line((lx, 226, 586, 226), fill=BLUE, width=3)
    label(draw, (lx, 242), "场景 A · 汇报同类群体均值", 25, BLUE, "sans_bold")
    label(draw, (lx, 284), "对象：所有基线 = 50 的同类受试者", 20, WHITE, "sans")
    label(draw, (lx, 318), "工具：95% 均值置信区间 (CI)", 20, BLUE, "sans_bold")
    label(draw, (lx, 360), "[51.23, 53.66]   (±1.21)", 26, WHITE, "math_bold")

    draw.line((rx, 226, 1168, 226), fill=CORAL, width=3)
    label(draw, (rx, 242), "场景 B · 告知一位新患者个人预期", 25, CORAL, "sans_bold")
    label(draw, (rx, 284), "对象：诊室里基线 = 50 的某一位新个体", 20, WHITE, "sans")
    label(draw, (rx, 318), "工具：95% 新个体预测区间 (PI)", 20, CORAL, "sans_bold")
    label(draw, (rx, 360), "[47.18, 57.72]   (±5.27)", 26, WHITE, "math_bold")

    # Common visual ruler underneath both (x = 96..1050)
    if step >= 4:
        ry_ci, ry_pi = 434, 476
        vx0, vx1 = 190, 1010
        draw.line((vx0, 496, vx1, 496), fill=FAINT, width=2)
        for v in (46, 50, 54, 58):
            px = vx0 + (v - 45) / 15.0 * (vx1 - vx0)
            draw.line((px, 491, px, 501), fill=MUTED, width=2)
            label(draw, (px, 514), str(v), 16, MUTED, "math", "mm")
        label(draw, (96, ry_ci), "均值 CI", 19, BLUE, "sans_bold", "lm")
        label(draw, (96, ry_pi), "个体 PI", 19, CORAL, "sans_bold", "lm")
        draw_interval_bar(draw, vx0, vx1, ry_ci, (45.0, 60.0), LOW_AT_50["ci"][0], LOW_AT_50["yhat"], LOW_AT_50["ci"][1], BLUE, 10, reveal=q if step == 4 else 1.0)
        draw_interval_bar(draw, vx0, vx1, ry_pi, (45.0, 60.0), LOW_AT_50["pi"][0], LOW_AT_50["yhat"], LOW_AT_50["pi"][1], CORAL, 10, reveal=q if step == 4 else 1.0)

    if step == 5:
        footer(draw, "边界：仅适用于符合本试验入组标准的同类参与者，不可跨人群或高基线外推", GOLD)
    else:
        footer(draw, "拿窄的群体均值区间去向单个患者打包票，是临床统计最常见误读之一")


# ---------------------------------------------------------------------------
# Scene 7: ai_contrast (6 steps: 0..5)
# ---------------------------------------------------------------------------

def ai_contrast(draw, step, elapsed, t):
    title(draw, "AI 对照：用连续特征预测模型评分", "虚构 RAG 评测集（n = 24）：检索语义相似度 X → 回答质量评分 Y")
    box = (112, 224, 646, 508)
    x_lim, y_lim = (0.20, 1.00), (28.0, 110.0)
    draw_axis(
        draw,
        box,
        x_ticks=[((v - 0.2) / 0.8, f"{v:.1f}") for v in (0.3, 0.5, 0.7, 0.9)],
        y_ticks=[((v - 28.0) / 82.0, str(v)) for v in (40, 60, 80, 100)],
        x_label="检索语义相似度 X",
        y_label="回答质量评分 Y",
    )
    to_px = make_mapper(box, x_lim, y_lim)
    q = progress(elapsed, 0.8)

    if step >= 5:
        draw_band(draw, box, x_lim, y_lim, AI_REG, (0.24, 0.96), "pi", CORAL, fill_alpha=42, edge_alpha=210, reveal=q)
    if step >= 4:
        draw_band(draw, box, x_lim, y_lim, AI_REG, (0.24, 0.96), "ci", BLUE, fill_alpha=72, edge_alpha=230, reveal=q if step == 4 else 1.0)
    if step >= 1:
        draw_reg_line(draw, box, x_lim, y_lim, AI_REG["b0"], AI_REG["b1"], (0.24, 0.96), GOLD, width=3, reveal=q if step == 1 else 1.0)

    draw_scatter_points(draw, box, AI_POINTS, x_lim, y_lim, fill=MINT, radius=5.2, reveal=q if step == 0 else 1.0)

    if step >= 3:
        px0, py0 = to_px(0.75, AI_AT_75["yhat"])
        draw_dashed_line(draw, (px0, box[3]), (px0, box[1] + 32), WHITE, width=1, dash=5, gap=5)
        draw.ellipse((px0 - 6, py0 - 6, px0 + 6, py0 + 6), fill=WHITE, outline=GOLD, width=2)
        math_tx(draw, px0, box[1] + 14, "x_0 = 0.75", size=17, fill=WHITE, anchor="mm")

    # Right column
    rx = 682
    label(draw, (rx, 214), "n = 24 条独立问答（教学虚构）", 20, MUTED, "sans")
    if step >= 1:
        math_tx(draw, rx, 260, r"r = 0.892, \quad R^2 = 79.6\%", size=28, fill=MINT)
    if step >= 2:
        math_tx(draw, rx, 312, r"\hat{y} = 32.00 + 60.37\, x", size=26, fill=GOLD)
        label(draw, (rx, 346), "斜率 95% CI：[46.84, 73.89]（每 +0.10 → +6.04 分）", 17, MUTED, "sans")
    if step >= 3:
        label(draw, (rx, 382), "残差 se = 6.50 分  |  x0 = 0.75 点预测 77.27 分", 19, WHITE, "sans_bold")

    # Shared score axis for CI vs PI bars (y = 426..502, x <= 1085 clear of mascot)
    if step >= 4:
        bx0, bx1 = rx + 82, 1076
        v_lim = (58.0, 96.0)
        label(draw, (rx, 430), "批次 CI", 18, BLUE, "sans_bold", "lm")
        draw_interval_bar(draw, bx0, bx1, 430, v_lim, AI_AT_75["ci"][0], AI_AT_75["yhat"], AI_AT_75["ci"][1], BLUE, 9, reveal=q if step == 4 else 1.0)
        label(draw, (bx1 + 8, 430), "±3.3", 17, BLUE, "math_bold", "lm")

    if step >= 5:
        bx0, bx1 = rx + 82, 1076
        v_lim = (58.0, 96.0)
        label(draw, (rx, 472), "单条 PI", 18, CORAL, "sans_bold", "lm")
        draw_interval_bar(draw, bx0, bx1, 472, v_lim, AI_AT_75["pi"][0], AI_AT_75["yhat"], AI_AT_75["pi"][1], CORAL, 9, reveal=q)
        label(draw, (bx1 + 8, 472), "±13.9", 17, CORAL, "math_bold", "lm")
        draw.line((bx0, 496, bx1, 496), fill=FAINT, width=2)
        for v in (60, 70, 80, 90):
            px = bx0 + (v - 58.0) / 38.0 * (bx1 - bx0)
            label(draw, (px, 512), str(v), 15, MUTED, "math", "mm")
        footer(draw, "批次均分稳在 [74.0, 80.6]，但单条回答可落进 [63.4, 91.1]", CORAL)
    else:
        footer(draw, "高相关说明系统平均趋势可靠，不代表单次模型输出波动很小")


# ---------------------------------------------------------------------------
# Scene 8: mlr_adjust (7 steps: 0..6)
# ---------------------------------------------------------------------------

def mlr_adjust(draw, step, elapsed, t):
    title(draw, "§11.3 多元线性回归：基线与剂量联合预测", "完整 54 人三中心试验（对照 18 · 低剂量 18 · 高剂量 18）")
    box = (110, 224, 648, 508)
    x_lim, y_lim = (36.0, 73.0), (36.0, 74.0)
    draw_axis(
        draw,
        box,
        x_ticks=[((v - x_lim[0]) / (x_lim[1] - x_lim[0]), str(v)) for v in (40, 48, 56, 64)],
        y_ticks=[((v - y_lim[0]) / (y_lim[1] - y_lim[0]), str(v)) for v in (40, 50, 60, 70)],
        x_label="基线指标 X",
        y_label="随访指标 Y",
    )
    to_px = make_mapper(box, x_lim, y_lim)
    q = progress(elapsed, 0.8)

    # Legend top-left inside plot
    for i, (name, col) in enumerate((("对照 18", BLUE), ("低剂量 18", GOLD), ("高剂量 18", MINT))):
        lx = 128 + i * 116
        draw.ellipse((lx, 232, lx + 12, 244), fill=col)
        label(draw, (lx + 18, 238), name, 16, col, "sans_bold", "lm")

    # Scatter all 54 participants by arm
    draw_scatter_points(draw, box, [(r[3], r[4]) for r in CONTROL_18], x_lim, y_lim, fill=BLUE, radius=4.8, reveal=q if step == 0 else 1.0)
    draw_scatter_points(draw, box, [(r[3], r[4]) for r in LOW_18], x_lim, y_lim, fill=GOLD, radius=4.8, reveal=q if step == 0 else 1.0)
    draw_scatter_points(draw, box, [(r[3], r[4]) for r in HIGH_18], x_lim, y_lim, fill=MINT, radius=4.8, reveal=q if step == 0 else 1.0)

    b0 = MLR_ADJ["coefs"]["intercept"]["est"]
    b_base = MLR_ADJ["coefs"]["baseline"]["est"]
    b_low = MLR_ADJ["coefs"]["low_vs_ctrl"]["est"]
    b_high = MLR_ADJ["coefs"]["high_vs_ctrl"]["est"]

    if step == 1:
        # Unadjusted horizontal mean lines
        for code, col in (("C", BLUE), ("L", GOLD), ("H", MINT)):
            ym = ARM_SUMMARY[code]["mean_fup"]
            draw_reg_line(draw, box, x_lim, y_lim, ym, 0.0, (38.0, 65.5), col, width=2, reveal=q, dashed=True)
    elif step >= 2:
        # Three parallel ANCOVA regression lines
        rev = q if step == 2 else 1.0
        draw_reg_line(draw, box, x_lim, y_lim, b0, b_base, (38.0, 65.5), BLUE, width=3, reveal=rev)
        draw_reg_line(draw, box, x_lim, y_lim, b0 + b_low, b_base, (38.0, 65.5), GOLD, width=3, reveal=rev)
        draw_reg_line(draw, box, x_lim, y_lim, b0 + b_high, b_base, (38.0, 65.5), MINT, width=3, reveal=rev)

    # Vertical gap arrows cleanly placed at the right end of the parallel lines (clear of scatter points)
    if step >= 3:
        xv_a = 65.5
        y_c = b0 + b_base * xv_a
        y_l = y_c + b_low
        y_h = y_c + b_high
        p_c = to_px(xv_a, y_c)
        p_l = to_px(xv_a, y_l)
        p_h = to_px(xv_a, y_h)
        ax1 = p_c[0] + 10
        ax2 = p_c[0] + 24
        draw_arrow_hi(draw, (ax1, p_c[1]), (ax1, p_l[1]), GOLD, width=3, head_len=9)
        draw_arrow_hi(draw, (ax2, p_c[1]), (ax2, p_h[1]), MINT, width=3, head_len=9)
        label(draw, (ax2 + 8, (p_c[1] + p_l[1]) * 0.5 + 8), "+4.53", 16, GOLD, "math_bold", "lm")
        label(draw, (ax2 + 8, (p_l[1] + p_h[1]) * 0.5 - 4), "+9.71", 16, MINT, "math_bold", "lm")

    # Right analysis column
    rx = 682
    if step == 0:
        label(draw, (rx, 232), "54 人全试验三组均基线", 23, WHITE, "sans_bold")
        label(draw, (rx, 276), "对照组 (18 人)：基线 51.06 → 随访 48.78", 19, BLUE, "sans")
        label(draw, (rx, 312), "低剂量 (18 人)：基线 50.67 → 随访 53.00", 19, GOLD, "sans")
        label(draw, (rx, 348), "高剂量 (18 人)：基线 52.11 → 随访 59.33", 19, MINT, "sans")
        label(draw, (rx, 404), "各组基线跨度大，且起跑线略有起伏", 20, MUTED, "sans")
    elif step == 1:
        label(draw, (rx, 224), "仅按分组比较随访（未调基线）", 23, CORAL, "sans_bold")
        label(draw, (rx, 268), "残差标准误 se = 6.04    R² = 35.3%", 20, WHITE, "sans_bold")
        label(draw, (rx, 312), "低 vs 对照：+4.22  (SE = 2.01)", 20, GOLD, "sans")
        label(draw, (rx, 346), "高 vs 对照：+10.56 (SE = 2.01)", 20, MINT, "sans")
        label(draw, (rx, 398), "基线差异全部被扔进误差项，拖宽标准误", 19, MUTED, "sans")
    else:
        math_tx(draw, rx, 228, r"\hat{Y} = 7.83 + 0.802\,X + 4.53\,I_{L} + 9.71\,I_{H}", size=23, fill=WHITE)
        label(draw, (rx, 266), "相同基线 X 下，三条平行线斜率同为 0.802", 17, MUTED, "sans")

        if step in (3, 4):
            draw.line((rx, 300, 1168, 300), fill=FAINT, width=1)
            label(draw, (rx, 318), "调整后组别系数含义（固定同一基线）：", 20, WHITE, "sans_bold")
            label(draw, (rx, 360), "低剂量 vs 对照：+4.53  [3.32, 5.74]", 21, GOLD, "sans_bold")
            label(draw, (rx, 398), "高剂量 vs 对照：+9.71  [8.50, 10.92]", 21, MINT, "sans_bold")
            label(draw, (rx, 446), "几何直觉：直接等于两条平行线的垂直间距", 19, BLUE, "sans")
        elif step >= 5:
            # Forest comparison: Unadjusted vs Adjusted 95% CIs on [0, 15]
            draw.line((rx, 294, 1168, 294), fill=FAINT, width=1)
            label(draw, (rx, 306), "调整前后对比：se  6.04 → 1.81  |  R²  35.3% → 94.3%", 18, MINT, "sans_bold")
            bx0, bx1 = rx + 114, 1084
            v_lim = (0.0, 15.0)
            rows = [
                ("低·未调", MLR_UNADJ["coefs"]["low_vs_ctrl"], color(GOLD, 0.55), 356),
                ("低·调基线", MLR_ADJ["coefs"]["low_vs_ctrl"], GOLD, 390),
                ("高·未调", MLR_UNADJ["coefs"]["high_vs_ctrl"], color(MINT, 0.55), 434),
                ("高·调基线", MLR_ADJ["coefs"]["high_vs_ctrl"], MINT, 468),
            ]
            for name, cobj, col, yy in rows:
                label(draw, (rx, yy), name, 17, col, "sans_bold", "lm")
                draw_interval_bar(draw, bx0, bx1, yy, v_lim, cobj["ci"][0], cobj["est"], cobj["ci"][1], col, 7, reveal=1.0)
            draw.line((bx0, 492, bx1, 492), fill=FAINT, width=2)
            for v in (0, 5, 10, 15):
                px = bx0 + (v / 15.0) * (bx1 - bx0)
                label(draw, (px, 508), f"+{v}" if v > 0 else "0", 15, MUTED, "math", "mm")
            if step == 6:
                footer(draw, "SE 由 2.01 缩至 0.60，并校正基线不平衡；交互检验 p = 0.43 / 0.46", GOLD)
            else:
                footer(draw, "纳入强相关协变量，组间比较标准误骤缩三倍以上", MINT)
            return

    footer(draw, "多元回归让基线与剂量分工合作，同时提升精度与可比性")


# ---------------------------------------------------------------------------
# Scene 9: outro (4 steps: 0..3)
# ---------------------------------------------------------------------------

def outro(draw, step, elapsed, t):
    q = progress(elapsed, 0.75)

    if step == 3:
        q1 = progress(elapsed, 0.75)
        q2 = progress(elapsed - 0.35, 0.75)
        label(draw, (640, 292), "相关给出方向，回归画出边界；", 40, color(WHITE, q1), "serif_heavy", "mm")
        label(draw, (640, 368), "真正可靠的预测，永远带着不确定性的宽度。", 40, color(GOLD, q2), "serif_heavy", "mm")
        draw.line((450, 430, 830, 430), fill=color(FAINT, q2), width=1)
        label(draw, (640, 464), "钟形之外  ·  S5E07  ·  数理统计专题", 20, color(MUTED, q2), "sans", "mm")
        return

    if step == 2:
        title(draw, "下集预告 · S5E08 试验设计与正交表", "数理统计专题收官之作（第 12 章）")
        # Draw minimalist 3D cube projection of 8 full-factorial corners, highlighting 4 L4(2^3) corners
        cx, cy = 360, 372
        dx, dy = 148, 122
        ox, oy = 68, -56
        # Vertices (a, b, c) in {0, 1}^3
        def vpos(a, b, c):
            return (cx + (a - 0.5) * dx + c * ox, cy - (b - 0.5) * dy + c * oy)

        edges = [
            ((0,0,0),(1,0,0)), ((0,1,0),(1,1,0)), ((0,0,0),(0,1,0)), ((1,0,0),(1,1,0)),
            ((0,0,1),(1,0,1)), ((0,1,1),(1,1,1)), ((0,0,1),(0,1,1)), ((1,0,1),(1,1,1)),
            ((0,0,0),(0,0,1)), ((1,0,0),(1,0,1)), ((0,1,0),(0,1,1)), ((1,1,0),(1,1,1)),
        ]
        l4_corners = {(0,0,0), (0,1,1), (1,0,1), (1,1,0)}

        def _paint_cube(d, m, s):
            for u, v in edges:
                d.line((*m(*vpos(*u)), *m(*vpos(*v))), fill=(*FAINT, 210), width=2 * s)
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        p = m(*vpos(a, b, c))
                        in_l4 = (a, b, c) in l4_corners
                        rr = (10 if in_l4 else 6) * s
                        col = GOLD if in_l4 else BLUE
                        d.ellipse((p[0] - rr, p[1] - rr, p[0] + rr, p[1] + rr), fill=(*col, int((240 if in_l4 else 110) * q)))

        aa_overlay(draw, (180, 210, 560, 520), _paint_cube)
        label(draw, (370, 514), "全因子 8 个点 vs 正交表 L4(2³) 的 4 个点", 19, GOLD, "sans_bold", "mm")

        rx = 610
        label(draw, (rx, 248), "三个二水平因素有 8 种搭配，", 28, WHITE, "serif_heavy")
        label(draw, (rx, 296), "只做 4 种，究竟能看出什么？", 28, GOLD, "serif_heavy")
        label(draw, (rx, 364), "· 区组随机化与正交安排", 21, BLUE, "sans")
        label(draw, (rx, 404), "· 主效应直观分析与 AB 交互混杂", 21, MINT, "sans")
        label(draw, (rx, 444), "· 为什么没有独立重复就估不出误差", 21, CORAL, "sans")
        footer(draw, "从样本到结论 · 第八集收官，敬请期待")
        return

    # Steps 0..1: Three-tier knowledge map
    title(draw, "第 11 章知识地图：从相关到多元回归", "一步步把散点图翻译成带精度边界的预测方程")
    cards = [
        ("§11.1 相关分析", BLUE, r"r = \frac{L_{xy}}{\sqrt{L_{xx} L_{yy}}}", "无量纲余弦紧密度 · 对称 · 警惕非线性与因果"),
        ("§11.2 一元线性回归", GOLD, r"\hat{\beta}_1 = r \cdot \frac{s_y}{s_x}", "残差自由度 n−2 · 斜率 t 区间 · 均值 CI vs 个体 PI"),
        ("§11.3 多元线性回归", MINT, r"\hat{Y} = \hat{\beta}_0 + \hat{\beta}_1 X + \hat{\beta}_2 I_L + \hat{\beta}_3 I_H", "控制基线协变量 · 误差缩减 · 读出调整后组别效应"),
    ]
    n_show = 2 if step == 0 else 3
    for i in range(n_show):
        head, col, eq, desc = cards[i]
        yy = 224 + i * 112
        bar_a = q if (i == n_show - 1) else 1.0
        draw.line((94, yy, 94, yy + 74), fill=color(col, bar_a), width=5)
        label(draw, (118, yy + 2), head, 26, color(col, bar_a), "sans_bold")
        math_tx(draw, 430, yy + 18, eq, size=24, fill=color(WHITE, bar_a), anchor="lm")
        label(draw, (118, yy + 48), desc, 20, color(MUTED, bar_a), "sans")
    footer(draw, "相关看紧密度，回归画预测线，多元调整让效应剥离混杂")
