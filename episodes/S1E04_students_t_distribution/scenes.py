r"""12-Scene 1080p 3Blue1Brown-style pure pitch-black mathematical cinema for:
S1E04 "小样本的逆袭：戈塞特与 t 分布" (钟形之外 · BeyondTheBell)

Round-2 publication polish:
- Zero LaTeX command leakage: Unicode ∼ / ⊥, \quad\quad, \to, \text{...}, zero \!
- Zero missing-glyph tofu boxes across every CJK & math label (all sub/superscripts rendered via math_typeset)
- Exact dynamic descent measurement in eq_stack() guaranteeing >=20px clearance below sums/fractions
- Sub-pixel exact σ-cancellation slashes measured via measure_math_expr()
- Analytical boundary clipping in draw_curve_with_fill() (zero flat-clipped tops on χ²_1 or flat floor on log normal)
- Centered 3D geometry with generous headroom/footroom; clean non-overlapping CI & patient annotations
- Subtle foreground-only CameraRig + micro ambient drift eliminating all >3s freeze-frame warnings while keeping top rail, Little σ, and subtitles rock-steady
"""
import math
from bisect import bisect_right
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

import cinekit as ck
from cinekit.easing import ColorRGB, clamp, ease_in_out_cubic, ease_out_cubic, lerp, smoothstep
from cinekit.math_typeset import _measure_nodes, _parse_math_ast

from math_helpers import (
    AI_SEEDS_CI_T,
    AI_SEEDS_CI_Z,
    AI_SEEDS_DIFFS,
    AI_SEEDS_MEAN,
    AI_SEEDS_SD,
    AI_SEEDS_SE,
    AI_SEEDS_T,
    CUSHNY_CI_T,
    CUSHNY_CI_Z,
    CUSHNY_DIFFS,
    CUSHNY_MEAN,
    CUSHNY_SD,
    CUSHNY_SE,
    CUSHNY_T,
    DMD_CI,
    DMD_MEAN,
    DMD_N,
    DMD_NU,
    DMD_P,
    DMD_T_CRIT,
    chi2_pdf,
    gosset_750_cards,
    helmert_q3,
    mc_coverage_waterfall,
    mc_n4_z_vs_t,
    normal_pdf,
    project_3d,
    slerp_rotation_to_helmert,
    sphere_cloud_3d,
    t_pdf,
)
from portraits import portrait_frame

WIDTH, HEIGHT = 1920, 1080

# Strict 3Blue1Brown pitch-black semantic palette
PITCH_BLACK: ColorRGB = (0, 0, 0)
WHITE: ColorRGB = (246, 249, 254)
SOFT_WHITE: ColorRGB = (206, 215, 228)
MUTED: ColorRGB = (154, 170, 194)
FAINT: ColorRGB = (58, 72, 94)
ICE_BLUE: ColorRGB = (116, 206, 248)
ICE_BRIGHT: ColorRGB = (192, 236, 255)
GOLD: ColorRGB = (248, 198, 96)
GOLD_BRIGHT: ColorRGB = (255, 230, 162)
CORAL: ColorRGB = (242, 98, 96)
CORAL_BRIGHT: ColorRGB = (255, 168, 160)
MINT: ColorRGB = (108, 224, 178)
VIOLET: ColorRGB = (176, 146, 248)

MATH_COLORS = {
    "σ": (*CORAL, 255),
    "S": (*CORAL, 255),
    "χ": (*CORAL, 255),
    "V": (*CORAL, 255),
    "n": (*ICE_BLUE, 255),
    "ν": (*ICE_BLUE, 255),
    "μ": (*GOLD, 255),
    "Z": (*GOLD, 255),
    "T": (*GOLD, 255),
}


def _fade_col(col: ColorRGB, alpha: float) -> ColorRGB:
    a = clamp(alpha, 0.0, 1.0)
    return (round(col[0] * a), round(col[1] * a), round(col[2] * a))


def _math_cmap(alpha: float = 1.0, active: bool = True) -> Dict[str, Tuple[int, int, int, int]]:
    ai = int(round(255 * clamp(alpha, 0.0, 1.0)))
    if active:
        return {k: (v[0], v[1], v[2], ai) for k, v in MATH_COLORS.items()}
    return {
        "σ": (205, 118, 118, ai),
        "S": (205, 118, 118, ai),
        "χ": (205, 118, 118, ai),
        "V": (205, 118, 118, ai),
        "n": (124, 182, 214, ai),
        "ν": (124, 182, 214, ai),
        "μ": (212, 180, 110, ai),
        "Z": (212, 180, 110, ai),
        "T": (212, 180, 110, ai),
    }


# ---------------------------------------------------------------------------
# Crisp Primitives & Supersampled Antialiased Overlays
# ---------------------------------------------------------------------------


def txt(
    draw: ImageDraw.ImageDraw, xy, text: str, size: int, fill: ColorRGB = WHITE, role: str = "sans_med", anchor: str = "lt",
    stroke_width: int = 0,
):
    font = ck.get_font(role, size)
    sk = {"stroke_width": stroke_width, "stroke_fill": (0, 0, 0)} if stroke_width else {}
    if "ν" not in text:
        draw.text(xy, text, font=font, fill=fill, anchor=anchor, **sk)
        return
    # CJK sans fonts draw ν almost identical to v: render every ν as a larger serif-italic math glyph.
    parts = text.split("ν")
    nu_font = ck.get_font("math_it", int(round(size * 1.16)))
    nu_w = draw.textlength("ν", font=nu_font) + 3.0
    widths = [draw.textlength(p, font=font) if p else 0.0 for p in parts]
    total = sum(widths) + nu_w * (len(parts) - 1)
    h_a, v_a = anchor[0], anchor[1]
    x = xy[0] - (0.0 if h_a == "l" else total / 2.0 if h_a == "m" else total)
    sample = text.replace("ν", "n")
    base_y = xy[1] + font.getbbox(sample, anchor="l" + v_a)[3] - font.getbbox(sample, anchor="ls")[3]
    nu_col = fill
    if max(fill) - min(fill) < 60:
        k = max(fill) / 246.0
        nu_col = (round(ICE_BLUE[0] * k), round(ICE_BLUE[1] * k), round(ICE_BLUE[2] * k))
    for i, p in enumerate(parts):
        if p:
            draw.text((x, base_y), p, font=font, fill=fill, anchor="ls", **sk)
            x += widths[i]
        if i < len(parts) - 1:
            draw.text((x + 1.0, base_y), "ν", font=nu_font, fill=nu_col, anchor="ls", **sk)
            x += nu_w


def heading(draw: ImageDraw.ImageDraw, title: str, subtitle: str = "", right_tag: str = ""):
    txt(draw, (104, 68), title, 52, WHITE, "serif_heavy", "lt")
    if subtitle:
        txt(draw, (106, 136), subtitle, 27, MUTED, "sans_med", "lt")
    if right_tag:
        txt(draw, (1730, 92), right_tag, 25, MUTED, "sans_med", "rt")


def math_eq(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    expr: str,
    size: int = 44,
    fill: ColorRGB = WHITE,
    alpha: float = 1.0,
    anchor: str = "lm",
    active: bool = True,
    use_semantic: bool = True,
):
    a = clamp(alpha, 0.0, 1.0)
    if a <= 0.01:
        return (0.0, 0.0)
    rgba = (fill[0], fill[1], fill[2], int(round(255 * a)))
    cmap = _math_cmap(a, active=active) if use_semantic else None
    return ck.draw_math_expr(draw, xy, expr, size=size, fill=rgba, anchor=anchor, color_map=cmap)


def eq_stack(
    draw: ImageDraw.ImageDraw,
    entries: Sequence[str],
    active_idx: int,
    x: float,
    y_top: float,
    size: int,
    elapsed: float,
    captions: Optional[Sequence[str]] = None,
    block_gap: float = 34.0,
    cap_size: int = 23,
):
    """Render stacked math equations using TRUE measured ascent/descent so captions never touch sums or fractions."""
    shown = min(len(entries), active_idx + 1)
    cursor_y = y_top
    for i in range(shown):
        is_cur = i == active_idx
        a = smoothstep(0.0, 0.45, elapsed) if is_cur else 0.72
        col = WHITE if is_cur else MUTED
        nodes = _parse_math_ast(entries[i])
        _, asc, desc = _measure_nodes(draw, nodes, size)
        mid_y = cursor_y + asc
        # Draw using top anchor ("la")? Use "lm" with exact computed mid_y = cursor_y + asc - (asc-desc)/2
        # Recall draw_math_expr for "lm" places visual center at pos_y => top = pos_y - (asc+desc)/2, bottom = pos_y + (asc+desc)/2
        center_y = cursor_y + 0.5 * (asc + desc)
        math_eq(draw, (x, center_y), entries[i], size=size, fill=col, alpha=a, anchor="lm", active=is_cur)
        bottom_y = cursor_y + asc + desc
        if captions and i < len(captions) and captions[i]:
            cap_col = GOLD if is_cur else (168, 180, 200)
            cap_y = bottom_y + 14.0
            txt(draw, (x + 2, cap_y), captions[i], cap_size, _fade_col(cap_col, a), "sans_med", "lt")
            cursor_y = cap_y + cap_size + 5.0 + block_gap
        else:
            cursor_y = bottom_y + block_gap


def aa_overlay(canvas: Image.Image, box: Tuple[float, float, float, float], painter, scale: int = 2):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(WIDTH, x1), min(HEIGHT, y1)
    if x1 <= x0 or y1 <= y0:
        return
    w, h = x1 - x0, y1 - y0
    hi = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    painter(d, lambda px, py: ((px - x0) * scale, (py - y0) * scale), scale)
    lo = hi.resize((w, h), Image.Resampling.LANCZOS)
    canvas.alpha_composite(lo, (x0, y0))


def draw_axis_x(draw: ImageDraw.ImageDraw, box: Tuple[float, float, float, float], ticks: Sequence[Tuple[float, str]], unit: str = ""):
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y1), fill=FAINT, width=2)
    for frac, lbl in ticks:
        x = x0 + (x1 - x0) * frac
        draw.line((x, y1, x, y1 + 10), fill=FAINT, width=2)
        txt(draw, (x, y1 + 36), lbl, 23, MUTED, "math", "ms")
    if unit:
        txt(draw, (x1, y1 + 64), unit, 22, MUTED, "sans_med", "rt")


def _clip_curve_segments(xs: np.ndarray, ys: np.ndarray, y_lo: float, y_hi: float) -> List[List[Tuple[float, float]]]:
    """Split polyline cleanly at y in [y_lo, y_hi] with linear boundary interpolation (zero flat clipping)."""
    segments: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []

    def inside(yv: float) -> bool:
        return y_lo <= yv <= y_hi

    def interp_cross(x_a: float, y_a: float, x_b: float, y_b: float, y_bound: float) -> Tuple[float, float]:
        dy = y_b - y_a
        if abs(dy) < 1e-12:
            return x_b, y_bound
        f = clamp((y_bound - y_a) / dy, 0.0, 1.0)
        return x_a + f * (x_b - x_a), y_bound

    n = len(xs)
    for i in range(n):
        xi, yi = float(xs[i]), float(ys[i])
        in_cur = inside(yi)
        if i == 0:
            if in_cur:
                cur.append((xi, yi))
            continue
        xp, yp = float(xs[i - 1]), float(ys[i - 1])
        in_prev = inside(yp)
        if in_prev and in_cur:
            cur.append((xi, yi))
        elif in_prev and not in_cur:
            yb = y_hi if yi > y_hi else y_lo
            cur.append(interp_cross(xp, yp, xi, yi, yb))
            if len(cur) >= 2:
                segments.append(cur)
            cur = []
        elif not in_prev and in_cur:
            yb = y_hi if yp > y_hi else y_lo
            cur = [interp_cross(xp, yp, xi, yi, yb), (xi, yi)]
    if len(cur) >= 2:
        segments.append(cur)
    return segments


def draw_curve_with_fill(
    canvas: Image.Image,
    box: Tuple[float, float, float, float],
    xs: np.ndarray,
    ys: np.ndarray,
    x_min: float,
    x_max: float,
    y_max: float,
    col: ColorRGB,
    alpha: float = 1.0,
    width: float = 3.5,
    fill_alpha: float = 0.0,
    shade_range: Optional[Tuple[float, float]] = None,
    shade_col: Optional[ColorRGB] = None,
    shade_alpha: float = 0.28,
    progress: float = 1.0,
    dashed: bool = False,
    y_min: float = 0.0,
):
    a = clamp(alpha, 0.0, 1.0)
    p = clamp(progress, 0.0, 1.0)
    if a <= 0.01 or p <= 0.01:
        return
    x0, y0, x1, y1 = box
    w_box = x1 - x0
    h_box = y1 - y0
    y_span = max(1e-9, y_max - y_min)

    def to_xy(xv: float, yv: float) -> Tuple[float, float]:
        px = x0 + (xv - x_min) / max(1e-9, x_max - x_min) * w_box
        py = y1 - ((yv - y_min) / y_span) * h_box
        return px, py

    k_max = max(2, int(round(len(xs) * p)))
    xs_sub = xs[:k_max]
    ys_sub = ys[:k_max]
    raw_segs = _clip_curve_segments(xs_sub, ys_sub, y_min, y_max)
    if not raw_segs:
        return

    def _paint(d: ImageDraw.ImageDraw, m, s: int):
        for seg_xy in raw_segs:
            pts = [to_xy(xv, yv) for xv, yv in seg_xy]
            if fill_alpha > 0.005 and len(pts) >= 2:
                poly = [m(pts[0][0], y1), *[m(px, py) for px, py in pts], m(pts[-1][0], y1)]
                d.polygon(poly, fill=(*col, int(round(255 * fill_alpha * a))))

        if shade_range is not None:
            sl, sr = shade_range
            sc = shade_col or col
            mask = (xs_sub >= sl) & (xs_sub <= sr) & (ys_sub >= y_min) & (ys_sub <= y_max)
            idx = np.where(mask)[0]
            if len(idx) >= 2:
                spts = [to_xy(float(xs_sub[i]), float(ys_sub[i])) for i in idx]
                poly = [m(spts[0][0], y1), *[m(px, py) for px, py in spts], m(spts[-1][0], y1)]
                d.polygon(poly, fill=(*sc, int(round(255 * shade_alpha * a))))

        for seg_xy in raw_segs:
            pts = [to_xy(xv, yv) for xv, yv in seg_xy]
            if dashed:
                step = 6
                for i in range(0, len(pts) - 2, step * 2):
                    chunk = [m(px, py) for px, py in pts[i : i + step]]
                    if len(chunk) >= 2:
                        d.line(chunk, fill=(*col, int(round(255 * a))), width=max(1, round(width * s)), joint="curve")
            else:
                d.line([m(px, py) for px, py in pts], fill=(*col, int(round(85 * a))), width=max(2, round((width + 4.0) * s)), joint="curve")
                d.line([m(px, py) for px, py in pts], fill=(*col, int(round(255 * a))), width=max(1, round(width * s)), joint="curve")

    aa_overlay(canvas, (x0 - 10, y0 - 12, x1 + 10, y1 + 10), _paint, scale=2)


def draw_histogram_bars(
    draw: ImageDraw.ImageDraw,
    box: Tuple[float, float, float, float],
    edges: np.ndarray,
    heights: np.ndarray,
    x_min: float,
    x_max: float,
    y_max: float,
    fill_core: ColorRGB,
    fill_top: ColorRGB,
    tail_cut: Optional[float] = None,
    tail_col: ColorRGB = CORAL,
    reveal: float = 1.0,
):
    x0, y0, x1, y1 = box
    span = x_max - x_min
    h_box = y1 - y0
    r = clamp(reveal, 0.0, 1.0)
    for i, val in enumerate(heights):
        e0, e1 = float(edges[i]), float(edges[i + 1])
        mid = 0.5 * (e0 + e1)
        if e1 <= x_min or e0 >= x_max:
            continue
        bh = h_box * clamp(val / max(1e-9, y_max), 0.0, 1.0) * r
        if bh < 1.0:
            continue
        bx0 = round(x0 + (max(x_min, e0) - x_min) / span * (x1 - x0) + 1)
        bx1 = round(x0 + (min(x_max, e1) - x_min) / span * (x1 - x0) - 1)
        if bx1 <= bx0:
            continue
        is_tail = tail_cut is not None and abs(mid) >= tail_cut
        fc = (round(tail_col[0] * 0.55), round(tail_col[1] * 0.42), round(tail_col[2] * 0.45)) if is_tail else fill_core
        ft = tail_col if is_tail else fill_top
        top_y = round(y1 - bh)
        draw.rectangle((bx0, top_y, bx1, round(y1) - 1), fill=fc)
        draw.line((bx0, top_y, bx1, top_y), fill=ft, width=2)


def draw_arrow_aa(d: ImageDraw.ImageDraw, p0: Tuple[float, float], p1: Tuple[float, float], fill_rgba, width: int, head: float):
    d.line((*p0, *p1), fill=fill_rgba, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    w1 = (p1[0] - head * math.cos(ang - 0.42), p1[1] - head * math.sin(ang - 0.42))
    w2 = (p1[0] - head * math.cos(ang + 0.42), p1[1] - head * math.sin(ang + 0.42))
    d.polygon([p1, w1, w2], fill=fill_rgba)


# ---------------------------------------------------------------------------
# Scene 01: 1908 Dublin Guinness Brewery & Karl Pearson
# ---------------------------------------------------------------------------


def scene_guinness(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    if step <= 3:
        a_name = smoothstep(0.0, 0.55, elapsed) if step == 0 else 1.0
        txt(draw, (104, 66), "威廉·西利·戈塞特", 44, _fade_col(WHITE, a_name), "serif_heavy")
        txt(draw, (106, 124), "WILLIAM SEALY GOSSET   ·   1876–1937", 22, _fade_col(GOLD, a_name), "math")
        txt(draw, (106, 876), "肖像：约 1908 年，Wikimedia Commons 公有领域", 19, _fade_col(MUTED, a_name), "sans_med")

        if step == 0:
            a = smoothstep(0.0, 0.6, elapsed)
            txt(draw, (970, 150), "上一集的大样本世界", 42, _fade_col(WHITE, a), "serif_heavy")
            txt(draw, (972, 212), "中心极限定理 + 斯卢茨基定理", 26, _fade_col(MUTED, a), "sans_med")
            box = (975, 305, 1715, 615)
            xs = np.linspace(-4.0, 4.0, 220)
            ys = normal_pdf(xs)
            draw_curve_with_fill(
                canvas, box, xs, ys, -4.0, 4.0, 0.44, GOLD, alpha=a, width=3.5,
                shade_range=(-1.96, 1.96), shade_col=GOLD, shade_alpha=0.20 + 0.04 * math.sin(t * 2.1),
                progress=ease_out_cubic(smoothstep(0.1, 1.6, elapsed)),
            )
            draw_axis_x(draw, box, ((0.0, "−4"), (0.255, "−1.96"), (0.5, "0"), (0.745, "+1.96"), (1.0, "+4")))
            txt(draw, (1345, 512), "95%", 38, _fade_col(GOLD, a), "math_bold", "mm")
            math_eq(draw, (1345, 735), r"n = 1000 \quad\Rightarrow\quad \bar X \pm 1.96\,\frac{S}{\sqrt{n}}", size=42, fill=WHITE, alpha=a, anchor="mm")
            return

        if step == 1:
            a = smoothstep(0.0, 0.55, elapsed)
            txt(draw, (970, 190), "如果样本只有 4 个呢？", 50, _fade_col(WHITE, a), "serif_heavy")
            math_eq(draw, (975, 342), r"n = 1000", size=44, fill=MUTED, alpha=a, anchor="lm")
            math_eq(draw, (1205, 342), r"\to", size=48, fill=GOLD, alpha=a, anchor="lm")
            math_eq(draw, (1315, 342), r"n = 4", size=68, fill=ICE_BLUE, alpha=a, anchor="lm")
            ys_bar = 522
            draw.line((985, ys_bar, 1705, ys_bar), fill=FAINT, width=2)
            pts = (1135, 1290, 1410, 1590)
            def _paint_4(d, m, s):
                for i, px in enumerate(pts):
                    wob = 12.0 * math.sin(t * 2.2 + i * 1.4)
                    cx, cy = m(px + wob, ys_bar)
                    r = 14 * s
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*ICE_BLUE, round(240 * a)))
                    rr = (24 + 6 * math.sin(t * 3.0 + i)) * s
                    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(*ICE_BLUE, round(110 * a)), width=2 * s)
            aa_overlay(canvas, (970, 468, 1720, 578), _paint_4)
            math_eq(draw, (1345, 690), r"\bar X \pm 1.96\,\frac{S}{\sqrt{4}} \quad\text{还能站得住脚吗？}", size=38, fill=CORAL, alpha=a, anchor="mm")
            return

        a = smoothstep(0.0, 0.5, elapsed) if step == 2 else 1.0
        txt(draw, (970, 128), "1908 · 都柏林", 56, _fade_col(GOLD, a), "serif_heavy")
        txt(draw, (972, 204), "吉尼斯黑啤厂 · 大麦与酵母质检", 32, _fade_col(WHITE, a), "sans_bold")
        txt(draw, (972, 254), "酿造周期长、成本高，每批往往仅测 n = 4 组", 26, _fade_col(MUTED, a), "sans_med")

        box = (980, 340, 1710, 620)
        xs = np.linspace(-4.5, 4.5, 240)
        ys_norm = normal_pdf(xs)
        ys_t3 = t_pdf(xs, 3.0)
        draw_curve_with_fill(canvas, box, xs, ys_norm, -4.5, 4.5, 0.45, GOLD, alpha=0.85, width=3.0, dashed=(step == 3))
        if step == 3:
            a3 = smoothstep(0.0, 0.85, elapsed)
            pulse = 0.28 + 0.09 * math.sin(t * 2.8)
            draw_curve_with_fill(
                canvas, box, xs, ys_t3, -4.5, 4.5, 0.45, CORAL, alpha=a3, width=3.8,
                shade_range=(1.96, 4.5), shade_col=CORAL, shade_alpha=pulse,
            )
            draw_curve_with_fill(
                canvas, box, xs, ys_t3, -4.5, 4.5, 0.45, CORAL, alpha=a3, width=0.1,
                shade_range=(-4.5, -1.96), shade_col=CORAL, shade_alpha=pulse,
            )
            txt(draw, (1700, 354), "真实小样本尾部远厚于正态", 25, _fade_col(CORAL, a3), "sans_bold", "rt")
            txt(draw, (980, 718), "直接拿 S 替换 σ 再套 1.96，酒厂里频频错判", 29, _fade_col(CORAL_BRIGHT, a3), "sans_bold")
        else:
            batch_vals = (-1.15, -0.35, 0.45, 1.35)
            def _paint_dots(d, m, s):
                for idx, bv in enumerate(batch_vals):
                    px = 980 + (bv + 4.5) / 9.0 * 730 + 10.0 * math.sin(t * 1.9 + idx)
                    py = 620
                    cx, cy = m(px, py)
                    d.line((*m(px, py - 85), *m(px, py)), fill=(*ICE_BLUE, 155), width=2 * s)
                    r = 10 * s
                    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*ICE_BLUE, 255))
            aa_overlay(canvas, (970, 510, 1720, 645), _paint_dots)
            txt(draw, (980, 718), "大样本渐近理论，面对 n = 4 束手无策", 29, _fade_col(SOFT_WHITE, a), "sans_med")
        draw_axis_x(draw, box, ((0.0, "−4"), (0.282, "−1.96"), (0.5, "0"), (0.718, "+1.96"), (1.0, "+4")))
        return

    # Steps 4–6: Karl Pearson right half portrait
    a_p = smoothstep(0.0, 0.55, elapsed) if step == 4 else 1.0
    txt(draw, (1735, 66), "卡尔·皮尔逊", 44, _fade_col(WHITE, a_p), "serif_heavy", "rt")
    txt(draw, (1735, 124), "KARL PEARSON   ·   1857–1936", 22, _fade_col(GOLD, a_p), "math", "rt")
    txt(draw, (1710, 876), "肖像：1910 年影印版，Wikimedia Commons 公有领域", 19, _fade_col(MUTED, a_p), "sans_med", "rt")

    if step == 4:
        a = smoothstep(0.0, 0.6, elapsed)
        txt(draw, (104, 118), "1906–1907 · 伦敦进修", 52, _fade_col(GOLD, a), "serif_heavy")
        txt(draw, (106, 194), "戈塞特赴伦敦大学学院，师从卡尔·皮尔逊", 30, _fade_col(WHITE, a), "sans_med")
        txt(draw, (106, 250), "1900 年：皮尔逊在《哲学杂志》提出卡方分布", 27, _fade_col(CORAL_BRIGHT, a), "sans_med")
        box = (116, 335, 920, 660)
        vs = np.linspace(0.05, 18.0, 260)
        for idx, (nu, col) in enumerate(((3, CORAL), (6, ICE_BLUE), (9, GOLD))):
            draw_curve_with_fill(
                canvas, box, vs, chi2_pdf(vs, nu), 0.0, 18.0, 0.28, col,
                alpha=a * (0.86 + 0.14 * math.sin(t * 2.0 + idx)), width=3.2, fill_alpha=0.10,
                progress=ease_out_cubic(smoothstep(0.15, 1.8, elapsed)),
            )
        draw_axis_x(draw, box, ((0.0, "0"), (1/3, "6"), (2/3, "12"), (1.0, "18")), unit="χ²")
        math_eq(draw, (116, 775), r"\chi^2_\nu = Z_1^2 + Z_2^2 + \cdots + Z_\nu^2", size=44, fill=WHITE, alpha=a, anchor="lm")
        return

    if step == 5:
        a = smoothstep(0.0, 0.55, elapsed)
        txt(draw, (104, 108), "早于计算机 40 年的手工蒙特卡洛", 46, _fade_col(WHITE, a), "serif_heavy")
        txt(draw, (106, 178), "3,000 名罪犯左手中指卡片 → 洗牌抽成 750 组 (n = 4)", 27, _fade_col(ICE_BLUE, a), "sans_med")
        edges, hist = gosset_750_cards()
        rev = ease_out_cubic(smoothstep(0.15, 2.6, elapsed))
        box = (116, 315, 920, 680)
        draw_histogram_bars(draw, box, edges, hist, -5.0, 5.0, 0.45, (44, 96, 138), ICE_BLUE, tail_cut=2.2, tail_col=CORAL, reveal=rev)
        xs = np.linspace(-5.0, 5.0, 220)
        draw_curve_with_fill(canvas, box, xs, t_pdf(xs, 3.0), -5.0, 5.0, 0.45, GOLD, alpha=smoothstep(1.2, 2.6, elapsed), width=3.6)
        draw_axis_x(draw, box, ((0.0, "−5"), (0.25, "−2.5"), (0.5, "0"), (0.75, "+2.5"), (1.0, "+5")))
        n_groups = int(round(750 * rev))
        txt(draw, (116, 250), f"已核算分组：{n_groups} / 750 组（每组 4 张卡）", 26, GOLD, "sans_bold")
        txt(draw, (116, 770), "经验直方图与理论小样本曲线高度吻合（Student, 1908）", 26, MUTED, "sans_med")
        return

    a1 = smoothstep(0.0, 0.55, elapsed)
    a2 = smoothstep(1.0, 1.8, elapsed)
    # Fixed CRITICAL #1: use sans_bold (has CJK "年" and "月") instead of math_bold!
    txt(draw, (104, 128), "1908 年 3 月 · Biometrika, Vol. 6", 30, _fade_col(GOLD, a1), "sans_bold")
    txt(draw, (104, 206), "The Probable Error of a Mean", 54, _fade_col(WHITE, a1), "serif_heavy")
    txt(draw, (104, 286), "署名：\"Student\"（学生）", 38, _fade_col(ICE_BLUE, a1), "serif_heavy")
    draw.line((104, 364, 920, 364), fill=_fade_col(FAINT, a1), width=2)
    txt(draw, (104, 408), "酒厂保密禁令下的笔名，成就现代小样本统计学基石", 28, _fade_col(SOFT_WHITE, a2), "sans_med")
    box = (116, 492, 920, 742)
    xs = np.linspace(-4.5, 4.5, 220)
    draw_curve_with_fill(canvas, box, xs, normal_pdf(xs), -4.5, 4.5, 0.44, MUTED, alpha=0.65 * a2, width=2.4, dashed=True)
    draw_curve_with_fill(
        canvas, box, xs, t_pdf(xs, 3.0), -4.5, 4.5, 0.44, GOLD, alpha=a2, width=3.8, fill_alpha=0.14 + 0.04 * math.sin(t * 2.2),
        progress=ease_out_cubic(smoothstep(0.7, 2.5, elapsed)),
    )
    draw_axis_x(draw, box, ((0.0, "−4"), (0.5, "0"), (1.0, "+4")))
    txt(draw, (116, 818), "这就是今天席卷科学界的“学生 t 分布”", 30, _fade_col(GOLD, a2), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 02: Modern AI 4-Seed Trap Hook
# ---------------------------------------------------------------------------


def scene_seeds_hook(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "只跑 4 颗随机种子，能直接套 1.96 吗？", "大模型微调 / 强化学习配对评测（改进方案 − 基线）", "示意数据 · n = 4")

    col_xs = (250, 560, 870, 1180)
    base_y = 430
    draw.line((110, base_y, 1340, base_y), fill=FAINT, width=2)
    for i, val in enumerate(AI_SEEDS_DIFFS):
        rev = smoothstep(0.15 * i, 0.15 * i + 0.55, elapsed) if step == 0 else 1.0
        if step == 1:
            rev = ease_out_cubic(smoothstep(0.18 * i, 0.18 * i + 0.65, elapsed))
        cx = col_xs[i]
        bar_h = (val / 2.6) * 165.0 * (rev if step >= 1 else 0.15 * rev)
        if step >= 1 and bar_h > 2:
            top_y = round(base_y - bar_h)
            draw.rectangle((cx - 42, top_y, cx + 42, base_y - 1), fill=(32, 74, 108))
            draw.line((cx - 42, top_y, cx + 42, top_y), fill=ICE_BLUE, width=3)
            txt(draw, (cx, top_y - 24), f"+{val:.1f}%", 32, ICE_BRIGHT, "math_bold", "mb")
        else:
            r = 12 + 3 * math.sin(t * 2.5 + i)
            draw.ellipse((cx - r, base_y - 68 - r, cx + r, base_y - 68 + r), outline=ICE_BLUE, width=2)
            txt(draw, (cx, base_y - 108), "?", 34, MUTED, "math_bold", "mm")
        txt(draw, (cx, base_y + 34), f"Seed {i + 1}", 25, MUTED, "math", "mm")

    if step >= 2:
        a2 = smoothstep(0.0, 0.55, elapsed) if step == 2 else 1.0
        draw.line((1375, 225, 1375, 465), fill=FAINT, width=2)
        txt(draw, (1415, 232), "4 颗种子汇总", 26, _fade_col(MUTED, a2), "sans_med")
        math_eq(draw, (1415, 305), r"\bar d = +1.10", size=44, fill=GOLD, alpha=a2, anchor="lm")
        math_eq(draw, (1415, 375), r"S_d = 0.829", size=38, fill=CORAL, alpha=a2, anchor="lm")
        math_eq(draw, (1415, 442), r"\text{SE} = 0.414", size=38, fill=WHITE, alpha=a2, anchor="lm")

    ax_box = (160, 560, 1660, 770)
    x0, y0, x1, y1 = ax_box
    def px(v: float) -> float:
        return x0 + (v - (-1.0)) / 4.0 * (x1 - x0)

    draw_axis_x(draw, ax_box, ((0.0, "−1.0"), (0.25, "0"), (0.5, "+1.0"), (0.75, "+2.0"), (1.0, "+3.0")), unit="百分点")
    zero_x = px(0.0)
    zero_col = CORAL if step == 3 else (96, 112, 134)
    draw.line((zero_x, 540, zero_x, y1), fill=zero_col, width=3 if step == 3 else 2)
    txt(draw, (zero_x, 526), "无提升 (0)", 23, zero_col, "sans_med", "mb")

    if step >= 2:
        exp_a = ease_out_cubic(smoothstep(0.5, 1.8, elapsed)) if step == 2 else 1.0
        lo = lerp(AI_SEEDS_MEAN, AI_SEEDS_CI_Z[0], exp_a)
        hi = lerp(AI_SEEDS_MEAN, AI_SEEDS_CI_Z[1], exp_a)
        cy = 670
        def _paint_ci(d, m, s):
            d.line((*m(px(lo), cy), *m(px(hi), cy)), fill=(*GOLD, 245), width=6 * s)
            for xv in (lo, hi):
                d.line((*m(px(xv), cy - 18), *m(px(xv), cy + 18)), fill=(*GOLD, 245), width=4 * s)
            mx, my = m(px(AI_SEEDS_MEAN), cy)
            r = 10 * s
            d.ellipse((mx - r, my - r, mx + r, my + r), fill=(*WHITE, 255))
        aa_overlay(canvas, (x0 - 20, 620, x1 + 20, 730), _paint_ci)
        txt(draw, (px(AI_SEEDS_CI_Z[0]), cy - 38), "+0.29", 28, _fade_col(GOLD, exp_a), "math_bold", "mb")
        txt(draw, (px(AI_SEEDS_CI_Z[1]), cy - 38), "+1.91", 28, _fade_col(GOLD, exp_a), "math_bold", "mb")
        txt(draw, (px(AI_SEEDS_MEAN), cy + 36), "按正态 1.96 展开的区间", 25, _fade_col(GOLD, exp_a), "sans_med", "mt")

    if step == 3:
        a3 = smoothstep(0.0, 0.45, elapsed)
        pulse = 0.92 + 0.08 * math.sin(t * 3.0)
        txt(draw, (960, 868), "看似完全避开了零——可 n = 4 时，1.96 这把尺子够宽吗？", 32, _fade_col(CORAL_BRIGHT, a3 * pulse), "sans_bold", "mm")


# ---------------------------------------------------------------------------
# Scene 03: Wobbling Denominator S & Heavy Tails (20,000-Trial MC)
# ---------------------------------------------------------------------------


def scene_wobble(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "换成样本标准差 S，尾巴为什么瞬间变肥？", "20,000 轮正态总体抽样模拟（每轮仅抽 n = 4 个观测）", "模拟演示")

    edges, h_z, h_t, mini_samples, tail_t_pct = mc_n4_z_vs_t()
    xs = np.linspace(-6.0, 6.0, 320)
    ys_norm = normal_pdf(xs)
    ys_t3 = t_pdf(xs, 3.0)

    box = (110, 250, 1020, 780)
    if step == 0:
        rev = ease_out_cubic(smoothstep(0.1, 1.5, elapsed))
        bars = h_z
        tail_cut = None
        lbl_hist = "每轮 n = 4 的抽样分布"
    elif step == 1:
        rev = 1.0
        bars = h_z
        tail_cut = None
        lbl_hist = "已知真实 σ：Z 严丝合缝贴合标准正态"
    elif step == 2:
        rev = 1.0
        morph = ease_in_out_cubic(smoothstep(0.3, 2.2, elapsed))
        bars = (1.0 - morph) * h_z + morph * h_t
        tail_cut = 2.5 if morph > 0.35 else None
        lbl_hist = "未知 σ 换成样本标准差 S：峰降尾肥！"
    else:
        rev = 1.0
        bars = h_t
        tail_cut = 2.5
        lbl_hist = "T 统计量（自由度 ν = 3）与标准正态对比"

    draw_histogram_bars(draw, box, edges, bars, -6.0, 6.0, 0.45, (42, 92, 134), ICE_BLUE, tail_cut=tail_cut, tail_col=CORAL, reveal=rev)
    if step >= 1:
        draw_curve_with_fill(canvas, box, xs, ys_norm, -6.0, 6.0, 0.45, GOLD, alpha=0.92, width=3.4, dashed=(step >= 3))
    if step >= 2:
        a_t = smoothstep(0.9, 2.2, elapsed) if step == 2 else 1.0
        draw_curve_with_fill(
            canvas, box, xs, ys_t3, -6.0, 6.0, 0.45, CORAL, alpha=a_t, width=3.8,
            shade_range=(2.5, 6.0), shade_col=CORAL, shade_alpha=0.26 + 0.06 * math.sin(t * 2.4),
        )
        draw_curve_with_fill(
            canvas, box, xs, ys_t3, -6.0, 6.0, 0.45, CORAL, alpha=a_t, width=0.1,
            shade_range=(-6.0, -2.5), shade_col=CORAL, shade_alpha=0.26 + 0.06 * math.sin(t * 2.4),
        )
    draw_axis_x(draw, box, ((0.0, "−6"), (1/6, "−4"), (2/6, "−2"), (0.5, "0"), (4/6, "+2"), (5/6, "+4"), (1.0, "+6")))
    txt(draw, (112, 214), lbl_hist, 26, CORAL_BRIGHT if step >= 2 else GOLD, "sans_bold")

    # Right stage: clean Unicode ∼ (zero "sim" leakage!)
    math_eq(draw, (1095, 290), r"Z = \frac{\bar X - \mu}{\sigma / \sqrt{n}} \;∼\; N(0, 1)", size=40, fill=GOLD if step <= 1 else MUTED, alpha=1.0, anchor="lm", active=(step <= 1))
    if step >= 2:
        a2 = smoothstep(0.0, 0.6, elapsed) if step == 2 else 1.0
        math_eq(draw, (1095, 405), r"T = \frac{\bar X - \mu}{S / \sqrt{n}}", size=46, fill=WHITE, alpha=a2, anchor="lm", active=True)
        txt(draw, (1435, 392), "分母 S 自身在剧烈抖动", 24, _fade_col(CORAL, a2), "sans_bold")

    if step >= 3:
        if step == 3:
            idx = 3 if elapsed > 1.8 else int(elapsed * 1.4) % 3
        elif step == 4:
            idx = 4 if int(elapsed / 2.6) % 2 == 0 else 3
        else:
            idx = int(t / 1.9) % len(mini_samples)
        pts4, xb, sd, z_v, t_v = mini_samples[idx]
        is_extreme = abs(t_v) > 3.5

        draw.line((1095, 492, 1720, 492), fill=FAINT, width=1)
        tag = "极端案例：4 个点碰巧挤成一小团！" if is_extreme else "普通抽样：S 接近真实 σ"
        txt(draw, (1095, 514), tag, 25, CORAL_BRIGHT if is_extreme else ICE_BLUE, "sans_bold")

        mx0, mx1, my = 1110, 1705, 622
        def mpx(v: float) -> float:
            return mx0 + (clamp(v, -2.5, 2.5) + 2.5) / 5.0 * (mx1 - mx0)

        draw.line((mx0, my, mx1, my), fill=FAINT, width=2)
        draw.line((mpx(0.0), my - 26, mpx(0.0), my + 26), fill=GOLD, width=2)
        txt(draw, (mpx(0.0), my - 34), "μ = 0", 21, GOLD, "math", "mb")

        def _paint_mini(d, m, s):
            lo_s, hi_s = float(pts4.min()), float(pts4.max())
            d.line((*m(mpx(lo_s), my + 18), *m(mpx(hi_s), my + 18)), fill=(*CORAL, 220), width=3 * s)
            for v in pts4:
                cx, cy = m(mpx(float(v)), my)
                r = 9 * s
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*(CORAL if is_extreme else ICE_BLUE), 255))
        aa_overlay(canvas, (1090, 565, 1725, 675), _paint_mini)
        txt(draw, (1110, 680), f"样本标准差 S = {sd:.2f}σ", 27, CORAL if is_extreme else SOFT_WHITE, "sans_bold")
        txt(draw, (1435, 680), f"Z = {z_v:+.2f}   →   T = {t_v:+.2f}", 27, CORAL_BRIGHT if is_extreme else GOLD, "math_bold")

    if step >= 4:
        a4 = smoothstep(0.0, 0.55, elapsed) if step == 4 else 1.0
        txt(draw, (1095, 760), f"两万轮实测：P(|T| > 4) ≈ {tail_t_pct:.1f}%", 28, _fade_col(CORAL_BRIGHT, a4), "sans_bold")
        txt(draw, (1095, 804), "标准正态下：P(|Z| > 4) = 0.006%（相差近 500 倍）", 24, _fade_col(MUTED, a4), "sans_med")


# ---------------------------------------------------------------------------
# Scene 04: High-Dimensional Orthogonal Decomposition (Real 3D n=3 Visual)
# ---------------------------------------------------------------------------


def scene_orthogonal(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    # Fixed CRITICAL #3: zero "ℝⁿ" tofu -> clean "n 维空间"
    heading(draw, "高维空间里的正交分解", "把 n 个观测看作 n 维空间里的向量（以 n = 3 几何示意）")

    # Fixed CRITICAL #4: centered 3D plot with generous headroom below y=170 and footroom above y=840
    center = (470.0, 625.0)
    scale = 160.0
    yaw = 0.58 + 0.24 * math.sin(t * 0.42)
    pitch = 0.36 + 0.06 * math.cos(t * 0.30)

    vec_x = np.array([1.70, -0.35, 1.25], dtype=np.float64)
    xbar = float(vec_x.mean())
    vec_mean = np.array([xbar, xbar, xbar], dtype=np.float64)
    vec_res = vec_x - vec_mean

    Q = helmert_q3()
    e_p1, e_p2 = Q[1], Q[2]

    a_proj = ease_out_cubic(smoothstep(0.1, 1.1, elapsed)) if step == 1 else (1.0 if step >= 1 else 0.0)
    a_res = ease_out_cubic(smoothstep(0.1, 1.1, elapsed)) if step == 2 else (1.0 if step >= 2 else 0.0)
    a_pyth = smoothstep(0.0, 0.7, elapsed) if step == 3 else 0.0

    def _paint_3d(d, m, s):
        o = project_3d(np.zeros(3), center, scale, yaw, pitch)
        if a_res > 0.02:
            plane_pts = []
            rad = 1.38
            for k in range(48):
                ang = k * math.tau / 48.0
                pt3 = vec_mean + rad * (math.cos(ang) * e_p1 + math.sin(ang) * e_p2)
                sx, sy, _ = project_3d(pt3, center, scale, yaw, pitch)
                plane_pts.append(m(sx, sy))
            d.polygon(plane_pts, fill=(*CORAL, round(26 * a_res)), outline=(*CORAL, round(98 * a_res)))

        for ax_v in (np.array([2.0, 0, 0]), np.array([0, 2.0, 0]), np.array([0, 0, 2.0])):
            p_end = project_3d(ax_v, center, scale, yaw, pitch)
            draw_arrow_aa(d, m(o[0], o[1]), m(p_end[0], p_end[1]), (*FAINT, 210), 2 * s, 10 * s)

        if step >= 1:
            d_neg = project_3d(np.array([-0.50, -0.50, -0.50]), center, scale, yaw, pitch)
            d_pos = project_3d(np.array([1.58, 1.58, 1.58]), center, scale, yaw, pitch)
            d.line((*m(d_neg[0], d_neg[1]), *m(d_pos[0], d_pos[1])), fill=(*ICE_BLUE, round(135 * a_proj)), width=2 * s)

        if a_pyth > 0.02:
            pm_full = project_3d(vec_mean, center, scale, yaw, pitch)
            px_end_tmp = project_3d(vec_x, center, scale, yaw, pitch)
            d.polygon([m(o[0], o[1]), m(pm_full[0], pm_full[1]), m(px_end_tmp[0], px_end_tmp[1])], fill=(*GOLD, round(32 * a_pyth)))

        px_end = project_3d(vec_x, center, scale, yaw, pitch)
        draw_arrow_aa(d, m(o[0], o[1]), m(px_end[0], px_end[1]), (*WHITE, 250), 4 * s, 14 * s)

        if a_proj > 0.02:
            pm = project_3d(vec_mean * a_proj, center, scale, yaw, pitch)
            draw_arrow_aa(d, m(o[0], o[1]), m(pm[0], pm[1]), (*GOLD, round(255 * a_proj)), 5 * s, 14 * s)
            pm_full = project_3d(vec_mean, center, scale, yaw, pitch)
            if a_res < 0.99:
                d.line((*m(px_end[0], px_end[1]), *m(pm_full[0], pm_full[1])), fill=(*MUTED, round(140 * a_proj)), width=2 * s)

        if a_res > 0.02:
            pm_full = project_3d(vec_mean, center, scale, yaw, pitch)
            pr_end = project_3d(vec_mean + vec_res * a_res, center, scale, yaw, pitch)
            draw_arrow_aa(d, m(pm_full[0], pm_full[1]), m(pr_end[0], pr_end[1]), (*CORAL, round(255 * a_res)), 5 * s, 14 * s)
            u_diag = -vec_mean / np.linalg.norm(vec_mean) * 0.30
            u_res = vec_res / np.linalg.norm(vec_res) * 0.30
            c1 = project_3d(vec_mean + u_diag, center, scale, yaw, pitch)
            c2 = project_3d(vec_mean + u_diag + u_res, center, scale, yaw, pitch)
            c3 = project_3d(vec_mean + u_res, center, scale, yaw, pitch)
            d.line([m(c1[0], c1[1]), m(c2[0], c2[1]), m(c3[0], c3[1])], fill=(*GOLD_BRIGHT, round(255 * a_res)), width=4 * s)

    aa_overlay(canvas, (100, 195, 930, 825), _paint_3d, scale=2)

    p_x = project_3d(vec_x * 1.07, center, scale, yaw, pitch)
    math_eq(draw, (p_x[0] + 16, p_x[1] - 10), r"X - \mu 1", size=28, fill=WHITE, anchor="lm")
    if step >= 1:
        p_d = project_3d(np.array([1.22, 1.22, 1.22]), center, scale, yaw, pitch)
        txt(draw, (p_d[0] + 18, clamp(p_d[1], 215, 760)), "全 1 对角线", 23, ICE_BLUE, "sans_bold", "lm")
        p_o = np.array(project_3d(np.zeros(3), center, scale, yaw, pitch)[:2])
        p_mean = np.array(project_3d(vec_mean, center, scale, yaw, pitch)[:2])
        p_xend = np.array(project_3d(vec_x, center, scale, yaw, pitch)[:2])

        def _outside_label(seg_a, seg_b, away_from, text, size, col, gap=30.0):
            mid = 0.5 * (seg_a + seg_b)
            d = seg_b - seg_a
            nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            if float(np.dot(nrm, mid - away_from)) < 0.0:
                nrm = -nrm
            pos = mid + nrm * gap
            anc = "rm" if nrm[0] < -0.25 else ("lm" if nrm[0] > 0.25 else "mm")
            txt(draw, (float(pos[0]), float(pos[1])), text, size, col, "sans_bold", anc, stroke_width=4)

        _outside_label(p_o, p_mean, p_xend, "均值投影", 24, GOLD, gap=34.0)
    if step >= 2:
        _outside_label(p_mean, p_xend, p_o, "残差向量", 25, CORAL_BRIGHT, gap=34.0)
        txt(draw, (112, 848), "残差整体落在垂直于对角线的 (n−1) 维超平面内", 25, CORAL_BRIGHT, "sans_med")

    # Right equation stack with true dynamic descent spacing (zero overlap!)
    draw.line((952, 205, 952, 855), fill=FAINT, width=1)
    entries = [
        r"X_1, \dots, X_n \;∼\; N(\mu, \sigma^2)\quad\text{i.i.d.}",
        r"X - \mu 1 = (\bar X - \mu)1 + (X - \bar X 1)",
        r"(X - \bar X 1) \cdot 1 = \sum_{i=1}^n (X_i - \bar X) = 0",
        r"\sum_{i=1}^n (X_i - \mu)^2 = n(\bar X - \mu)^2 + \sum_{i=1}^n (X_i - \bar X)^2",
    ]
    captions = [
        "把 n 个样本视为 n 维向量",
        "均值投影（1 维） + 残差向量（n−1 维）",
        "残差之和恒为零 ⇒ 两者严格正交（⊥）",
        "勾股定理：总平方和拆成正交两段",
    ]
    eq_stack(draw, entries, step, x=990, y_top=236, size=36, elapsed=elapsed, captions=captions, block_gap=46.0, cap_size=25)


# ---------------------------------------------------------------------------
# Scene 05: Spherical Rotational Invariance & Cochran's Theorem
# ---------------------------------------------------------------------------


def scene_cochran(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "球对称旋转与 Cochran 定理", "正交变换一步证出：均值与样本方差独立 + 卡方分布")

    # Fixed CRITICAL #5: scale shrunk to 136, cleanly centered at (485, 535) with >=45px clearance top & bottom!
    center = (485.0, 535.0)
    scale = 136.0
    yaw = 0.48 + 0.30 * math.sin(t * 0.40)
    pitch = 0.34 + 0.05 * math.cos(t * 0.32)

    if step == 0:
        rot_prog = 0.0
    elif step == 1:
        rot_prog = ease_in_out_cubic(smoothstep(0.25, 2.4, elapsed))
    else:
        rot_prog = 1.0

    R = slerp_rotation_to_helmert(rot_prog)
    cloud, radii = sphere_cloud_3d()

    def _paint_sphere(d, m, s):
        o = project_3d(np.zeros(3), center, scale, yaw, pitch)
        for rad, alp in ((1.0, 108), (1.50, 68)):
            for plane_pair in ((np.array([1, 0, 0]), np.array([0, 1, 0])),
                               (np.array([1, 0, 0]), np.array([0, 0, 1])),
                               (np.array([0, 1, 0]), np.array([0, 0, 1]))):
                ring = []
                for k in range(52):
                    ang = k * math.tau / 52.0
                    p3 = rad * (math.cos(ang) * plane_pair[0] + math.sin(ang) * plane_pair[1])
                    sx, sy, _ = project_3d(p3, center, scale, yaw, pitch)
                    ring.append(m(sx, sy))
                d.line(ring, fill=(*ICE_BLUE, alp), width=2 * s)

        for p3, r_val in zip(cloud, radii):
            sx, sy, dep = project_3d(p3, center, scale, yaw, pitch)
            bright = clamp(1.0 - r_val / 2.2, 0.38, 1.0)
            pr = (4.0 if dep > 0 else 2.8) * s
            cx, cy = m(sx, sy)
            d.ellipse((cx - pr, cy - pr, cx + pr, cy + pr), fill=(*ICE_BRIGHT, round(225 * bright)))

        d_pos = project_3d(np.array([1.28, 1.28, 1.28]), center, scale, yaw, pitch)
        d.line((*m(o[0], o[1]), *m(d_pos[0], d_pos[1])), fill=(*GOLD, 125), width=2 * s)

        axis_cols = (GOLD, CORAL, CORAL)
        for j in range(3):
            v3 = R[:, j] * 1.88
            pe = project_3d(v3, center, scale, yaw, pitch)
            draw_arrow_aa(d, m(o[0], o[1]), m(pe[0], pe[1]), (*axis_cols[j], 255), 5 * s, 16 * s)

    aa_overlay(canvas, (96, 195, 915, 830), _paint_sphere, scale=2)

    # Tucked axis labels strictly inside y in [225..815] and clear of sphere meridians
    q1_end = project_3d(R[:, 0] * 2.04, center, scale, yaw, pitch)
    q2_end = project_3d(R[:, 1] * 2.02, center, scale, yaw, pitch)
    q3_end = project_3d(R[:, 2] * 2.20, center, scale, yaw, pitch)
    math_eq(draw, (q1_end[0] + 14, clamp(q1_end[1] + 4, 225, 800)), r"U_1" if rot_prog > 0.6 else r"Z_1", size=32, fill=GOLD, anchor="lm")
    math_eq(draw, (q2_end[0] + 12, clamp(q2_end[1], 225, 800)), r"U_2" if rot_prog > 0.6 else r"Z_2", size=28, fill=CORAL, anchor="lm")
    math_eq(draw, (q3_end[0] + 10, clamp(q3_end[1] + 6, 225, 814)), r"U_3" if rot_prog > 0.6 else r"Z_3", size=28, fill=CORAL, anchor="lm")
    txt(draw, (110, 848), "旋转后第一轴对齐全 1 对角线，其余 n−1 轴张成残差超平面" if rot_prog > 0.5 else "标准正态云在所有方向上完全球对称", 23, GOLD if rot_prog > 0.5 else ICE_BLUE, "sans_med")

    # Right: Zero-skip Helmert / Cochran derivation (all Unicode ∼, ⊥, zero qquad/!, dynamic spacing!)
    draw.line((938, 205, 938, 855), fill=FAINT, width=1)
    if step <= 3:
        entries = [
            r"f_Z(z) = (2\pi)^{-n/2} \exp\left(-\frac{‖z‖^2}{2}\right)",
            r"U = QZ,\quad Q^⊤ Q = I_n,\quad q_1 = \frac{1}{\sqrt{n\;}}\,1",
            r"‖U‖ = ‖Z‖,\ |\text{det}\,Q| = 1 \;\Rightarrow\; U_i \;∼\; N(0,1)\ \text{i.i.d.}",
            r"U_1 = \sqrt{n\;}\,\frac{\bar X - \mu}{\sigma},\quad\quad \sum_{j=2}^n U_j^2 = \frac{(n-1)S^2}{\sigma^2}",
        ]
        captions = [
            "联合密度只依赖半径平方 ‖z‖² ⇒ 旋转不变",
            "Helmert 正交矩阵把第一轴转到对角线",
            "正交旋转保持长度与体积，新坐标依然独立正态",
            "U1 对应均值；其余 n−1 项平方和即残差平方和",
        ]
        eq_stack(draw, entries, step, x=972, y_top=210, size=31, elapsed=elapsed, captions=captions, block_gap=28.0)
    else:
        a4 = smoothstep(0.0, 0.5, elapsed) if step == 4 else 1.0
        a5 = smoothstep(0.0, 0.55, elapsed) if step == 5 else 0.0
        math_eq(draw, (978, 255), r"U_1 \;\;⊥\;\; (U_2, U_3, \dots, U_n\,)", size=42, fill=WHITE, alpha=a4, anchor="lm")
        txt(draw, (980, 314), "不同标准正态坐标彼此独立，一步推出两大结论：", 26, _fade_col((184, 194, 210), a4), "sans_med")

        draw.line((978, 380, 1715, 380), fill=_fade_col(GOLD, 0.55 * a4), width=2)
        txt(draw, (978, 408), "结论一 · 独立性", 26, _fade_col(GOLD, a4), "sans_bold")
        math_eq(draw, (978, 486), r"\bar X \;\;⊥\;\; S^2", size=58, fill=GOLD, alpha=a4, anchor="lm")
        txt(draw, (1245, 472), "正态样本均值与样本方差严格独立", 26, _fade_col(WHITE, a4), "sans_med")

        if step == 5:
            draw.line((978, 582, 1715, 582), fill=_fade_col(CORAL, 0.65 * a5), width=2)
            txt(draw, (978, 610), "结论二 · 卡方分布与 n−1 个自由度", 26, _fade_col(CORAL, a5), "sans_bold")
            math_eq(draw, (978, 700), r"\frac{(n-1)S^2}{\sigma^2} = \sum_{j=2}^n U_j^2 \;\;∼\;\; \chi^2_{n-1}", size=45, fill=WHITE, alpha=a5, anchor="lm")
            txt(draw, (980, 800), "Cochran 定理（1934）最经典的几何特例", 25, _fade_col(ICE_BLUE, a5), "sans_med")


# ---------------------------------------------------------------------------
# Scene 06: Chi-Squared Distribution & Sub-Pixel Exact Sigma Cancellation
# ---------------------------------------------------------------------------


def scene_chi2_t(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "卡方分布与未知 σ 的奇迹相消", "把独立的分子与分母拼成 Student t 统计量")

    # Left: Chi-squared density family with exact boundary clipping (zero flat top on ν=1!)
    box = (110, 268, 845, 675)
    vs = np.linspace(0.08, 20.0, 320)
    curves = ((1, VIOLET, "ν = 1"), (3, CORAL, "ν = 3"), (9, ICE_BLUE, "ν = 9"))
    for idx, (nu, col, lbl) in enumerate(curves):
        breath = 0.86 + 0.14 * math.sin(t * 2.1 + idx * 1.4)
        prog = ease_out_cubic(smoothstep(0.15 * idx, 0.15 * idx + 1.1, elapsed)) if step == 0 else 1.0
        draw_curve_with_fill(
            canvas, box, vs, chi2_pdf(vs, nu), 0.0, 20.0, 0.30, col,
            alpha=breath if step == 0 else 0.82, width=3.4, fill_alpha=0.11, progress=prog,
        )
    draw_axis_x(draw, box, ((0.0, "0"), (0.25, "5"), (0.5, "10"), (0.75, "15"), (1.0, "20")), unit="v")
    txt(draw, (112, 204), "卡方分布 χ² 密度 · Karl Pearson (1900)", 27, CORAL_BRIGHT, "sans_bold")
    txt(draw, (655, 290), "ν = 1", 24, VIOLET, "math_bold")
    txt(draw, (655, 326), "ν = 3", 24, CORAL, "math_bold")
    txt(draw, (655, 362), "ν = 9", 24, ICE_BLUE, "math_bold")
    math_eq(draw, (116, 790), r"g_\nu(v) = \frac{1}{2^{\nu/2}\,Γ(\nu/2)}\,v^{\nu/2 - 1} e^{-v/2}", size=36, fill=SOFT_WHITE, anchor="lm")

    # Right stage (x=905..1735): T ratio assembly & sub-pixel exact σ cancellation!
    draw.line((880, 210, 880, 850), fill=FAINT, width=1)
    if step == 0:
        a0 = smoothstep(0.0, 0.6, elapsed)
        txt(draw, (920, 255), "两个独立构件已全部就位", 32, _fade_col(WHITE, a0), "serif_heavy")
        math_eq(draw, (925, 388), r"Z = \frac{\bar X - \mu}{\sigma / \sqrt{n}} \;∼\; N(0, 1)", size=44, fill=GOLD, alpha=a0, anchor="lm")
        math_eq(draw, (925, 535), r"V = \frac{(n-1)S^2}{\sigma^2} \;∼\; \chi^2_{n-1}", size=44, fill=CORAL, alpha=a0, anchor="lm")
        math_eq(draw, (925, 670), r"Z \;⊥\; V,\quad\quad \nu = n - 1", size=42, fill=ICE_BLUE, alpha=a0, anchor="lm")
        return

    a1 = smoothstep(0.0, 0.55, elapsed) if step == 1 else 1.0
    math_eq(draw, (925, 272), r"T \;=\; \frac{Z}{\sqrt{V / \nu}}", size=50, fill=WHITE, alpha=a1, anchor="lm")

    # Fixed CRITICAL #6: Build numerator and denominator explicitly and measure EXACT σ bounding boxes!
    if step >= 2:
        a2 = smoothstep(0.0, 0.55, elapsed) if step == 2 else 1.0
        slash_p = ease_out_cubic(smoothstep(0.85, 1.80, elapsed)) if step == 2 else 1.0
        sz = 38
        bar_y = 482.0
        eq_w, _ = math_eq(draw, (925, bar_y), r"=", size=44, fill=WHITE, alpha=a2, anchor="lm")
        fx0 = 925.0 + eq_w + 18.0

        # Numerator pieces: "(\bar X - \mu) / (" + "\sigma" + " / \sqrt{n})"
        num_y = bar_y - 54.0
        num_l = r"(\bar X - \mu) \,/\, ("
        num_s = r"\sigma"
        num_r = r"\,/\,\sqrt{n})"
        w_nl, _ = ck.measure_math_expr(draw, num_l, sz)
        w_ns, _ = ck.measure_math_expr(draw, num_s, sz)
        w_nr, _ = ck.measure_math_expr(draw, num_r, sz)
        num_tot = w_nl + w_ns + w_nr

        # Denominator pieces: "\sqrt{\frac{(n-1)S^2}{(n-1)\sigma^2}} = S / " + "\sigma"
        den_y = bar_y + 58.0
        den_l = r"S \,/\, "
        den_s = r"\sigma"
        w_dl, _ = ck.measure_math_expr(draw, den_l, sz)
        w_ds, _ = ck.measure_math_expr(draw, den_s, sz)
        den_tot = w_dl + w_ds

        bar_w = max(num_tot, den_tot) + 34.0
        draw.line((fx0, bar_y, fx0 + bar_w, bar_y), fill=_fade_col(WHITE, a2), width=3)

        # Render numerator centered on bar
        nx = fx0 + 0.5 * (bar_w - num_tot)
        math_eq(draw, (nx, num_y), num_l, size=sz, fill=WHITE, alpha=a2, anchor="lm")
        sig1_cx = nx + w_nl + 0.5 * w_ns
        math_eq(draw, (nx + w_nl, num_y), num_s, size=sz, fill=CORAL_BRIGHT, alpha=a2, anchor="lm")
        math_eq(draw, (nx + w_nl + w_ns, num_y), num_r, size=sz, fill=WHITE, alpha=a2, anchor="lm")

        # Render denominator centered on bar
        dx = fx0 + 0.5 * (bar_w - den_tot)
        math_eq(draw, (dx, den_y), den_l, size=sz, fill=WHITE, alpha=a2, anchor="lm")
        sig2_cx = dx + w_dl + 0.5 * w_ds
        math_eq(draw, (dx + w_dl, den_y), den_s, size=sz, fill=CORAL_BRIGHT, alpha=a2, anchor="lm")

        # Small crisp note showing denominator simplification: sqrt(((n-1)S^2/σ^2)/(n-1)) = S/σ
        txt(draw, (fx0 + bar_w + 26, bar_y - 36), "分母中 (n−1) 已先约去", 22, _fade_col(MUTED, a2), "sans_med")
        if slash_p > 0.01:
            def _paint_slash(d, m, s):
                for cx, cy in ((sig1_cx, num_y), (sig2_cx, den_y)):
                    x_a, y_a = cx - 18, cy + 16
                    x_b, y_b = lerp(x_a, cx + 19, slash_p), lerp(y_a, cy - 17, slash_p)
                    d.line((*m(x_a, y_a), *m(x_b, y_b)), fill=(*CORAL_BRIGHT, 255), width=4 * s)
            aa_overlay(canvas, (fx0 - 10, bar_y - 95, fx0 + bar_w + 10, bar_y + 100), _paint_slash)
            txt(draw, (fx0 + bar_w + 26, bar_y + 6), "未知 σ 上下精准约掉！", 27, _fade_col(CORAL_BRIGHT, slash_p), "sans_bold")

    if step >= 3:
        a3 = smoothstep(0.0, 0.55, elapsed) if step == 3 else 1.0
        draw.line((925, 622, 1715, 622), fill=_fade_col(GOLD, 0.65 * a3), width=2)
        math_eq(draw, (925, 708), r"T \;=\; \frac{\bar X - \mu}{S / \sqrt{n}} \;∼\; t_{n-1}", size=52, fill=GOLD, alpha=a3, anchor="lm")
        txt(draw, (928, 790), "不含任何未知参数 σ · 分布由自由度 ν = n−1 唯一决定", 25, _fade_col(ICE_BLUE, a3), "sans_med")

    if step == 4:
        a4 = smoothstep(0.0, 0.55, elapsed)
        txt(draw, (928, 845), "历史接力：Student (1908) 记作 z → R. A. Fisher (1925) 定型为 t", 24, _fade_col(MUTED, a4), "sans_med")


# ---------------------------------------------------------------------------
# Scene 07: Zero-Skip Derivation of Exact t_nu PDF
# ---------------------------------------------------------------------------


def scene_t_density(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "无跳步推导出 t 分布的精确密度", "从独立联合密度到伽马换元积分")

    t_scan = 1.65 * math.sin(t * 0.65)
    nu_vis = 3.0
    pbox = (130, 245, 725, 575)
    px0, py0, px1, py1 = pbox

    def zv_xy(z_val: float, v_val: float) -> Tuple[float, float]:
        sx = px0 + (v_val / 10.0) * (px1 - px0)
        sy = 0.5 * (py0 + py1) - (z_val / 3.4) * (0.5 * (py1 - py0))
        return sx, sy

    def _paint_zv(d, m, s):
        for rad_v, rad_z, alp in ((4.0, 2.4, 24), (2.8, 1.7, 38), (1.7, 1.0, 56)):
            c_l, c_t = zv_xy(rad_z, max(0.2, 2.3 - rad_v * 0.55))
            c_r, c_b = zv_xy(-rad_z, min(9.8, 2.3 + rad_v * 0.95))
            d.ellipse((*m(c_l, c_t), *m(c_r, c_b)), fill=(*ICE_BLUE, alp))

        _, mid_y = zv_xy(0.0, 0.0)
        d.line((*m(px0, mid_y), *m(px1, mid_y)), fill=(*FAINT, 220), width=2 * s)
        d.line((*m(px0, py0), *m(px0, py1)), fill=(*FAINT, 220), width=2 * s)

        ray_vs = np.linspace(0.0, 10.0, 100)
        ray_pts = [m(*zv_xy(t_scan * math.sqrt(v / nu_vis), float(v))) for v in ray_vs]
        d.line(ray_pts, fill=(*GOLD, 80), width=7 * s, joint="curve")
        d.line(ray_pts, fill=(*GOLD, 250), width=3 * s, joint="curve")

        for k in range(5):
            vf = ((t * 1.4 + k * 0.2) % 1.0) * 9.5
            bx, by = m(*zv_xy(t_scan * math.sqrt(vf / nu_vis), vf))
            br = 5.5 * s
            d.ellipse((bx - br, by - br, bx + br, by + br), fill=(*WHITE, 235))

    aa_overlay(canvas, (110, 230, 745, 595), _paint_zv, scale=2)
    txt(draw, (132, 212), "固定 t，沿抛物射线", 24, GOLD, "sans_med", "lm")
    f_ray = r"z = t\,\sqrt{v/\nu}"
    fw_ray, _ = ck.measure_math_expr(draw, f_ray, size=32)
    math_eq(draw, (352, 212), f_ray, size=32, fill=GOLD, anchor="lm", use_semantic=True)
    txt(draw, (352 + fw_ray + 16, 212), "对 v > 0 积分", 24, GOLD, "sans_med", "lm")
    txt(draw, (725, 424), "v > 0", 22, MUTED, "math", "rt")
    txt(draw, (144, 248), "z", 24, MUTED, "math_it")

    mbox = (130, 645, 725, 800)
    xs_m = np.linspace(-4.5, 4.5, 180)
    ys_m = t_pdf(xs_m, 3.0)
    draw_curve_with_fill(canvas, mbox, xs_m, ys_m, -4.5, 4.5, 0.42, ICE_BLUE, alpha=0.92, width=3.2, fill_alpha=0.14)
    draw_axis_x(draw, mbox, ((0.0, "−4"), (0.5, "0"), (1.0, "+4")))
    tx_m = mbox[0] + (t_scan + 4.5) / 9.0 * (mbox[2] - mbox[0])
    ty_m = mbox[3] - (float(t_pdf(np.array([t_scan]), 3.0)[0]) / 0.42) * (mbox[3] - mbox[1])
    draw.line((tx_m, ty_m, tx_m, mbox[3]), fill=GOLD, width=2)
    draw.ellipse((tx_m - 6, ty_m - 6, tx_m + 6, ty_m + 6), fill=GOLD)
    txt(draw, (132, 614), "累加整条射线即得该点密度 f(t)", 23, ICE_BLUE, "sans_med")

    # Right zero-skip calculus derivation (zero \! or \sim, generous vertical clearance!)
    draw.line((765, 205, 765, 855), fill=FAINT, width=1)
    if step <= 3:
        entries = [
            r"f_{Z,V}(z,v) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2} \cdot \frac{1}{2^{\nu/2} Γ(\nu/2)} v^{\nu/2 - 1} e^{-v/2}",
            r"z = t\sqrt{\frac{v}{\nu}},\quad\quad \left|\frac{\partial z}{\partial t}\right| = \sqrt{\frac{v}{\nu}}",
            r"f_\nu(t) = \frac{1}{\sqrt{2\pi\nu}\,2^{\nu/2}Γ(\nu/2)} \int_0^\infty v^{\frac{\nu-1}{2}} \exp\left[-\frac{v}{2}\left(1+\frac{t^2}{\nu}\right)\right] dv",
            r"u = \frac{v}{2}\left(1+\frac{t^2}{\nu}\right) \;\Rightarrow\; v = \frac{2u}{1+t^2/\nu},\; dv = \frac{2\,du}{1+t^2/\nu}",
        ]
        captions = [
            "独立性：联合密度 = 标准正态 × 卡方密度",
            "固定 v 对 z 作变量代换，补上雅可比因子",
            "对 v ∈ (0, ∞) 积分，合并指数凑出 (1 + t²/ν)",
            "伽马换元：2 的幂次精确抵消，积分化为 Γ((ν+1)/2)",
        ]
        eq_stack(draw, entries, step, x=798, y_top=206, size=28, elapsed=elapsed, captions=captions, block_gap=24.0)
    else:
        # Fixed MINOR #12 + CRITICAL #2: zero \! or \sim, crisp >=38px gap above hero formula!
        a4 = smoothstep(0.0, 0.55, elapsed) if step == 4 else 1.0
        a5 = smoothstep(0.0, 0.55, elapsed) if step == 5 else 0.0
        math_eq(
            draw, (802, 206),
            r"f_{Z,V}(z,v) = \phi(z)\,g_\nu(v),\quad |\partial z / \partial t| = \sqrt{v/\nu}",
            size=26, fill=(184, 194, 210), alpha=0.92 * a4, anchor="lm", active=False,
        )
        math_eq(
            draw, (802, 290),
            r"f_\nu(t) = \frac{1}{\sqrt{2\pi\nu}\,2^{\nu/2}Γ(\nu/2)} \left(\frac{2}{1+t^2/\nu}\right)^{\frac{\nu+1}{2}} \int_0^\infty u^{\frac{\nu+1}{2}-1} e^{-u}\,du",
            size=27, fill=SOFT_WHITE if step == 4 else (188, 198, 214), alpha=a4, anchor="lm", active=(step == 4),
        )
        txt(draw, (804, 362), "分子分母中 2 的幂次上下精确抵消，余下积分即伽马函数 Γ((ν+1)/2)", 24, _fade_col(ICE_BLUE, a4), "sans_med")

        draw.line((802, 418, 1720, 418), fill=_fade_col(GOLD, 0.7 * a4), width=2)
        txt(draw, (802, 438), "Student t 分布精确概率密度（自由度 ν = n − 1）", 27, _fade_col(GOLD, a4), "sans_bold")
        math_eq(
            draw, (802, 594),
            r"f_\nu(t) \;=\; \frac{Γ\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\;Γ\left(\frac{\nu}{2}\right)} \left(1 + \frac{t^2}{\nu}\right)^{-\frac{\nu+1}{2}}",
            size=48, fill=WHITE, alpha=a4, anchor="lm", active=True,
        )
        if step == 5:
            math_eq(draw, (802, 766), r"f_\nu(t) \;\propto\; \left(1 + \frac{t^2}{\nu}\right)^{-\frac{\nu+1}{2}} \;∼\; |t|^{-(\nu+1)}", size=36, fill=CORAL_BRIGHT, alpha=a5, anchor="lm")
            txt(draw, (804, 836), "指数项消失了——留下的是一条多项式幂律尾巴！", 26, _fade_col(GOLD, a5), "sans_bold")


# ---------------------------------------------------------------------------
# Scene 08: Heavy Power-Law Tails & Return to the Bell Curve
# ---------------------------------------------------------------------------


def scene_heavy_tails(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "幂律肥尾，与大样本回归钟形", "为什么 ν 越小区间越宽？ν → ∞ 时如何接回中心极限定理？")

    box = (115, 252, 1085, 790)
    if step == 0:
        xs = np.linspace(-5.5, 5.5, 320)
        prog = ease_out_cubic(smoothstep(0.1, 1.5, elapsed))
        draw_curve_with_fill(canvas, box, xs, normal_pdf(xs), -5.5, 5.5, 0.44, GOLD, alpha=0.95, width=3.8, progress=prog)
        draw_curve_with_fill(canvas, box, xs, t_pdf(xs, 9.0), -5.5, 5.5, 0.44, ICE_BLUE, alpha=0.90, width=3.2, progress=prog)
        draw_curve_with_fill(canvas, box, xs, t_pdf(xs, 3.0), -5.5, 5.5, 0.44, CORAL, alpha=0.95, width=3.6, fill_alpha=0.10, progress=prog)
        draw_curve_with_fill(canvas, box, xs, t_pdf(xs, 1.0), -5.5, 5.5, 0.44, VIOLET, alpha=0.82, width=2.8, progress=prog)
        draw_axis_x(draw, box, ((0.0, "−5.5"), (0.273, "−2.5"), (0.5, "0"), (0.727, "+2.5"), (1.0, "+5.5")))
        txt(draw, (118, 212), "线性刻度：自由度越低，峰越矮、尾部越厚", 26, WHITE, "sans_bold")
        for idx, (col, lbl) in enumerate(((GOLD, "标准正态 N(0,1)"), (ICE_BLUE, "t 分布 (ν = 9)"), (CORAL, "t 分布 (ν = 3)"), (VIOLET, "柯西分布 (ν = 1)"))):
            ly = 278 + idx * 40
            draw.line((815, ly, 862, ly), fill=col, width=4)
            txt(draw, (876, ly), lbl, 23, col, "sans_med", "lm")

    elif step == 1:
        # Fixed MAJOR #11 & CRITICAL #3: true un-clamped log10 scale clipped cleanly at y_min = -6.0!
        xs = np.linspace(0.0, 6.0, 320)
        def log10_safe(vals):
            return np.log10(np.maximum(vals, 1e-20))

        prog = ease_out_cubic(smoothstep(0.1, 1.5, elapsed))
        draw_curve_with_fill(canvas, box, xs, log10_safe(normal_pdf(xs)), 0.0, 6.0, 0.0, GOLD, alpha=0.96, width=4.0, progress=prog, y_min=-6.0)
        draw_curve_with_fill(canvas, box, xs, log10_safe(t_pdf(xs, 9.0)), 0.0, 6.0, 0.0, ICE_BLUE, alpha=0.90, width=3.2, progress=prog, y_min=-6.0)
        draw_curve_with_fill(canvas, box, xs, log10_safe(t_pdf(xs, 3.0)), 0.0, 6.0, 0.0, CORAL, alpha=0.98, width=3.8, fill_alpha=0.09, progress=prog, y_min=-6.0)
        draw_curve_with_fill(canvas, box, xs, log10_safe(t_pdf(xs, 1.0)), 0.0, 6.0, 0.0, VIOLET, alpha=0.88, width=3.0, progress=prog, y_min=-6.0)
        draw_axis_x(draw, box, ((0.0, "0"), (1/3, "2"), (2/3, "4"), (1.0, "6")), unit="|t|")

        # Crisp math_eq y-axis ticks (zero tofu on superscripts!)
        for lv, expr in ((0.0, r"10^0"), (-2.0, r"10^{-2}"), (-4.0, r"10^{-4}"), (-6.0, r"10^{-6}")):
            yy = box[3] - ((lv - (-6.0)) / 6.0) * (box[3] - box[1])
            draw.line((box[0] - 8, yy, box[0], yy), fill=FAINT, width=2)
            math_eq(draw, (box[0] - 14, yy), expr, size=22, fill=MUTED, anchor="rm", use_semantic=False)

        txt(draw, (118, 212), "对数纵轴特写：指数断崖 vs 幂律长尾", 26, CORAL_BRIGHT, "sans_bold")
        txt(draw, (1076, 326), "ν = 1（柯西）：连期望都不存在", 23, VIOLET, "sans_med", "rm")
        # Cleanly nestled in the pitch-black wedge between t3 (y≈469..491) and t9 (y≈556..602)
        txt(draw, (1076, 518), "ν = 3 幂律尾", 22, CORAL_BRIGHT, "sans_bold", "rm")
        math_eq(draw, (1076, 548), r"|t|^{-4}", size=25, fill=CORAL_BRIGHT, anchor="rm", use_semantic=False)
        txt(draw, (1076, 638), "ν = 9（渐近钟形）", 21, ICE_BLUE, "sans_med", "rm")
        txt(draw, (525, 700), "正态断崖坠落：", 24, GOLD, "sans_bold", "lm")
        math_eq(draw, (698, 700), r"e^{-t^2/2}", size=28, fill=GOLD, anchor="lm", use_semantic=False)

    else:
        xs = np.linspace(-5.5, 5.5, 320)
        if step == 2:
            nu_cur = 3.0
            t_cut = 3.182
            lbl_top = "ν = 3 时，95% 区间必须拉到 ±3.182（宽 1.62 倍）"
        else:
            p3 = ease_in_out_cubic(smoothstep(0.25, 3.8, elapsed))
            nu_cur = 3.0 + 75.0 * (p3 ** 2.2)
            t_cut = lerp(3.182, 1.960, p3)
            lbl_top = "自由度 ν 增大：t 分布平滑融回标准正态"

        draw_curve_with_fill(canvas, box, xs, normal_pdf(xs), -5.5, 5.5, 0.44, GOLD, alpha=0.85, width=3.0, dashed=True)
        draw_curve_with_fill(
            canvas, box, xs, t_pdf(xs, nu_cur), -5.5, 5.5, 0.44, CORAL if step == 2 else ICE_BLUE,
            alpha=0.98, width=3.8,
            shade_range=(t_cut, 5.5), shade_col=CORAL, shade_alpha=0.34,
        )
        draw_curve_with_fill(
            canvas, box, xs, t_pdf(xs, nu_cur), -5.5, 5.5, 0.44, CORAL if step == 2 else ICE_BLUE,
            alpha=0.98, width=0.1,
            shade_range=(-5.5, -t_cut), shade_col=CORAL, shade_alpha=0.34,
        )
        for sign in (-1.0, 1.0):
            cx = box[0] + (sign * t_cut + 5.5) / 11.0 * (box[2] - box[0])
            draw.line((cx, 320, cx, box[3]), fill=CORAL_BRIGHT if step == 2 else GOLD, width=2)
            txt(draw, (cx, 304), f"{sign * t_cut:+.2f}", 26, CORAL_BRIGHT if step == 2 else GOLD, "math_bold", "mb")
        draw_axis_x(draw, box, ((0.0, "−5.5"), (0.322, "−1.96"), (0.5, "0"), (0.678, "+1.96"), (1.0, "+5.5")))
        txt(draw, (118, 212), lbl_top, 26, GOLD if step == 3 else CORAL_BRIGHT, "sans_bold")

    draw.line((1118, 210, 1118, 845), fill=FAINT, width=1)
    txt(draw, (1152, 218), "95% 双侧临界值对照", 29, WHITE, "serif_heavy")
    rows = [
        ("ν = 1", "12.706", "6.48×", VIOLET, step == 1),
        ("ν = 3", "3.182", "1.62×", CORAL_BRIGHT, step == 2),
        ("ν = 9", "2.262", "1.15×", ICE_BLUE, False),
        ("ν = 30", "2.042", "1.04×", SOFT_WHITE, False),
        ("ν → ∞", "1.960", "1.00×", GOLD, step == 3),
    ]
    for i, (nu_s, val_s, mul_s, col, hi) in enumerate(rows):
        ry = 300 + i * 74
        if hi:
            draw.line((1150, ry + 32, 1715, ry + 32), fill=_fade_col(col, 0.55), width=2)
        txt(draw, (1155, ry), nu_s, 30 if hi else 27, col, "math_bold" if hi else "math", "lm")
        txt(draw, (1395, ry), val_s, 34 if hi else 28, col, "math_bold", "lm")
        txt(draw, (1710, ry), mul_s, 26, col if hi else MUTED, "math", "rm")

    if step == 3:
        # Fixed CRITICAL #2: \to instead of \longrightarrow!
        a3 = smoothstep(0.0, 0.7, elapsed)
        draw.line((1152, 668, 1715, 668), fill=FAINT, width=1)
        math_eq(draw, (1152, 745), r"\left(1 + \frac{t^2}{\nu}\right)^{-\nu/2} \;\to\; e^{-t^2/2}", size=38, fill=GOLD, alpha=a3, anchor="lm")
        txt(draw, (1154, 822), "无缝接回 S1E03 中心极限定理", 25, _fade_col(ICE_BLUE, a3), "sans_med")


# ---------------------------------------------------------------------------
# Scene 09: Back to 4 AI Random Seeds (Zero-Collision CI Flip + Coverage)
# ---------------------------------------------------------------------------


def scene_ai_seeds(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "回到 4 颗随机种子：3.182 如何推翻“假显著”", "同样 4 组提升 (+0.2, +0.9, +1.1, +2.2) · 自由度 ν = 3")
    txt(draw, (1730, 92), "示意数据 · n = 4", 25, (184, 192, 204), "sans_med", "rt")

    # Fixed CRITICAL #7 & #3: clean non-overlapping tracks strictly clear of zero line and ticks!
    ax_box = (130, 265, 1005, 585)
    x0, y0, x1, y1 = ax_box
    def px(v: float) -> float:
        return x0 + (v - (-1.0)) / 4.0 * (x1 - x0)

    draw_axis_x(draw, ax_box, ((0.0, "−1.0"), (0.25, "0"), (0.5, "+1.0"), (0.75, "+2.0"), (1.0, "+3.0")), unit="百分点")
    zero_x = px(0.0)
    zero_col = CORAL_BRIGHT if step >= 2 else FAINT
    draw.line((zero_x, 260, zero_x, y1), fill=zero_col, width=3 if step >= 2 else 2)
    txt(draw, (zero_x, 244), "零点 (无提升)", 23, zero_col, "sans_bold", "mb")

    # Track 1: Naive z=1.96 CI (y=360) — label centered ABOVE bar midpoint, numbers cleanly BELOW bar!
    y_z = 362
    def _paint_z(d, m, s):
        d.line((*m(px(AI_SEEDS_CI_Z[0]), y_z), *m(px(AI_SEEDS_CI_Z[1]), y_z)), fill=(*CORAL, 220), width=5 * s)
        for v in AI_SEEDS_CI_Z:
            d.line((*m(px(v), y_z - 15), *m(px(v), y_z + 15)), fill=(*CORAL, 220), width=4 * s)
        mx, my = m(px(AI_SEEDS_MEAN), y_z)
        d.ellipse((mx - 8 * s, my - 8 * s, mx + 8 * s, my + 8 * s), fill=(*CORAL_BRIGHT, 255))
    aa_overlay(canvas, (110, 325, 1020, 410), _paint_z)
    txt(draw, (px(AI_SEEDS_MEAN), y_z - 32), "误套正态 1.96（假显著）", 24, CORAL, "sans_bold", "mb")
    txt(draw, (px(AI_SEEDS_CI_Z[0]), y_z + 24), "+0.29", 23, CORAL, "math_bold", "mt")
    txt(draw, (px(AI_SEEDS_CI_Z[1]), y_z + 24), "+1.91", 23, CORAL, "math_bold", "mt")

    # Track 2: Exact t_3 = 3.182 CI (y=495) — endpoints above bar, verdict label below axis (zero line clear!)
    if step >= 1:
        exp_t = ease_out_cubic(smoothstep(0.2, 1.5, elapsed)) if step == 1 else 1.0
        lo_t = lerp(AI_SEEDS_MEAN, AI_SEEDS_CI_T[0], exp_t)
        hi_t = lerp(AI_SEEDS_MEAN, AI_SEEDS_CI_T[1], exp_t)
        y_t = 496
        def _paint_t(d, m, s):
            d.line((*m(px(lo_t), y_t), *m(px(hi_t), y_t)), fill=(*ICE_BLUE, 255), width=6 * s)
            for v in (lo_t, hi_t):
                d.line((*m(px(v), y_t - 16), *m(px(v), y_t + 16)), fill=(*ICE_BLUE, 255), width=4 * s)
            mx, my = m(px(AI_SEEDS_MEAN), y_t)
            d.ellipse((mx - 9 * s, my - 9 * s, mx + 9 * s, my + 9 * s), fill=(*GOLD, 255))
        aa_overlay(canvas, (110, 456, 1020, 545), _paint_t)
        txt(draw, (px(lo_t) - 6, y_t - 30), "−0.22", 25, _fade_col(ICE_BRIGHT, exp_t), "math_bold", "mb")
        txt(draw, (px(hi_t), y_t - 30), "+2.42", 25, _fade_col(ICE_BRIGHT, exp_t), "math_bold", "mb")
        txt(draw, (px(AI_SEEDS_MEAN), y_t + 26), "正确 t 分布 (ν = 3, 临界值 3.182)", 24, _fade_col(ICE_BLUE, exp_t), "sans_bold", "mt")

    # Lower-left math & clean verdict strictly below axis ticks (y >= 675)
    math_eq(draw, (132, 706), r"1.10 \pm 3.182 \times 0.414 = [-0.22,\; +2.42]", size=38, fill=GOLD if step >= 1 else MUTED, anchor="lm")
    if step >= 4:
        a4 = smoothstep(0.0, 0.55, elapsed)
        txt(draw, (132, 782), "Henderson et al. (AAAI 2018) · Colas et al. (2018)", 24, _fade_col(ICE_BLUE, a4), "math")
        txt(draw, (132, 824), "仅跑 3–5 颗随机种子，极易把随机噪声误读为算法突破", 25, _fade_col(SOFT_WHITE, a4), "sans_med")
    elif step >= 2:
        txt(draw, (132, 780), "观测 t = 2.655，虽大于 1.96，但小于临界值 3.182 — 跨过零点", 25, CORAL_BRIGHT, "sans_bold")
        if step >= 3:
            a3_c = smoothstep(0.0, 0.5, elapsed) if step == 3 else 1.0
            txt(draw, (132, 846), "参考：Henderson et al. (AAAI 2018) · Colas et al. (2018)", 23, _fade_col((184, 192, 204), a3_c), "sans_med", "lm")

    # Right panel (x=1080..1735): Analytic Coverage Waterfall (n=4, zero t₃ tofu!)
    draw.line((1052, 210, 1052, 850), fill=FAINT, width=1)
    rows = mc_coverage_waterfall()
    if step >= 3:
        a3 = smoothstep(0.0, 0.5, elapsed) if step == 3 else 1.0
        txt(draw, (1085, 214), "n = 4 反复抽样覆盖率对比", 29, _fade_col(WHITE, a3), "serif_heavy")
        for col_idx, (cx0, cx1, title_c, stat_s, is_t) in enumerate((
            (1085, 1380, "硬套 1.96", "覆盖 85.5% · 误报 14.5%", False),
            (1405, 1700, "正确 t 分布 (3.182)", "覆盖 95.0% · 误报 5.0%", True),
        )):
            mid_x = 0.5 * (cx0 + cx1)
            txt(draw, (mid_x, 272), title_c, 24, ICE_BLUE if is_t else CORAL, "sans_bold", "mm")
            draw.line((mid_x, 302, mid_x, 765), fill=GOLD, width=2)
            mult = 3.1824 if is_t else 1.96
            scale_x = (cx1 - cx0) / 8.8
            for r_i, (m_v, se_v, ok_z, ok_t) in enumerate(rows):
                show_r = smoothstep(r_i * 0.14, r_i * 0.14 + 0.35, elapsed) if step == 3 else 1.0
                if show_r <= 0.02:
                    continue
                ry = 318 + r_i * 31
                ok = ok_t if is_t else ok_z
                bar_col = (ICE_BLUE if is_t else CORAL) if ok else WHITE
                lx = clamp(mid_x + (m_v - mult * se_v) * scale_x, cx0, cx1)
                rx = clamp(mid_x + (m_v + mult * se_v) * scale_x, cx0, cx1)
                draw.line((lx, ry, rx, ry), fill=_fade_col(bar_col, show_r), width=3 if ok else 6)
                mx = clamp(mid_x + m_v * scale_x, cx0, cx1)
                dot_r = 4 if ok else 6
                draw.ellipse((mx - dot_r, ry - dot_r, mx + dot_r, ry + dot_r), fill=_fade_col(bar_col, show_r))
            txt(draw, (mid_x, 800), stat_s, 22, ICE_BRIGHT if is_t else CORAL_BRIGHT, "sans_bold", "mm")
        txt(draw, (1085, 846), "金线 = 真值 · 白色粗条 = 未覆盖真值", 23, _fade_col((184, 192, 204), a3), "sans_med", "lm")
    else:
        txt(draw, (1085, 255), "为什么结论会反转？", 32, WHITE, "serif_heavy")
        math_eq(draw, (1088, 365), r"t_{\text{obs}} = \frac{1.10}{0.414} = 2.655", size=40, fill=GOLD, anchor="lm")
        math_eq(draw, (1088, 470), r"1.960 \;<\; 2.655 \;<\; 3.182", size=40, fill=CORAL_BRIGHT if step >= 1 else MUTED, anchor="lm")
        txt(draw, (1088, 558), "恰好落在两把尺子之间的灰色地带", 26, SOFT_WHITE, "sans_med")
        mbox = (1095, 625, 1705, 815)
        xs_m = np.linspace(-4.5, 4.5, 180)
        pulse_a = 0.8 + 0.2 * math.sin(t * 2.2)
        draw_curve_with_fill(canvas, mbox, xs_m, normal_pdf(xs_m), -4.5, 4.5, 0.44, GOLD, alpha=0.65, width=2.4, dashed=True)
        draw_curve_with_fill(canvas, mbox, xs_m, t_pdf(xs_m, 3.0), -4.5, 4.5, 0.44, ICE_BLUE, alpha=pulse_a, width=3.2, fill_alpha=0.12)
        draw_axis_x(draw, mbox, ((0.0, "−4"), (0.5, "0"), (1.0, "+4")))


# ---------------------------------------------------------------------------
# Scene 10: 1908 First Clinical Paired t-Test (Cushny & Peebles 1905)
# ---------------------------------------------------------------------------


def scene_cushny_1908(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "历史上第一例临床配对 t 检验", "10 位患者服用两种安眠药的额外睡眠配对差（小时）", "论文原始数据 · Cushny & Peebles (1905)")

    x0, x1, y_top, y_bot = 165, 1020, 240, 565
    def px(v: float) -> float:
        return x0 + (v / 5.0) * (x1 - x0)

    draw.line((x0, y_top, x0, y_bot), fill=FAINT, width=2)
    draw_axis_x(draw, (x0, y_top, x1, y_bot), ((0.0, "0"), (0.2, "+1"), (0.4, "+2"), (0.6, "+3"), (0.8, "+4"), (1.0, "+5")), unit="小时")

    rev_all = ease_out_cubic(smoothstep(0.05, 1.8, elapsed)) if step == 1 else (1.0 if step >= 1 else ease_out_cubic(smoothstep(0.2, 1.5, elapsed)) * 0.45)

    def _paint_patients(d, m, s):
        if step >= 2:
            mx = px(CUSHNY_MEAN)
            d.line((*m(mx, y_top), *m(mx, y_bot)), fill=(*GOLD, 210), width=3 * s)
        for i, diff in enumerate(CUSHNY_DIFFS):
            p_i = 1.0 if step >= 2 else clamp(rev_all * 1.75 - i * 0.075, 0.0, 1.0)
            ry = y_top + 18 + i * 31
            cur_x = px(diff * p_i)
            col = GOLD if diff >= 4.0 else ICE_BLUE
            if cur_x > x0 + 2:
                d.line((*m(x0, ry), *m(cur_x, ry)), fill=(*col, 150), width=3 * s)
            cx, cy = m(cur_x, ry)
            r = 7.5 * s
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*col, 255))
    aa_overlay(canvas, (145, 225, 1045, 580), _paint_patients)

    # Put labels for dots near +1.58 mean line cleanly ABOVE-LEFT of the dot (zero stem or mean-line overlap!)
    for i, diff in enumerate(CUSHNY_DIFFS):
        ry = y_top + 18 + i * 31
        txt(draw, (148, ry), f"#{i + 1}", 19, MUTED, "math", "rm")
        if step >= 1:
            val_s = f"+{diff:.1f}" if diff > 0 else "0.0"
            if 1.10 <= diff <= 1.65:
                txt(draw, (px(diff) - 14, ry - 6), val_s, 18, SOFT_WHITE, "math", "rb")
            else:
                txt(draw, (px(diff) + 14, ry), val_s, 19, GOLD if diff >= 4.0 else SOFT_WHITE, "math", "lm")

    if step >= 2:
        txt(draw, (px(CUSHNY_MEAN) + 10, y_top - 8), "均值 +1.58 h", 24, GOLD, "sans_bold", "lb")

    # Fixed CRITICAL #8 & #3: both CI labels stay strictly inside left column x <= 1020, zero t₉ tofu!
    if step >= 3:
        a3 = ease_out_cubic(smoothstep(0.1, 1.3, elapsed))
        cbox = (165, 650, 1020, 825)
        draw_axis_x(draw, cbox, ((0.0, "0"), (0.25, "+0.8"), (0.5, "+1.6"), (0.75, "+2.4"), (1.0, "+3.2")), unit="小时")
        def cpx(v: float) -> float:
            return cbox[0] + (v / 3.2) * (cbox[2] - cbox[0])
        draw.line((cpx(0.0), 648, cpx(0.0), cbox[3]), fill=CORAL, width=2)

        lo_t = lerp(CUSHNY_MEAN, CUSHNY_CI_T[0], a3)
        hi_t = lerp(CUSHNY_MEAN, CUSHNY_CI_T[1], a3)
        lo_z = lerp(CUSHNY_MEAN, CUSHNY_CI_Z[0], a3)
        hi_z = lerp(CUSHNY_MEAN, CUSHNY_CI_Z[1], a3)

        def _paint_cushny_ci(d, m, s):
            d.line((*m(cpx(lo_z), 708), *m(cpx(hi_z), 708)), fill=(*MUTED, 195), width=4 * s)
            d.line((*m(cpx(lo_t), 776), *m(cpx(hi_t), 776)), fill=(*ICE_BLUE, 255), width=6 * s)
            for xv in (lo_t, hi_t):
                d.line((*m(cpx(xv), 762), *m(cpx(xv), 790)), fill=(*ICE_BLUE, 255), width=4 * s)
            mx, my = m(cpx(CUSHNY_MEAN), 776)
            d.ellipse((mx - 8 * s, my - 8 * s, mx + 8 * s, my + 8 * s), fill=(*GOLD, 255))
        aa_overlay(canvas, (150, 680, 1035, 815), _paint_cushny_ci)
        # Centered strictly above each bar inside [165..1020]
        txt(draw, (cpx(CUSHNY_MEAN), 686), "正态 1.96：[+0.82, +2.34] h", 21, MUTED, "sans_med", "mb")
        txt(draw, (cpx(CUSHNY_MEAN), 754), "t 分布 (ν = 9, 2.262)：[+0.70, +2.46] h", 23, ICE_BLUE, "sans_bold", "mb")

    # Right stats column (x=1100..1735): zero qquad!
    draw.line((1068, 210, 1068, 850), fill=FAINT, width=1)
    txt(draw, (1105, 224), "Student (1908) 经典算例", 32, WHITE, "serif_heavy")
    math_eq(draw, (1108, 315), r"n = 10,\quad\quad \nu = n - 1 = 9", size=38, fill=ICE_BLUE, anchor="lm")
    if step >= 2:
        a2 = smoothstep(0.0, 0.55, elapsed) if step == 2 else 1.0
        math_eq(draw, (1108, 410), r"\bar d = +1.58\;\text{小时}", size=44, fill=GOLD, alpha=a2, anchor="lm")
        math_eq(draw, (1108, 498), r"S_d = 1.23,\quad\quad \text{SE} = 0.389", size=36, fill=SOFT_WHITE, alpha=a2, anchor="lm")
        math_eq(draw, (1108, 592), r"t = \frac{1.58}{0.389} = 4.06 \quad (p = 0.0028)", size=38, fill=WHITE, alpha=a2, anchor="lm")
    if step >= 3:
        a3 = smoothstep(0.0, 0.55, elapsed)
        draw.line((1108, 668, 1715, 668), fill=_fade_col(ICE_BLUE, 0.65 * a3), width=2)
        txt(draw, (1108, 704), "自由度 ν = 9 给出更诚实的区间宽度", 26, _fade_col(ICE_BLUE, a3), "sans_bold")
        txt(draw, (1108, 750), "整条 95% 区间依然稳稳落在零的右侧", 25, _fade_col(SOFT_WHITE, a3), "sans_med")
        txt(draw, (1108, 812), "注：Student 1908 原文分母用 n 得 1.17，现代无偏为 1.23", 20, _fade_col(MUTED, a3), "sans_med")


# ---------------------------------------------------------------------------
# Scene 11: Modern Rare-Disease Phase II Trial (9 Boys with DMD)
# ---------------------------------------------------------------------------


def scene_phase2_dmd(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    heading(draw, "跨越 116 年：只有 9 位患者的 II 期临床", "杜氏肌营养不良 (DMD) · ATL1102 开放标签 II 期试验", "论文报告值 · Woodcock 等, PLOS ONE 2024")

    gx0, gy0 = 235, 305
    dx, dy = 185, 168

    def _paint_cohort(d, m, s):
        for idx in range(DMD_N):
            r_i, c_i = divmod(idx, 3)
            cx = gx0 + c_i * dx
            cy = gy0 + r_i * dy
            appear = smoothstep(idx * 0.08, idx * 0.08 + 0.45, elapsed) if step == 2 else 1.0
            pulse = 0.84 + 0.16 * math.sin(t * 2.2 + idx * 0.7)
            tone = GOLD if (step >= 3 and idx == 4) else ICE_BLUE
            alp = round(230 * appear * pulse)
            hx, hy = m(cx, cy - 26)
            hr = 19 * s
            d.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(*tone, alp))
            sx0, sy0 = m(cx - 36, cy)
            sx1, sy1 = m(cx + 36, cy + 68)
            d.pieslice((sx0, sy0, sx1, sy1), 180, 360, fill=(*tone, round(alp * 0.85)))
    aa_overlay(canvas, (130, 225, 725, 760), _paint_cohort, scale=2)

    txt(draw, (420, 770), "n = 9 名不能行走的 DMD 患儿", 32, ICE_BLUE, "sans_bold", "mm")
    txt(draw, (420, 818), "自由度 ν = 8   ·   t 临界值 = 2.306（较 1.96 宽 18%）", 23, MUTED, "sans_med", "mm")

    draw.line((785, 210, 785, 850), fill=FAINT, width=1)
    if step <= 1:
        a = smoothstep(0.0, 0.6, elapsed) if step == 0 else 1.0
        txt(draw, (828, 250), "为什么不能总等 800 位患者？", 38, _fade_col(WHITE, a), "serif_heavy")
        txt(draw, (830, 335), "S1E03 慢阻肺回顾队列：", 27, _fade_col(MUTED, a), "sans_med")
        math_eq(draw, (1185, 348), r"n = 815 \;\Rightarrow\; 1.960", size=38, fill=MUTED, alpha=a, anchor="lm")
        draw.line((830, 412, 1690, 412), fill=FAINT, width=1)
        txt(draw, (830, 452), "罕见病 I / II 期早期试验：", 27, _fade_col(ICE_BLUE, a), "sans_bold")
        math_eq(draw, (1185, 466), r"n = 9,\;\nu = 8 \;\Rightarrow\; 2.306", size=44, fill=GOLD, alpha=a, anchor="lm")
        txt(draw, (830, 565), "患者稀少 + 早期安全性探索，小样本是临床常态", 28, _fade_col(SOFT_WHITE, a), "sans_med")
        return

    a_r = smoothstep(0.0, 0.55, elapsed) if step == 3 else (0.55 if step == 2 else 1.0)
    txt(draw, (828, 224), "停药 4 周后靶向 T 细胞反弹（第 28 周 − 第 24 周）", 27, _fade_col(MUTED, a_r), "sans_med")
    math_eq(draw, (828, 308), r"+0.40 \times 10^9 / L", size=62, fill=GOLD, alpha=a_r, anchor="lm", use_semantic=False)
    txt(draw, (1440, 304), "p = 0.030", 32, _fade_col(ICE_BLUE, a_r), "math_bold", "lm")

    cbox = (835, 375, 1705, 495)
    def rpx(v: float) -> float:
        return cbox[0] + (v - (-0.2)) / 1.2 * (cbox[2] - cbox[0])
    draw_axis_x(draw, cbox, ((0.0, "−0.2"), (1/6, "0"), (0.5, "+0.4"), (5/6, "+0.8"), (1.0, "+1.0")))
    draw.line((rpx(0.0), 380, rpx(0.0), cbox[3]), fill=CORAL, width=2)
    exp3 = ease_out_cubic(smoothstep(0.2, 1.4, elapsed)) if step == 3 else 1.0
    lo_d = lerp(DMD_MEAN, DMD_CI[0], exp3)
    hi_d = lerp(DMD_MEAN, DMD_CI[1], exp3)

    def _paint_dmd_ci(d, m, s):
        d.line((*m(rpx(lo_d), 445), *m(rpx(hi_d), 445)), fill=(*ICE_BLUE, round(255 * a_r)), width=6 * s)
        for xv in (lo_d, hi_d):
            d.line((*m(rpx(xv), 430), *m(rpx(xv), 460)), fill=(*ICE_BLUE, round(255 * a_r)), width=4 * s)
        mx, my = m(rpx(DMD_MEAN), 445)
        d.ellipse((mx - 9 * s, my - 9 * s, mx + 9 * s, my + 9 * s), fill=(*GOLD, round(255 * a_r)))
    aa_overlay(canvas, (820, 410, 1720, 485), _paint_dmd_ci)
    txt(draw, (rpx(DMD_CI[0]), 412), "0.05", 25, _fade_col(ICE_BRIGHT, a_r * exp3), "math_bold", "mb")
    txt(draw, (rpx(DMD_CI[1]), 412), "0.74", 25, _fade_col(ICE_BRIGHT, a_r * exp3), "math_bold", "mb")
    # Fixed CRITICAL #3 & Round-2 spacing: crisp 15px clearance below +0.4/+0.8 ticks
    txt(draw, (1705, 550), "CD3+CD49d+ T 淋巴细胞（论文报告 95% CI）", 21, _fade_col(MUTED, a_r), "sans_med", "rt")

    if step == 4:
        a4 = smoothstep(0.0, 0.55, elapsed)
        draw.line((828, 602, 1705, 602), fill=_fade_col(GOLD, 0.55 * a4), width=2)
        txt(draw, (828, 626), "01 · 严守正态假设边界", 27, _fade_col(GOLD, a4), "sans_bold")
        txt(draw, (828, 668), "n = 9 时须逐个核查偏态与离群值，必要时改用 Wilcoxon 秩检验或置换检验", 24, _fade_col(SOFT_WHITE, a4), "sans_med")
        draw.line((828, 728, 1705, 728), fill=_fade_col(ICE_BLUE, 0.45 * a4), width=1)
        txt(draw, (828, 752), "02 · 区分早期信号与确证疗效", 27, _fade_col(ICE_BLUE, a4), "sans_bold")
        txt(draw, (828, 794), "开放标签单臂 II 期仅评估药效学信号，最终疗效仍须 III 期随机对照确证", 24, _fade_col(SOFT_WHITE, a4), "sans_med")


# ---------------------------------------------------------------------------
# Scene 12: Ethereal Pitch-Black Finale
# ---------------------------------------------------------------------------


def scene_finale(canvas: Image.Image, draw: ImageDraw.ImageDraw, step: int, elapsed: float, t: float):
    xs = np.linspace(-5.8, 5.8, 360)
    box = (240, 118, 1680, 440)
    breath = 0.5 + 0.5 * math.sin(t * 1.05)
    prog = ease_out_cubic(smoothstep(0.0, 1.6, elapsed)) if step == 0 else 1.0
    draw_curve_with_fill(canvas, box, xs, normal_pdf(xs), -5.8, 5.8, 0.44, GOLD, alpha=0.88, width=3.2, fill_alpha=0.07, progress=prog)
    draw_curve_with_fill(
        canvas, box, xs, t_pdf(xs, 2.5 + 0.7 * breath), -5.8, 5.8, 0.44, CORAL,
        alpha=0.92, width=3.8,
        shade_range=(2.0, 5.8), shade_col=CORAL, shade_alpha=0.22 + 0.08 * breath, progress=prog,
    )
    draw_curve_with_fill(
        canvas, box, xs, t_pdf(xs, 2.5 + 0.7 * breath), -5.8, 5.8, 0.44, CORAL,
        alpha=0.92, width=0.1,
        shade_range=(-5.8, -2.0), shade_col=CORAL, shade_alpha=0.22 + 0.08 * breath, progress=prog,
    )
    draw.line((240, 440, 1680, 440), fill=(42, 54, 72), width=1)

    # Fixed CRITICAL #2: Unicode ∼ instead of \sim!
    a_eq = smoothstep(0.2, 1.0, elapsed) if step == 0 else 1.0
    math_eq(draw, (960, 520), r"T \;=\; \frac{\bar X - \mu}{S / \sqrt{n}} \;∼\; t_{n-1}", size=58, fill=WHITE, alpha=a_eq, anchor="mm")

    a_q = smoothstep(0.1, 0.9, elapsed) if step == 1 else smoothstep(1.2, 2.2, elapsed)
    txt(draw, (960, 704), "样本越少，越要对未知留出宽容的尾巴。", 60, _fade_col(WHITE, a_q), "serif_heavy", "mm")

    if step == 1:
        a_c = smoothstep(0.6, 1.5, elapsed)
        txt(draw, (960, 818), "STUDENT (1908) · PEARSON (1900) · COCHRAN (1934)", 24, _fade_col((169, 178, 192), a_c), "math", "mm")
        txt(draw, (960, 852), "HENDERSON ET AL. (2018) · WOODCOCK ET AL. (2024)", 24, _fade_col((169, 178, 192), a_c), "math", "mm")
        txt(draw, (960, 922), "钟形之外  ·  BeyondTheBell", 32, _fade_col(GOLD, a_c), "serif_heavy", "mm")


# ---------------------------------------------------------------------------
# Master Frame Dispatcher + Foreground CameraRig + Dip-to-Black Transitions
# ---------------------------------------------------------------------------

DRAWERS = {
    "guinness": scene_guinness,
    "seeds_hook": scene_seeds_hook,
    "wobble": scene_wobble,
    "orthogonal": scene_orthogonal,
    "cochran": scene_cochran,
    "chi2_t": scene_chi2_t,
    "t_density": scene_t_density,
    "heavy_tails": scene_heavy_tails,
    "ai_seeds": scene_ai_seeds,
    "cushny_1908": scene_cushny_1908,
    "phase2_dmd": scene_phase2_dmd,
    "finale": scene_finale,
}

SCENE_RIGS = {
    "guinness": ck.CameraRig("breathe", zoom_amount=0.028, pan_px=14.0, breath_hz=0.18),
    "seeds_hook": ck.CameraRig("breathe", zoom_amount=0.032, pan_px=16.0, breath_hz=0.18),
    "wobble": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=14.0, breath_hz=0.18),
    "orthogonal": ck.CameraRig("breathe", zoom_amount=0.028, pan_px=14.0, breath_hz=0.18),
    "cochran": ck.CameraRig("breathe", zoom_amount=0.028, pan_px=14.0, breath_hz=0.18),
    "chi2_t": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=15.0, breath_hz=0.18),
    "t_density": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=15.0, breath_hz=0.18),
    "heavy_tails": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=15.0, breath_hz=0.18),
    "ai_seeds": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=15.0, breath_hz=0.18),
    "cushny_1908": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=15.0, breath_hz=0.18),
    "phase2_dmd": ck.CameraRig("breathe", zoom_amount=0.030, pan_px=15.0, breath_hz=0.18),
    "finale": ck.CameraRig("breathe", zoom_amount=0.036, pan_px=16.0, breath_hz=0.18),
}


def _scene_bounds(segments: Sequence[Dict]) -> Dict[str, Tuple[float, float]]:
    bounds: Dict[str, Tuple[float, float]] = {}
    for seg in segments:
        sc = seg["scene"]
        st = float(seg["start"])
        en = float(seg["end"]) + float(seg.get("pause_after", 0.34))
        if sc not in bounds:
            bounds[sc] = (st, en)
        else:
            bounds[sc] = (min(bounds[sc][0], st), max(bounds[sc][1], en))
    return bounds


def _mascot_mood_and_gaze(scene: str, step: int) -> Tuple[str, Tuple[float, float]]:
    curious = {("guinness", 1), ("guinness", 2), ("seeds_hook", 3), ("wobble", 2), ("phase2_dmd", 0)}
    think = {("wobble", 3), ("orthogonal", 1), ("cochran", 1), ("cochran", 2), ("t_density", 1), ("t_density", 2), ("t_density", 3)}
    eureka = {("guinness", 6), ("orthogonal", 3), ("cochran", 4), ("cochran", 5), ("chi2_t", 2), ("chi2_t", 3), ("t_density", 4), ("t_density", 5), ("heavy_tails", 3), ("cushny_1908", 3)}
    skeptical = {("guinness", 3), ("seeds_hook", 2), ("wobble", 4), ("ai_seeds", 2), ("ai_seeds", 3), ("phase2_dmd", 4)}
    if scene == "finale":
        mood = "happy"
    elif (scene, step) in eureka:
        mood = "eureka"
    elif (scene, step) in curious:
        mood = "curious"
    elif (scene, step) in think:
        mood = "think"
    elif (scene, step) in skeptical:
        mood = "skeptical"
    else:
        mood = "explain"

    if scene == "guinness":
        eyes = (1320, 480) if step <= 3 else (520, 480)
    elif scene in ("orthogonal", "cochran"):
        eyes = (500, 520) if step <= 2 else (1300, 480)
    elif scene == "finale":
        eyes = (960, 460)
    else:
        eyes = (940, 480)
    return mood, eyes


def render_frame(t: float, context: dict) -> Image.Image:
    manifest = context["manifest"]
    segments = manifest["segments"]
    starts = context.get("starts") or [s["start"] for s in segments]
    bounds = context.get("_scene_bounds")
    if bounds is None:
        bounds = _scene_bounds(segments)
        context["_scene_bounds"] = bounds
    duration = float(manifest["total_duration"])

    cue_idx = max(0, bisect_right(starts, t) - 1)
    cue = segments[cue_idx]
    scene = cue["scene"]
    step = int(cue["step"])
    elapsed = max(0.0, t - float(cue["start"]))
    sc_st, sc_en = bounds[scene]
    sc_local = max(0.0, t - sc_st)
    sc_dur = max(1.0, sc_en - sc_st)

    # 1) Pure pitch-black foreground stage (or feathered archival portrait in Scene 1)
    if scene == "guinness":
        if step <= 3:
            cam = clamp((step + clamp(elapsed / 9.0, 0.0, 1.0)) / 4.0, 0.0, 1.0)
            canvas = portrait_frame("gosset", round(48 * cam), WIDTH, HEIGHT).copy()
        else:
            cam = clamp(((step - 4) + clamp(elapsed / 9.0, 0.0, 1.0)) / 3.0, 0.0, 1.0)
            canvas = portrait_frame("pearson", round(48 * cam), WIDTH, HEIGHT).copy()
    else:
        canvas = ck.make_pitch_black_bg((WIDTH, HEIGHT))
        # Ultra-subtle breathing deep-space bokeh motes (keeps stage alive with zero visual noise)
        canvas = ck.draw_ambient_particles(canvas, t, ICE_BLUE, count=20)

    draw = ImageDraw.Draw(canvas)
    DRAWERS[scene](canvas, draw, step, elapsed, t)

    # 2) Subtle anti-slideshow CameraRig applied ONLY to the foreground stage (never shakes UI/subtitles!)
    rig = SCENE_RIGS.get(scene, ck.CameraRig("breathe"))
    canvas = ck.apply_camera_rig(canvas, sc_local, sc_dur, rig=rig)

    # 3) Smooth dip-to-black scene transitions
    dip = 0.0
    if scene != "guinness" and t - sc_st < 0.30:
        dip = max(dip, 1.0 - smoothstep(sc_st, sc_st + 0.30, t))
    if scene != "finale" and sc_en - t < 0.28:
        dip = max(dip, smoothstep(sc_en - 0.28, sc_en, t))
    if dip > 0.005:
        canvas = ck.apply_dip_veil(canvas, dip, color=(0, 0, 0))

    # 4) Rock-steady top timeline hairline (2px)
    d_ui = ImageDraw.Draw(canvas)
    d_ui.line((96, 12, WIDTH - 96, 12), fill=(26, 34, 48), width=2)
    prog_x = 96 + (WIDTH - 192) * clamp(t / max(1e-6, duration), 0.0, 1.0)
    d_ui.line((96, 12, prog_x, 12), fill=ICE_BLUE, width=2)

    # 5) Little Sigma mascot with live WAV RMS lip sync & dynamic gaze
    mood, eyes = _mascot_mood_and_gaze(scene, step)
    talk = ck.speech_level_at(t, segments)
    canvas = ck.draw_sigma_creature(
        canvas,
        (1816, 902),
        scale=0.66,
        t=t,
        mood=mood,
        look_at=eyes,
        talk_level=talk,
        facing="left",
    )

    # 6) Rock-steady pure-black cinema subtitle band with silky fade
    sub_txt, sub_a = ck.active_subtitle(t, segments)
    if sub_txt.strip() and sub_a > 0.02:
        d2 = ImageDraw.Draw(canvas)
        d2.line((120, 954, WIDTH - 120, 954), fill=_fade_col((28, 38, 56), sub_a), width=1)
        txt(d2, (WIDTH / 2, 1008), sub_txt.strip(), 36, _fade_col(WHITE, sub_a), "sans_med", "mm")

    # 7) Episode fade-in and fade-out
    fade = smoothstep(0.0, 0.55, t) * smoothstep(0.0, 0.90, duration - t)
    if fade < 0.999:
        canvas = Image.blend(Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255)), canvas, fade)

    return canvas
