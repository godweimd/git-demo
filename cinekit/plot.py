"""
Mathematical coordinate systems, glowing curves, gradient area fills, and animated Bezier beams.
"""
import math
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .canvas import composite_glow
from .easing import ColorRGB, clamp, lerp_color
from .fonts import get_font


class PlotArea:
    """2D Cartesian data-to-pixel transform rectangle."""

    def __init__(self, x0: int, y0: int, x1: int, y1: int, xmin: float, xmax: float, ymin: float, ymax: float):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.xmin, self.xmax = xmin, xmax
        self.ymin, self.ymax = ymin, ymax

    def to_px(self, x: float, y: float) -> Tuple[float, float]:
        px = self.x0 + (x - self.xmin) / (self.xmax - self.xmin) * (self.x1 - self.x0)
        py = self.y1 - (y - self.ymin) / (self.ymax - self.ymin) * (self.y1 - self.y0)
        return px, py

    def to_px_arr(self, xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        px = self.x0 + (xs - self.xmin) / (self.xmax - self.xmin) * (self.x1 - self.x0)
        py = self.y1 - (ys - self.ymin) / (self.ymax - self.ymin) * (self.y1 - self.y0)
        return px, py


def draw_axes(
    img: Image.Image,
    plot: PlotArea,
    xticks: Sequence[Tuple[float, str]],
    xlabel: str = "",
    ylabel: str = "",
    alpha: float = 1.0,
    show_y_axis: bool = True,
    zero_line: bool = False,
) -> Image.Image:
    """Draw clean scientific axes with centered X label below ticks (guaranteed zero tick collisions)."""
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img
    w, h = img.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    a_line = int(165 * alpha)
    a_grid = int(42 * alpha)
    a_text = int(195 * alpha)
    font_tick = get_font("sans_med", 21)
    font_lbl = get_font("sans_med", 22)

    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = plot.y1 - frac * (plot.y1 - plot.y0)
        d.line([(plot.x0, gy), (plot.x1, gy)], fill=(120, 148, 190, a_grid), width=1)

    if zero_line and plot.xmin < 0 < plot.xmax:
        zx, _ = plot.to_px(0.0, 0.0)
        for yy in range(int(plot.y0), int(plot.y1), 14):
            d.line([(zx, yy), (zx, min(yy + 7, plot.y1))], fill=(180, 198, 225, int(72 * alpha)), width=2)

    d.line([(plot.x0, plot.y1), (plot.x1 + 14, plot.y1)], fill=(186, 202, 226, a_line), width=2)
    d.polygon(
        [(plot.x1 + 18, plot.y1), (plot.x1 + 8, plot.y1 - 5), (plot.x1 + 8, plot.y1 + 5)],
        fill=(186, 202, 226, a_line),
    )

    if show_y_axis:
        d.line([(plot.x0, plot.y1), (plot.x0, plot.y0 - 14)], fill=(186, 202, 226, int(125 * alpha)), width=2)
        d.polygon(
            [(plot.x0, plot.y0 - 18), (plot.x0 - 5, plot.y0 - 8), (plot.x0 + 5, plot.y0 - 8)],
            fill=(186, 202, 226, int(125 * alpha)),
        )
        if ylabel:
            d.text((plot.x0 + 12, plot.y0 - 20), ylabel, font=font_lbl, fill=(165, 185, 212, a_text), anchor="ls")

    for xv, lbl in xticks:
        if plot.xmin - 1e-6 <= xv <= plot.xmax + 1e-6:
            px, _ = plot.to_px(xv, 0.0)
            d.line([(px, plot.y1), (px, plot.y1 + 8)], fill=(186, 202, 226, a_line), width=2)
            d.text((px, plot.y1 + 16), lbl, font=font_tick, fill=(188, 204, 226, a_text), anchor="mt")

    if xlabel:
        d.text(((plot.x0 + plot.x1) * 0.5, plot.y1 + 52), xlabel, font=font_lbl, fill=(215, 225, 240, a_text), anchor="mt")

    img.alpha_composite(layer)
    return img


def fill_curve_gradient(
    img: Image.Image,
    plot: PlotArea,
    xs: np.ndarray,
    ys: np.ndarray,
    color: ColorRGB,
    max_alpha: float = 0.34,
    y_floor: Optional[np.ndarray] = None,
) -> Image.Image:
    """Vectorized vertical translucent gradient fill under a curve (or between two curves)."""
    if len(xs) < 2 or max_alpha <= 0.005:
        return img
    w, h = img.size
    px, py = plot.to_px_arr(xs, ys)
    x_min_i = max(plot.x0, int(math.floor(px.min())))
    x_max_i = min(plot.x1, int(math.ceil(px.max())))
    if x_max_i <= x_min_i:
        return img

    cols = np.arange(x_min_i, x_max_i + 1, dtype=np.float64)
    top_y = np.interp(cols, px, py)
    if y_floor is not None:
        _, py_fl = plot.to_px_arr(xs, y_floor)
        bot_y = np.interp(cols, px, py_fl)
    else:
        bot_y = np.full_like(cols, float(plot.y1))

    y_min_i = max(0, int(math.floor(min(top_y.min(), bot_y.min()))))
    y_max_i = min(h - 1, int(math.ceil(max(top_y.max(), bot_y.max()))))
    if y_max_i <= y_min_i:
        return img

    rows = np.arange(y_min_i, y_max_i + 1, dtype=np.float64)[:, None]
    ty = top_y[None, :]
    by = bot_y[None, :]
    hi = np.minimum(ty, by)
    lo = np.maximum(ty, by)
    inside = (rows >= hi) & (rows <= lo)
    span = np.maximum(lo - hi, 1.0)
    frac = np.clip(1.0 - (rows - hi) / span, 0.0, 1.0)
    aa = np.clip(rows - hi + 0.7, 0.0, 1.0)
    alpha_arr = np.where(inside, (0.18 + 0.82 * (frac ** 1.25)) * aa * max_alpha * 255.0, 0.0)

    patch = np.zeros((y_max_i - y_min_i + 1, x_max_i - x_min_i + 1, 4), dtype=np.uint8)
    patch[:, :, 0] = color[0]
    patch[:, :, 1] = color[1]
    patch[:, :, 2] = color[2]
    patch[:, :, 3] = np.clip(alpha_arr, 0, 255).astype(np.uint8)

    img.alpha_composite(Image.fromarray(patch, mode="RGBA"), dest=(x_min_i, y_min_i))
    return img


def draw_glow_curve(
    img: Image.Image,
    plot: PlotArea,
    xs: np.ndarray,
    ys: np.ndarray,
    color: ColorRGB,
    core_color: Optional[ColorRGB] = None,
    progress: float = 1.0,
    width: int = 5,
    fill_alpha: float = 0.28,
    alpha: float = 1.0,
    dashed: bool = False,
    show_head_spark: bool = True,
) -> Image.Image:
    """Draw a luminous 3Blue1Brown-grade curve with optical Bloom, bright core, gradient fill, and head spark."""
    alpha = clamp(alpha)
    progress = clamp(progress)
    if alpha <= 0.01 or progress <= 0.005 or len(xs) < 2:
        return img
    w, h = img.size

    n_pts = max(2, int(len(xs) * progress))
    xs_sub = xs[:n_pts]
    ys_sub = ys[:n_pts]

    if fill_alpha > 0.005 and not dashed:
        img = fill_curve_gradient(img, plot, xs_sub, ys_sub, color, max_alpha=fill_alpha * alpha)

    px, py = plot.to_px_arr(xs_sub, ys_sub)
    pts = [(float(x), float(y)) for x, y in zip(px, py) if -50 <= y <= h + 50]
    if len(pts) < 2:
        return img

    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(glow_layer)

    if dashed:
        dash_len, gap_len = 14.0, 10.0
        acc, drawing = 0.0, True
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if drawing:
                d.line([p0, p1], fill=(color[0], color[1], color[2], int(230 * alpha)), width=width)
            acc += seg
            if drawing and acc >= dash_len:
                acc, drawing = 0.0, False
            elif not drawing and acc >= gap_len:
                acc, drawing = 0.0, True
        img = composite_glow(img, glow_layer, blur_big=6.0, blur_mid=2.5)
    else:
        d.line(pts, fill=(color[0], color[1], color[2], int(245 * alpha)), width=width + 2, joint="curve")
        img = composite_glow(img, glow_layer, blur_big=14.0, blur_mid=4.5)

        core = core_color if core_color is not None else lerp_color(color, (255, 255, 255), 0.55)
        core_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dc = ImageDraw.Draw(core_layer)
        dc.line(pts, fill=(core[0], core[1], core[2], int(255 * alpha)), width=max(2, width - 2), joint="curve")
        if show_head_spark and 0.01 < progress < 0.995:
            hx, hy = pts[-1]
            dc.ellipse([hx - 11, hy - 11, hx + 11, hy + 11], fill=(color[0], color[1], color[2], int(140 * alpha)))
            dc.ellipse([hx - 5, hy - 5, hx + 5, hy + 5], fill=(255, 255, 255, int(255 * alpha)))
        img.alpha_composite(core_layer)

    return img


def draw_bezier_beam(
    img: Image.Image,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    color: ColorRGB,
    progress: float = 1.0,
    t: float = 0.0,
    alpha: float = 1.0,
    dashed: bool = False,
) -> Image.Image:
    """Draw a glowing quadratic Bezier connector with arrowhead and traveling photon spark."""
    progress = clamp(progress)
    alpha = clamp(alpha)
    if progress <= 0.01 or alpha <= 0.01:
        return img
    w, h = img.size
    us = np.linspace(0.0, progress, 70)
    pts = [
        (
            (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u ** 2 * p2[0],
            (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u ** 2 * p2[1],
        )
        for u in us
    ]
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    if dashed:
        for i in range(0, len(pts) - 2, 3):
            dg.line([pts[i], pts[i + 1]], fill=(color[0], color[1], color[2], int(190 * alpha)), width=3)
    else:
        dg.line(pts, fill=(color[0], color[1], color[2], int(235 * alpha)), width=4, joint="curve")
        if progress > 0.5:
            pu = (t * 0.65) % 1.0
            if pu <= progress:
                px = (1 - pu) ** 2 * p0[0] + 2 * (1 - pu) * pu * p1[0] + pu ** 2 * p2[0]
                py = (1 - pu) ** 2 * p0[1] + 2 * (1 - pu) * pu * p1[1] + pu ** 2 * p2[1]
                dg.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(255, 255, 255, int(240 * alpha)))
        if len(pts) >= 4:
            tip, prev = pts[-1], pts[-3]
            ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
            a1, a2 = ang + 2.65, ang - 2.65
            sz = 15
            dg.polygon(
                [tip, (tip[0] + sz * math.cos(a1), tip[1] + sz * math.sin(a1)), (tip[0] + sz * math.cos(a2), tip[1] + sz * math.sin(a2))],
                fill=(color[0], color[1], color[2], int(245 * alpha)),
            )
    return composite_glow(img, glow, blur_big=10.0, blur_mid=3.5)
