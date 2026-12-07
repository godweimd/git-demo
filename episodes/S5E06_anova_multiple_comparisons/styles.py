"""Shared dark-stage palette, simulation cache, archival portrait, and Little Sigma choreography for S5E06."""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from cinekit.episode import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    INK,
    MINT,
    MUTED,
    STAGE_H,
    STAGE_W,
    VIOLET,
    WHITE,
    aa_overlay,
    color,
    draw_arrow_hi,
    draw_axis,
    draw_dashed_line,
    formula,
    heading,
    label,
    load_archival_portrait,
    paste_portrait,
    progress,
    render_scene_frame as _base_render_scene_frame,
    stage,
    subheading,
)

HERE = Path(__file__).resolve().parent
S5E01_ASSETS = HERE.parent / "S5E01_sampling_distributions" / "assets"
WIDTH = STAGE_W
HEIGHT = STAGE_H

# Shared S5E01–S5E08 trial group colors (identical across all episodes)
CTRL_COLOR = BLUE   # Control group
LOW_COLOR = GOLD    # Low-dose group
HIGH_COLOR = MINT   # High-dose group

# Semantic symbol colors (consistent with BeyondTheBell)
COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "μ": GOLD,
    "σ": CORAL,
    "α": CORAL,
    "F": VIOLET,
    "q": GOLD,
    "t": BLUE,
    "d": MINT,
    "k": BLUE,
    "N": BLUE,
    "n": BLUE,
    "p": CORAL,
}


@lru_cache(maxsize=1)
def sim_data() -> Dict[str, Any]:
    cache = HERE / "work" / "sim_data.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    from .sim_check import compute_all_data

    return compute_all_data()


@lru_cache(maxsize=4)
def fisher_portrait(width: int = 166, height: int = 198) -> Image.Image:
    return load_archival_portrait(
        S5E01_ASSETS / "fisher.jpg",
        crop=(0.04, 0.02, 0.96, 0.96),
        centering=(0.5, 0.30),
        width=width,
        height=height,
    )


def draw_dot_hi(
    d: ImageDraw.ImageDraw,
    pt: Tuple[float, float],
    r: float,
    rgb: Tuple[int, int, int],
    s: int,
    alpha: float = 1.0,
    glow: bool = True,
) -> None:
    if alpha <= 0.01:
        return
    cx, cy = pt
    rad = r * s
    if glow:
        gr = rad * 1.95
        d.ellipse((cx - gr, cy - gr, cx + gr, cy + gr), fill=(*rgb, int(46 * alpha)))
    d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(*rgb, int(244 * alpha)))


def draw_glow_polyline_hi(
    d: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    rgb: Tuple[int, int, int],
    s: int,
    width: float = 2.6,
    alpha: float = 1.0,
) -> None:
    if len(pts) < 2 or alpha <= 0.01:
        return
    for mult, a_fac in ((3.0, 0.14), (1.7, 0.32), (1.0, 0.96)):
        d.line(
            pts,
            fill=(*rgb, int(255 * a_fac * alpha)),
            width=max(1, int(round(width * mult * s))),
            joint="curve",
        )


def draw_filled_curve_hi(
    d: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    base_y: float,
    rgb: Tuple[int, int, int],
    s: int,
    fill_alpha: int = 44,
    line_width: float = 2.5,
    alpha: float = 1.0,
) -> None:
    if len(pts) < 2 or alpha <= 0.01:
        return
    poly = [(pts[0][0], base_y)] + list(pts) + [(pts[-1][0], base_y)]
    d.polygon(poly, fill=(*rgb, int(fill_alpha * alpha)))
    draw_glow_polyline_hi(d, pts, rgb, s, width=line_width, alpha=alpha)


def draw_ci_bar_hi(
    d: ImageDraw.ImageDraw,
    m,
    s: int,
    x_lo: float,
    x_est: float,
    x_hi: float,
    y: float,
    rgb: Tuple[int, int, int],
    alpha: float = 1.0,
    width: float = 3.2,
    cap: float = 9.0,
    dot_r: float = 6.2,
) -> None:
    """Draw a sleek horizontal confidence interval bar with end-caps and glowing point estimate."""
    if alpha <= 0.01:
        return
    p_lo = m(x_lo, y)
    p_hi = m(x_hi, y)
    p_est = m(x_est, y)
    # Soft glow under bar
    d.line((*p_lo, *p_hi), fill=(*rgb, int(52 * alpha)), width=max(2, int(width * 2.5 * s)))
    d.line((*p_lo, *p_hi), fill=(*rgb, int(235 * alpha)), width=max(1, int(width * s)))
    # End caps
    for px in (x_lo, x_hi):
        c0 = m(px, y - cap)
        c1 = m(px, y + cap)
        d.line((*c0, *c1), fill=(*rgb, int(235 * alpha)), width=max(1, int(2.4 * s)))
    draw_dot_hi(d, p_est, dot_r, rgb, s, alpha=alpha, glow=True)


def draw_anova_emblem_hi(
    d: ImageDraw.ImageDraw,
    m,
    s: int,
    cx: float,
    cy: float,
    w: float,
    h: float,
    phase: float = 0.0,
    alpha: float = 1.0,
) -> None:
    """Minimalist 3B1B cover emblem: three dose-group bells + F-distribution silhouette + Tukey bars."""
    xs = np.linspace(-7.0, 10.5, 180)
    base_y = cy + h * 0.16
    x_lo, x_hi = -7.0, 10.5

    def _px(v: float) -> float:
        return cx - w * 0.48 + (v - x_lo) / (x_hi - x_lo) * (w * 0.96)

    # Three group bells at -3 (BLUE), +2 (GOLD), +4 (MINT)
    for mu, sd, col in ((-3.0, 1.9, CTRL_COLOR), (2.0, 2.3, LOW_COLOR), (4.0, 2.1, HIGH_COLOR)):
        ys = np.exp(-0.5 * ((xs - mu) / sd) ** 2)
        pts = [m(_px(float(x)), base_y - float(y) * h * 0.56) for x, y in zip(xs, ys)]
        draw_filled_curve_hi(d, pts, m(cx, base_y)[1], col, s, fill_alpha=34, line_width=2.4, alpha=alpha)
        # Group mean stem
        mx = _px(mu)
        draw_dashed_line(
            d,
            m(mx, base_y - h * 0.60),
            m(mx, base_y + 6),
            (*col, int(185 * alpha)),
            width=max(1, int(1.6 * s)),
            dash=6 * s,
            gap=5 * s,
        )

    # Baseline
    d.line((*m(cx - w * 0.50, base_y), *m(cx + w * 0.50, base_y)), fill=(*FAINT, int(225 * alpha)), width=2 * s)

    # Simultaneous Tukey interval bars below baseline
    ci_base_y = cy + h * 0.34
    zero_x = cx - w * 0.22
    scale_x = w * 0.056
    draw_dashed_line(
        d,
        m(zero_x, ci_base_y - 16),
        m(zero_x, ci_base_y + 92),
        (*FAINT, int(220 * alpha)),
        width=max(1, int(1.8 * s)),
        dash=6 * s,
        gap=5 * s,
    )
    bars = [
        (7.0, 2.26, 11.74, HIGH_COLOR),
        (5.0, 0.26, 9.74, GOLD),
        (2.0, -2.74, 6.74, CORAL),
    ]
    for idx, (est, lo, hi, col) in enumerate(bars):
        by = ci_base_y + idx * 34 + math.sin(phase + idx * 1.1) * 1.2
        draw_ci_bar_hi(
            d,
            m,
            s,
            zero_x + lo * scale_x,
            zero_x + est * scale_x,
            zero_x + hi * scale_x,
            by,
            col,
            alpha=alpha,
            width=2.8,
            cap=7.0,
            dot_r=5.2,
        )


def mascot_mood_and_gaze(scene: str, step: int) -> Tuple[str, Tuple[int, int]]:
    if scene == "fisher_three_groups_hook":
        return ("happy", "explain", "happy", "curious", "skeptical", "curious")[min(step, 5)], (540, 355)
    if scene == "three_dose_data_setup":
        return ("explain", "explain", "explain", "eureka", "curious", "think")[min(step, 5)], (570, 355)
    if scene == "ss_decomposition_proof":
        return ("curious", "explain", "think", "curious", "eureka", "explain", "happy")[min(step, 6)], (560, 350)
    if scene == "anova_table_and_f_test":
        return ("explain", "explain", "explain", "think", "curious", "eureka", "skeptical")[min(step, 6)], (560, 350)
    if scene == "fwer_inflation_trap":
        return ("curious", "skeptical", "think", "explain", "skeptical", "eureka")[min(step, 5)], (570, 355)
    if scene == "tukey_simultaneous_ci":
        return ("happy", "curious", "eureka", "explain", "think", "happy", "skeptical")[min(step, 6)], (580, 355)
    if scene == "two_factor_interaction":
        return ("curious", "explain", "happy", "explain", "skeptical", "eureka", "think")[min(step, 6)], (590, 350)
    if scene == "ai_ablation_comparison":
        return ("curious", "explain", "happy", "skeptical", "eureka", "happy")[min(step, 5)], (580, 350)
    if scene == "biostat_comparison_hierarchy":
        return ("explain", "explain", "curious", "eureka", "think", "happy")[min(step, 5)], (580, 350)
    if scene == "outro_bridge":
        return ("happy", "explain", "curious", "eureka", "happy")[min(step, 4)], (640, 310)
    return "explain", (590, 355)


def render_scene_frame(t: float, context: Dict[str, Any], scene_titles: Dict[str, str], scene_drawers: Dict[str, Any]):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S5E06",
        brand="钟形之外",
        mascot_fn=mascot_mood_and_gaze,
        accent=VIOLET,
    )


__all__ = [
    "HERE",
    "WIDTH",
    "HEIGHT",
    "INK",
    "WHITE",
    "MUTED",
    "FAINT",
    "BLUE",
    "GOLD",
    "CORAL",
    "MINT",
    "VIOLET",
    "CTRL_COLOR",
    "LOW_COLOR",
    "HIGH_COLOR",
    "COLOR_MAP",
    "sim_data",
    "fisher_portrait",
    "label",
    "formula",
    "color",
    "progress",
    "aa_overlay",
    "stage",
    "heading",
    "subheading",
    "draw_axis",
    "draw_dashed_line",
    "draw_arrow_hi",
    "draw_dot_hi",
    "draw_glow_polyline_hi",
    "draw_filled_curve_hi",
    "draw_ci_bar_hi",
    "draw_anova_emblem_hi",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
