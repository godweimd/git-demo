"""Shared dark-stage palette, simulation cache, archival portraits, and Little Sigma choreography for S5E01."""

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
ASSETS = HERE / "assets"
WIDTH = STAGE_W
HEIGHT = STAGE_H

# Shared S5E01–S5E08 trial group colors (kept identical across all 8 episodes)
CTRL_COLOR = BLUE     # Control group
LOW_COLOR = GOLD      # Low-dose group (focal group in S5E01)
HIGH_COLOR = MINT     # High-dose group

# Semantic symbol colors (consistent with BeyondTheBell S1–S4)
COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "μ": GOLD,
    "σ": CORAL,
    "n": BLUE,
    "S": CORAL,
    "s": CORAL,
    "χ": CORAL,
    "T": GOLD,
    "t": GOLD,
    "F": VIOLET,
    "Z": BLUE,
    "e": CORAL,
}


@lru_cache(maxsize=1)
def sim_data() -> Dict[str, Any]:
    cache = HERE / "work" / "sim_data.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    from .sim_check import compute_all_data

    return compute_all_data()


@lru_cache(maxsize=4)
def gosset_portrait(width: int = 164, height: int = 196) -> Image.Image:
    return load_archival_portrait(
        ASSETS / "gosset_1908.jpg",
        crop=(0.06, 0.04, 0.94, 0.94),
        centering=(0.5, 0.34),
        width=width,
        height=height,
    )


@lru_cache(maxsize=4)
def pearson_portrait(width: int = 108, height: int = 128) -> Image.Image:
    return load_archival_portrait(
        ASSETS / "pearson_1910.jpg",
        crop=(0.05, 0.04, 0.95, 0.94),
        centering=(0.5, 0.32),
        width=width,
        height=height,
    )


@lru_cache(maxsize=4)
def fisher_portrait(width: int = 108, height: int = 128) -> Image.Image:
    return load_archival_portrait(
        ASSETS / "fisher.jpg",
        crop=(0.04, 0.02, 0.96, 0.96),
        centering=(0.5, 0.30),
        width=width,
        height=height,
    )


portrait_gosset = gosset_portrait
portrait_pearson = pearson_portrait
portrait_fisher = fisher_portrait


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
        gr = rad * 1.9
        d.ellipse((cx - gr, cy - gr, cx + gr, cy + gr), fill=(*rgb, int(48 * alpha)))
    d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(*rgb, int(242 * alpha)))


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


def draw_sampling_emblem_hi(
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
    """Minimalist 3B1B cover emblem: wide blue population bell vs sharp gold/mint sampling bells."""
    xs = np.linspace(-3.6, 3.6, 160)
    base_y = cy + h * 0.44
    # Wide population bell
    y_pop = np.exp(-0.5 * (xs / 1.35) ** 2)
    pts_pop = [m(cx + (x / 3.6) * (w * 0.5), base_y - float(y) * h * 0.44) for x, y in zip(xs, y_pop)]
    draw_filled_curve_hi(d, pts_pop, m(cx, base_y)[1], BLUE, s, fill_alpha=32, line_width=2.4, alpha=alpha * 0.85)

    # Medium n=6 sampling bell
    y_n6 = np.exp(-0.5 * (xs / 0.65) ** 2)
    pts_n6 = [m(cx + (x / 3.6) * (w * 0.5), base_y - float(y) * h * 0.72) for x, y in zip(xs, y_n6)]
    draw_filled_curve_hi(d, pts_n6, m(cx, base_y)[1], GOLD, s, fill_alpha=46, line_width=2.8, alpha=alpha)

    # Sharp n=24 sampling bell
    y_n24 = np.exp(-0.5 * (xs / 0.34) ** 2)
    pts_n24 = [m(cx + (x / 3.6) * (w * 0.5), base_y - float(y) * h * 0.96) for x, y in zip(xs, y_n24)]
    draw_filled_curve_hi(d, pts_n24, m(cx, base_y)[1], MINT, s, fill_alpha=44, line_width=2.6, alpha=alpha)

    # Baseline and center mu dashed line
    d.line((*m(cx - w * 0.52, base_y), *m(cx + w * 0.52, base_y)), fill=(*FAINT, int(220 * alpha)), width=2 * s)
    draw_dashed_line(
        d,
        m(cx, base_y - h * 1.02),
        m(cx, base_y + 8),
        (*GOLD, int(190 * alpha)),
        width=max(1, int(1.8 * s)),
        dash=8 * s,
        gap=6 * s,
    )

    # Sample-mean dots hovering around center
    for idx, xoff in enumerate((-0.42, -0.18, 0.12, 0.34, -0.05)):
        px = cx + xoff * w * 0.28 + math.sin(phase + idx * 1.3) * 3.0
        py = base_y - 16 - (idx % 3) * 14
        mp = m(px, py)
        r = 4.6 * s
        d.ellipse((mp[0] - r * 1.8, mp[1] - r * 1.8, mp[0] + r * 1.8, mp[1] + r * 1.8), fill=(*GOLD, int(52 * alpha)))
        d.ellipse((mp[0] - r, mp[1] - r, mp[0] + r, mp[1] + r), fill=(*GOLD, int(245 * alpha)))


def mascot_mood_and_gaze(scene: str, step: int) -> Tuple[str, Tuple[int, int]]:
    if scene == "benchmark_hook":
        return ("happy", "curious", "skeptical", "skeptical", "think", "curious")[min(step, 5)], (540, 355)
    if scene == "population_vs_statistic":
        return ("explain", "explain", "think", "curious", "explain", "eureka", "skeptical")[min(step, 6)], (580, 350)
    if scene == "sampling_dist_simulation":
        return ("curious", "explain", "curious", "explain", "eureka", "happy", "eureka", "think")[min(step, 7)], (560, 355)
    if scene == "mean_var_derivation":
        return ("curious", "explain", "happy", "think", "explain", "eureka", "think")[min(step, 6)], (540, 345)
    if scene == "normal_geometry_dof":
        return ("curious", "think", "explain", "explain", "curious", "think", "eureka", "happy")[min(step, 7)], (550, 350)
    if scene == "three_distributions_map":
        return ("happy", "explain", "explain", "curious", "explain", "eureka", "explain", "happy")[min(step, 7)], (600, 350)
    if scene == "ai_benchmark_comparison":
        return ("curious", "explain", "skeptical", "think", "skeptical", "explain", "eureka")[min(step, 6)], (590, 350)
    if scene == "biostat_trial_design":
        return ("happy", "explain", "explain", "explain", "think", "explain", "curious")[min(step, 6)], (580, 355)
    if scene == "low_dose_six_numbers":
        return ("curious", "explain", "explain", "think", "eureka", "happy", "skeptical", "explain")[min(step, 7)], (560, 350)
    if scene == "outro_bridge":
        return ("happy", "curious", "think", "eureka", "happy")[min(step, 4)], (640, 310)
    return "explain", (590, 355)


def render_scene_frame(t: float, context: Dict[str, Any], scene_titles: Dict[str, str], scene_drawers: Dict[str, Any]):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S5E01",
        brand="钟形之外",
        mascot_fn=mascot_mood_and_gaze,
        accent=GOLD,
    )


__all__ = [
    "HERE",
    "ASSETS",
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
    "gosset_portrait",
    "pearson_portrait",
    "fisher_portrait",
    "portrait_gosset",
    "portrait_pearson",
    "portrait_fisher",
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
    "draw_sampling_emblem_hi",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
