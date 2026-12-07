"""Shared visual helpers, semantic colors, archival portraits, and Little Sigma mapping for S5E03."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

from PIL import Image

from cinekit.episode import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    INK,
    MINT,
    MUTED,
    STAGE_H as HEIGHT,
    STAGE_W as WIDTH,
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

# Unified semantic color map across S5E01-S5E08:
# GOLD  = mu / Low-dose group / Sample mean / t critical
# BLUE  = n / Control group / Z distribution / sample observations
# CORAL = sigma / S / alpha tails / misses / wrong z warning
# MINT  = High-dose group / covered intervals / 1 - alpha confidence / p-hat proportion
COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "μ": GOLD,
    "σ": CORAL,
    "n": BLUE,
    "t": GOLD,
    "T": GOLD,
    "Z": BLUE,
    "z": BLUE,
    "S": CORAL,
    "s": CORAL,
    "α": CORAL,
    "X": GOLD,
    "p": MINT,
    "ν": BLUE,
}


@lru_cache(maxsize=1)
def sim_data() -> dict:
    p = HERE / "work" / "sim_data.json"
    if not p.is_file():
        from .sim_check import main as _run_sim
        _run_sim()
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=6)
def portrait_gosset(width: int = 152, height: int = 180) -> Image.Image:
    return load_archival_portrait(ASSETS / "gosset_1908.jpg", centering=(0.5, 0.34), width=width, height=height)


@lru_cache(maxsize=6)
def portrait_neyman(width: int = 152, height: int = 180) -> Image.Image:
    return load_archival_portrait(ASSETS / "neyman.jpg", centering=(0.5, 0.34), width=width, height=height)


def draw_glow_polyline_hi(d, pts, rgb, s: int, width: float = 2.6, alpha: float = 1.0) -> None:
    if len(pts) < 2 or alpha <= 0.01:
        return
    for mult, a_m in ((2.6, 0.16), (1.5, 0.34), (1.0, 0.96)):
        d.line(pts, fill=(*rgb, int(250 * a_m * alpha)), width=max(1, int(round(width * mult * s))), joint="curve")


def draw_dot_hi(d, pt, r: float, rgb, s: int, alpha: float = 1.0, glow: bool = True) -> None:
    if alpha <= 0.01:
        return
    cx, cy = pt
    rad = r * s
    if glow:
        gr = rad * 1.9
        d.ellipse((cx - gr, cy - gr, cx + gr, cy + gr), fill=(*rgb, int(50 * alpha)))
    d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(*rgb, int(244 * alpha)))


def draw_ci_bar_hi(
    d,
    m,
    s: int,
    x_lo: float,
    x_hi: float,
    x_mid: float,
    y: float,
    rgb: Tuple[int, int, int],
    *,
    alpha: float = 1.0,
    cap_h: float = 8.0,
    line_w: float = 2.6,
    dot_r: float = 4.6,
) -> None:
    """Draw a crisp antialiased horizontal confidence interval bar with end caps and center point."""
    if alpha <= 0.01:
        return
    lw = max(1, int(round(line_w * s)))
    d.line((*m(x_lo, y), *m(x_hi, y)), fill=(*rgb, int(235 * alpha)), width=lw)
    d.line((*m(x_lo, y - cap_h), *m(x_lo, y + cap_h)), fill=(*rgb, int(235 * alpha)), width=lw)
    d.line((*m(x_hi, y - cap_h), *m(x_hi, y + cap_h)), fill=(*rgb, int(235 * alpha)), width=lw)
    draw_dot_hi(d, m(x_mid, y), dot_r, rgb, s, alpha=alpha, glow=False)


def draw_check_badge(draw, cx: float, cy: float, rgb: Tuple[int, int, int], alpha: float = 1.0, r: float = 8.0) -> None:
    """Draw a crisp antialiased vector checkmark icon centered at (cx, cy)."""
    if alpha <= 0.01:
        return
    def _paint(d, m, s):
        pts = [m(cx - r * 0.72, cy + r * 0.04), m(cx - r * 0.14, cy + r * 0.62), m(cx + r * 0.82, cy - r * 0.58)]
        d.line(pts, fill=(*rgb, int(245 * alpha)), width=max(2, int(2.6 * s)), joint="curve")
    aa_overlay(draw, (cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4), _paint)


def draw_cross_badge(draw, cx: float, cy: float, rgb: Tuple[int, int, int], alpha: float = 1.0, r: float = 7.0) -> None:
    """Draw a crisp antialiased vector cross (X) icon centered at (cx, cy)."""
    if alpha <= 0.01:
        return
    def _paint(d, m, s):
        lw = max(2, int(2.6 * s))
        d.line((*m(cx - r * 0.68, cy - r * 0.68), *m(cx + r * 0.68, cy + r * 0.68)), fill=(*rgb, int(245 * alpha)), width=lw)
        d.line((*m(cx + r * 0.68, cy - r * 0.68), *m(cx - r * 0.68, cy + r * 0.68)), fill=(*rgb, int(245 * alpha)), width=lw)
    aa_overlay(draw, (cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4), _paint)


def mascot_mood_and_gaze(scene: str, step: int) -> Tuple[str, Tuple[int, int]]:
    if scene == "point_to_interval_hook":
        return ("explain", "curious", "skeptical", "explain", "think", "curious")[min(step, 5)], (540, 355)
    if scene == "pivot_idea_z_to_t":
        return ("explain", "curious", "explain", "happy", "skeptical", "eureka", "happy")[min(step, 6)], (560, 350)
    if scene == "t_pivot_inversion":
        return ("curious", "explain", "think", "explain", "eureka", "happy", "eureka")[min(step, 6)], (560, 360)
    if scene == "t5_critical_and_calc":
        return ("explain", "explain", "explain", "think", "curious", "explain", "eureka", "skeptical")[min(step, 7)], (560, 355)
    if scene == "coverage_100_sim":
        return ("curious", "explain", "happy", "curious", "explain", "think", "eureka", "skeptical")[min(step, 7)], (520, 365)
    if scene == "misconception_and_knobs":
        return ("think", "skeptical", "skeptical", "eureka", "explain", "curious", "happy")[min(step, 6)], (570, 355)
    if scene == "ai_benchmark_ci":
        return ("explain", "explain", "skeptical", "skeptical", "think", "eureka", "happy")[min(step, 6)], (560, 360)
    if scene == "biostat_mean_ci_revisit":
        return ("explain", "explain", "curious", "think", "skeptical", "explain")[min(step, 5)], (560, 355)
    if scene == "proportion_ci_example":
        return ("curious", "explain", "explain", "explain", "think", "eureka", "skeptical", "happy")[min(step, 7)], (560, 360)
    if scene == "outro_bridge":
        return ("happy", "curious", "eureka", "explain", "happy")[min(step, 4)], (620, 320)
    return "explain", (580, 355)


def render_scene_frame(t, context, scene_titles, scene_drawers):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S5E03",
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
    "COLOR_MAP",
    "sim_data",
    "portrait_gosset",
    "portrait_neyman",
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
    "draw_glow_polyline_hi",
    "draw_dot_hi",
    "draw_ci_bar_hi",
    "draw_check_badge",
    "draw_cross_badge",
    "paste_portrait",
    "render_scene_frame",
]
