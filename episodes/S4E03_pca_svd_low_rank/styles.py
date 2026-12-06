"""Shared palette, typography, antialiased primitives, and stage chrome for S4E03.

Reuses `cinekit.episode` primitives directly instead of duplicating boilerplate.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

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
    formula as _base_formula,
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
PEARSON_PORTRAIT_PATH = HERE.parent / "S1E04_students_t_distribution" / "assets" / "pearson_1910.jpg"

# Semantic symbol colors for S4E03
COLOR_MAP = {
    "X": BLUE,
    "x": BLUE,
    "V": BLUE,
    "v": BLUE,
    "u": MINT,
    "U": MINT,
    "σ": GOLD,
    "Σ": GOLD,
    "λ": GOLD,
    "S": VIOLET,
    "r": VIOLET,
    "k": VIOLET,
    "B": MINT,
    "A": BLUE,
    "W": WHITE,
    "Δ": GOLD,
    "z": GOLD,
    "p": BLUE,
    "n": MUTED,
    "β": VIOLET,
    "ω": GOLD,
    "τ": GOLD,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def pearson_portrait(width=150, height=182):
    return load_archival_portrait(PEARSON_PORTRAIT_PATH, width=width, height=height, centering=(0.5, 0.34))


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None):
    cmap = COLOR_MAP if color_map is None else color_map
    return _base_formula(draw, xy, expression, size=size, fill=fill, anchor=anchor, color_map=cmap)


def draw_glow_polyline_hi(d, pts, rgb, s, width=2.8, alpha=245, glow=True):
    if len(pts) < 2:
        return
    if glow:
        d.line(pts, fill=(*rgb, int(alpha * 0.24)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def draw_svd_emblem_hi(d, m, s, cx, cy, rx, ry, angle, alpha=1.0):
    """Minimalist 3B1B glowing SVD ellipse emblem with orthogonal singular axes."""
    pts = []
    ca, sa = math.cos(angle), math.sin(angle)
    for k in range(73):
        th = (2.0 * math.pi * k) / 72.0
        lx = rx * math.cos(th)
        ly = ry * math.sin(th)
        px = cx + lx * ca - ly * sa
        py = cy + lx * sa + ly * ca
        pts.append(m(px, py))
    draw_glow_polyline_hi(d, pts, BLUE, s, width=2.8, alpha=int(235 * alpha), glow=True)

    # Major axis (sigma_1 u_1)
    p1 = (cx + rx * ca, cy + rx * sa)
    p1_neg = (cx - rx * ca, cy - rx * sa)
    d.line((*m(*p1_neg), *m(*p1)), fill=(*GOLD, int(110 * alpha)), width=max(1, int(1.6 * s)))
    draw_arrow_hi(d, m(cx, cy), m(*p1), (*GOLD, int(245 * alpha)), width=max(2, int(2.8 * s)), head_len=11 * s)

    # Minor axis (sigma_2 u_2)
    p2 = (cx - ry * sa, cy + ry * ca)
    p2_neg = (cx + ry * sa, cy - ry * ca)
    d.line((*m(*p2_neg), *m(*p2)), fill=(*MINT, int(100 * alpha)), width=max(1, int(1.6 * s)))
    draw_arrow_hi(d, m(cx, cy), m(*p2), (*MINT, int(235 * alpha)), width=max(2, int(2.4 * s)), head_len=10 * s)

    # Center dot
    r0 = 4.5
    d.ellipse((*m(cx - r0, cy - r0), *m(cx + r0, cy + r0)), fill=(*WHITE, int(245 * alpha)))


def colormap_value(v: float) -> tuple:
    """Crisp dark-stage scientific colormap (deep midnight -> ice blue -> mint -> warm gold)."""
    t = max(0.0, min(1.0, float(v)))
    if t < 0.35:
        u = t / 0.35
        return (
            int(10 + u * 26),
            int(18 + u * 54),
            int(36 + u * 96),
        )
    if t < 0.70:
        u = (t - 0.35) / 0.35
        return (
            int(36 + u * 84),
            int(72 + u * 136),
            int(132 + u * 98),
        )
    u = (t - 0.70) / 0.30
    return (
        int(120 + u * 135),
        int(208 + u * 14),
        int(230 - u * 110),
    )


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "pearson_1901_hook":
        return ("curious", "skeptical", "eureka", "explain")[min(step, 3)], (540, 360)
    if scene == "pca_two_faces_pythagoras":
        return ("curious", "explain", "eureka")[min(step, 2)], (520, 360)
    if scene == "lagrange_eigen_proof":
        return ("think", "explain", "eureka", "happy")[min(step, 3)], (560, 355)
    if scene == "svd_geometry_dance":
        return ("curious", "explain", "eureka", "eureka")[min(step, 3)], (580, 350)
    if scene == "eckart_young_theorem":
        return ("curious", "explain", "think", "eureka")[min(step, 3)], (620, 360)
    if scene == "rank_energy_spectrum":
        return ("curious", "explain", "eureka")[min(step, 2)], (560, 360)
    if scene == "lora_intrinsic_rank":
        return ("skeptical", "curious", "eureka", "happy")[min(step, 3)], (580, 350)
    if scene == "lora_gpt3_and_sim":
        return ("curious", "eureka", "think", "eureka")[min(step, 3)], (600, 360)
    if scene == "scrna_svd_mp_law":
        return ("curious", "think", "explain", "eureka")[min(step, 3)], (560, 360)
    if scene == "scrna_alra_gene_modules":
        return ("curious", "skeptical", "eureka", "happy")[min(step, 3)], (580, 355)
    if scene == "takeaway":
        return ("happy", "curious")[min(step, 1)], (640, 330)
    if scene == "outro":
        return ("happy", "happy")[min(step, 1)], (640, 300)
    return "explain", (590, 355)


def render_scene_frame(t, context, scene_titles, scene_drawers):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S4E03",
        brand="钟形之外",
        mascot_fn=mascot_mood_and_gaze,
        accent=BLUE,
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
    "COLOR_MAP",
    "sim_data",
    "pearson_portrait",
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
    "draw_svd_emblem_hi",
    "colormap_value",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
