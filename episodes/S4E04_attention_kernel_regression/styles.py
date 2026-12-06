"""Shared palette, typography, antialiased primitives, and stage chrome for S4E04.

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

# Semantic symbol colors for S4E04
COLOR_MAP = {
    "Q": BLUE,
    "q": BLUE,
    "x": BLUE,
    "X": BLUE,
    "K": GOLD,
    "k": GOLD,
    "h": GOLD,
    "w": GOLD,
    "τ": GOLD,
    "d": GOLD,
    "V": MINT,
    "v": MINT,
    "y": MINT,
    "Y": MINT,
    "m": MINT,
    "φ": VIOLET,
    "ϕ": VIOLET,
    "W": VIOLET,
    "p": BLUE,
    "z": CORAL,
    "σ": CORAL,
    "H": MINT,
    "N": CORAL,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None):
    cmap = COLOR_MAP if color_map is None else color_map
    return _base_formula(draw, xy, expression, size=size, fill=fill, anchor=anchor, color_map=cmap)


def draw_glow_polyline_hi(d, pts, rgb, s, width=2.8, alpha=245, glow=True):
    if len(pts) < 2:
        return
    if glow:
        d.line(pts, fill=(*rgb, int(alpha * 0.24)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def draw_kernel_emblem_hi(d, m, s, cx, cy, rx=150, ry=92, phase=0.0, alpha=1.0):
    """Minimalist 3B1B glowing Kernel-Attention emblem:
    Gaussian smoothing bell centered on Query q, radiating weighted arcs to Key-Value nodes.
    """
    # Baseline axis
    d.line((*m(cx - rx - 14, cy + 44), *m(cx + rx + 14, cy + 44)), fill=(*FAINT, int(210 * alpha)), width=max(1, int(1.8 * s)))

    # Smooth Gaussian kernel bell curve
    pts = []
    shift = 12.0 * math.sin(phase)
    for idx in range(73):
        u = -1.0 + 2.0 * idx / 72.0
        px = cx + u * rx
        g = math.exp(-0.5 * ((u * rx - shift) / (rx * 0.34)) ** 2)
        py = cy + 44 - g * (ry * 1.12)
        pts.append(m(px, py))
    draw_glow_polyline_hi(d, pts, VIOLET, s, width=3.0, alpha=int(240 * alpha), glow=True)

    # Query node at peak
    qx = cx + shift
    qy = cy + 44 - ry * 1.12
    # Radiating weighted arcs to 5 Key/Value nodes along baseline
    key_xs = [cx - rx * 0.78, cx - rx * 0.38, cx, cx + rx * 0.38, cx + rx * 0.78]
    for idx, kx in enumerate(key_xs):
        w = math.exp(-0.5 * ((kx - qx) / (rx * 0.34)) ** 2)
        ky = cy + 44
        # Vertical stem up to bell curve
        hy = ky - w * (ry * 1.12)
        d.line((*m(kx, ky), *m(kx, hy)), fill=(*GOLD, int((60 + 185 * w) * alpha)), width=max(1, int((1.5 + 2.4 * w) * s)))
        # Attention arc from Query to Key node
        arc_pts = []
        for k_step in range(19):
            tt = k_step / 18.0
            ax = qx + (kx - qx) * tt
            ay = qy + (ky - qy) * tt - math.sin(math.pi * tt) * (18.0 + 14.0 * w)
            arc_pts.append(m(ax, ay))
        col_arc = BLUE if w > 0.45 else MUTED
        d.line(arc_pts, fill=(*col_arc, int((40 + 175 * w) * alpha)), width=max(1, int((1.2 + 1.8 * w) * s)), joint="curve")

        # Key node dot
        kr = 4.2 + 3.2 * w
        d.ellipse((*m(kx - kr, ky - kr), *m(kx + kr, ky + kr)), fill=(*GOLD, int((110 + 140 * w) * alpha)))

    # Query glowing center node
    d.ellipse((*m(qx - 11, qy - 11), *m(qx + 11, qy + 11)), fill=(*BLUE, int(55 * alpha)))
    d.ellipse((*m(qx - 6.0, qy - 6.0), *m(qx + 6.0, qy + 6.0)), fill=(*WHITE, int(250 * alpha)), outline=(*BLUE, int(250 * alpha)), width=max(1, int(2 * s)))


def colormap_attn(v: float) -> tuple:
    """Dark-stage scientific heatmap colormap: deep ink -> indigo -> cyan -> warm gold."""
    t = max(0.0, min(1.0, float(v)))
    if t < 0.35:
        u = t / 0.35
        return (int(12 + u * 34), int(18 + u * 34), int(38 + u * 92))
    if t < 0.70:
        u = (t - 0.35) / 0.35
        return (int(46 + u * 78), int(52 + u * 136), int(130 + u * 112))
    u = (t - 0.70) / 0.30
    return (int(124 + u * 131), int(188 + u * 22), int(242 - u * 132))


def colormap_corr(v: float) -> tuple:
    """Warm-coral colormap for Pearson correlation matrix to visually contrast with Attention."""
    t = max(0.0, min(1.0, float(v)))
    if t < 0.40:
        u = t / 0.40
        return (int(14 + u * 52), int(18 + u * 26), int(32 + u * 34))
    u = (t - 0.40) / 0.60
    return (int(66 + u * 181), int(44 + u * 96), int(66 + u * 62))


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "nw_1964_hook":
        return ("curious", "explain", "eureka", "happy")[min(step, 3)], (560, 355)
    if scene == "kde_to_nw_proof":
        return ("curious", "think", "explain", "eureka")[min(step, 3)], (520, 350)
    if scene == "bandwidth_bias_var":
        return ("curious", "skeptical", "eureka")[min(step, 2)], (560, 360)
    if scene == "nw_is_attention":
        return ("curious", "think", "eureka", "eureka")[min(step, 3)], (600, 350)
    if scene == "sqrt_d_variance_proof":
        return ("skeptical", "curious", "explain", "eureka")[min(step, 3)], (580, 355)
    if scene == "softmax_gradient_death":
        return ("skeptical", "skeptical", "think", "eureka")[min(step, 3)], (560, 360)
    if scene == "attention_learnable_kernel":
        return ("curious", "explain", "think", "eureka")[min(step, 3)], (580, 350)
    if scene == "kernel_trick_linear_attn":
        return ("skeptical", "curious", "eureka")[min(step, 2)], (560, 355)
    if scene == "single_cell_gene_sentence":
        return ("curious", "explain", "eureka", "happy")[min(step, 3)], (580, 355)
    if scene == "grn_attention_perturbation":
        return ("curious", "skeptical", "eureka", "happy")[min(step, 3)], (560, 350)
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
        episode_code="S4E04",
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
    "draw_kernel_emblem_hi",
    "colormap_attn",
    "colormap_corr",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
