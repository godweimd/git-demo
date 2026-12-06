"""Shared palette, typography, antialiased primitives, and stage chrome for S4E05.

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

# Semantic symbol colors for S4E05 (consistent across every formula & chart)
COLOR_MAP = {
    "x": BLUE,
    "X": BLUE,
    "u": BLUE,
    "q": BLUE,
    "y": MINT,
    "Y": MINT,
    "v": MINT,
    "I": MINT,
    "τ": GOLD,
    "s": GOLD,
    "K": GOLD,
    "c": GOLD,
    "N": BLUE,
    "Z": CORAL,
    "k": CORAL,
    "ℒ": VIOLET,
    "L": VIOLET,
    "H": VIOLET,
    "D": GOLD,
    "p": BLUE,
    "f": VIOLET,
    "g": VIOLET,
    "θ": GOLD,
    "ρ": MINT,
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


def draw_hypersphere_emblem_hi(d, m, s, cx, cy, r=136, phase=0.0, alpha=1.0):
    """Minimalist 3B1B glowing Hypersphere Cross-Modal Alignment Emblem:
    Unit sphere with subtle latitude/longitude meridians, where 3 semantic anchors
    pull image (BLUE), text (GOLD), and protein/gene (MINT) embeddings together
    while repelling distinct anchors uniformly apart.
    """
    # Soft outer halo
    d.ellipse(
        (*m(cx - r * 1.07, cy - r * 1.07), *m(cx + r * 1.07, cy + r * 1.07)),
        outline=(*VIOLET, int(46 * alpha)),
        width=max(2, int(4.5 * s)),
    )
    # Main unit sphere rim
    d.ellipse(
        (*m(cx - r, cy - r), *m(cx + r, cy + r)),
        outline=(*VIOLET, int(185 * alpha)),
        width=max(2, int(2.2 * s)),
    )

    # Subtle 3D equator & tilted meridian ellipses
    for ry_ratio, col_ring, ring_a in [(0.34, FAINT, 155), (0.66, FAINT, 90)]:
        pts = []
        for idx in range(73):
            ang = 2.0 * math.pi * idx / 72.0
            px = cx + r * math.cos(ang)
            py = cy + r * ry_ratio * math.sin(ang)
            pts.append(m(px, py))
        d.line(pts, fill=(*col_ring, int(ring_a * alpha)), width=max(1, int(1.3 * s)), joint="curve")

    for rx_ratio in (0.36, 0.72):
        pts = []
        for idx in range(73):
            ang = 2.0 * math.pi * idx / 72.0
            px = cx + r * rx_ratio * math.cos(ang)
            py = cy + r * math.sin(ang)
            pts.append(m(px, py))
        d.line(pts, fill=(*FAINT, int(115 * alpha)), width=max(1, int(1.2 * s)), joint="curve")

    # 3 uniformly spaced semantic anchors on the sphere (120 deg apart)
    base_angles = [phase - 0.55, phase + 1.54, phase + 3.64]
    anchors = []
    for a in base_angles:
        ax = cx + r * 0.74 * math.cos(a)
        ay = cy + r * 0.66 * math.sin(a)
        anchors.append((ax, ay, a))

    # Faint uniformity repulsion dashed triangle between distinct anchors
    for i in range(3):
        p0 = anchors[i][:2]
        p1 = anchors[(i + 1) % 3][:2]
        draw_dashed_line(d, m(*p0), m(*p1), (*CORAL, int(105 * alpha)), width=max(1, int(1.3 * s)), dash=7 * s, gap=6 * s)

    # At each semantic anchor, draw 3 aligned cross-modal vectors (Image=BLUE, Text=GOLD, Protein=MINT)
    modal_offsets = [
        (-19.0, -13.0, BLUE),
        (20.0, -11.0, GOLD),
        (2.0, 21.0, MINT),
    ]
    for ax, ay, a in anchors:
        # Glowing anchor aura
        d.ellipse((*m(ax - 15, ay - 15), *m(ax + 15, ay + 15)), fill=(*VIOLET, int(52 * alpha)))
        # Origin ray from center to anchor
        d.line((*m(cx, cy), *m(ax, ay)), fill=(*VIOLET, int(95 * alpha)), width=max(1, int(1.6 * s)))

        for dx, dy, col_m in modal_offsets:
            # Rotate small offset gently with phase
            rot = a * 0.35
            ox = dx * math.cos(rot) - dy * math.sin(rot)
            oy = dx * math.sin(rot) + dy * math.cos(rot)
            mx, my = ax + ox, ay + oy
            # Attraction geodesic arc pulling modal dot into semantic anchor
            d.line((*m(mx, my), *m(ax, ay)), fill=(*col_m, int(195 * alpha)), width=max(1, int(2.0 * s)))
            d.ellipse((*m(mx - 6.8, my - 6.8), *m(mx + 6.8, my + 6.8)), fill=(*col_m, int(68 * alpha)))
            d.ellipse(
                (*m(mx - 4.4, my - 4.4), *m(mx + 4.4, my + 4.4)),
                fill=(*col_m, int(245 * alpha)),
                outline=(*WHITE, int(220 * alpha)),
                width=max(1, int(1.1 * s)),
            )

        # Bright semantic core star
        d.ellipse(
            (*m(ax - 4.8, ay - 4.8), *m(ax + 4.8, ay + 4.8)),
            fill=(*WHITE, int(250 * alpha)),
            outline=(*VIOLET, int(240 * alpha)),
            width=max(1, int(1.5 * s)),
        )

    # Center origin dot
    d.ellipse((*m(cx - 3.5, cy - 3.5), *m(cx + 3.5, cy + 3.5)), fill=(*MUTED, int(200 * alpha)))


def colormap_sim(v: float) -> tuple:
    """Dark-stage scientific heatmap colormap for cross-modal cosine similarity:
    deep ink -> indigo -> cyan/blue -> glowing gold peak on diagonal.
    """
    t = max(0.0, min(1.0, float(v)))
    if t < 0.38:
        u = t / 0.38
        return (int(10 + u * 30), int(16 + u * 34), int(34 + u * 86))
    if t < 0.72:
        u = (t - 0.38) / 0.34
        return (int(40 + u * 82), int(50 + u * 138), int(120 + u * 124))
    u = (t - 0.72) / 0.28
    return (int(122 + u * 133), int(188 + u * 24), int(244 - u * 135))


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "contrastive_hook":
        return ("curious", "skeptical", "eureka", "happy")[min(step, 3)], (580, 355)
    if scene == "nce_partition_trick":
        return ("skeptical", "think", "eureka")[min(step, 2)], (590, 355)
    if scene == "infonce_formula":
        return ("curious", "explain", "think", "eureka")[min(step, 3)], (570, 355)
    if scene == "mi_lower_bound_proof":
        return ("curious", "explain", "think", "think", "eureka")[min(step, 4)], (540, 350)
    if scene == "alignment_uniformity":
        return ("curious", "explain", "skeptical", "eureka")[min(step, 3)], (590, 355)
    if scene == "temperature_batch_dynamics":
        return ("skeptical", "think", "skeptical", "eureka")[min(step, 3)], (570, 355)
    if scene == "simclr_clip_architecture":
        return ("curious", "explain", "eureka", "happy")[min(step, 3)], (580, 350)
    if scene == "rag_vector_retrieval":
        return ("curious", "skeptical", "eureka")[min(step, 2)], (580, 355)
    if scene == "bio_multimodal_bridge":
        return ("curious", "explain", "eureka", "happy")[min(step, 3)], (590, 350)
    if scene == "bio_crossmodal_sim":
        return ("curious", "skeptical", "eureka", "happy")[min(step, 3)], (560, 355)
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
        episode_code="S4E05",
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
    "draw_hypersphere_emblem_hi",
    "colormap_sim",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
