"""Shared palette, typography, antialiased primitives, and stage chrome for S4E06.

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
SHANNON_PORTRAIT_PATH = HERE / "assets" / "shannon.jpg"

# Semantic symbol colors for S4E06: Scaling Laws
COLOR_MAP = {
    "N": BLUE,
    "α": BLUE,
    "a": BLUE,
    "D": MINT,
    "β": MINT,
    "b": MINT,
    "C": GOLD,
    "L": GOLD,
    "E": CORAL,
    "A": BLUE,
    "B": MINT,
    "λ": VIOLET,
    "γ": VIOLET,
    "r": VIOLET,
    "s": VIOLET,
    "d": VIOLET,
    "k": MUTED,
    "U": MINT,
    "R": CORAL,
    "f": GOLD,
    "c": MUTED,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def shannon_portrait(width=150, height=182):
    return load_archival_portrait(SHANNON_PORTRAIT_PATH, width=width, height=height, centering=(0.5, 0.34))


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None):
    cmap = COLOR_MAP if color_map is None else color_map
    return _base_formula(draw, xy, expression, size=size, fill=fill, anchor=anchor, color_map=cmap)


def draw_glow_polyline_hi(d, pts, rgb, s, width=2.8, alpha=245, glow=True):
    if len(pts) < 2:
        return
    if glow:
        d.line(pts, fill=(*rgb, int(alpha * 0.24)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def draw_star_hi(d, cx, cy, r_outer, rgb, s, alpha=250):
    """Crisp 4-point glowing star marker for optimal tangent points."""
    r_in = r_outer * 0.38
    pts = []
    for k in range(8):
        ang = k * math.pi / 4.0 - math.pi / 2.0
        rr = r_outer if k % 2 == 0 else r_in
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    # Soft outer halo
    hr = r_outer * 1.45
    d.ellipse((cx - hr, cy - hr, cx + hr, cy + hr), fill=(*rgb, int(alpha * 0.22)))
    d.polygon(pts, fill=(*rgb, int(alpha)))


def draw_scaling_emblem_hi(d, m, s, cx, cy, rx, ry, phase=0.0, alpha=1.0):
    """Minimalist 3B1B glowing log-log power-law envelope & tangent curves emblem."""
    # Axes frame
    x0, x1 = cx - rx, cx + rx
    y0, y1 = cy - ry, cy + ry
    d.line((*m(x0, y1), *m(x1, y1)), fill=(*FAINT, int(200 * alpha)), width=max(1, int(1.8 * s)))
    d.line((*m(x0, y0), *m(x0, y1)), fill=(*FAINT, int(200 * alpha)), width=max(1, int(1.8 * s)))

    # 3 crisp, well-separated tangent U-curves kissing the golden power-law envelope
    env_p0 = (x0 + rx * 0.12, y0 + ry * 0.28)
    env_p1 = (x1 - rx * 0.10, y1 - ry * 0.28)
    curve_cols = [BLUE, MINT, VIOLET]
    for idx, col in enumerate(curve_cols):
        u_t = 0.22 + idx * 0.28
        tx = env_p0[0] + (env_p1[0] - env_p0[0]) * u_t
        ty = env_p0[1] + (env_p1[1] - env_p0[1]) * u_t
        slope = (env_p1[1] - env_p0[1]) / (env_p1[0] - env_p0[0])
        pts = []
        for j in range(29):
            dx = (j / 28.0 - 0.5) * rx * 0.44
            px = tx + dx
            # Compact parabola cleanly tangent at dx=0 without trailing tails colliding across curves
            py = ty + slope * dx - 0.0115 * (dx ** 2) * (120.0 / max(40.0, rx))
            if x0 + 6 <= px <= x1 - 4 and y0 + 4 <= py <= y1 - 6:
                pts.append(m(px, py))
        draw_glow_polyline_hi(d, pts, col, s, width=2.8, alpha=int(225 * alpha), glow=True)

    # Main glowing golden power-law envelope line
    draw_glow_polyline_hi(d, [m(*env_p0), m(*env_p1)], GOLD, s, width=3.2, alpha=int(245 * alpha), glow=True)

    # Moving luminous star sliding smoothly along the optimal frontier
    u_star = 0.5 + 0.30 * math.sin(phase)
    sx = env_p0[0] + (env_p1[0] - env_p0[0]) * u_star
    sy = env_p0[1] + (env_p1[1] - env_p0[1]) * u_star
    msx, msy = m(sx, sy)
    draw_star_hi(d, msx, msy, 10.5 * s, GOLD, s, alpha=int(250 * alpha))


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "zipf_power_law_hook":
        return ("curious", "explain", "eureka", "explain")[min(step, 3)], (540, 360)
    if scene == "loss_anatomy_6nd":
        return ("curious", "explain", "eureka")[min(step, 2)], (560, 355)
    if scene == "lagrange_compute_optimal":
        return ("think", "explain", "eureka", "happy")[min(step, 3)], (580, 350)
    if scene == "optimal_exponents_envelope":
        return ("think", "explain", "eureka", "happy")[min(step, 3)], (600, 355)
    if scene == "why_power_laws_spectrum":
        return ("curious", "explain", "eureka", "think")[min(step, 3)], (560, 360)
    if scene == "kaplan_vs_chinchilla":
        return ("skeptical", "curious", "eureka", "happy")[min(step, 3)], (590, 350)
    if scene == "inference_optimal_overtraining":
        return ("curious", "think", "eureka")[min(step, 2)], (580, 355)
    if scene == "data_wall_repetition":
        return ("skeptical", "think", "curious", "explain")[min(step, 3)], (570, 360)
    if scene == "protein_scaling_esm2":
        return ("curious", "eureka", "happy", "think")[min(step, 3)], (580, 350)
    if scene == "single_cell_scaling_bottleneck":
        return ("skeptical", "think", "curious", "eureka")[min(step, 3)], (580, 355)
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
        episode_code="S4E06",
        brand="钟形之外",
        mascot_fn=mascot_mood_and_gaze,
        accent=GOLD,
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
    "shannon_portrait",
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
    "draw_star_hi",
    "draw_scaling_emblem_hi",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
