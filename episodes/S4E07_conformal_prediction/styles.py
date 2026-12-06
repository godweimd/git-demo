"""Shared palette, typography, antialiased primitives, and stage chrome for S4E07.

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
KOLMOGOROV_PORTRAIT_PATH = HERE / "assets" / "kolmogorov.jpg"

# Semantic symbol colors for S4E07: Conformal Prediction (Series Finale)
COLOR_MAP = {
    "n": BLUE,
    "X": BLUE,
    "x": BLUE,
    "f": BLUE,
    "p": BLUE,
    "C": MINT,
    "Y": MINT,
    "y": MINT,
    "q": GOLD,
    "k": GOLD,
    "P": GOLD,
    "ℙ": GOLD,
    "α": CORAL,
    "s": VIOLET,
    "τ": VIOLET,
    "π": GOLD,
    "γ": VIOLET,
    "w": BLUE,
    "Z": BLUE,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def kolmogorov_portrait(width=150, height=182):
    return load_archival_portrait(
        KOLMOGOROV_PORTRAIT_PATH,
        crop=(0.08, 0.06, 0.85, 0.62),
        centering=(0.5, 0.42),
        width=width,
        height=height,
    )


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
    """Crisp 4-point glowing star marker."""
    r_in = r_outer * 0.38
    pts = []
    for k in range(8):
        ang = k * math.pi / 4.0 - math.pi / 2.0
        rr = r_outer if k % 2 == 0 else r_in
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    hr = r_outer * 1.45
    d.ellipse((cx - hr, cy - hr, cx + hr, cy + hr), fill=(*rgb, int(alpha * 0.22)))
    d.polygon(pts, fill=(*rgb, int(alpha)))


def draw_conformal_emblem_hi(d, m, s, cx, cy, r_outer, phase=0.0, alpha=1.0):
    """Minimalist 3B1B glowing Conformal Prediction Set C(X_{n+1}) emblem.

    Shows an outer distribution-free golden quantile halo (1 - alpha), an adaptive
    mint prediction set contour enclosing true target Y_{n+1}, and orbiting candidate dots.
    """
    # Subtle faint outer reference circle (beyond the bell curve)
    r_ref = r_outer * 1.06
    p0_ref, p1_ref = m(cx - r_ref, cy - r_ref), m(cx + r_ref, cy + r_ref)
    d.ellipse((*p0_ref, *p1_ref), outline=(*FAINT, int(170 * alpha)), width=max(1, int(1.4 * s)))

    # Glowing golden quantile ring q_hat (coverage 1 - alpha)
    r_q = r_outer * 0.80
    for mult, a_m in ((2.6, 0.16), (1.5, 0.34), (1.0, 0.96)):
        p0, p1 = m(cx - r_q, cy - r_q), m(cx + r_q, cy + r_q)
        d.ellipse((*p0, *p1), outline=(*GOLD, int(250 * a_m * alpha)), width=max(2, int(2.6 * mult * s)))

    # Soft translucent mint interior for conformal set C(X_{n+1})
    r_set = r_outer * 0.56
    p0s, p1s = m(cx - r_set, cy - r_set), m(cx + r_set, cy + r_set)
    d.ellipse((*p0s, *p1s), fill=(*MINT, int(36 * alpha)), outline=(*MINT, int(225 * alpha)), width=max(2, int(2.2 * s)))

    # Orbiting candidate labels inside the set (mint/blue) and 1 rejected outlier (coral) outside
    in_angles = [0.25 + phase * 0.35, 2.35 + phase * 0.35, 4.30 + phase * 0.35]
    in_cols = [MINT, BLUE, VIOLET]
    for ang, col in zip(in_angles, in_cols):
        rr = r_set * 0.62
        px = cx + rr * math.cos(ang)
        py = cy + rr * math.sin(ang)
        mp = m(px, py)
        rad = 6.2 * s
        d.ellipse((mp[0] - rad * 1.6, mp[1] - rad * 1.6, mp[0] + rad * 1.6, mp[1] + rad * 1.6), fill=(*col, int(55 * alpha)))
        d.ellipse((mp[0] - rad, mp[1] - rad, mp[0] + rad, mp[1] + rad), fill=(*col, int(240 * alpha)))

    # One rejected high-score outlier outside the golden ring (alpha tail)
    out_ang = -0.58 + 0.15 * math.sin(phase)
    ox = cx + r_outer * 0.98 * math.cos(out_ang)
    oy = cy + r_outer * 0.98 * math.sin(out_ang)
    mo = m(ox, oy)
    ro = 5.4 * s
    d.ellipse((mo[0] - ro * 1.7, mo[1] - ro * 1.7, mo[0] + ro * 1.7, mo[1] + ro * 1.7), fill=(*CORAL, int(52 * alpha)))
    d.ellipse((mo[0] - ro, mo[1] - ro, mo[0] + ro, mo[1] + ro), fill=(*CORAL, int(235 * alpha)))

    # Central glowing golden star representing true target Y_{n+1} safely inside C(X_{n+1})
    draw_star_hi(d, *m(cx, cy), 11.5 * s, GOLD, s, alpha=int(250 * alpha))


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "overconfident_hook":
        return ("skeptical", "skeptical", "curious", "eureka")[min(step, 3)], (550, 355)
    if scene == "exchangeability_idea":
        return ("curious", "explain", "eureka")[min(step, 2)], (560, 355)
    if scene == "nonconformity_split":
        return ("explain", "think", "curious", "eureka")[min(step, 3)], (600, 350)
    if scene == "finite_sample_proof":
        return ("think", "explain", "eureka", "happy")[min(step, 3)], (580, 350)
    if scene == "adaptive_sets_aps_cqr":
        return ("curious", "eureka", "skeptical", "happy")[min(step, 3)], (590, 355)
    if scene == "shift_and_limits":
        return ("think", "skeptical", "eureka")[min(step, 2)], (580, 355)
    if scene == "llm_conformal_hallucination":
        return ("curious", "explain", "think", "happy")[min(step, 3)], (590, 350)
    if scene == "medical_pathology_triage":
        return ("curious", "explain", "think", "eureka")[min(step, 3)], (580, 355)
    if scene == "drug_toxicity_mondrian":
        return ("skeptical", "think", "eureka", "happy")[min(step, 3)], (590, 355)
    if scene == "episode_takeaway":
        return ("happy", "eureka")[min(step, 1)], (640, 340)
    if scene == "series_finale_map":
        return ("explain", "happy", "eureka")[min(step, 2)], (640, 330)
    if scene == "outro":
        return ("happy", "happy")[min(step, 1)], (640, 300)
    return "explain", (590, 355)


def render_scene_frame(t, context, scene_titles, scene_drawers):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S4E07",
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
    "kolmogorov_portrait",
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
    "draw_conformal_emblem_hi",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
