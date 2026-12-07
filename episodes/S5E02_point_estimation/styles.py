"""Shared palette, typography, antialiased primitives, and stage chrome for S5E02.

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
PEARSON_PORTRAIT_PATH = HERE / "assets" / "pearson_1910.jpg"
FISHER_PORTRAIT_PATH = HERE / "assets" / "fisher.jpg"

# Shared S5E01-S5E08 3-arm trial colors (consistent with S5E01)
ARM_CTRL = BLUE
ARM_LOW = GOLD
ARM_HIGH = MINT

# Semantic symbol colors for S5E02: Point Estimation & Estimator Evaluation
COLOR_MAP = {
    "θ": GOLD,
    "μ": GOLD,
    "σ": CORAL,
    "X": BLUE,
    "x": BLUE,
    "D": BLUE,
    "n": BLUE,
    "L": CORAL,
    "S": MINT,
    "M": VIOLET,
    "c": VIOLET,
    "P": WHITE,
    "E": GOLD,
    "𝔼": GOLD,
    "ℙ": WHITE,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def pearson_portrait(width=144, height=176):
    return load_archival_portrait(
        PEARSON_PORTRAIT_PATH,
        crop=(0.06, 0.02, 0.94, 0.78),
        centering=(0.5, 0.36),
        width=width,
        height=height,
    )


@lru_cache(maxsize=4)
def fisher_portrait(width=144, height=176):
    return load_archival_portrait(
        FISHER_PORTRAIT_PATH,
        crop=(0.05, 0.02, 0.95, 0.82),
        centering=(0.5, 0.36),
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
        d.line(pts, fill=(*rgb, int(alpha * 0.22)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def draw_dot_hi(d, pt, r, rgb, s, alpha=250, glow=True):
    x, y = pt
    rs = r * s
    if glow:
        hr = rs * 1.9
        d.ellipse((x - hr, y - hr, x + hr, y + hr), fill=(*rgb, int(alpha * 0.22)))
    d.ellipse((x - rs, y - rs, x + rs, y + rs), fill=(*rgb, int(alpha)))


def draw_curve_fill_hi(d, pts, base_y, rgb, alpha_fill=42):
    if len(pts) < 2:
        return
    poly = [(pts[0][0], base_y)] + list(pts) + [(pts[-1][0], base_y)]
    d.polygon(poly, fill=(*rgb, alpha_fill))


def draw_estimation_emblem_hi(d, m, s, cx, cy, half_w=138, half_h=94, phase=0.0, alpha=1.0):
    """Minimalist 3B1B luminous emblem for S5E02: three estimator densities aligned on golden θ."""
    x0, x1 = cx - half_w, cx + half_w
    y_bot = cy + half_h * 0.62
    y_top = cy - half_h * 0.85

    # Baseline axis
    d.line((*m(x0, y_bot), *m(x1, y_bot)), fill=(*FAINT, int(210 * alpha)), width=max(1, int(1.8 * s)))

    # True parameter golden vertical target line at x_theta
    x_th = cx + half_w * 0.08
    draw_dashed_line(
        d,
        m(x_th, y_top - 8),
        m(x_th, y_bot + 6),
        (*GOLD, int(230 * alpha)),
        width=max(2, int(2.2 * s)),
        dash=8 * s,
        gap=5 * s,
    )

    # 1. Blue wide MoM curve centered on x_th
    pts_mom = []
    for i in range(65):
        u = i / 64.0
        px = x0 + (x1 - x0) * u
        z = (px - x_th) / (half_w * 0.44)
        val = math.exp(-0.5 * z * z) * (0.50 + 0.02 * math.sin(phase))
        pts_mom.append(m(px, y_bot - val * (y_bot - y_top)))
    draw_curve_fill_hi(d, pts_mom, m(0, y_bot)[1], BLUE, int(24 * alpha))
    draw_glow_polyline_hi(d, pts_mom, BLUE, s, width=2.2, alpha=int(215 * alpha))

    # 2. Coral sharp MLE ramp peaking left of x_th (biased left)
    x_mle_l = x0 + (x1 - x0) * 0.14
    x_mle_r = x_th
    pts_mle = []
    for i in range(48):
        u = i / 47.0
        px = x_mle_l + (x_mle_r - x_mle_l) * u
        val = (u ** 3) * (0.82 + 0.025 * math.sin(phase + 1.4))
        pts_mle.append(m(px, y_bot - val * (y_bot - y_top)))
    pts_mle.append(m(x_mle_r, y_bot))
    draw_curve_fill_hi(d, pts_mle, m(0, y_bot)[1], CORAL, int(30 * alpha))
    draw_glow_polyline_hi(d, pts_mle, CORAL, s, width=2.3, alpha=int(230 * alpha))

    # 3. Mint unbiased corrected peak reaching slightly past x_th with mean right on x_th
    x_ub_l = x0 + (x1 - x0) * 0.14
    x_ub_r = x_th + (x_mle_r - x_mle_l) * 0.25
    pts_ub = []
    for i in range(52):
        u = i / 51.0
        px = x_ub_l + (x_ub_r - x_ub_l) * u
        val = (u ** 3) * (0.68 + 0.03 * math.cos(phase + 0.7))
        pts_ub.append(m(px, y_bot - val * (y_bot - y_top)))
    pts_ub.append(m(x_ub_r, y_bot))
    draw_curve_fill_hi(d, pts_ub, m(0, y_bot)[1], MINT, int(38 * alpha))
    draw_glow_polyline_hi(d, pts_ub, MINT, s, width=2.8, alpha=int(250 * alpha))

    # Glowing golden target diamond on baseline
    p_th = m(x_th, y_bot)
    draw_dot_hi(d, p_th, 5.2, GOLD, s, alpha=int(250 * alpha))


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "hook_two_answers":
        return ("curious" if step < 3 else "explain"), (600, 340)
    if scene == "method_of_moments":
        return ("doubt" if step == 3 else "explain"), (560, 360)
    if scene == "maximum_likelihood":
        return ("eureka" if step == 3 else "explain"), (540, 340)
    if scene == "unbiased_correction":
        return ("eureka" if step == 3 else "explain"), (580, 360)
    if scene == "sampling_dist_race":
        return ("eureka" if step == 3 else "curious"), (620, 370)
    if scene == "evaluation_criteria":
        return ("eureka" if step >= 3 else "explain"), (680, 350)
    if scene == "ai_bounded_latency":
        return ("doubt" if step == 2 else "explain"), (620, 365)
    if scene == "biostat_variance_n_vs_n1":
        return ("curious" if step <= 1 else "eureka" if step == 4 else "explain"), (600, 360)
    if scene == "biostat_variance_tradeoff":
        return ("doubt" if step == 1 else "explain"), (620, 355)
    if scene == "outro_bridge":
        return ("happy" if step == 2 else "eureka"), (640, 320)
    return "explain", (600, 350)


def render_scene_frame(t, context, scene_titles, scene_drawers):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S5E02",
        mascot_fn=mascot_mood_and_gaze,
        accent=GOLD,
    )


__all__ = [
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
    "ARM_CTRL",
    "ARM_LOW",
    "ARM_HIGH",
    "COLOR_MAP",
    "sim_data",
    "pearson_portrait",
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
    "draw_glow_polyline_hi",
    "draw_dot_hi",
    "draw_curve_fill_hi",
    "draw_estimation_emblem_hi",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
