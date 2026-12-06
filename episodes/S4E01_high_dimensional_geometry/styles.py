"""Shared palette, typography, antialiased primitives, and stage chrome for S4E01.

Reuses `cinekit.episode` primitives directly instead of duplicating boilerplate.
"""

import json
from functools import lru_cache
from pathlib import Path

from cinekit.math_typeset import draw_rich_text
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

# Semantic symbol colors for S4E01
COLOR_MAP = {
    "d": BLUE,
    "k": BLUE,
    "N": WHITE,
    "M": MINT,
    "ε": GOLD,
    "θ": GOLD,
    "r": VIOLET,
    "V": GOLD,
    "Γ": MUTED,
    "π": MUTED,
    "χ": VIOLET,
    "D": CORAL,
    "R": BLUE,
    "P": WHITE,
    "E": GOLD,
    "x": WHITE,
    "y": WHITE,
    "z": MINT,
    "u": BLUE,
    "v": GOLD,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None):
    cmap = COLOR_MAP if color_map is None else color_map
    return _base_formula(draw, xy, expression, size=size, fill=fill, anchor=anchor, color_map=cmap)


def rich_label(draw, xy, text, size, fill=WHITE, role="sans_bold", anchor="lm", smart_math=True):
    """Draw inline math + CJK with real subscripts/superscripts and tight Cambria Math radicals."""
    rgba = fill if len(fill) == 4 else (*fill, 255)
    # Map common anchors to draw_rich_text horizontal anchor (l/m/r) + vertical midpoint adjustment
    x, y = xy
    if anchor.endswith("t"):
        y = y + size * 0.52
    elif anchor.endswith("b"):
        y = y - size * 0.45
    h_anc = anchor[0] if anchor else "l"
    return draw_rich_text(draw, (x, y), text, font_role=role, size=size, fill=rgba, anchor=f"{h_anc}m", smart_math=smart_math)


def draw_axis_rich(draw, box, x_ticks=(), y_ticks=(), x_label="", y_label="", show_y=True):
    """Draw standard axis with rich-math x/y axis titles (no raw ASCII ^ or _)."""
    draw_axis(draw, box, x_ticks=x_ticks, y_ticks=y_ticks, x_label="", y_label="", show_y=show_y)
    x0, y0, x1, y1 = box
    if x_label:
        rich_label(draw, (x1, y1 + 48), x_label, 17, MUTED, role="sans", anchor="rm", smart_math=True)
    if y_label:
        rich_label(draw, (x0, y0 - 18), y_label, 17, MUTED, role="sans", anchor="lm", smart_math=True)


def draw_glow_polyline_hi(d, pts, rgb, s, width=2.8, alpha=245, glow=True):
    if len(pts) < 2:
        return
    if glow:
        d.line(pts, fill=(*rgb, int(alpha * 0.24)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def draw_year_badge(draw, cx, cy, year, title, subtitle, accent=GOLD, alpha=1.0, width=188):
    """Minimalist typographic milestone badge (no heavy card boxes)."""
    if alpha <= 0.02:
        return
    half_w = width / 2.0

    def _paint(d, m, s):
        d.line((*m(cx - half_w, cy - 30), *m(cx + half_w, cy - 30)), fill=(*accent, int(210 * alpha)), width=max(2, int(2.2 * s)))
        d.line((*m(cx - half_w, cy + 36), *m(cx + half_w, cy + 36)), fill=(*FAINT, int(170 * alpha)), width=max(1, int(1.2 * s)))

    aa_overlay(draw, (cx - half_w - 8, cy - 40, cx + half_w + 8, cy + 46), _paint)
    label(draw, (cx, cy - 12), year, 22, color(accent, alpha), role="math_bold", anchor="mm")
    label(draw, (cx, cy + 12), title, 17, color(WHITE, alpha), role="sans_bold", anchor="mm")
    if subtitle:
        label(draw, (cx, cy + 52), subtitle, 14, color(MUTED, alpha), role="sans", anchor="mt")


def mascot_mood_and_gaze(scene: str, step: int):
    if scene == "orange_peel_paradox":
        return ("curious", "skeptical", "eureka", "explain")[min(step, 3)], (460, 360)
    if scene == "sphere_cube_corner":
        return ("curious", "think", "explain", "eureka")[min(step, 3)], (480, 360)
    if scene == "gaussian_soap_bubble":
        return ("curious", "skeptical", "think", "eureka")[min(step, 3)], (560, 360)
    if scene == "distance_collapse":
        return ("think", "skeptical", "explain")[min(step, 2)], (580, 360)
    if scene == "almost_orthogonal":
        return ("curious", "explain", "eureka", "eureka")[min(step, 3)], (560, 350)
    if scene == "jl_lemma_statement":
        return ("curious", "eureka", "explain")[min(step, 2)], (580, 340)
    if scene == "jl_lemma_proof":
        return ("think", "explain", "eureka", "eureka")[min(step, 3)], (620, 360)
    if scene == "llm_embedding_superposition":
        return ("curious", "explain", "eureka", "happy")[min(step, 3)], (600, 360)
    if scene == "scrna_curse":
        return ("curious", "skeptical", "think")[min(step, 2)], (600, 360)
    if scene == "scrna_pipeline_rescue":
        return ("explain", "think", "eureka", "happy")[min(step, 3)], (620, 360)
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
        episode_code="S4E01",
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
    "rich_label",
    "formula",
    "color",
    "progress",
    "aa_overlay",
    "stage",
    "heading",
    "subheading",
    "draw_axis",
    "draw_axis_rich",
    "draw_dashed_line",
    "draw_arrow_hi",
    "draw_glow_polyline_hi",
    "draw_year_badge",
    "load_archival_portrait",
    "paste_portrait",
    "render_scene_frame",
]
