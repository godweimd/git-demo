"""Shared visual helpers, semantic colors, 3D factorial cube projection, archival portrait,
and Little Sigma mapping for S5E08 (Experimental Design & Orthogonal Arrays)."""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
FISHER_PORTRAIT_PATH = HERE.parent / "S5E01_sampling_distributions" / "assets" / "fisher.jpg"

# Semantic color map for S5E08:
# GOLD   = Factor A (dominant factor) / Low-dose group / Optimal candidate
# BLUE   = Factor B / Control group / F curve
# MINT   = Factor C / High-dose group / Verified confirmation / Significant pass
# CORAL  = Aliasing (A*B) / Pure Error (SS_e, MS_e) / Saturated trap / Rejection tail
# VIOLET = Center blocks / Grand total / Secondary highlight
COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "A": GOLD,
    "B": BLUE,
    "C": MINT,
    "R": GOLD,
    "F": GOLD,
    "e": CORAL,
    "α": CORAL,
    "σ": CORAL,
    "μ": GOLD,
    "n": BLUE,
    "N": BLUE,
    "y": WHITE,
    "K": GOLD,
    "T": VIOLET,
}

# 12 edges of a unit cube indexed over (-1,+1)^3 in order:
# 0:(-1,-1,-1), 1:(-1,-1,+1), 2:(-1,+1,-1), 3:(-1,+1,+1),
# 4:(+1,-1,-1), 5:(+1,-1,+1), 6:(+1,+1,-1), 7:(+1,+1,+1)
CUBE_VERTS: Tuple[Tuple[int, int, int], ...] = (
    (-1, -1, -1),  # (1,1,1) -> L4 run 1
    (-1, -1, +1),  # (1,1,2)
    (-1, +1, -1),  # (1,2,1)
    (-1, +1, +1),  # (1,2,2) -> L4 run 2
    (+1, -1, -1),  # (2,1,1)
    (+1, -1, +1),  # (2,1,2) -> L4 run 3
    (+1, +1, -1),  # (2,2,1) -> L4 run 4
    (+1, +1, +1),  # (2,2,2)
)

CUBE_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 4),
    (1, 3), (1, 5),
    (2, 3), (2, 6),
    (3, 7),
    (4, 5), (4, 6),
    (5, 7), (6, 7),
)

# Indices in CUBE_VERTS corresponding to L4(2^3) runs 1..4
L4_VERT_INDICES: Tuple[int, int, int, int] = (0, 3, 5, 6)
TETRA_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 3), (0, 5), (0, 6),
    (3, 5), (3, 6), (5, 6),
)


@lru_cache(maxsize=1)
def sim_data() -> dict:
    p = HERE / "work" / "sim_data.json"
    if not p.is_file():
        from .sim_check import main as _run_sim
        _run_sim()
    return json.loads(p.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def portrait_fisher(width: int = 154, height: int = 184) -> Image.Image:
    return load_archival_portrait(FISHER_PORTRAIT_PATH, centering=(0.5, 0.34), width=width, height=height)


def project_3d(
    x: float,
    y: float,
    z: float,
    cx: float,
    cy: float,
    scale: float,
    yaw: float = 0.56,
    pitch: float = 0.36,
) -> Tuple[float, float, float]:
    """Project 3D point (A=x, B=y, C=z) with gentle perspective; returns (sx, sy, depth)."""
    # Rotate around Z-axis (vertical C axis) by yaw
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    rx = x * cyaw - y * syaw
    ry = x * syaw + y * cyaw
    rz = z
    # Pitch tilt
    cp, sp = math.cos(pitch), math.sin(pitch)
    py = ry * cp - rz * sp
    pz = ry * sp + rz * cp
    # Mild perspective foreshortening
    persp = 4.8 / (4.8 - py * 0.65)
    sx = cx + rx * scale * persp
    sy = cy - pz * scale * persp
    return sx, sy, py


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
        d.ellipse((cx - gr, cy - gr, cx + gr, cy + gr), fill=(*rgb, int(52 * alpha)))
    d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(*rgb, int(246 * alpha)))


def draw_ring_dot_hi(d, pt, r: float, rgb, s: int, alpha: float = 1.0, width: float = 2.2) -> None:
    if alpha <= 0.01:
        return
    cx, cy = pt
    rad = r * s
    d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(*rgb, int(235 * alpha)), width=max(1, int(round(width * s))))


def draw_check_badge(draw, cx: float, cy: float, rgb: Tuple[int, int, int], alpha: float = 1.0, r: float = 8.0) -> None:
    if alpha <= 0.01:
        return

    def _paint(d, m, s):
        pts = [m(cx - r * 0.72, cy + r * 0.04), m(cx - r * 0.14, cy + r * 0.62), m(cx + r * 0.82, cy - r * 0.58)]
        d.line(pts, fill=(*rgb, int(245 * alpha)), width=max(2, int(2.6 * s)), joint="curve")

    aa_overlay(draw, (cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4), _paint)


def draw_cross_badge(draw, cx: float, cy: float, rgb: Tuple[int, int, int], alpha: float = 1.0, r: float = 7.0) -> None:
    if alpha <= 0.01:
        return

    def _paint(d, m, s):
        lw = max(2, int(2.6 * s))
        d.line((*m(cx - r * 0.68, cy - r * 0.68), *m(cx + r * 0.68, cy + r * 0.68)), fill=(*rgb, int(245 * alpha)), width=lw)
        d.line((*m(cx + r * 0.68, cy - r * 0.68), *m(cx - r * 0.68, cy + r * 0.68)), fill=(*rgb, int(245 * alpha)), width=lw)

    aa_overlay(draw, (cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4), _paint)


def draw_factorial_cube_hi(
    d,
    m,
    s: int,
    cx: float,
    cy: float,
    scale: float,
    *,
    yaw: float = 0.58,
    pitch: float = 0.36,
    highlight_l4: float = 0.0,
    show_tetra: float = 0.0,
    show_axes: bool = True,
    vertex_colors: Dict[int, Tuple[int, int, int]] = None,
    dim_non_l4: bool = False,
) -> List[Tuple[float, float, float]]:
    """Draw a 3D 2^3 factorial cube in supersampled aa_overlay; returns projected (sx, sy, depth) for all 8 vertices."""
    proj = [project_3d(vx, vy, vz, cx, cy, scale, yaw=yaw, pitch=pitch) for vx, vy, vz in CUBE_VERTS]

    # Cube wireframe edges (back edges dimmer, front edges brighter)
    for i, j in CUBE_EDGES:
        p0, p1 = proj[i], proj[j]
        avg_d = 0.5 * (p0[2] + p1[2])
        edge_a = int(95 + 85 * ((avg_d + 1.4) / 2.8))
        edge_a = max(60, min(185, edge_a))
        d.line((*m(p0[0], p0[1]), *m(p1[0], p1[1])), fill=(*FAINT, edge_a), width=max(1, int(1.8 * s)))

    # Coordinate axis arrows hugging the cube neatly from (-1.12, -1.12, -1.12)
    if show_axes:
        orig = project_3d(-1.12, -1.12, -1.12, cx, cy, scale, yaw=yaw, pitch=pitch)
        ax_a = project_3d(1.18, -1.12, -1.12, cx, cy, scale, yaw=yaw, pitch=pitch)
        ax_b = project_3d(-1.12, 1.18, -1.12, cx, cy, scale, yaw=yaw, pitch=pitch)
        ax_c = project_3d(-1.12, -1.12, 1.18, cx, cy, scale, yaw=yaw, pitch=pitch)
        draw_arrow_hi(d, m(orig[0], orig[1]), m(ax_a[0], ax_a[1]), (*GOLD, 210), width=max(2, int(2.2 * s)), head_len=9 * s)
        draw_arrow_hi(d, m(orig[0], orig[1]), m(ax_b[0], ax_b[1]), (*BLUE, 210), width=max(2, int(2.2 * s)), head_len=9 * s)
        draw_arrow_hi(d, m(orig[0], orig[1]), m(ax_c[0], ax_c[1]), (*MINT, 210), width=max(2, int(2.2 * s)), head_len=9 * s)

    # Optional inscribed tetrahedron connecting the 4 L4(2^3) vertices
    if show_tetra > 0.01:
        for i, j in TETRA_EDGES:
            p0, p1 = proj[i], proj[j]
            draw_glow_polyline_hi(d, [m(p0[0], p0[1]), m(p1[0], p1[1])], GOLD, s, width=2.2, alpha=0.82 * show_tetra)

    # Vertices sorted back-to-front by depth
    order = sorted(range(8), key=lambda idx: proj[idx][2])
    for idx in order:
        sx, sy, _ = proj[idx]
        is_l4 = idx in L4_VERT_INDICES
        if vertex_colors and idx in vertex_colors:
            col = vertex_colors[idx]
            rad = 8.2 if is_l4 else 5.2
            alp = 1.0 if is_l4 else (0.36 if dim_non_l4 else 0.78)
            draw_dot_hi(d, m(sx, sy), rad, col, s, alpha=alp, glow=is_l4)
        elif is_l4 and highlight_l4 > 0.01:
            rad = 6.2 + 2.8 * highlight_l4
            col = tuple(round(a + (b - a) * highlight_l4) for a, b in zip(BLUE, GOLD))
            draw_dot_hi(d, m(sx, sy), rad, col, s, alpha=1.0, glow=True)
        else:
            alp = 1.0 - 0.65 * highlight_l4 if (dim_non_l4 and not is_l4) else 0.88
            draw_dot_hi(d, m(sx, sy), 5.6, BLUE, s, alpha=alp, glow=(alp > 0.6))

    return proj


def draw_l4_table(
    draw,
    x0: float,
    y0: float,
    col_widths: Sequence[float],
    row_h: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    header_colors: Sequence[Tuple[int, int, int]] = None,
    row_highlights: Dict[int, Tuple[int, int, int]] = None,
    cell_colors: Dict[Tuple[int, int], Tuple[int, int, int]] = None,
    alpha: float = 1.0,
    font_size: int = 19,
    header_size: int = 18,
) -> None:
    """Clean 3B1B minimalist horizontal-rule table (no heavy grid boxes)."""
    if alpha <= 0.01:
        return
    total_w = sum(col_widths)
    centers = []
    cx = x0
    for w in col_widths:
        centers.append(cx + w * 0.5)
        cx += w

    # Header row + crisp top & mid rules
    draw.line((x0, y0, x0 + total_w, y0), fill=color(FAINT, alpha), width=1)
    for j, htxt in enumerate(headers):
        hcol = header_colors[j] if header_colors and j < len(header_colors) else MUTED
        label(draw, (centers[j], y0 + row_h * 0.48), htxt, header_size, color(hcol, alpha), role="sans_bold", anchor="mm")
    draw.line((x0, y0 + row_h, x0 + total_w, y0 + row_h), fill=color(MUTED, alpha * 0.75), width=2)

    # Data rows
    for i, row in enumerate(rows):
        ry = y0 + row_h * (i + 1)
        if row_highlights and i in row_highlights:
            h_rgb = row_highlights[i]
            def _bg(d, m, s, _ry=ry, _rgb=h_rgb):
                d.rounded_rectangle((*m(x0 + 2, _ry + 3), *m(x0 + total_w - 2, _ry + row_h - 3)), radius=5 * s, fill=(*_rgb, int(34 * alpha)))
            aa_overlay(draw, (x0, ry, x0 + total_w, ry + row_h), _bg, scale=2)
        for j, val in enumerate(row):
            ccol = WHITE
            if cell_colors and (i, j) in cell_colors:
                ccol = cell_colors[(i, j)]
            is_num = all(ch in "0123456789.-+%()×," for ch in val.replace(" ", ""))
            role = "math_bold" if (cell_colors and (i, j) in cell_colors and is_num) else ("math" if is_num else "sans")
            label(draw, (centers[j], ry + row_h * 0.50), val, font_size, color(ccol, alpha), role=role, anchor="mm")
        if i + 1 < len(rows):
            draw.line((x0, ry + row_h, x0 + total_w, ry + row_h), fill=color(FAINT, alpha * 0.6), width=1)
    draw.line((x0, y0 + row_h * (len(rows) + 1), x0 + total_w, y0 + row_h * (len(rows) + 1)), fill=color(FAINT, alpha), width=1)


def mascot_mood_and_gaze(scene: str, step: int) -> Tuple[str, Tuple[int, int]]:
    if scene == "hook_block_and_cube":
        return ("explain", "curious", "skeptical", "explain", "think", "curious")[min(step, 5)], (540, 355)
    if scene == "three_principles":
        return ("explain", "explain", "think", "explain", "happy", "explain", "eureka")[min(step, 6)], (560, 355)
    if scene == "full_factorial_vs_l4":
        return ("explain", "curious", "skeptical", "skeptical", "eureka", "happy", "explain", "eureka")[min(step, 7)], (520, 355)
    if scene == "range_analysis_worked":
        return ("explain", "explain", "explain", "explain", "happy", "explain", "explain", "eureka")[min(step, 7)], (560, 355)
    if scene == "confounding_c_and_ab":
        return ("curious", "explain", "think", "skeptical", "skeptical", "think", "curious", "skeptical")[min(step, 7)], (540, 355)
    if scene == "anova_saturated_trap":
        return ("curious", "explain", "explain", "explain", "happy", "skeptical", "skeptical")[min(step, 6)], (560, 355)
    if scene == "replicates_unlock_error":
        return ("eureka", "explain", "explain", "happy", "explain", "eureka", "happy", "think")[min(step, 7)], (550, 355)
    if scene == "ai_config_screening":
        return ("explain", "explain", "happy", "eureka", "skeptical", "curious", "happy")[min(step, 6)], (560, 355)
    if scene == "biostat_workflow_design":
        return ("explain", "explain", "explain", "explain", "think", "eureka", "curious", "happy")[min(step, 7)], (560, 355)
    if scene == "series_finale_recap":
        return ("happy", "happy", "explain", "explain", "think", "happy")[min(step, 5)], (620, 320)
    return "explain", (580, 355)


def render_scene_frame(t, context, scene_titles, scene_drawers):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S5E08",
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
    "CUBE_VERTS",
    "CUBE_EDGES",
    "L4_VERT_INDICES",
    "TETRA_EDGES",
    "sim_data",
    "portrait_fisher",
    "project_3d",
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
    "draw_ring_dot_hi",
    "draw_check_badge",
    "draw_cross_badge",
    "draw_factorial_cube_hi",
    "draw_l4_table",
    "paste_portrait",
    "render_scene_frame",
]
