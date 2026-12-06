"""Shared palette, typography, geometric shrinkage primitives, and stage chrome for S4E02.

Reuses public dark-stage primitives from `cinekit.episode` per repository guidelines.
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
    paste_portrait as _base_paste_portrait,
    progress,
    render_scene_frame as _base_render_scene_frame,
    stage,
    subheading,
)

HERE = Path(__file__).resolve().parent

COLOR_MAP = {
    "X": BLUE,
    "θ": GOLD,
    "μ": GOLD,
    "ε": CORAL,
    "σ": CORAL,
    "p": BLUE,
    "g": MINT,
    "R": MINT,
    "τ": VIOLET,
    "λ": VIOLET,
    "β": GOLD,
    "d": BLUE,
    "s": CORAL,
    "t": MINT,
    "E": GOLD,
    "P": WHITE,
}

PORTRAIT_SPECS = {
    "gauss": {
        "path": HERE.parent / "S3E03_regression_logistic_softmax" / "assets" / "gauss.jpg",
        "crop": None,
        "centering": (0.50, 0.30),
    },
    "wald": {
        "path": HERE.parent / "S3E04_survival_analysis" / "assets" / "wald.jpg",
        "crop": None,
        "centering": (0.50, 0.30),
    },
    "efron": {
        "path": HERE.parent / "S3E05_bootstrap_permutation" / "assets" / "efron.jpg",
        "crop": None,
        "centering": (0.50, 0.28),
    },
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None, alpha=1.0):
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 0.01:
        return None
    base_cmap = COLOR_MAP if color_map is None else color_map
    if a < 0.999:
        eff_fill = color(fill, a)
        eff_cmap = {k: color(v, a) for k, v in base_cmap.items()}
    else:
        eff_fill = fill
        eff_cmap = base_cmap
    return _base_formula(draw, xy, expression, size=size, fill=eff_fill, anchor=anchor, color_map=eff_cmap)


def paste_portrait(draw, key, cx, cy, width=146, height=172, alpha=1.0, ring_color=None, ring_alpha=175):
    spec = PORTRAIT_SPECS[key]
    port = load_archival_portrait(
        spec["path"],
        crop=spec["crop"],
        centering=spec["centering"],
        width=width,
        height=height,
    )
    _base_paste_portrait(
        draw,
        port,
        cx,
        cy,
        width=width,
        height=height,
        alpha=alpha,
        ring_color=ring_color,
        ring_alpha=ring_alpha,
    )


def draw_glow_polyline_hi(d, pts, rgb, s, width=2.8, alpha=245, glow=True):
    if len(pts) < 2:
        return
    if glow:
        d.line(pts, fill=(*rgb, int(alpha * 0.22)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def draw_shrinkage_emblem_hi(d, cx, cy, r_outer, m, s, alpha=255, phase=0.0):
    """Minimal 3B1B geometric emblem: concentric hyperspheres with radial inward shrinkage arrows."""
    # Outer noisy observation sphere
    d.ellipse(
        (*m(cx - r_outer, cy - r_outer), *m(cx + r_outer, cy + r_outer)),
        fill=(*BLUE, int(alpha * 0.06)),
        outline=(*BLUE, int(alpha * 0.68)),
        width=max(2, int(2.0 * s)),
    )
    # Inner true-signal sphere
    r_mid = r_outer * 0.62
    d.ellipse(
        (*m(cx - r_mid, cy - r_mid), *m(cx + r_mid, cy + r_mid)),
        fill=(*MINT, int(alpha * 0.08)),
        outline=(*MINT, int(alpha * 0.90)),
        width=max(2, int(2.4 * s)),
    )
    # Subtle origin core
    r_core = 6.0
    d.ellipse(
        (*m(cx - r_core, cy - r_core), *m(cx + r_core, cy + r_core)),
        fill=(*GOLD, int(alpha * 0.95)),
    )
    # 6 radial inward arrows pulsing gently
    pulse = 0.06 * math.sin(phase * 2.2)
    for k in range(6):
        ang = k * (math.pi / 3.0) + 0.25
        r0 = r_outer * (0.94 + pulse)
        r1 = r_mid * (1.03 + pulse * 0.5)
        p0 = m(cx + r0 * math.cos(ang), cy + r0 * math.sin(ang))
        p1 = m(cx + r1 * math.cos(ang), cy + r1 * math.sin(ang))
        draw_arrow_hi(d, p0, p1, (*MINT, int(alpha * 0.92)), width=max(2, int(2.2 * s)), head_len=9 * s)


def mascot_mood_and_gaze(scene, step):
    curious = {
        ("stein_paradox_hook", 0),
        ("baseball_1970", 0),
        ("geometry_overlength", 0),
        ("js_formula_intro", 0),
        ("empirical_bayes_view", 0),
        ("ridge_weight_decay", 0),
        ("bio_limma_eb", 0),
        ("bio_deseq2_lfc", 0),
        ("takeaway", 1),
    }
    think = {
        ("stein_paradox_hook", 1),
        ("baseball_1970", 3),
        ("geometry_overlength", 1),
        ("js_formula_intro", 1),
        ("stein_lemma_proof", 0),
        ("stein_lemma_proof", 1),
        ("risk_dominance_proof", 0),
        ("empirical_bayes_view", 1),
        ("bio_limma_eb", 1),
    }
    eureka = {
        ("stein_paradox_hook", 2),
        ("baseball_1970", 2),
        ("geometry_overlength", 2),
        ("geometry_overlength", 3),
        ("js_formula_intro", 2),
        ("js_formula_intro", 3),
        ("stein_lemma_proof", 2),
        ("risk_dominance_proof", 1),
        ("risk_dominance_proof", 2),
        ("risk_dominance_proof", 3),
        ("empirical_bayes_view", 2),
        ("ridge_weight_decay", 1),
        ("ridge_weight_decay", 2),
        ("ridge_weight_decay", 3),
        ("llm_shrinkage_modern", 2),
        ("bio_limma_eb", 2),
        ("bio_limma_eb", 3),
        ("bio_deseq2_lfc", 2),
        ("bio_deseq2_lfc", 3),
    }
    skeptical = {
        ("baseball_1970", 1),
        ("empirical_bayes_view", 3),
        ("bio_deseq2_lfc", 1),
    }

    if scene == "outro":
        mood = "happy"
    elif (scene, step) in eureka:
        mood = "eureka"
    elif (scene, step) in curious:
        mood = "curious"
    elif (scene, step) in think:
        mood = "think"
    elif (scene, step) in skeptical:
        mood = "skeptical"
    else:
        mood = "explain"

    if scene in ("stein_paradox_hook", "baseball_1970"):
        eyes = (380, 340) if step <= 1 else (760, 340)
    elif scene in ("geometry_overlength", "js_formula_intro", "stein_lemma_proof", "risk_dominance_proof"):
        eyes = (520, 340)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (560, 350)
    return mood, eyes


def render_s4e02_frame(t, context, scene_titles, scene_drawers):
    return _base_render_scene_frame(
        t,
        context,
        scene_titles,
        scene_drawers,
        episode_code="S4E02",
        mascot_fn=mascot_mood_and_gaze,
        accent=BLUE,
    )
