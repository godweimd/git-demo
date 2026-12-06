"""Shared palette, typography, antialiased drawing helpers, and stage chrome for S1E06."""

import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import cinekit as ck

WIDTH, HEIGHT = 1280, 720

INK = (4, 7, 13)
WHITE = (244, 247, 252)
MUTED = (158, 174, 197)
FAINT = (56, 72, 96)
BLUE = (123, 200, 255)    # sample size n, parameters p, gamma
GOLD = (255, 199, 109)    # true signal f, beta, bias
CORAL = (247, 133, 128)   # variance, noise sigma, spike / danger
MINT = (116, 224, 176)    # minimum-norm smooth solution, bio conservation
VIOLET = (178, 152, 255)  # regularization / secondary accent

COLOR_MAP = {
    "σ": CORAL,
    "ε": CORAL,
    "n": BLUE,
    "p": BLUE,
    "γ": BLUE,
    "f": GOLD,
    "β": GOLD,
    "λ": MINT,
}


def label(draw, xy, text, size, fill=WHITE, role="sans", anchor="lt"):
    draw.text(xy, text, font=ck.get_font(role, size), fill=fill, anchor=anchor)


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None):
    cmap = COLOR_MAP if color_map is None else color_map
    return ck.draw_math_expr(
        draw, xy, expression, size=size, fill=(*fill, 255), anchor=anchor, color_map=cmap
    )


def color(base, intensity):
    t = ck.clamp(float(intensity), 0.0, 1.0)
    return tuple(round(a + (b - a) * t) for a, b in zip(INK, base))


def progress(elapsed, span=0.55):
    return ck.smoothstep(0.0, span, elapsed)


def aa_overlay(draw, box, painter, scale=3):
    """Render smooth supersampled antialiased curves/shapes onto the canvas inside `box`."""
    canvas = getattr(draw, "_canvas", None)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(WIDTH, x1), min(HEIGHT, y1)
    if canvas is None or x1 <= x0 or y1 <= y0:
        painter(draw, lambda px, py: (px, py), 1)
        return
    w, h = x1 - x0, y1 - y0
    hi = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    painter(d, lambda px, py: ((px - x0) * scale, (py - y0) * scale), scale)
    lo = hi.resize((w, h), Image.Resampling.LANCZOS)
    canvas.alpha_composite(lo, (x0, y0))


@lru_cache(maxsize=1)
def stage():
    x, y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    field = np.exp(-(((x - 630) / 790) ** 2 + ((y - 410) / 570) ** 2))
    pixels = np.asarray(INK) + field[:, :, None] * np.asarray((3, 5, 11))
    return Image.fromarray(pixels.astype("uint8")).convert("RGBA")


def heading(draw, text, size=44):
    label(draw, (84, 112), text, size, WHITE, role="serif_heavy")


def subheading(draw, text, right_text=None):
    label(draw, (86, 166), text, 20, MUTED, role="sans")
    if right_text:
        label(draw, (1192, 167), right_text, 18, MUTED, role="sans", anchor="rt")


def draw_axis(draw, box, x_ticks=(), y_ticks=(), x_label="", y_label="", show_y=True):
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y1), fill=FAINT, width=2)
    if show_y:
        draw.line((x0, y0, x0, y1), fill=FAINT, width=2)
    for ratio, legend in x_ticks:
        x = x0 + (x1 - x0) * ratio
        draw.line((x, y1, x, y1 + 6), fill=FAINT, width=2)
        label(draw, (x, y1 + 26), legend, 17, MUTED, role="sans", anchor="ms")
    for ratio, legend in y_ticks:
        y = y1 - (y1 - y0) * ratio
        draw.line((x0 - 6, y, x0, y), fill=FAINT, width=2)
        label(draw, (x0 - 12, y), legend, 16, MUTED, role="sans", anchor="rm")
    if x_label:
        label(draw, (x1, y1 + 48), x_label, 18, MUTED, role="sans", anchor="rt")
    if y_label:
        label(draw, (x0, y0 - 12), y_label, 18, MUTED, role="sans", anchor="lb")


def draw_dashed_line(d, p0, p1, fill, width=2, dash=10, gap=7):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        d.line(
            (p0[0] + ux * pos, p0[1] + uy * pos, p0[0] + ux * end, p0[1] + uy * end),
            fill=fill,
            width=width,
        )
        pos += dash + gap


def draw_arrow_hi(d, p0, p1, fill, width=3, head_len=14, head_ang=0.42):
    d.line((*p0, *p1), fill=fill, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    w1 = (p1[0] - head_len * math.cos(ang - head_ang), p1[1] - head_len * math.sin(ang - head_ang))
    w2 = (p1[0] - head_len * math.cos(ang + head_ang), p1[1] - head_len * math.sin(ang + head_ang))
    d.polygon([p1, w1, w2], fill=fill)


def equations(draw, entries, active, x=90, y=260, spacing=78, size=36, elapsed=None):
    for idx, entry in enumerate(entries[: active + 1]):
        if idx == active:
            fill = color(WHITE, progress(elapsed, 0.45)) if elapsed is not None else WHITE
        else:
            fill = MUTED
        formula(draw, (x, y + spacing * idx), entry, size, fill)


def _mascot_mood_and_gaze(scene, step):
    curious = {
        ("history", 5),
        ("dartboard", 5),
        ("linear_setup", 4),
        ("exact_formula", 4),
    }
    think = {
        ("decompose", 1),
        ("decompose", 3),
        ("decompose", 4),
        ("linear_setup", 2),
        ("singular", 1),
        ("singular", 2),
        ("exact_formula", 0),
        ("llm_implication", 0),
    }
    eureka = {
        ("history", 4),
        ("decompose", 5),
        ("linear_setup", 5),
        ("singular", 5),
        ("exact_formula", 3),
        ("smooth_interp", 4),
        ("smooth_interp", 5),
        ("llm_implication", 1),
        ("single_cell", 5),
    }
    skeptical = {
        ("history", 2),
        ("dartboard", 4),
        ("singular", 4),
        ("smooth_interp", 2),
        ("deep_dd", 3),
        ("single_cell", 3),
        ("single_cell", 4),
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

    if scene in ("history", "takeaway"):
        eyes = (380, 360) if step <= 2 else (860, 360)
    elif scene in ("decompose", "linear_setup", "singular"):
        eyes = (520, 380)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (600, 370)
    return mood, eyes


def render_scene_frame(t, context, scene_titles, scene_drawers):
    segments = context["segments"]
    cue = segments[max(0, bisect_right(context["starts"], t) - 1)]
    step, scene = cue["step"], cue["scene"]
    elapsed = max(0.0, t - cue["start"])
    cue_dur = max(1.0, float(cue["duration"]) + float(cue.get("pause_after", 0.35)))

    # Render main stage body first, then apply gentle documentary CameraRig breath
    # BEFORE locking top HUD chrome, Little Sigma, and bottom subtitles.
    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    scene_drawers[scene](draw, step, elapsed, t)

    rig = ck.CameraRig(preset="breathe", zoom_amount=0.020, pan_px=10.0, breath_hz=0.22)
    image = ck.apply_camera_rig(image, local_t=t, duration=context["duration"], rig=rig)

    # Lock clean pure-black HUD bands so chrome & subtitles never clip or drift
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 86), fill=(*INK, 255))
    draw.rectangle((0, 628, WIDTH, HEIGHT), fill=(*INK, 255))

    # Minimal 3B1B top chrome
    label(draw, (84, 44), "钟形之外", 22, WHITE, "serif_heavy")
    label(draw, (204, 46), "S1E06", 18, BLUE, "math_bold")
    label(draw, (1196, 46), scene_titles[scene], 19, MUTED, anchor="rt")
    draw.line((84, 82, 1196, 82), fill=FAINT, width=1)
    prog_w = 1112.0 * ck.clamp(t / max(1e-6, context["duration"]), 0.0, 1.0)
    draw.line((84, 82, 84 + prog_w, 82), fill=BLUE, width=2)

    # Little Sigma mascot in lower-right corner
    mood, eyes = _mascot_mood_and_gaze(scene, step)
    image = ck.draw_sigma_creature(
        image,
        (1186, 618),
        scale=0.54,
        t=t,
        mood=mood,
        look_at=eyes,
        talk_level=ck.speech_level_at(t, segments),
        facing="left",
    )

    # Bottom subtitle strip
    if cue["start"] <= t <= cue["end"]:
        draw = ImageDraw.Draw(image)
        draw.line((84, 633, 1196, 633), fill=(31, 43, 62), width=1)
        label(draw, (WIDTH / 2, 665), cue["subtitle"], 27, WHITE, role="sans", anchor="mm")

    # Gentle opening & ending dip
    first_light = progress(t, 0.42)
    last_light = progress(context["duration"] - t, 0.65)
    if first_light * last_light < 1.0:
        image = Image.blend(Image.new("RGBA", image.size, INK), image, first_light * last_light)
    return image
