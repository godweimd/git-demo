"""Shared palette, typography, antialiased drawing helpers, and stage chrome for S3E01."""

import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import cinekit as ck

HERE = Path(__file__).resolve().parent

WIDTH, HEIGHT = 1280, 720

INK = (4, 7, 13)
WHITE = (244, 247, 252)
MUTED = (158, 174, 197)
FAINT = (56, 72, 96)
BLUE = (123, 200, 255)    # 零假设 H0 / 先倒奶 MIF / 基准分布
GOLD = (255, 199, 109)    # 备择假设 H1 / 效应量 δ / 先倒茶 TIF / 样本量 n
CORAL = (247, 133, 128)   # 第一类错误 α / p 值尾部 / 假阳性 / 拒绝域
MINT = (116, 224, 176)    # 检验效能 1-β / 最优区域 R* / 合法序贯边界 / 临床获益
VIOLET = (178, 152, 255)  # 第二类错误 β / 门槛 c, k / 似然比 Λ

COLOR_MAP = {
    "H": BLUE,
    "0": BLUE,
    "p": CORAL,
    "α": CORAL,
    "β": VIOLET,
    "Λ": VIOLET,
    "k": VIOLET,
    "c": VIOLET,
    "δ": GOLD,
    "n": GOLD,
    "σ": GOLD,
    "R": MINT,
    "z": BLUE,
}


def label(draw, xy, text, size, fill=WHITE, role="sans", anchor="lt"):
    if role.startswith("math") and any(ord(ch) > 0x2E80 for ch in text):
        role = "sans_bold" if "bold" in role else "sans"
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
        label(draw, (x, y1 + 24), legend, 16, MUTED, role="sans", anchor="ms")
    for ratio, legend in y_ticks:
        y = y1 - (y1 - y0) * ratio
        draw.line((x0 - 6, y, x0, y), fill=FAINT, width=2)
        label(draw, (x0 - 12, y), legend, 16, MUTED, role="sans", anchor="rm")
    if x_label:
        label(draw, (x1, y1 + 46), x_label, 17, MUTED, role="sans", anchor="rt")
    if y_label:
        label(draw, (x0, y0 - 12), y_label, 17, MUTED, role="sans", anchor="lb")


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


def draw_teacup_hi(d, cx, cy, size, accent, m, s, alpha=255, highlight=False, badge=""):
    """Draw a clean minimalist porcelain teacup vector icon on supersampled canvas."""
    r = size * 0.5
    # Cup body (rounded trapezoid / bowl)
    top_y = cy - r * 0.42
    bot_y = cy + r * 0.52
    pts = []
    # Smooth bowl contour
    n_arc = 22
    for i in range(n_arc + 1):
        ang = math.pi * (i / n_arc)  # 0 -> pi (right rim to left rim via bottom)
        px = cx + r * 0.84 * math.cos(ang)
        py = top_y + (bot_y - top_y) * (math.sin(ang) ** 0.78)
        pts.append(m(px, py))

    # Handle on the right
    h_box_0 = m(cx + r * 0.62, top_y + r * 0.12)
    h_box_1 = m(cx + r * 1.18, top_y + r * 0.68)
    d.arc((*h_box_0, *h_box_1), start=-72, end=82, fill=(*accent, int(alpha * 0.92)), width=max(2, int(2.6 * s)))

    # Saucer line
    s0 = m(cx - r * 0.92, bot_y + r * 0.10)
    s1 = m(cx + r * 0.92, bot_y + r * 0.10)
    d.line((*s0, *s1), fill=(*MUTED, int(alpha * 0.65)), width=max(2, int(2.2 * s)))

    # Cup fill & rim outline
    fill_alpha = int(alpha * (0.28 if highlight else 0.17))
    d.polygon(pts, fill=(*accent, fill_alpha))
    d.line(pts + [pts[0]], fill=(*accent, int(alpha * 0.95)), width=max(2, int((2.8 if highlight else 2.2) * s)), joint="curve")

    # Tea liquid top ellipse
    ell0 = m(cx - r * 0.80, top_y - r * 0.12)
    ell1 = m(cx + r * 0.80, top_y + r * 0.14)
    d.ellipse((*ell0, *ell1), fill=(*accent, int(alpha * 0.34)), outline=(*accent, int(alpha * 0.92)), width=max(1, int(1.8 * s)))

    # Gentle rising steam curls
    for dx in (-r * 0.24, r * 0.16):
        steam = []
        for j in range(10):
            u = j / 9.0
            sx = cx + dx + math.sin(u * math.pi * 1.6) * r * 0.08
            sy = top_y - r * 0.22 - u * r * 0.42
            steam.append(m(sx, sy))
        d.line(steam, fill=(*accent, int(alpha * 0.48)), width=max(1, int(1.5 * s)), joint="curve")


@lru_cache(maxsize=8)
def load_archival_portrait(key, width=184, height=216):
    """Load, cleanly crop around face, harmonize into archival warm-silver duotone, and vignette-blend."""
    paths = {
        "fisher": HERE.parent / "S1E05_anova_f_distribution" / "assets" / "fisher.jpg",
        "neyman": HERE / "assets" / "neyman.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    w, h = img.size
    if key == "fisher":
        img = img.crop((int(w * 0.04), int(h * 0.02), int(w * 0.96), int(h * 0.92)))
    elif key == "neyman":
        # Tight head-and-collar crop isolating Jerzy Neyman cleanly from background figure
        img = img.crop((int(w * 0.39), int(h * 0.25), int(w * 0.89), int(h * 0.72)))

    img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.34))
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2)
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.45)
    ny = (yy - height * 0.5) / (height * 0.45)
    rad = np.sqrt(nx * nx + ny * ny)

    if key == "neyman":
        vig = np.clip(1.0 - 0.36 * np.clip((rad - 0.42) / 0.58, 0.0, 1.0) ** 1.5, 0.58, 1.0)
        arr = np.clip((arr ** 1.12) * 0.92 * vig, 0.0, 1.0)
    else:
        vig = np.clip(1.0 - 0.20 * np.clip((rad - 0.52) / 0.48, 0.0, 1.0) ** 1.4, 0.76, 1.0)
        arr = np.clip((arr ** 1.05) * 0.95 * vig, 0.0, 1.0)

    r = np.clip(arr * 238.0 + 10.0, 0, 255)
    g = np.clip(arr * 232.0 + 12.0, 0, 255)
    b = np.clip(arr * 222.0 + 16.0, 0, 255)
    alpha = np.clip(1.0 - np.clip((rad - 0.85) / 0.15, 0.0, 1.0) ** 1.4, 0.0, 1.0)

    rgba = np.stack([r, g, b, alpha * 246.0], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def paste_portrait(draw, key, cx, cy, width=184, height=216, alpha=1.0, ring_color=None, ring_alpha=160):
    """Composite an archival portrait centered at (cx, cy) with subtle oval halo ring."""
    canvas = getattr(draw, "_canvas", None)
    if canvas is None or alpha <= 0.01:
        return
    port = load_archival_portrait(key, width=width, height=height)
    if alpha < 0.999:
        port = port.copy()
        a = port.getchannel("A").point(lambda v: int(round(v * alpha)))
        port.putalpha(a)
    x0 = int(round(cx - width / 2))
    y0 = int(round(cy - height / 2))
    canvas.alpha_composite(port, dest=(x0, y0))
    if ring_color is not None:
        def _paint_ring(d, m, s):
            p0 = m(cx - width * 0.45, cy - height * 0.45)
            p1 = m(cx + width * 0.45, cy + height * 0.45)
            d.ellipse((*p0, *p1), outline=(*ring_color, int(ring_alpha * alpha)), width=2 * s)
        aa_overlay(draw, (x0 - 6, y0 - 6, x0 + width + 6, y0 + height + 6), _paint_ring)


def _mascot_mood_and_gaze(scene, step):
    curious = {
        ("history", 0),
        ("tea_combinatorics", 0),
        ("pvalue_trap", 0),
        ("two_errors", 0),
        ("ab_testing", 0),
    }
    think = {
        ("tea_combinatorics", 1),
        ("two_errors", 1),
        ("np_lemma", 2),
        ("np_lemma", 3),
        ("sample_size", 1),
        ("century_debate", 1),
    }
    eureka = {
        ("tea_combinatorics", 3),
        ("np_lemma", 4),
        ("sample_size", 2),
        ("sample_size", 3),
        ("sequential_fix", 1),
        ("sequential_fix", 2),
        ("phase3_rct", 2),
        ("phase3_rct", 3),
    }
    skeptical = {
        ("pvalue_trap", 1),
        ("pvalue_trap", 2),
        ("two_errors", 3),
        ("century_debate", 2),
        ("ab_testing", 3),
        ("peeking_disaster", 0),
        ("peeking_disaster", 2),
        ("peeking_disaster", 3),
        ("takeaway", 1),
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

    if scene in ("history", "century_debate", "phase3_rct"):
        eyes = (340, 340) if step <= 1 else (860, 340)
    elif scene in ("np_lemma", "sample_size", "pvalue_trap"):
        eyes = (520, 350)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (600, 355)
    return mood, eyes


def render_scene_frame(t, context, scene_titles, scene_drawers):
    segments = context["segments"]
    cue = segments[max(0, bisect_right(context["starts"], t) - 1)]
    step, scene = cue["step"], cue["scene"]
    elapsed = max(0.0, t - cue["start"])

    image = stage().copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    scene_drawers[scene](draw, step, elapsed, t)

    rig = ck.CameraRig(preset="breathe", zoom_amount=0.018, pan_px=9.0, breath_hz=0.22)
    image = ck.apply_camera_rig(image, local_t=t, duration=context["duration"], rig=rig)

    # Pure-black locked HUD bands so chrome & subtitles stay rock-solid
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 86), fill=(*INK, 255))
    draw.rectangle((0, 628, WIDTH, HEIGHT), fill=(*INK, 255))

    label(draw, (84, 44), "钟形之外", 22, WHITE, "serif_heavy")
    label(draw, (204, 46), "S3E01", 18, BLUE, "math_bold")
    label(draw, (1196, 46), scene_titles[scene], 19, MUTED, anchor="rt")
    draw.line((84, 82, 1196, 82), fill=FAINT, width=1)
    prog_w = 1112.0 * ck.clamp(t / max(1e-6, context["duration"]), 0.0, 1.0)
    draw.line((84, 82, 84 + prog_w, 82), fill=BLUE, width=2)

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

    if cue["start"] <= t <= cue["end"]:
        draw = ImageDraw.Draw(image)
        draw.line((84, 633, 1196, 633), fill=(31, 43, 62), width=1)
        label(draw, (WIDTH / 2, 665), cue["subtitle"], 27, WHITE, role="sans", anchor="mm")

    first_light = progress(t, 0.42)
    last_light = progress(context["duration"] - t, 0.65)
    if first_light * last_light < 1.0:
        image = Image.blend(Image.new("RGBA", image.size, INK), image, first_light * last_light)
    return image
