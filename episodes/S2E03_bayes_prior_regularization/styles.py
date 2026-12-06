"""Shared palette, typography, antialiased drawing helpers, and stage chrome for S2E03."""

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
GOLD = (255, 199, 109)    # 先验与参数 θ, w, p(θ)
BLUE = (123, 200, 255)    # 数据与似然 D, n, p(D|θ)
MINT = (116, 224, 176)    # 后验分布与贝叶斯推断 p(θ|D)
CORAL = (247, 133, 128)   # 正则惩罚、稀疏与假阳性 λ, FP
VIOLET = (178, 152, 255)  # 预测不确定性与边际似然

COLOR_MAP = {
    "θ": GOLD,
    "w": GOLD,
    "τ": GOLD,
    "b": GOLD,
    "D": BLUE,
    "n": BLUE,
    "k": BLUE,
    "σ": BLUE,
    "λ": CORAL,
    "p": MINT,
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


def heading(draw, text, size=42):
    label(draw, (84, 110), text, size, WHITE, role="serif_heavy")


def subheading(draw, text, right_text=None):
    label(draw, (86, 164), text, 20, MUTED, role="sans")
    if right_text:
        label(draw, (1192, 165), right_text, 18, MUTED, role="sans", anchor="rt")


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
        label(draw, (x0 - 11, y), legend, 15, MUTED, role="sans", anchor="rm")
    if x_label:
        label(draw, (x1, y1 + 44), x_label, 17, MUTED, role="sans", anchor="rt")
    if y_label:
        label(draw, (x0, y0 - 10), y_label, 17, MUTED, role="sans", anchor="lb")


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


@lru_cache(maxsize=6)
def load_archival_portrait(key, width=172, height=200):
    """Load, crop, harmonize into archival warm-monochrome, and oval-feather into pure black."""
    paths = {
        "richard_price": HERE / "assets" / "richard_price.jpg",
        "laplace": HERE / "assets" / "laplace.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    w, h = img.size
    if key == "richard_price":
        # Tight bust crop on Dr. Richard Price (Benjamin West, 1784)
        img = img.crop((int(w * 0.25), int(h * 0.08), int(w * 0.90), int(h * 0.62)))
    elif key == "laplace":
        # Tight bust crop on Pierre-Simon Laplace (Guérin oil painting, excluding background bust)
        img = img.crop((int(w * 0.28), int(h * 0.08), int(w * 0.74), int(h * 0.46)))

    img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.28))
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    r = np.clip(arr * 240.0 + 10.0, 0, 255)
    g = np.clip(arr * 232.0 + 12.0, 0, 255)
    b = np.clip(arr * 218.0 + 16.0, 0, 255)

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.45)
    ny = (yy - height * 0.5) / (height * 0.45)
    rad = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip(1.0 - np.clip((rad - 0.86) / 0.14, 0.0, 1.0) ** 1.4, 0.0, 1.0)

    rgba = np.stack([r, g, b, alpha * 246.0], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def paste_portrait(draw, key, cx, cy, width=172, height=200, alpha=1.0, ring_color=None, ring_alpha=170):
    """Composite an archival portrait centered at (cx, cy) with uniform subtle oval ring."""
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


def draw_manuscript_emblem(draw, cx, cy, width=172, height=200, alpha=1.0, accent=GOLD):
    """Archival manuscript medallion for Thomas Bayes (no authenticated portrait exists)."""
    if alpha <= 0.01:
        return

    def _paint(d, m, s):
        rx, ry = width * 0.45, height * 0.45
        p0 = m(cx - rx, cy - ry)
        p1 = m(cx + rx, cy + ry)
        d.ellipse((*p0, *p1), fill=(15, 21, 33, int(230 * alpha)), outline=(*accent, int(205 * alpha)), width=2 * s)
        p0i = m(cx - rx + 7, cy - ry + 7)
        p1i = m(cx + rx - 7, cy + ry - 7)
        d.ellipse((*p0i, *p1i), outline=(*FAINT, int(180 * alpha)), width=1 * s)
        # Subtle ruled manuscript lines inside the oval
        for dy in (-32, -16, 18, 34, 50):
            w_line = 38 if abs(dy) > 30 else 48
            d.line((*m(cx - w_line, cy + dy), *m(cx + w_line, cy + dy)), fill=(*FAINT, int(145 * alpha)), width=1 * s)

    aa_overlay(draw, (cx - width // 2 - 6, cy - height // 2 - 6, cx + width // 2 + 6, cy + height // 2 + 6), _paint)
    label(draw, (cx, cy - 54), "PHIL. TRANS.", 13, color(MUTED, alpha), "math_bold", anchor="mm")
    label(draw, (cx, cy - 10), "1763", 32, color(accent, alpha), "serif_heavy", anchor="mm")
    label(draw, (cx, cy + 20), "遗稿 · 第 53 卷", 14, color(WHITE, alpha), "sans", anchor="mm")
    label(draw, (cx, cy + 44), "无确凿存世肖像", 12, color(MUTED, alpha), "sans", anchor="mm")


def _mascot_mood_and_gaze(scene, step):
    curious = {
        ("puzzle", 0),
        ("puzzle", 3),
        ("bayes_rule", 0),
        ("icl_bayes", 0),
        ("cancer_screening", 0),
    }
    think = {
        ("history", 2),
        ("map_bridge", 1),
        ("l2_gaussian", 1),
        ("l1_laplace", 0),
        ("bnn_lora", 1),
        ("icl_bayes", 1),
        ("cancer_screening", 1),
    }
    eureka = {
        ("bayes_rule", 1),
        ("bayes_rule", 2),
        ("map_bridge", 3),
        ("l2_gaussian", 2),
        ("l1_laplace", 2),
        ("l1_laplace", 3),
        ("bnn_lora", 2),
        ("bnn_lora", 3),
        ("icl_bayes", 2),
        ("icl_bayes", 3),
        ("cancer_screening", 4),
    }
    skeptical = {
        ("puzzle", 1),
        ("bnn_lora", 0),
        ("cancer_screening", 2),
        ("cancer_screening", 3),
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

    if scene in ("history", "puzzle", "bnn_lora", "cancer_screening"):
        eyes = (380, 360) if step <= 1 else (780, 360)
    elif scene in ("bayes_rule", "map_bridge", "l2_gaussian", "l1_laplace"):
        eyes = (520, 360)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (600, 360)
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
    label(draw, (204, 46), "S2E03", 18, MINT, "math_bold")
    label(draw, (1196, 46), scene_titles[scene], 19, MUTED, anchor="rt")
    draw.line((84, 82, 1196, 82), fill=FAINT, width=1)
    prog_w = 1112.0 * ck.clamp(t / max(1e-6, context["duration"]), 0.0, 1.0)
    draw.line((84, 82, 84 + prog_w, 82), fill=MINT, width=2)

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
