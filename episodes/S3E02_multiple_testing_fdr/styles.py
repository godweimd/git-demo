"""Shared palette, typography, antialiased drawing helpers, and stage chrome for S3E02."""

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
BLUE = (123, 200, 255)    # 零假设 H0 / p 值 / 基准分布
GOLD = (255, 199, 109)    # 检验数 m / 门槛 q, α' / Bonferroni / 胜者诅咒
CORAL = (247, 133, 128)   # 假发现 V / FWER 爆炸 / 未校正红线 / 死鱼假激活
MINT = (116, 224, 176)    # BH-FDR 斜线 / 真发现 S / 总发现 R / 留一消元
VIOLET = (178, 152, 255)  # 校正后 q 值 / 留一量 / GWAS 显著峰

COLOR_MAP = {
    "H": BLUE,
    "p": BLUE,
    "t": BLUE,
    "V": CORAL,
    "α": CORAL,
    "m": GOLD,
    "k": GOLD,
    "q": GOLD,
    "S": MINT,
    "R": MINT,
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


def draw_salmon_fmri_hi(d, cx, cy, w, h, m, s, alpha=255, hot_intensity=1.0, scan_phase=0.0):
    """Minimalist fMRI-slice vector emblem of the post-mortem Atlantic salmon matching archival portrait oval."""
    # Oval halo ring matching portrait proportions (width=172, height=202 -> rx=77.4, ry=90.9)
    rx, ry = w * 0.45, h * 0.45
    b0 = m(cx - rx, cy - ry)
    b1 = m(cx + rx, cy + ry)
    d.ellipse((*b0, *b1), fill=(*BLUE, int(alpha * 0.06)), outline=(*BLUE, int(alpha * 0.72)), width=max(2, int(2.0 * s)))

    # Subtle voxel grid clipped comfortably inside the oval
    gx0, gx1 = cx - rx * 0.78, cx + rx * 0.78
    gy0, gy1 = cy - ry * 0.52, cy + ry * 0.52
    for i in range(1, 9):
        xx = gx0 + (gx1 - gx0) * (i / 9.0)
        d.line((*m(xx, gy0), *m(xx, gy1)), fill=(*BLUE, int(alpha * 0.16)), width=max(1, int(1.0 * s)))
    for j in range(1, 6):
        yy = gy0 + (gy1 - gy0) * (j / 6.0)
        d.line((*m(gx0, yy), *m(gx1, yy)), fill=(*BLUE, int(alpha * 0.16)), width=max(1, int(1.0 * s)))

    # Smooth salmon body profile (head left, tail right) centered inside oval
    hw, hh = rx * 0.86, ry * 0.58
    top_pts = []
    bot_pts = []
    n_seg = 28
    for i in range(n_seg + 1):
        u = i / n_seg
        px = cx - hw * 0.84 + u * hw * 1.34
        env = math.sin(math.pi * (u ** 0.76)) * (1.0 - 0.16 * u)
        py_t = cy - hh * 0.46 * env
        py_b = cy + hh * 0.44 * env
        top_pts.append(m(px, py_t))
        bot_pts.append(m(px, py_b))

    tail_root_x = cx - hw * 0.84 + hw * 1.34
    tail_pts = [
        m(tail_root_x - 3, cy - hh * 0.08),
        m(tail_root_x + hw * 0.30, cy - hh * 0.38),
        m(tail_root_x + hw * 0.20, cy),
        m(tail_root_x + hw * 0.30, cy + hh * 0.38),
        m(tail_root_x - 3, cy + hh * 0.08),
    ]
    d.polygon(tail_pts, fill=(*BLUE, int(alpha * 0.20)), outline=(*BLUE, int(alpha * 0.82)))

    body_poly = top_pts + list(reversed(bot_pts))
    d.polygon(body_poly, fill=(*BLUE, int(alpha * 0.22)))
    d.line(body_poly + [body_poly[0]], fill=(*BLUE, int(alpha * 0.94)), width=max(2, int(2.2 * s)), joint="curve")

    # Faint spine line inside fish
    d.line((*m(cx - hw * 0.56, cy - hh * 0.02), *m(tail_root_x - 2, cy)), fill=(*MUTED, int(alpha * 0.50)), width=max(1, int(1.5 * s)))

    # Dead eye ("x") near snout
    ex, ey = cx - hw * 0.62, cy - hh * 0.07
    er = 3.8
    d.line((*m(ex - er, ey - er), *m(ex + er, ey + er)), fill=(*MUTED, int(alpha * 0.88)), width=max(1, int(1.8 * s)))
    d.line((*m(ex - er, ey + er), *m(ex + er, ey - er)), fill=(*MUTED, int(alpha * 0.88)), width=max(1, int(1.8 * s)))

    # Subtle target reticle on brain cavity (always lightly visible as fMRI ROI cue)
    bx, by = cx - hw * 0.40, cy - hh * 0.07
    d.ellipse((*m(bx - 11, by - 11), *m(bx + 11, by + 11)), outline=(*(MINT if hot_intensity <= 0.05 else CORAL), int(alpha * 0.42)), width=max(1, int(1.4 * s)))

    # Uncorrected fMRI "false active" voxel clusters (brain cavity + spine)
    if hot_intensity > 0.02:
        pulse = 0.84 + 0.16 * math.sin(scan_phase * 4.5)
        hi_a = int(alpha * ck.clamp(hot_intensity, 0.0, 1.0) * pulse)
        voxels = [
            (cx - hw * 0.44, cy - hh * 0.09, GOLD),
            (cx - hw * 0.37, cy - hh * 0.11, CORAL),
            (cx - hw * 0.39, cy - hh * 0.03, CORAL),
            (cx - hw * 0.06, cy - hh * 0.04, CORAL),
            (cx + hw * 0.01, cy - hh * 0.02, GOLD),
            (cx + hw * 0.07, cy - hh * 0.05, CORAL),
        ]
        g0 = m(cx - hw * 0.52, cy - hh * 0.25)
        g1 = m(cx - hw * 0.26, cy + hh * 0.10)
        d.ellipse((*g0, *g1), fill=(*CORAL, int(hi_a * 0.30)))
        vs = 4.6
        for vx, vy, vcol in voxels:
            p0 = m(vx - vs, vy - vs)
            p1 = m(vx + vs, vy + vs)
            d.rectangle((*p0, *p1), fill=(*vcol, hi_a), outline=(*WHITE, int(hi_a * 0.45)), width=max(1, int(s)))


@lru_cache(maxsize=8)
def load_archival_portrait(key, width=184, height=216):
    """Load, cleanly crop around face, harmonize into archival warm-silver duotone, and vignette-blend."""
    paths = {
        "bonferroni": HERE / "assets" / "bonferroni.jpg",
        "benjamini": HERE / "assets" / "benjamini.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    w, h = img.size
    if key == "bonferroni":
        img = img.crop((int(w * 0.02), int(h * 0.01), int(w * 0.98), int(h * 0.94)))
        centering = (0.5, 0.38)
    elif key == "benjamini":
        # Center nicely on Yoav Benjamini's face and shoulders
        img = img.crop((int(w * 0.12), int(h * 0.06), int(w * 0.88), int(h * 0.88)))
        centering = (0.48, 0.38)
    else:
        centering = (0.5, 0.35)

    img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=centering)
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2)
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.45)
    ny = (yy - height * 0.5) / (height * 0.45)
    rad = np.sqrt(nx * nx + ny * ny)

    vig = np.clip(1.0 - 0.24 * np.clip((rad - 0.48) / 0.52, 0.0, 1.0) ** 1.45, 0.72, 1.0)
    arr = np.clip((arr ** 1.06) * 0.94 * vig, 0.0, 1.0)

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
        ("salmon_hook", 0),
        ("fwer_vs_fdr", 0),
        ("bh_stepup", 0),
        ("ai_benchmarks", 0),
        ("gwas_manhattan", 0),
        ("takeaway", 1),
    }
    think = {
        ("bonferroni_proof", 0),
        ("fwer_vs_fdr", 1),
        ("bh_stepup", 2),
        ("bh_intuition", 0),
        ("bh_proof", 0),
        ("bh_proof", 1),
        ("bh_proof", 2),
        ("bh_proof", 3),
    }
    eureka = {
        ("salmon_hook", 2),
        ("fwer_vs_fdr", 2),
        ("bh_stepup", 3),
        ("bh_intuition", 2),
        ("bh_proof", 4),
        ("bh_proof", 5),
        ("ai_benchmarks", 3),
        ("rnaseq_volcano", 3),
        ("gwas_manhattan", 2),
    }
    skeptical = {
        ("salmon_hook", 1),
        ("fwer_explosion", 1),
        ("fwer_explosion", 2),
        ("fwer_explosion", 3),
        ("bonferroni_proof", 3),
        ("ai_benchmarks", 1),
        ("ai_benchmarks", 2),
        ("rnaseq_volcano", 1),
        ("rnaseq_volcano", 2),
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

    if scene in ("salmon_hook", "fwer_vs_fdr"):
        eyes = (340, 340) if step <= 1 else (860, 340)
    elif scene in ("bh_proof", "bh_intuition", "bonferroni_proof"):
        eyes = (520, 340)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (590, 355)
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
    label(draw, (204, 46), "S3E02", 18, BLUE, "math_bold")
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
