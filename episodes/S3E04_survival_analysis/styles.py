"""Shared palette, typography, antialiased drawing helpers, and stage chrome for S3E04."""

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
BLUE = (123, 200, 255)    # 生存函数 S(t) / 在风险人数 n_j / 基准风险 h_0(t) / 化疗对照组
GOLD = (255, 199, 109)    # 右删失 + / 失访截止 / 中位生存期 / 风险比 HR
CORAL = (247, 133, 128)   # 终点事件 d_j / 瞬时风险 h(t) / 弹孔与删失偏误 / 高危组
MINT = (116, 224, 176)    # Kaplan-Meier / 免疫治疗组 / 偏似然消元 / 引擎装甲
VIOLET = (178, 152, 255)  # 累积风险 H(t) / 偏似然 L_p(β) / LLM <EOS> / RMST

COLOR_MAP = {
    "S": BLUE,
    "n": BLUE,
    "h": CORAL,
    "d": CORAL,
    "f": CORAL,
    "β": GOLD,
    "c": GOLD,
    "C": GOLD,
    "H": VIOLET,
    "L": VIOLET,
    "R": MINT,
    "t": WHITE,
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
        label(draw, (x1, y1 + 44), x_label, 17, MUTED, role="sans", anchor="rt")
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


def draw_censor_cross_hi(d, cx, cy, r, m, s, fill, width=2.2):
    """Draw a crisp supersampled '+' censoring tick centered at (cx, cy)."""
    w = max(2, int(width * s))
    d.line((*m(cx - r, cy), *m(cx + r, cy)), fill=fill, width=w)
    d.line((*m(cx, cy - r), *m(cx, cy + r)), fill=fill, width=w)


def draw_step_curve_hi(d, ts, ss, box, t_max, m, s, fill, width=3.0, reveal_t=None, dashed=False):
    """Draw a right-continuous Kaplan-Meier step function inside `box`."""
    x0, y0, x1, y1 = box
    pts = []
    max_t = t_max if reveal_t is None else min(t_max, reveal_t)
    for i in range(len(ts)):
        ti = float(ts[i])
        si = float(ss[i])
        if ti > max_t:
            break
        px = x0 + (x1 - x0) * (ti / t_max)
        py = y1 - (y1 - y0) * si
        if i > 0:
            prev_s = float(ss[i - 1])
            prev_py = y1 - (y1 - y0) * prev_s
            pts.append(m(px, prev_py))
        pts.append(m(px, py))
    if pts:
        # Extend horizontally to max_t
        last_s = float(ss[max(0, sum(1 for v in ts if v <= max_t) - 1)])
        end_x = x0 + (x1 - x0) * (max_t / t_max)
        end_y = y1 - (y1 - y0) * last_s
        pts.append(m(end_x, end_y))

    w = max(2, int(width * s))
    if len(pts) >= 2:
        if dashed:
            for a, b in zip(pts[:-1], pts[1:]):
                draw_dashed_line(d, a, b, fill, width=w, dash=int(9 * s), gap=int(6 * s))
        else:
            d.line(pts, fill=fill, width=w, joint="miter")


def draw_bomber_hi(d, cx, cy, scale_px, m, s, alpha=255, armor_intensity=0.0, pulse_t=0.0):
    """Minimalist top-down WWII bomber silhouette with Wald's bullet holes & mint engine armor."""
    # Scale reference: scale_px ~ 155 means total wingspan ~ 290px, fuselage ~ 240px
    u = scale_px / 140.0

    def pt(dx, dy):
        return m(cx + dx * u, cy + dy * u)

    # Subtle radar circle backdrop
    r_bg = 132 * u
    d.ellipse(
        (*m(cx - r_bg, cy - r_bg), *m(cx + r_bg, cy + r_bg)),
        fill=(*BLUE, int(alpha * 0.04)),
        outline=(*FAINT, int(alpha * 0.55)),
        width=max(1, int(1.5 * s)),
    )

    # Fuselage polygon (nose at top -y, tail at bottom +y)
    fuse = [
        pt(0, -116), pt(12, -96), pt(15, -62), pt(14, 48),
        pt(9, 98), pt(0, 114), pt(-9, 98), pt(-14, 48),
        pt(-15, -62), pt(-12, -96),
    ]
    # Swept main wings
    wings = [
        pt(-14, -46), pt(-126, -12), pt(-128, 8), pt(-14, 16),
        pt(14, 16), pt(128, 8), pt(126, -12), pt(14, -46),
    ]
    # Horizontal tail stabilizer
    tail = [
        pt(-8, 80), pt(-48, 96), pt(-46, 108), pt(0, 102),
        pt(46, 108), pt(48, 96), pt(8, 80),
    ]
    fill_body = (*BLUE, int(alpha * 0.16))
    edge_body = (*BLUE, int(alpha * 0.88))
    w_edge = max(2, int(2.0 * s))

    for poly in (wings, tail, fuse):
        d.polygon(poly, fill=fill_body)
        d.line(poly + [poly[0]], fill=edge_body, width=w_edge)

    # Four wing engine nacelles (clean, no bullet holes!)
    engines = [(-44, -34), (-82, -23), (44, -34), (82, -23)]
    for ex, ey in engines:
        e_poly = [
            pt(ex - 6, ey - 18), pt(ex + 6, ey - 18),
            pt(ex + 5, ey + 14), pt(ex - 5, ey + 14),
        ]
        d.polygon(e_poly, fill=(*BLUE, int(alpha * 0.30)), outline=edge_body)

    # Cockpit canopy
    cockpit = [pt(-7, -86), pt(7, -86), pt(8, -62), pt(-8, -62)]
    d.polygon(cockpit, fill=(*BLUE, int(alpha * 0.34)), outline=edge_body)

    # Coral bullet holes concentrated on wings, mid-fuselage, and tail (survivor damage)
    holes = [
        (-105, -5), (-96, 1), (-62, -16), (-58, -4), (-30, -24), (-26, -6), (-68, 2), (-112, 2),
        (102, -4), (94, 3), (64, -14), (60, -2), (32, -22), (28, -5), (72, 3), (114, 1),
        (-5, -20), (4, -10), (-6, 12), (5, 24), (-4, 38), (3, 52), (-5, 68),
        (-28, 95), (-36, 101), (26, 94), (35, 100), (2, 88), (-9, 44), (8, 16),
    ]
    hr = 3.2 * u
    for hx, hy in holes:
        p0 = m(cx + hx * u - hr, cy + hy * u - hr)
        p1 = m(cx + hx * u + hr, cy + hy * u + hr)
        d.ellipse((*p0, *p1), fill=(*CORAL, int(alpha * 0.94)))

    # Wald's Mint armor rings highlighting undamaged engines & cockpit
    if armor_intensity > 0.02:
        pulse = 0.84 + 0.16 * math.sin(pulse_t * 4.2)
        a_arm = int(alpha * ck.clamp(armor_intensity, 0.0, 1.0) * pulse)
        for ex, ey in engines:
            r0 = m(cx + (ex - 12) * u, cy + (ey - 22) * u)
            r1 = m(cx + (ex + 12) * u, cy + (ey + 18) * u)
            d.rounded_rectangle((*r0, *r1), radius=int(6 * s), fill=(*MINT, int(a_arm * 0.22)), outline=(*MINT, a_arm), width=max(2, int(2.2 * s)))
        c0 = m(cx - 14 * u, cy - 94 * u)
        c1 = m(cx + 14 * u, cy - 56 * u)
        d.rounded_rectangle((*c0, *c1), radius=int(6 * s), fill=(*MINT, int(a_arm * 0.22)), outline=(*MINT, a_arm), width=max(2, int(2.2 * s)))


def draw_km_emblem_hi(d, cx, cy, w, h, m, s, alpha=255):
    """Minimalist Kaplan-Meier staircase emblem matching the oval archival portrait silhouette."""
    rx, ry = w * 0.45, h * 0.45
    d.ellipse(
        (*m(cx - rx, cy - ry), *m(cx + rx, cy + ry)),
        fill=(*MINT, int(alpha * 0.06)),
        outline=(*MINT, int(alpha * 0.78)),
        width=max(2, int(2.0 * s)),
    )
    # Clean mini-axes inside oval
    ax0, ay0 = cx - rx * 0.62, cy - ry * 0.46
    ax1, ay1 = cx + rx * 0.66, cy + ry * 0.44
    d.line((*m(ax0, ay1), *m(ax1, ay1)), fill=(*MUTED, int(alpha * 0.65)), width=max(1, int(1.6 * s)))
    d.line((*m(ax0, ay0), *m(ax0, ay1)), fill=(*MUTED, int(alpha * 0.65)), width=max(1, int(1.6 * s)))

    # Stepped survival curve
    steps = [(0.0, 0.96), (0.20, 0.80), (0.44, 0.58), (0.72, 0.38), (0.95, 0.30)]
    pts = []
    for idx, (ux, uy) in enumerate(steps):
        px = ax0 + (ax1 - ax0) * ux
        py = ay1 - (ay1 - ay0) * uy
        if idx > 0:
            prev_py = ay1 - (ay1 - ay0) * steps[idx - 1][1]
            pts.append(m(px, prev_py))
        pts.append(m(px, py))
    d.line(pts, fill=(*MINT, alpha), width=max(2, int(2.8 * s)))

    # Gold '+' censoring ticks on horizontal plateaus
    for ux, uy in ((0.32, 0.80), (0.58, 0.58), (0.86, 0.38)):
        px = ax0 + (ax1 - ax0) * ux
        py = ay1 - (ay1 - ay0) * uy
        draw_censor_cross_hi(d, px, py, 5.2, m, s, fill=(*GOLD, alpha), width=2.0)


@lru_cache(maxsize=8)
def load_archival_portrait(key, width=172, height=202):
    """Load, cleanly crop around face, harmonize into archival warm-silver duotone, and vignette-blend."""
    paths = {
        "wald": HERE / "assets" / "wald.jpg",
        "cox": HERE / "assets" / "cox.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    w, h = img.size
    if key == "wald":
        # Abraham Wald stands in the right-center of the frame beside a blackboard
        img = img.crop((int(w * 0.38), int(h * 0.22), int(w * 0.94), int(h * 0.66)))
        centering = (0.52, 0.42)
    elif key == "cox":
        # Sir David Cox in front of whiteboard equations
        img = img.crop((int(w * 0.04), int(h * 0.01), int(w * 0.82), int(h * 0.68)))
        centering = (0.48, 0.38)
    else:
        centering = (0.5, 0.38)

    img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=centering)
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2)
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.45)
    ny = (yy - height * 0.5) / (height * 0.45)
    rad = np.sqrt(nx * nx + ny * ny)

    vig = np.clip(1.0 - 0.24 * np.clip((rad - 0.48) / 0.52, 0.0, 1.0) ** 1.45, 0.72, 1.0)
    arr = np.clip((arr ** 1.05) * 0.94 * vig, 0.0, 1.0)

    r = np.clip(arr * 238.0 + 10.0, 0, 255)
    g = np.clip(arr * 232.0 + 12.0, 0, 255)
    b = np.clip(arr * 222.0 + 16.0, 0, 255)
    alpha = np.clip(1.0 - np.clip((rad - 0.85) / 0.15, 0.0, 1.0) ** 1.4, 0.0, 1.0)

    rgba = np.stack([r, g, b, alpha * 246.0], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def paste_portrait(draw, key, cx, cy, width=172, height=202, alpha=1.0, ring_color=None, ring_alpha=175):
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
        ("wald_bomber", 0),
        ("survival_hazard", 0),
        ("km_derivation", 0),
        ("cox_model", 0),
        ("ai_survival", 0),
        ("takeaway", 1),
    }
    think = {
        ("wald_bomber", 2),
        ("survival_hazard", 1),
        ("km_derivation", 1),
        ("km_walkthrough", 2),
        ("cox_partial_likelihood", 0),
        ("cox_partial_likelihood", 1),
        ("keynote024_clinical", 3),
        ("ph_check_rmst", 1),
    }
    eureka = {
        ("wald_bomber", 1),
        ("censoring_trap", 3),
        ("survival_hazard", 3),
        ("km_derivation", 3),
        ("km_walkthrough", 3),
        ("cox_model", 2),
        ("cox_partial_likelihood", 2),
        ("cox_partial_likelihood", 3),
        ("ai_survival", 2),
        ("ai_survival", 3),
        ("keynote024_clinical", 2),
        ("ph_check_rmst", 2),
    }
    skeptical = {
        ("censoring_trap", 1),
        ("censoring_trap", 2),
        ("cox_model", 3),
        ("ph_check_rmst", 0),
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

    if scene in ("wald_bomber", "censoring_trap"):
        eyes = (340, 340) if step <= 1 else (860, 340)
    elif scene in ("survival_hazard", "km_derivation", "cox_partial_likelihood"):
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
    label(draw, (204, 46), "S3E04", 18, BLUE, "math_bold")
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
