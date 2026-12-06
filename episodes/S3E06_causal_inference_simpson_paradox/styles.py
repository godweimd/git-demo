"""Shared palette, typography, antialiased causal-graph primitives, and stage chrome for S3E06."""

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
BLUE = (123, 200, 255)    # 处理/干预 X / 开放手术 / 观察分布 P(Y|X) / 倾向性评分 e(Z)
GOLD = (255, 199, 109)    # 干预算子 do(X) / 剪断箭头 / 因果阶梯 / Cornfield 下界
CORAL = (247, 133, 128)   # 混杂因素 Z / 辛普森反转 / 虚假相关 / 后门路径 / 吸烟风险
MINT = (116, 224, 176)    # 真实因果效应 ATE / 后门调整 / 随机化与平衡 / 经皮取石术
VIOLET = (178, 152, 255)  # 潜在结果 Y(1), Y(0) / 反事实 / 碰撞因子 C / AI 表征

COLOR_MAP = {
    "X": BLUE,
    "Y": WHITE,
    "Z": CORAL,
    "U": CORAL,
    "M": GOLD,
    "C": VIOLET,
    "e": BLUE,
    "P": WHITE,
    "E": GOLD,
    "τ": MINT,
    "β": GOLD,
}


def label(draw, xy, text, size, fill=WHITE, role="sans", anchor="lt"):
    if role.startswith("math") and any(ord(ch) > 0x2E80 for ch in text):
        role = "sans_bold" if "bold" in role else "sans"
    draw.text(xy, text, font=ck.get_font(role, size), fill=fill, anchor=anchor)


def formula(draw, xy, expression, size, fill=WHITE, anchor="lm", color_map=None, alpha=1.0):
    a = ck.clamp(float(alpha), 0.0, 1.0)
    if a <= 0.01:
        return None
    base_cmap = COLOR_MAP if color_map is None else color_map
    if a < 0.999:
        eff_fill = color(fill, a)
        eff_cmap = {k: color(v, a) for k, v in base_cmap.items()}
    else:
        eff_fill = fill
        eff_cmap = base_cmap
    return ck.draw_math_expr(
        draw, xy, expression, size=size, fill=(*eff_fill, 255), anchor=anchor, color_map=eff_cmap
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
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    # Shorten shaft slightly so it does not poke past arrowhead tip
    shaft_end = (p1[0] - head_len * 0.72 * math.cos(ang), p1[1] - head_len * 0.72 * math.sin(ang))
    d.line((*p0, *shaft_end), fill=fill, width=width)
    w1 = (p1[0] - head_len * math.cos(ang - head_ang), p1[1] - head_len * math.sin(ang - head_ang))
    w2 = (p1[0] - head_len * math.cos(ang + head_ang), p1[1] - head_len * math.sin(ang + head_ang))
    d.polygon([p1, w1, w2], fill=fill)


def draw_dag_node_hi(d, cx, cy, r, m, s, fill_rgb, alpha=255, controlled=False, dashed=False):
    """Draw a clean 3B1B-style DAG circular node (with optional square conditioning frame)."""
    if controlled:
        pad = r + 8
        q0 = m(cx - pad, cy - pad)
        q1 = m(cx + pad, cy + pad)
        d.rounded_rectangle(
            (*q0, *q1),
            radius=int(8 * s),
            fill=(*fill_rgb, int(alpha * 0.10)),
            outline=(*GOLD, int(alpha * 0.92)),
            width=max(2, int(2.2 * s)),
        )
    p0 = m(cx - r, cy - r)
    p1 = m(cx + r, cy + r)
    d.ellipse(
        (*p0, *p1),
        fill=(*fill_rgb, int(alpha * 0.16)),
        outline=(*fill_rgb, int(alpha * 0.94)) if not dashed else (*fill_rgb, int(alpha * 0.55)),
        width=max(2, int(2.6 * s)),
    )


def draw_dag_edge_hi(
    d,
    p0,
    p1,
    r0,
    r1,
    m,
    s,
    fill_rgb,
    alpha=255,
    width=2.6,
    dashed=False,
    cut_prog=0.0,
    pulse_phase=None,
):
    """Draw a directed causal edge between circular nodes of radii r0 and r1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist <= r0 + r1 + 4:
        return
    ux, uy = dx / dist, dy / dist
    sx, sy = p0[0] + ux * (r0 + 5), p0[1] + uy * (r0 + 5)
    ex, ey = p1[0] - ux * (r1 + 5), p1[1] - uy * (r1 + 5)
    ms, me = m(sx, sy), m(ex, ey)
    w = max(2, int(width * s))
    eff_alpha = int(alpha * (1.0 - 0.68 * cut_prog))
    col = (*fill_rgb, eff_alpha)

    if dashed or cut_prog > 0.05:
        draw_dashed_line(d, ms, me, col, width=w, dash=int(9 * s), gap=int(6 * s))
        ang = math.atan2(me[1] - ms[1], me[0] - ms[0])
        hl = 12 * s
        w1 = (me[0] - hl * math.cos(ang - 0.42), me[1] - hl * math.sin(ang - 0.42))
        w2 = (me[0] - hl * math.cos(ang + 0.42), me[1] - hl * math.sin(ang + 0.42))
        d.polygon([me, w1, w2], fill=col)
    else:
        draw_arrow_hi(d, ms, me, col, width=w, head_len=12 * s)

    if cut_prog > 0.05:
        mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
        cr = 10.5 * cut_prog
        ca = int(255 * cut_prog)
        cw = max(2, int(3.0 * s))
        d.line((*m(mx - cr, my - cr), *m(mx + cr, my + cr)), fill=(*GOLD, ca), width=cw)
        d.line((*m(mx - cr, my + cr), *m(mx + cr, my - cr)), fill=(*GOLD, ca), width=cw)

    if pulse_phase is not None and cut_prog < 0.05:
        ph = pulse_phase % 1.0
        px = sx + (ex - sx) * ph
        py = sy + (ey - sy) * ph
        pr = 4.2
        d.ellipse((*m(px - pr, py - pr), *m(px + pr, py + pr)), fill=(*fill_rgb, int(alpha * 0.95)))


@lru_cache(maxsize=8)
def load_archival_portrait(key, width=172, height=202):
    """Load, cleanly crop around face, harmonize into archival warm-silver duotone, and vignette-blend."""
    paths = {
        "neyman": HERE.parent / "S3E01_hypothesis_testing_lady_tasting_tea" / "assets" / "neyman.jpg",
        "fisher": HERE.parent / "S1E05_anova_f_distribution" / "assets" / "fisher.jpg",
        "pearl": HERE / "assets" / "pearl.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    w, h = img.size
    if key == "neyman":
        img = img.crop((int(w * 0.08), int(h * 0.02), int(w * 0.92), int(h * 0.95)))
        centering = (0.50, 0.30)
    elif key == "fisher":
        centering = (0.50, 0.28)
    elif key == "pearl":
        # Tightly crop Judea Pearl face & shoulders, excluding poster text at upper-right
        img = img.crop((int(w * 0.275), int(h * 0.325), int(w * 0.475), int(h * 0.625)))
        centering = (0.48, 0.42)
    else:
        centering = (0.5, 0.38)

    img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=centering)
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2)
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.45)
    ny = (yy - height * 0.5) / (height * 0.45)
    rad = np.sqrt(nx * nx + ny * ny)

    vig_strength = 0.42 if key == "pearl" else 0.28
    vig = np.clip(1.0 - vig_strength * np.clip((rad - 0.44) / 0.56, 0.0, 1.0) ** 1.40, 0.54, 1.0)
    arr = np.clip((arr ** 1.06) * 0.94 * vig, 0.0, 1.0)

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
        ("smoking_debate", 0),
        ("simpson_kidney", 0),
        ("causal_ladder", 0),
        ("potential_outcomes", 0),
        ("ai_spurious_ood", 0),
        ("propensity_score_theory", 0),
        ("takeaway", 1),
    }
    think = {
        ("simpson_kidney", 2),
        ("causal_ladder", 3),
        ("backdoor_derivation", 0),
        ("cornfield_sensitivity", 0),
        ("potential_outcomes", 1),
        ("ai_spurious_ood", 2),
    }
    eureka = {
        ("smoking_debate", 2),
        ("simpson_kidney", 3),
        ("causal_ladder", 2),
        ("dag_structures", 3),
        ("backdoor_derivation", 1),
        ("backdoor_derivation", 2),
        ("cornfield_sensitivity", 1),
        ("cornfield_sensitivity", 2),
        ("potential_outcomes", 3),
        ("ai_spurious_ood", 3),
        ("propensity_score_theory", 2),
        ("propensity_score_theory", 3),
        ("rwd_rhc_clinical", 1),
    }
    skeptical = {
        ("smoking_debate", 1),
        ("simpson_kidney", 1),
        ("dag_structures", 2),
        ("ai_spurious_ood", 1),
        ("rwd_rhc_clinical", 2),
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

    if scene in ("smoking_debate", "simpson_kidney", "causal_ladder"):
        eyes = (340, 340) if step <= 1 else (820, 340)
    elif scene in ("dag_structures", "backdoor_derivation", "cornfield_sensitivity", "potential_outcomes"):
        eyes = (520, 340)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (580, 355)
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
    label(draw, (204, 46), "S3E06", 18, BLUE, "math_bold")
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
