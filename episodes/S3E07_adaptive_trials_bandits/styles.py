"""Shared palette, typography, antialiased mathematical primitives, and stage chrome for S3E07."""

import json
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
BLUE = (123, 200, 255)    # UCB 置信上界 / 探索奖励项 / 对照组与平台框架
GOLD = (255, 199, 109)    # 最优臂 mu* / 乐观顶棚 / 历史里程碑与定理
CORAL = (247, 133, 128)   # 累积遗憾 R(T) / 次优间隙 Delta_a / 固定 RCT 浪费与 ECMO 警示
MINT = (116, 224, 176)    # 汤普森采样 / Beta 后验胜出 / 约束 RAR 获益与 I-SPY 2 毕业
VIOLET = (178, 152, 255)  # Lai-Robbins KL 下界 / 上下文 LLM 路由 / MCTS 树搜索

COLOR_MAP = {
    "R": CORAL,
    "Δ": CORAL,
    "μ": GOLD,
    "θ": MINT,
    "N": BLUE,
    "T": WHITE,
    "t": BLUE,
    "P": WHITE,
    "E": GOLD,
    "α": MINT,
    "β": CORAL,
    "ε": BLUE,
    "λ": VIOLET,
    "D": VIOLET,
}


@lru_cache(maxsize=1)
def sim_data():
    path = HERE / "work" / "sim_data.json"
    return json.loads(path.read_text(encoding="utf-8"))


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


def heading(draw, text, size=42):
    label(draw, (84, 110), text, size, WHITE, role="serif_heavy")


def subheading(draw, text, right_text=None):
    label(draw, (86, 163), text, 20, MUTED, role="sans")
    if right_text:
        label(draw, (1192, 164), right_text, 18, MUTED, role="sans", anchor="rt")


def draw_axis(draw, box, x_ticks=(), y_ticks=(), x_label="", y_label="", show_y=True):
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y1), fill=FAINT, width=2)
    if show_y:
        draw.line((x0, y0, x0, y1), fill=FAINT, width=2)
    for ratio, legend in x_ticks:
        x = x0 + (x1 - x0) * ratio
        draw.line((x, y1, x, y1 + 6), fill=FAINT, width=2)
        label(draw, (x, y1 + 22), legend, 15, MUTED, role="sans", anchor="ms")
    for ratio, legend in y_ticks:
        y = y1 - (y1 - y0) * ratio
        draw.line((x0 - 6, y, x0, y), fill=FAINT, width=2)
        label(draw, (x0 - 10, y), legend, 15, MUTED, role="sans", anchor="rm")
    if x_label:
        label(draw, (x1, y1 + 42), x_label, 16, MUTED, role="sans", anchor="rt")
    if y_label:
        label(draw, (x0, y0 - 10), y_label, 16, MUTED, role="sans", anchor="lb")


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
    shaft_end = (p1[0] - head_len * 0.72 * math.cos(ang), p1[1] - head_len * 0.72 * math.sin(ang))
    d.line((*p0, *shaft_end), fill=fill, width=width)
    w1 = (p1[0] - head_len * math.cos(ang - head_ang), p1[1] - head_len * math.sin(ang - head_ang))
    w2 = (p1[0] - head_len * math.cos(ang + head_ang), p1[1] - head_len * math.sin(ang + head_ang))
    d.polygon([p1, w1, w2], fill=fill)


def draw_glow_polyline_hi(d, pts, rgb, s, width=2.8, alpha=245, glow=True):
    if len(pts) < 2:
        return
    if glow:
        d.line(pts, fill=(*rgb, int(alpha * 0.24)), width=max(4, int(width * 2.5 * s)), joint="curve")
    d.line(pts, fill=(*rgb, int(alpha)), width=max(2, int(width * s)), joint="curve")


def beta_pdf_grid(alpha_p, beta_p, xs):
    """Numerically stable Beta(alpha, beta) PDF evaluated on xs in (0, 1)."""
    x = np.clip(xs, 1e-4, 1.0 - 1e-4)
    log_b = math.lgamma(alpha_p) + math.lgamma(beta_p) - math.lgamma(alpha_p + beta_p)
    log_pdf = (alpha_p - 1.0) * np.log(x) + (beta_p - 1.0) * np.log(1.0 - x) - log_b
    return np.exp(np.clip(log_pdf, -50.0, 50.0))


def draw_slot_arm_hi(d, cx, cy, w, h, m, s, rgb, alpha=240, lever_pull=0.0, glow=False):
    """Draw a minimal 3B1B geometric bandit machine (arm) with animated lever."""
    x0, y0 = cx - w * 0.5, cy - h * 0.5
    x1, y1 = cx + w * 0.5, cy + h * 0.5
    p0, p1 = m(x0, y0), m(x1, y1)
    fill_a = int(alpha * (0.16 if glow else 0.08))
    d.rounded_rectangle(
        (*p0, *p1),
        radius=int(12 * s),
        fill=(*rgb, fill_a),
        outline=(*rgb, int(alpha * (0.98 if glow else 0.78))),
        width=max(2, int((3.0 if glow else 2.2) * s)),
    )
    # Inner display window
    wx0, wy0 = x0 + 12, y0 + 14
    wx1, wy1 = x1 - 12, y0 + h * 0.56
    d.rounded_rectangle(
        (*m(wx0, wy0), *m(wx1, wy1)),
        radius=int(7 * s),
        fill=(8, 14, 26, int(alpha * 0.85)),
        outline=(*rgb, int(alpha * 0.45)),
        width=max(1, int(1.5 * s)),
    )
    # Lever on right side
    lx = x1 + 4
    ly = cy + 6
    ang = -0.75 + 1.35 * ck.clamp(lever_pull, 0.0, 1.0)
    tip_x = lx + 26 * math.cos(ang)
    tip_y = ly + 26 * math.sin(ang)
    d.line((*m(lx, ly), *m(tip_x, tip_y)), fill=(*rgb, int(alpha * 0.9)), width=max(2, int(2.6 * s)))
    kr = 6.5
    d.ellipse(
        (*m(tip_x - kr, tip_y - kr), *m(tip_x + kr, tip_y + kr)),
        fill=(*rgb, int(alpha)),
    )


@lru_cache(maxsize=6)
def load_archival_portrait(key, width=140, height=166):
    """Load reused Wikimedia Commons archival portraits in warm-silver duotone with soft vignette."""
    paths = {
        "laplace": HERE.parent / "S2E03_bayes_prior_regularization" / "assets" / "laplace.jpg",
        "wald": HERE.parent / "S3E04_survival_analysis" / "assets" / "wald.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    centering = (0.50, 0.30) if key == "wald" else (0.50, 0.34)
    img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS, centering=centering)
    gray = ImageOps.autocontrast(ImageOps.grayscale(img), cutoff=2)
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width * 0.5) / (width * 0.45)
    ny = (yy - height * 0.5) / (height * 0.45)
    rad = np.sqrt(nx * nx + ny * ny)
    vig = np.clip(1.0 - 0.30 * np.clip((rad - 0.45) / 0.55, 0.0, 1.0) ** 1.4, 0.55, 1.0)
    arr = np.clip((arr ** 1.06) * 0.94 * vig, 0.0, 1.0)
    r = np.clip(arr * 238.0 + 10.0, 0, 255)
    g = np.clip(arr * 232.0 + 12.0, 0, 255)
    b = np.clip(arr * 222.0 + 16.0, 0, 255)
    alpha = np.clip(1.0 - np.clip((rad - 0.85) / 0.15, 0.0, 1.0) ** 1.4, 0.0, 1.0)
    rgba = np.stack([r, g, b, alpha * 246.0], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def paste_portrait(draw, key, cx, cy, width=140, height=166, alpha=1.0, ring_color=None):
    canvas = getattr(draw, "_canvas", None)
    if canvas is None or alpha <= 0.01:
        return
    port = load_archival_portrait(key, width=width, height=height)
    if alpha < 0.999:
        port = port.copy()
        port.putalpha(port.getchannel("A").point(lambda v: int(round(v * alpha))))
    x0, y0 = int(round(cx - width / 2)), int(round(cy - height / 2))
    canvas.alpha_composite(port, dest=(x0, y0))
    if ring_color is not None:
        def _ring(d, m, s):
            d.ellipse(
                (*m(cx - width * 0.45, cy - height * 0.45), *m(cx + width * 0.45, cy + height * 0.45)),
                outline=(*ring_color, int(170 * alpha)),
                width=2 * s,
            )
        aa_overlay(draw, (x0 - 6, y0 - 6, x0 + width + 6, y0 + height + 6), _ring)


def _mascot_mood_and_gaze(scene, step):
    curious = {
        ("thompson_1933", 0),
        ("explore_exploit", 0),
        ("ucb_derivation", 0),
        ("thompson_sampling", 0),
        ("bandit_arena_sim", 0),
        ("ai_llm_routing", 0),
        ("season3_finale_takeaway", 1),
    }
    think = {
        ("explore_exploit", 2),
        ("lai_robbins_limit", 0),
        ("ucb_derivation", 1),
        ("ucb_regret_proof", 0),
        ("clinical_ethics_ecmo", 1),
    }
    eureka = {
        ("thompson_1933", 2),
        ("explore_exploit", 3),
        ("lai_robbins_limit", 2),
        ("ucb_derivation", 2),
        ("ucb_regret_proof", 1),
        ("ucb_regret_proof", 2),
        ("thompson_sampling", 2),
        ("thompson_sampling", 3),
        ("bandit_arena_sim", 1),
        ("bandit_arena_sim", 2),
        ("ai_llm_routing", 2),
        ("ai_llm_routing", 3),
        ("clinical_ethics_ecmo", 2),
        ("ispy2_platform", 1),
        ("ispy2_platform", 2),
    }
    skeptical = {
        ("thompson_1933", 1),
        ("explore_exploit", 1),
        ("clinical_ethics_ecmo", 0),
    }
    if scene == "outro" or (scene == "ispy2_platform" and step == 3) or (scene == "season3_finale_takeaway" and step == 1):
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

    if scene in ("thompson_1933", "explore_exploit", "lai_robbins_limit"):
        eyes = (340, 340) if step <= 1 else (780, 340)
    elif scene in ("ucb_derivation", "ucb_regret_proof", "thompson_sampling", "bandit_arena_sim"):
        eyes = (520, 340)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (560, 350)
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
    label(draw, (204, 46), "S3E07", 18, BLUE, "math_bold")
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
        blink_seed=1.35,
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
