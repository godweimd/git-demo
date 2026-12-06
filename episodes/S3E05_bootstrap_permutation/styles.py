"""Shared palette, typography, antialiased drawing helpers, and stage chrome for S3E05."""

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
BLUE = (123, 200, 255)    # 原始样本 x_i / 经验分布 F_n / 独立测试误差
GOLD = (255, 199, 109)    # Bootstrap 重抽样 x* / 百分位 CI / 进化树稳健支持
CORAL = (247, 133, 128)   # 置换打乱零分布 / 极端值失效尖刺 / 高方差单树
MINT = (116, 224, 176)    # 袋外样本 OOB (36.8%) / Bagging 平滑 / ROC 曲线 / 强进化支
VIOLET = (178, 152, 255)  # 大模型配对评测 / ROC 95% 置信带 / DNA 重抽样矩阵

COLOR_MAP = {
    "F": BLUE,
    "X": BLUE,
    "x": BLUE,
    "n": BLUE,
    "B": GOLD,
    "θ": GOLD,
    "p": CORAL,
    "T": CORAL,
    "e": MINT,
    "ρ": MINT,
    "σ": CORAL,
    "L": VIOLET,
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
        label(draw, (x, y1 + 24), legend, 15, MUTED, role="sans", anchor="ms")
    for ratio, legend in y_ticks:
        y = y1 - (y1 - y0) * ratio
        draw.line((x0 - 6, y, x0, y), fill=FAINT, width=2)
        label(draw, (x0 - 12, y), legend, 15, MUTED, role="sans", anchor="rm")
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
    d.line((*p0, *p1), fill=fill, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    w1 = (p1[0] - head_len * math.cos(ang - head_ang), p1[1] - head_len * math.sin(ang - head_ang))
    w2 = (p1[0] - head_len * math.cos(ang + head_ang), p1[1] - head_len * math.sin(ang + head_ang))
    d.polygon([p1, w1, w2], fill=fill)


def draw_histogram_hi(
    d,
    values,
    box,
    xmin,
    xmax,
    bins,
    m,
    s,
    base_fill,
    highlight_fn=None,
    highlight_fill=None,
    reveal=1.0,
    max_density=None,
):
    """Draw a crisp supersampled histogram inside `box` with optional tail highlighting."""
    counts, edges = np.histogram(values, bins=bins, range=(xmin, xmax), density=True)
    peak = max_density if max_density is not None else max(1e-9, float(np.max(counts)))
    x0, y0, x1, y1 = box
    h_span = (y1 - y0) * 0.92
    for c, e0, e1 in zip(counts, edges[:-1], edges[1:]):
        if c <= 0:
            continue
        mid = 0.5 * (e0 + e1)
        bx0 = x0 + (x1 - x0) * ((e0 - xmin) / (xmax - xmin)) + 0.8
        bx1 = x0 + (x1 - x0) * ((e1 - xmin) / (xmax - xmin)) - 0.8
        if bx1 <= bx0:
            bx1 = bx0 + 1.0
        bh = min(1.0, c / peak) * h_span * reveal
        by0 = y1 - bh
        col = highlight_fill if (highlight_fn is not None and highlight_fill is not None and highlight_fn(mid)) else base_fill
        d.rectangle((*m(bx0, by0), *m(bx1, y1)), fill=col)


def draw_bootstrap_loop_hi(d, cx, cy, r_outer, m, s, alpha=255, loop_phase=0.0, show_resamples=False):
    """Minimalist geometric emblem: 1 original sample urn self-generating B bootstrap copies."""
    # Central original sample cluster (blue dots in a circle)
    r_urn = r_outer * 0.44
    d.ellipse(
        (*m(cx - r_urn, cy - r_urn), *m(cx + r_urn, cy + r_urn)),
        fill=(*BLUE, int(alpha * 0.10)),
        outline=(*BLUE, int(alpha * 0.85)),
        width=max(2, int(2.4 * s)),
    )
    # 7 fixed sample dots inside original sample circle
    dot_offsets = [
        (-0.42, -0.22), (0.05, -0.45), (0.44, -0.15),
        (-0.35, 0.30), (0.12, 0.08), (0.40, 0.32), (-0.02, 0.48),
    ]
    for idx, (ox, oy) in enumerate(dot_offsets):
        px, py = cx + ox * r_urn * 1.15, cy + oy * r_urn * 1.15
        dr = 5.4
        col = GOLD if (show_resamples and idx in (0, 2, 4)) else BLUE
        d.ellipse((*m(px - dr, py - dr), *m(px + dr, py + dr)), fill=(*col, int(alpha * 0.94)))

    # Circular self-lifting bootstrap arrows around the urn
    if show_resamples:
        n_arcs = 3
        for k in range(n_arcs):
            a_start = k * (2 * math.pi / n_arcs) + loop_phase * 0.35 - 0.5
            a_end = a_start + 1.32
            arc_pts = [
                m(cx + r_outer * 0.86 * math.cos(th), cy + r_outer * 0.86 * math.sin(th))
                for th in np.linspace(a_start, a_end, 28)
            ]
            col_arc = (GOLD, MINT, VIOLET)[k]
            d.line(arc_pts, fill=(*col_arc, int(alpha * 0.86)), width=max(2, int(2.6 * s)))
            # Arrowhead at end of arc
            p_prev = arc_pts[-2]
            p_tip = arc_pts[-1]
            ang = math.atan2(p_tip[1] - p_prev[1], p_tip[0] - p_prev[0])
            hl = 10.5 * s
            w1 = (p_tip[0] - hl * math.cos(ang - 0.48), p_tip[1] - hl * math.sin(ang - 0.48))
            w2 = (p_tip[0] - hl * math.cos(ang + 0.48), p_tip[1] - hl * math.sin(ang + 0.48))
            d.polygon([p_tip, w1, w2], fill=(*col_arc, int(alpha * 0.92)))


def draw_phylo_emblem_hi(d, cx, cy, w, h, m, s, alpha=255):
    """Minimalist phylogenetic tree emblem matching the oval archival portrait silhouette."""
    rx, ry = w * 0.45, h * 0.45
    d.ellipse(
        (*m(cx - rx, cy - ry), *m(cx + rx, cy + ry)),
        fill=(*MINT, int(alpha * 0.06)),
        outline=(*MINT, int(alpha * 0.80)),
        width=max(2, int(2.0 * s)),
    )
    # Clean cladogram inside oval
    x_root = cx - rx * 0.58
    x_mid = cx - rx * 0.14
    x_tip1 = cx + rx * 0.24
    x_end = cx + rx * 0.56
    ys = [cy - ry * 0.46, cy - ry * 0.18, cy + ry * 0.14, cy + ry * 0.46]
    lw = max(2, int(2.4 * s))

    # Root to (A,B,C) and D
    y_top3 = 0.5 * (ys[0] + ys[2])
    y_ab = 0.5 * (ys[0] + ys[1])
    y_root = 0.5 * (y_top3 + ys[3])
    # Stem
    d.line((*m(x_root - 10, y_root), *m(x_root, y_root)), fill=(*MUTED, alpha), width=lw)
    d.line((*m(x_root, y_top3), *m(x_root, ys[3])), fill=(*MINT, alpha), width=lw)
    d.line((*m(x_root, ys[3]), *m(x_end, ys[3])), fill=(*BLUE, alpha), width=lw)
    # Top 3 clade
    d.line((*m(x_root, y_top3), *m(x_mid, y_top3)), fill=(*MINT, alpha), width=lw)
    d.line((*m(x_mid, y_ab), *m(x_mid, ys[2])), fill=(*MINT, alpha), width=lw)
    d.line((*m(x_mid, ys[2]), *m(x_end, ys[2])), fill=(*MINT, alpha), width=lw)
    # AB clade
    d.line((*m(x_mid, y_ab), *m(x_tip1, y_ab)), fill=(*GOLD, alpha), width=lw)
    d.line((*m(x_tip1, ys[0]), *m(x_tip1, ys[1])), fill=(*GOLD, alpha), width=lw)
    d.line((*m(x_tip1, ys[0]), *m(x_end, ys[0])), fill=(*GOLD, alpha), width=lw)
    d.line((*m(x_tip1, ys[1]), *m(x_end, ys[1])), fill=(*GOLD, alpha), width=lw)

    # Support nodes
    for nx, ny, col in ((x_tip1, y_ab, GOLD), (x_mid, y_top3, MINT), (x_root, y_root, BLUE)):
        d.ellipse((*m(nx - 4.5, ny - 4.5), *m(nx + 4.5, ny + 4.5)), fill=(*col, alpha))


@lru_cache(maxsize=8)
def load_archival_portrait(key, width=172, height=202):
    """Load, cleanly crop around face, harmonize into archival warm-silver duotone, and vignette-blend."""
    paths = {
        "fisher": HERE.parent / "S1E05_anova_f_distribution" / "assets" / "fisher.jpg",
        "efron": HERE / "assets" / "efron.jpg",
    }
    img = Image.open(paths[key]).convert("RGB")
    w, h = img.size
    if key == "fisher":
        img = img.crop((int(w * 0.06), int(h * 0.02), int(w * 0.94), int(h * 0.78)))
        centering = (0.50, 0.36)
    elif key == "efron":
        img = img.crop((int(w * 0.06), int(h * 0.02), int(w * 0.94), int(h * 0.86)))
        centering = (0.50, 0.38)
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
        ("bootstrap_paradox", 0),
        ("fisher_darwin_perm", 0),
        ("plug_in_ecdf", 0),
        ("magic_368_proof", 0),
        ("bagging_rf_oob", 0),
        ("llm_eval_resampling", 0),
        ("felsenstein_phylo", 0),
        ("takeaway", 1),
    }
    think = {
        ("bootstrap_paradox", 2),
        ("fisher_darwin_perm", 1),
        ("plug_in_ecdf", 1),
        ("magic_368_proof", 1),
        ("magic_368_proof", 2),
        ("percentile_ci", 3),
        ("compare_and_limits", 3),
        ("biomarker_roc_auc", 3),
    }
    eureka = {
        ("bootstrap_paradox", 1),
        ("fisher_darwin_perm", 2),
        ("plug_in_ecdf", 3),
        ("magic_368_proof", 3),
        ("percentile_ci", 2),
        ("compare_and_limits", 1),
        ("bagging_rf_oob", 2),
        ("bagging_rf_oob", 3),
        ("llm_eval_resampling", 2),
        ("biomarker_roc_auc", 2),
        ("felsenstein_phylo", 2),
        ("felsenstein_phylo", 3),
    }
    skeptical = {
        ("compare_and_limits", 2),
        ("llm_eval_resampling", 1),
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

    if scene in ("bootstrap_paradox", "fisher_darwin_perm"):
        eyes = (340, 340) if step <= 1 else (840, 340)
    elif scene in ("plug_in_ecdf", "magic_368_proof", "percentile_ci"):
        eyes = (540, 340)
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
    label(draw, (204, 46), "S3E05", 18, BLUE, "math_bold")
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
