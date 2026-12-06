"""Render a narrated S1E03 excerpt with CineKit."""

import argparse
import json
import math
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import cinekit as ck

from .preview_audio import WORK

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1280, 720
INK = (4, 7, 13)
WHITE = (244, 247, 252)
MUTED = (158, 174, 197)
FAINT = (62, 78, 102)
BLUE = (123, 200, 255)
GOLD = (255, 199, 109)
CORAL = (247, 133, 128)

SCENE_TITLES = {
    "score": "AI 榜单",
    "coins": "重复抽样",
    "variance": "均值的方差",
    "zoom": "标准化",
    "function": "特征函数",
    "result": "回到榜单",
}


def label(draw, xy, text, size, fill=WHITE, role="sans", anchor="lt"):
    draw.text(xy, text, font=ck.get_font(role, size), fill=fill, anchor=anchor)


def formula(draw, xy, expression, size, fill=WHITE):
    return ck.draw_math_expr(
        draw, xy, expression, size=size, fill=(*fill, 255), anchor="lm",
        color_map={"σ": CORAL, "n": BLUE, "μ": GOLD},
    )


def color(base, intensity):
    return tuple(round(a + (b - a) * intensity) for a, b in zip(INK, base))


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
    pixels = np.asarray(INK) + field[:, :, None] * np.asarray((2, 4, 9))
    return Image.fromarray(pixels.astype("uint8")).convert("RGBA")


def heading(draw, text):
    label(draw, (84, 120), text, 48, role="serif_heavy")


def progress(elapsed, span=0.55):
    return ck.smoothstep(0, span, elapsed)


def draw_score(draw, step, elapsed):
    heading(draw, "领先 0.6 个百分点，够了吗？")
    label(draw, (88, 193), "同一批题   /   1,000 道", 24, MUTED)
    label(draw, (1170, 194), "示意数据", 20, MUTED, anchor="rt")
    draw.line((145, 440, 1123, 440), fill=FAINT, width=2)
    draw.line((638, 274, 638, 440), fill=FAINT, width=1)
    label(draw, (397, 310), "模型 A", 25, MUTED, anchor="mm")
    label(draw, (397, 381), "80.0%", 86, BLUE, "math_bold", "mm")
    if step >= 1:
        alpha = progress(elapsed, 0.62) if step == 1 else 1.0
        label(draw, (887, 310), "模型 B", 25, color(MUTED, alpha), anchor="mm")
        label(draw, (887, 381 - 15 * (1 - alpha)), "80.6%", 86,
              color(GOLD, alpha), "math_bold", "mm")
    if step == 2:
        alpha = progress(elapsed)
        label(draw, (640, 517), "+0.6 个百分点", 40, color(GOLD, alpha),
              "sans_bold", "mm")


@lru_cache(maxsize=3)
def coin_samples(n):
    return np.random.default_rng(521 + n).binomial(n, 0.5, size=12000) / n


@lru_cache(maxsize=8)
def coin_histogram(n, standardized):
    ratios = coin_samples(n)
    if standardized:
        xs = (ratios - 0.5) / (0.5 / math.sqrt(n))
        if n == 10:
            dz = 1.0 / math.sqrt(2.5)
            edges = (np.arange(-0.5, 11.5) - 5.0) * dz
        elif n == 100:
            edges = np.arange(-4.1, 4.2, 0.2)
        else:
            k_edges = np.arange(500 - 62, 500 + 68, 5) - 0.5
            edges = (k_edges - 500.0) / math.sqrt(250.0)
        return np.histogram(xs, bins=edges, density=True)
    return np.histogram(ratios, bins=np.arange(-0.01, 1.02, 0.02), density=True)


def draw_axis(draw, box, ticks):
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y1), fill=FAINT, width=2)
    for ratio, legend in ticks:
        x = x0 + (x1 - x0) * ratio
        draw.line((x, y1, x, y1 + 7), fill=FAINT, width=2)
        label(draw, (x, y1 + 30), legend, 18, MUTED, anchor="ms")


def draw_histogram(draw, box, bars, top, reveal=1.0, center_line=True):
    x0, y0, x1, y1 = box
    width = (x1 - x0) / len(bars)
    middle = (x0 + x1) / 2
    if center_line:
        draw.line((middle, y0, middle, y1), fill=(97, 78, 58), width=1)
    for i, density in enumerate(bars):
        h = (y1 - y0) * min(1, density / top) * reveal
        if h >= 1:
            left = round(x0 + i * width + 1)
            right = round(x0 + (i + 1) * width - 2)
            draw.rectangle((left, round(y1 - h), right, y1 - 1), fill=(67, 142, 203))
            draw.line((left, round(y1 - h), right, round(y1 - h)), fill=BLUE)


def draw_histogram_edges(draw, box, bars, edges, low, high, top, reveal=1.0, center_line=True):
    x0, y0, x1, y1 = box
    if center_line and low < 0 < high:
        zero_x = x0 + (0.0 - low) / (high - low) * (x1 - x0)
        draw.line((zero_x, y0, zero_x, y1), fill=(97, 78, 58), width=1)
    span = high - low
    for i, density in enumerate(bars):
        e0, e1 = float(edges[i]), float(edges[i + 1])
        if e1 <= low or e0 >= high:
            continue
        c0, c1 = max(low, e0), min(high, e1)
        h = (y1 - y0) * min(1.0, density / top) * reveal
        if h >= 1:
            left = round(x0 + (c0 - low) / span * (x1 - x0) + 1)
            right = round(x0 + (c1 - low) / span * (x1 - x0) - 1)
            if right > left:
                draw.rectangle((left, round(y1 - h), right, y1 - 1), fill=(67, 142, 203))
                draw.line((left, round(y1 - h), right, round(y1 - h)), fill=BLUE)


def draw_coins(draw, step, elapsed):
    heading(draw, "每轮只记一个正面比例")
    n = (10, 100, 1000)[step]
    label(draw, (88, 191), "12,000 轮模拟", 22, MUTED)
    label(draw, (1077, 216), "每轮抛", 22, MUTED, anchor="mt")
    label(draw, (1077, 260), f"{n:,}", 66, BLUE, "math_bold", "mt")
    label(draw, (1077, 343), "次公平硬币", 21, MUTED, anchor="mt")
    box = (112, 244, 914, 517)
    bars, _ = coin_histogram(n, False)
    blend = progress(elapsed, 1.0)
    if step:
        prior, _ = coin_histogram((10, 100)[step - 1], False)
        bars = (1.0 - blend) * prior + blend * bars
    draw_histogram(draw, box, bars, 27, blend if step == 0 else 1)
    draw_axis(draw, box, ((0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")))
    if step == 0:
        for idx in range(10):
            opacity = progress(elapsed - idx * 0.13)
            x, y = (1009 + (idx % 5) * 34, 406 + (idx // 5) * 36)
            fill = GOLD if idx < 6 else BLUE
            draw.ellipse((x - 12, y - 12, x + 12, y + 12),
                         outline=color(fill, opacity), width=2)
            if idx < 6:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color(fill, opacity))
        label(draw, (1077, 476), "单轮示例：6/10", 19, MUTED, anchor="mt")


def draw_variance(draw, step, elapsed):
    heading(draw, "均值的波动为什么会变窄？")
    label(draw, (88, 191), "每次误差 = 单次观测减去总体均值", 22, MUTED)
    left, top, size = 155, 270, 59
    for row in range(4):
        formula(draw, (left - 47, top + row * size + size / 2), rf"\varepsilon_{{{row + 1}}}", 20, MUTED)
        formula(draw, (left + row * size + 17, top - 21), rf"\varepsilon_{{{row + 1}}}", 20, MUTED)
        for col in range(4):
            x, y = left + col * size, top + row * size
            diagonal = row == col
            visible = step >= 2
            accent = CORAL if diagonal else BLUE
            intensity = 1.0
            zeroed = step > 4 or (step == 4 and elapsed >= (row + col) * 0.10)
            if zeroed and not diagonal:
                intensity = 0.24
            if not visible:
                intensity = 0.16
            elif step == 2:
                intensity *= progress(elapsed - (row + col) * 0.08)
            fill = color(accent, 0.17 * intensity)
            draw.rectangle((x, y, x + size - 5, y + size - 5),
                           fill=fill, outline=color(accent, 0.53 * intensity), width=1)
            if visible:
                expr = rf"\varepsilon_{{{row + 1}}}^2" if diagonal else rf"\varepsilon_{{{row + 1}}}\varepsilon_{{{col + 1}}}"
                if zeroed:
                    expr = r"\sigma^2" if diagonal else "0"
                ck.draw_math_expr(draw, (x + 27, y + 29), expr,
                                  size=19, fill=color(accent, intensity))
    label(draw, (155, 524), "取期望后的 4×4 示意" if step >= 4 else "平方展开的 4×4 示意",
          20, MUTED)
    draw.line((476, 225, 476, 557), fill=FAINT)
    formula(draw, (534, 262), r"\bar X_n-\mu=\frac{1}{n}(\varepsilon_1+\cdots+\varepsilon_n)", 33)
    if step >= 1:
        formula(draw, (534, 338),
                r"\mathbb E[(\bar X_n-\mu)^2]=\frac{1}{n^2}\mathbb E[(\varepsilon_1+\cdots+\varepsilon_n)^2]", 31)
    if step in (3, 4):
        formula(draw, (534, 436),
                r"\mathbb E[\varepsilon_j\varepsilon_k]=\mathbb E[\varepsilon_j]\mathbb E[\varepsilon_k]=0", 35,
                color(BLUE, progress(elapsed) if step == 3 else 1))
        label(draw, (536, 473), "j 和 k 不同，观测相互独立", 20, MUTED)
    if step >= 5:
        formula(draw, (534, 426),
                r"Var(\bar X_n)=\frac{n\sigma^2}{n^2}=\frac{\sigma^2}{n}", 48)
        if step == 5:
            label(draw, (536, 487), "只剩下 n 个对角项", 20, MUTED)
    if step >= 6:
        formula(draw, (534, 540), r"\sqrt{Var(\bar X_n)}=\frac{\sigma}{\sqrt{n}}", 49,
                color(WHITE, progress(elapsed)))


def draw_zoom(draw, step, elapsed):
    heading(draw, "用波动本身当刻度")
    formula(draw, (88, 232), r"Z_n=\frac{\bar X_n-\mu}{\sigma/\sqrt{n}}", 34)
    if step < 2:
        box = (110, 326, 1050, 536)
        cx, half = 580.0, 470.0
        standard = progress(elapsed, 2.1) if step == 1 else 0.0
        bars, edges = coin_histogram(100, True)
        unit_width = ck.lerp(47.0, 117.5, standard)
        z_half = half / unit_width
        draw_histogram_edges(draw, box, bars, edges, -z_half, z_half, ck.lerp(0.46, 0.50, standard))
        ticks = ((0.1, "10%"), (0.3, "30%"), (0.5, "50%"), (0.7, "70%"), (0.9, "90%"))
        point_x = cx + unit_width
        if standard > 0.5:
            ticks = ((0, "−4"), (0.25, "−2"), (0.5, "0"), (0.75, "2"), (1, "4"))
        draw_axis(draw, box, ticks)
        draw.line((point_x, 306, point_x, 536), fill=color(GOLD, 0.72), width=2)
        draw.ellipse((point_x - 6, 530, point_x + 6, 542), fill=GOLD)
        label(draw, (point_x, 298), "Z = 1" if standard > 0.5 else "55%",
              22, GOLD, "math_bold", anchor="mb")
        label(draw, (1050, 232), "每轮 100 次", 25, BLUE, anchor="rm")
        return
    for idx, n in enumerate((10, 100, 1000)):
        x = 84 + idx * 336
        box = (x, 344, x + 272, 524)
        bars, edges = coin_histogram(n, True)
        draw_histogram_edges(draw, box, bars, edges, -4.0, 4.0, 0.48, progress(elapsed - 0.15 * idx))
        draw_axis(draw, box, ((0, "−4"), (0.5, "0"), (1, "4")))
        label(draw, (x + 136, 312), f"n = {n:,}", 25, BLUE, "math", "mm")
        points = []
        for i in range(120):
            frac = i / 119
            z = -4 + 8 * frac
            density = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            points.append((x + 272 * frac, 524 - 180 * density / 0.48))
        curve_a = progress(elapsed - 1.1)
        if curve_a > 0.01:
            aa_overlay(
                draw, (x - 4, 336, x + 276, 530),
                lambda d, m, s, pts=points, ca=curve_a: d.line(
                    [m(px, py) for px, py in pts], fill=(*GOLD, round(255 * ca)), width=3 * s, joint="curve"
                ),
            )


def arrow(draw, start, stop, fill):
    draw.line((*start, *stop), fill=fill, width=3)
    angle = math.atan2(stop[1] - start[1], stop[0] - start[0])
    wings = [
        (stop[0] - 13 * math.cos(angle + offset), stop[1] - 13 * math.sin(angle + offset))
        for offset in (-0.44, 0.44)
    ]
    draw.polygon([stop, *wings], fill=fill)


def draw_function(draw, step, elapsed):
    heading(draw, "钟形从哪里来？")
    center, radius = (327, 383), 131
    x, y = center
    angle = 0.90 * (progress(elapsed, 1.7) if step == 1 else 1.0)
    draw.line((147, y, 512, y), fill=FAINT, width=1)
    draw.line((x, 216, x, 550), fill=FAINT, width=1)

    def _paint_circle(d, m, s):
        x0, y0 = m(x - radius, y - radius)
        x1, y1 = m(x + radius, y + radius)
        d.ellipse((x0, y0, x1, y1), outline=(*FAINT, 255), width=2 * s)
        if step >= 1:
            px = x + radius * math.cos(angle)
            dy = radius * math.sin(angle)
            d.line((*m(px, y - dy), *m(px, y + dy)), fill=(*FAINT, 255), width=1 * s)
            for stop, tone in (((px, y - dy), BLUE), ((px, y + dy), CORAL), ((px, y), GOLD)):
                p0, p1 = m(*center), m(*stop)
                d.line((*p0, *p1), fill=(*tone, 255), width=3 * s)
                ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                wings = [
                    (p1[0] - 13 * s * math.cos(ang + off), p1[1] - 13 * s * math.sin(ang + off))
                    for off in (-0.44, 0.44)
                ]
                d.polygon([p1, *wings], fill=(*tone, 255))

    aa_overlay(draw, (x - radius - 16, y - radius - 16, x + radius + 16, y + radius + 16), _paint_circle)
    label(draw, (512, y - 8), "实轴", 17, MUTED, anchor="rb")
    label(draw, (x + 11, 217), "虚轴", 17, MUTED)
    label(draw, (x, 557), "公平硬币 · 两种结果等可能", 20, MUTED, anchor="mt")
    if step >= 1:
        px = x + radius * math.cos(angle)
        if px - x > 28:
            label(draw, (x + (px - x) * 0.64, y + 10), "cos t", 20, GOLD, "math", anchor="mt")
    formula(draw, (560, 270), r"Y=\pm{1},\quad \phi_Y(t)=\mathbb E[e^{itY}]", 37)
    if step >= 1:
        formula(draw, (560, 340), r"\phi_Y(t)=\frac{e^{it}+e^{-it}}{2}=\cos t", 37)
    if step >= 2:
        formula(draw, (560, 416), r"\phi_{Z_n}(t)=[\cos(t/\sqrt{n})]^n", 39)
    if step >= 3:
        formula(draw, (560, 484), r"\cos(t/\sqrt{n})=1-\frac{t^2}{2n}+o(1/n)", 34)
    if step == 4:
        formula(draw, (560, 555),
                r"n\log(\cos(t/\sqrt{n}))\to-\frac{t^2}{2}\quad\Rightarrow\quad e^{-t^2/2}", 34, GOLD)


def draw_result(draw, step, elapsed):
    heading(draw, "给 0.6 个百分点画上区间")
    label(draw, (88, 191), "同一批题 · B 减 A · 示意数据", 22, MUTED)
    label(draw, (300, 289), "只 B 对", 23, MUTED, anchor="mt")
    label(draw, (300, 331), "56", 45, BLUE, "math_bold", "mt")
    label(draw, (640, 289), "只 A 对", 23, MUTED, anchor="mt")
    label(draw, (640, 331), "50", 45, CORAL, "math_bold", "mt")
    label(draw, (981, 289), "净分差", 23, MUTED, anchor="mt")
    label(draw, (981, 331), "+0.6", 45, GOLD, "math_bold", "mt")
    x0, x1, y = 163, 1117, 506
    center = (x0 + x1) / 2
    def position(value):
        return center + value * (x1 - x0) / 8
    draw_axis(draw, (x0, 400, x1, y),
              ((0, "−4"), (0.25, "−2"), (0.5, "0"), (0.75, "2"), (1, "4")))
    draw.line((center, 419, center, 509), fill=FAINT if step < 2 else CORAL, width=2)
    if step >= 1:
        alpha = progress(elapsed, 1.4) if step == 1 else 1.0
        left = position(ck.lerp(0.6, -1.42, alpha))
        right = position(ck.lerp(0.6, 2.62, alpha))
        draw.line((left, 470, right, 470), fill=BLUE, width=4)
        for point in (left, right):
            draw.line((point, 458, point, 482), fill=BLUE, width=3)
        label(draw, (left, 437), "−1.42", 23, color(BLUE, alpha), "math", "mm")
        label(draw, (right, 437), "+2.62", 23, color(BLUE, alpha), "math", "mm")
    x = position(0.6)
    draw.ellipse((x - 7, 463, x + 7, 477), fill=GOLD)
    label(draw, (1098, 555), "百分点", 18, MUTED, anchor="rt")


DRAW_SCENE = {
    "score": draw_score,
    "coins": draw_coins,
    "variance": draw_variance,
    "zoom": draw_zoom,
    "function": draw_function,
    "result": draw_result,
}


def _mascot_mood_and_gaze(scene, step):
    curious = {("history", 2), ("history", 3), ("score", 1), ("score", 2), ("coins", 4), ("slutsky", 0)}
    think = {("taylor", 4), ("taylor", 5), ("limit", 1), ("limit", 2), ("limit", 3), ("gaussian", 3), ("gaussian", 4)}
    eureka = {("history", 7), ("variance", 6), ("zoom", 4), ("limit", 4), ("gaussian", 6), ("gaussian", 8), ("slutsky", 5)}
    skeptical = {("interval", 4), ("clinic", 4)}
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

    if scene == "history":
        eyes = (860, 360) if step <= 2 else (400, 380)
    elif scene in ("variance", "pairing"):
        eyes = (790, 400)
    elif scene == "outro":
        eyes = (640, 300)
    else:
        eyes = (620, 380)
    return mood, eyes


def render_scene_frame(t, context, scene_titles, scene_drawers, background=None):
    segments = context["segments"]
    cue = segments[max(0, bisect_right(context["starts"], t) - 1)]
    step, scene = cue["step"], cue["scene"]
    elapsed = max(0.0, t - cue["start"])
    image = stage().copy() if background is None else background(scene, step, elapsed)
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    label(draw, (84, 47), "钟形之外", 22, WHITE, "serif_heavy")
    label(draw, (204, 48), "S1E03", 18, BLUE, "math_bold")
    label(draw, (1196, 49), scene_titles[scene], 19, MUTED, anchor="rt")
    draw.line((84, 85, 1196, 85), fill=FAINT)
    draw.line((84, 85, 84 + 1112 * t / context["duration"], 85), fill=BLUE, width=2)
    scene_drawers[scene](draw, step, elapsed)
    mood, eyes = _mascot_mood_and_gaze(scene, step)
    image = ck.draw_sigma_creature(
        image, (1184, 622), scale=0.55, t=t,
        mood=mood, look_at=eyes, talk_level=ck.speech_level_at(t, segments), facing="left",
    )
    if cue["start"] <= t <= cue["end"]:
        draw = ImageDraw.Draw(image)
        draw.line((84, 633, 1196, 633), fill=(31, 43, 62))
        label(draw, (WIDTH / 2, 662), cue["subtitle"], 27, WHITE, anchor="mm")
    first_light = progress(t, 0.38)
    last_light = progress(context["duration"] - t, 0.55)
    if first_light * last_light < 1:
        image = Image.blend(Image.new("RGBA", image.size, INK), image, first_light * last_light)
    return image


def render_frame(t, context):
    return render_scene_frame(t, context, SCENE_TITLES, DRAW_SCENE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((WORK / "audio_manifest.json").read_text(encoding="utf-8"))
    duration = manifest["total_duration"]
    segments = manifest["segments"]
    context = {"segments": segments, "starts": [s["start"] for s in segments], "duration": duration}
    if args.stills:
        by_id = {s["id"]: s for s in segments}
        sample_ids = ("score_2", "coins_2", "variance_3", "variance_6", "zoom_2", "function_4", "result_2")
        beats = [(cue_id, by_id[cue_id]["start"] + 1.8) for cue_id in sample_ids]
        print(ck.render_previews(render_frame, beats, WORK / "stills", context=context))
        return
    print(ck.render_video(
        f"{HERE.name}.render_preview:render_frame", duration,
        HERE / "S1E03_中心极限定理_有声试片.mp4",
        work_dir=WORK / "video", audio_path=WORK / "soundtrack.m4a", audio_codec="mp3",
        context=context, width=WIDTH, height=HEIGHT, fps=24, crf=18,
        preset="veryfast", workers=6, resume=False, search_dirs=[HERE.parent],
    ))


if __name__ == "__main__":
    main()
