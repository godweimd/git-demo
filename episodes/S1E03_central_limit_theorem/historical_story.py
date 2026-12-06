"""Portraits, black-urn recall and binomial-to-normal transition for S1E03."""

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

import cinekit as ck

from .render_preview import (
    BLUE, FAINT, GOLD, MUTED, WHITE, HEIGHT, WIDTH, aa_overlay, color, draw_axis, formula, label, progress,
)

HERE = Path(__file__).resolve().parent
BERNOULLI = HERE.parent / "S1E01_law_of_large_numbers" / "assets" / "bernoulli.jpg"
# Joseph Highmore, 1736, Royal Society, RS.9548. Commons PD-Art reproduction.
MOIVRE = HERE / "assets" / "de_moivre_highmore.jpg"


def _smoothstep_arr(a, b, v):
    t = np.clip((v - a) / max(1e-6, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=1)
def _moivre_isolated_path():
    """Melt Highmore's bright olive oval canvas & bottom-right signature into pure pitch black."""
    out = HERE / "work" / "historical_cut" / "moivre_isolated.png"
    if out.is_file() and out.stat().st_size > 4096:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    src = Image.open(MOIVRE).convert("RGB")
    arr = np.asarray(src, dtype=np.float32)
    h, w, _ = arr.shape
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    # Teardrop bust silhouette: tighter around wig/head, wider across coat/shoulders
    rx = 0.25 + 0.13 * _smoothstep_arr(0.28, 0.72, ys)
    u = (xs - 0.46) / rx
    v = (ys - 0.54) / 0.42
    r = np.sqrt(u * u + v * v)
    spatial_mask = 1.0 - _smoothstep_arr(0.68, 1.04, r)

    # Gently darken the flat olive-gray painting backdrop outside his face/cravat/coat
    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch
    warmth = r_ch - b_ch
    olive_like = (
        (1.0 - _smoothstep_arr(72.0, 128.0, lum))
        * (1.0 - _smoothstep_arr(22.0, 42.0, np.abs(warmth - 22.0)))
        * _smoothstep_arr(38.0, 62.0, lum)
    )
    # Protect face & white cravat center completely
    face_r = np.sqrt(((xs - 0.49) / 0.16) ** 2 + ((ys - 0.35) / 0.19) ** 2)
    coat_r = np.sqrt(((xs - 0.47) / 0.26) ** 2 + ((ys - 0.72) / 0.24) ** 2)
    subject_protect = np.maximum(
        1.0 - _smoothstep_arr(0.65, 1.05, face_r),
        1.0 - _smoothstep_arr(0.65, 1.05, coat_r),
    )
    bg_darken = 1.0 - 0.88 * olive_like * (1.0 - subject_protect)

    # Extra clean erase of bottom-right painting signature & outer oval bezel
    sig_fade = 1.0 - _smoothstep_arr(0.70, 0.86, xs) * _smoothstep_arr(0.56, 0.76, ys)
    top_fade = _smoothstep_arr(0.08, 0.20, ys)

    final_mask = np.clip(spatial_mask * bg_darken * sig_fade * top_fade, 0.0, 1.0)
    cleaned = np.clip(arr * final_mask[:, :, None], 0.0, 255.0).astype(np.uint8)
    tmp = out.with_name(f"moivre_isolated.{os.getpid()}.tmp.png")
    Image.fromarray(cleaned, mode="RGB").save(tmp)
    os.replace(tmp, out)
    return out


def _apply_stage_matte(img, side):
    """Ensure portraits sit strictly above the subtitle divider (y=633) and leave pure black under headers."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    # Pure black below y=622 (11px above subtitle divider line at y=633)
    bot_mask = 1.0 - _smoothstep_arr(535.0, 622.0, ys)
    # Pure black behind top header & portrait name/years
    top_mask = _smoothstep_arr(158.0, 224.0, ys) if side == "right" else _smoothstep_arr(168.0, 222.0, ys)
    mask = bot_mask * top_mask
    if side == "right":
        # Feather far right edge & lower-right Little Sigma corner to pure black
        right_mask = 1.0 - _smoothstep_arr(1155.0, 1268.0, xs)
        sigma_d = np.sqrt(((xs - 1184.0) / 108.0) ** 2 + ((ys - 605.0) / 98.0) ** 2)
        sigma_mask = _smoothstep_arr(0.75, 1.25, sigma_d)
        mask = mask * right_mask * sigma_mask
    arr[:, :, :3] *= mask[:, :, None]
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGBA")


@lru_cache(maxsize=48)
def portrait(name, camera_step):
    frame = ck.make_pitch_black_bg((WIDTH, HEIGHT))
    camera = camera_step / 24
    if name == "bernoulli":
        base = ck.draw_feathered_portrait_half(
            frame, BERNOULLI, side="left", progress=camera, width_frac=0.54,
            feather_frac=0.40, crop_bottom=0.118, headroom_pad=0.25,
            warm_sepia=0.08, zoom_start=1.00, zoom_end=1.045,
            pan_start=(0.50, 0.43), pan_end=(0.50, 0.40),
        )
        return _apply_stage_matte(base, "left")
    base = ck.draw_feathered_portrait_half(
        frame, _moivre_isolated_path(), side="right", progress=camera, width_frac=0.50,
        feather_frac=0.44, headroom_pad=0.16, warm_sepia=0.08,
        zoom_start=1.00, zoom_end=1.05,
        pan_start=(0.48, 0.41), pan_end=(0.48, 0.38),
    )
    return _apply_stage_matte(base, "right")


@lru_cache(maxsize=1)
def urn_particles():
    rng = np.random.default_rng(1713)
    return rng.uniform(-0.70, 0.70, (64, 3)), rng.uniform(0.45, 1.0, (64, 3))


def historical_background(step, elapsed):
    if step <= 2:
        move = min(1, (step + min(elapsed / 8.5, 1)) / 2.8)
        image = portrait("bernoulli", round(24 * move)).copy()
        if step < 2:
            phase = step + elapsed * 0.23
            xyz, speeds = urn_particles()
            points = xyz + 0.09 * np.sin(phase * speeds)
            particles = [(float(x), float(y), float(z), GOLD if i % 3 == 0 else WHITE)
                         for i, (x, y, z) in enumerate(points)]
            ck.draw_wireframe_cube_3d(
                image, (880, 355), scale=110, yaw=0.44 + phase * 0.8, pitch=0.26,
                particles=particles, particle_radius=4.6, alpha=progress(elapsed) if step == 0 else 1,
            )
        return image
    move = min(1, ((step - 3) * 0.13 + min(elapsed / 10, 1) * 0.13))
    image = portrait("moivre", round(24 * move)).copy()
    if step >= 7:
        image = Image.blend(image, ck.make_pitch_black_bg((WIDTH, HEIGHT)), 0.17)
    return image


def binomial_closeup(draw, curve_amount):
    n = 100
    x0, x1, y0, y1 = 100, 665, 285, 503
    left, right = 34.5, 65.5

    def x(count):
        return x0 + (count - left) / (right - left) * (x1 - x0)

    def y(density):
        return y1 - (y1 - y0) * density / 0.082

    def normal(count):
        return math.exp(-((count - 50) / 5)**2 / 2) / (5 * math.sqrt(2 * math.pi))

    if curve_amount > 0:
        path = [(x(k), y(normal(k))) for k in np.linspace(44.5, 55.5, 65)]
        draw.polygon([(x(44.5), y1), *path, (x(55.5), y1)], fill=(46, 34, 19))
    for k in range(35, 66):
        probability = math.comb(n, k) / 2**n
        fill = (105, 84, 53) if 45 <= k <= 55 else (39, 79, 112)
        if k == 50:
            fill = GOLD
        draw.rectangle((x(k - 0.43), y(probability), x(k + 0.43), y1), fill=fill)
    if curve_amount > 0:
        path = [(x(k), y(normal(k))) for k in np.linspace(left, left + (right - left) * curve_amount, 141)]
        aa_overlay(draw, (x0 - 6, y0 - 8, x1 + 6, y1 + 6),
                   lambda d, m, s: d.line([m(px, py) for px, py in path], fill=(*GOLD, 255), width=3 * s, joint="curve"))
    draw_axis(draw, (x0, y0, x1, y1),
              tuple(((k - left) / (right - left), str(k)) for k in (35, 40, 45, 50, 55, 60, 65)))


def draw_history(draw, step, elapsed):
    if step <= 2:
        label(draw, (83, 116), "雅各布·伯努利", 41, WHITE, "serif_heavy")
        label(draw, (86, 172), "JACOB BERNOULLI   /   1654–1705", 19, GOLD, "math")
        if step < 2:
            label(draw, (880, 148), "黑罐里的比例，能摸出来吗？", 33, WHITE, "serif_heavy", "mm")
            if step == 1:
                a = progress(elapsed, 0.5)
                label(draw, (880, 598), "1713   /   《猜度术》在身后出版", 23, color(GOLD, a), "sans", "mm")
        else:
            a = progress(elapsed, 0.5)
            label(draw, (884, 270), "如果只抛 100 次呢？", 45, color(WHITE, a), "serif_heavy", "mm")
            formula(draw, (707, 374), r"P(45\le K\le55)=\,?", 47, color(GOLD, a))
            label(draw, (744, 439), "K 表示正面出现的次数", 22, color(MUTED, a))
        return
    label(draw, (83, 114), "1733 · 伦敦", 51, GOLD, "serif_heavy")
    label(draw, (869, 102), "亚伯拉罕·棣莫弗", 37, WHITE, "serif_heavy")
    label(draw, (871, 152), "ABRAHAM DE MOIVRE   /   1667–1754", 18, GOLD, "math")
    label(draw, (993, 603), "肖像：Joseph Highmore，1736", 16, WHITE, "sans", "mm")
    if step == 3:
        a = progress(elapsed, 0.5)
        label(draw, (87, 282), "一长串概率，怎么加得更快？", 35, color(WHITE, a), "serif_heavy")
        label(draw, (90, 371), "从公平硬币开始", 24, color(MUTED, a))
        return
    if step == 4:
        label(draw, (88, 207), "十次抛掷 · 恰好五次正面", 23, MUTED)
        for i in range(10):
            x, y = 136 + 53 * i, 336
            a = progress(elapsed - i * 0.08, 0.35)
            tone = GOLD if i in (0, 2, 3, 5, 8) else BLUE
            draw.ellipse((x - 16, y - 16, x + 16, y + 16), outline=color(tone, a), width=2)
            if tone == GOLD:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color(tone, a))
        formula(draw, (95, 462), r"P(K=5)=\binom{10}{5}2^{-10}=252\cdot2^{-10}", 38, color(WHITE, progress(elapsed - 0.5, 0.55)))
        label(draw, (463, 377), "金色代表正面", 19, MUTED)
        return
    if step <= 7:
        if step == 5:
            label(draw, (87, 208), "一百次抛掷，要加十一项", 27, WHITE)
        elif step == 6:
            label(draw, (87, 208), "棣莫弗的目标：找一个便于计算的近似", 25, WHITE)
        else:
            label(draw, (87, 208), "先看中央一项，再用曲线包住整段", 25, WHITE)
        binomial_closeup(draw, progress(elapsed - 2.0, 2.8) if step == 7 else 0)
        if step < 7:
            formula(draw, (100, 570), r"P(45\le K\le55)=\sum_{k=45}^{55}\,\binom{100}{k}2^{-100}", 31)
        else:
            a = progress(elapsed - 2.2, 0.65)
            label(draw, (103, 570), "现代换算 · 精确 72.8747%，曲线面积约 72.8668%", 21, color(WHITE, a))
        return
    if step == 8:
        a1 = progress(elapsed, 0.45)
        a2 = progress(elapsed - 2.4, 0.55)
        label(draw, (91, 219), "1733", 47, color(GOLD, a1), "math_bold")
        label(draw, (245, 224), "七页小册，首先递给几位朋友", 27, color(WHITE, a1))
        draw.line((95, 306, 689, 306), fill=color(FAINT, a2))
        label(draw, (91, 350), "1738", 47, color(GOLD, a2), "math_bold")
        label(draw, (245, 356), "英文译本收入第二版", 27, color(WHITE, a2))
        label(draw, (96, 445), "The Doctrine of Chances", 39, color(WHITE, a2), "math")
        return
    a = progress(elapsed, 0.55)
    label(draw, (88, 290), "一串概率，变成钟形下的面积。", 34, color(WHITE, a), "serif_heavy")
    label(draw, (90, 376), "换到今天，一张模型榜单也能问同样的问题。", 22, color(MUTED, progress(elapsed - 1.6, 0.55)))
