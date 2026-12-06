"""
Cinematic canvas primitives:
- Vectorized breathing radial spotlight backgrounds + cached drifting precision grid
- Ambient depth-of-field bokeh particles
- Fast localized multi-stage optical Bloom (outer soft + tight mid + crisp core)
- Glassmorphism cards & luminous pill badges
"""
import math
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .easing import ColorRGB, ColorRGBA, clamp
from .fonts import get_font
from .palette import BG_DEEP, BG_MID

DEFAULT_W, DEFAULT_H = 1920, 1080


@lru_cache(maxsize=8)
def _bg_caches(width: int, height: int):
    qw, qh = max(16, width // 4), max(16, height // 4)
    qgx = np.linspace(0.0, 1.0, qw, dtype=np.float32)[None, :]
    qgy = np.linspace(0.0, 1.0, qh, dtype=np.float32)[:, None]
    qmix_v = np.clip(qgy * 0.85 + qgx * 0.15, 0.0, 1.0)

    dist = np.sqrt(((qgx - 0.5) * 1.15) ** 2 + ((qgy - 0.48) * 1.05) ** 2)
    qvig = np.clip(1.0 - 0.62 * (dist ** 1.85), 0.32, 1.0)

    rng = np.random.default_rng(1908)
    qgrain = rng.normal(0.0, 1.9, (qh, qw)).astype(np.float32)

    step = 64
    grid_base = Image.new("RGBA", (width + step, height), (0, 0, 0, 0))
    dg = ImageDraw.Draw(grid_base)
    for gx in range(0, width + step, step):
        dg.line([(gx, 0), (gx, height)], fill=(120, 150, 200, 11), width=1)
    for gy in range(0, height, step):
        dg.line([(0, gy), (width + step, gy)], fill=(120, 150, 200, 11), width=1)
    for gx in range(0, width + step, step * 2):
        for gy in range(step, height, step * 2):
            dg.line([(gx - 3, gy), (gx + 3, gy)], fill=(160, 190, 230, 24), width=1)
            dg.line([(gx, gy - 3), (gx, gy + 3)], fill=(160, 190, 230, 24), width=1)

    return qgx, qgy, qmix_v, qvig, qgrain, grid_base, step


@lru_cache(maxsize=8)
def _particle_field(width: int, height: int, count: int = 55, seed: int = 42):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0.0, width, count),
        rng.uniform(0.0, height, count),
        rng.uniform(1.5, 4.8, count),
        rng.uniform(-18.0, -5.0, count),
        rng.uniform(0.0, 2.0 * math.pi, count),
        rng.uniform(22.0, 85.0, count),
    )


def make_cinematic_bg(
    t: float,
    accent: ColorRGB,
    accent2: ColorRGB = (28, 52, 92),
    glow_pos: Tuple[float, float] = (0.36, 0.36),
    glow_strength: float = 0.25,
    show_grid: bool = True,
    bg_deep: ColorRGB = BG_DEEP,
    bg_mid: ColorRGB = BG_MID,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
) -> Image.Image:
    """Create a deep cinematic background with drifting dual radial glows, vignette, film grain, and fine grid."""
    w, h = size
    qgx, qgy, qmix_v, qvig, qgrain, grid_base, step = _bg_caches(w, h)

    r = bg_deep[0] + (bg_mid[0] - bg_deep[0]) * qmix_v
    g = bg_deep[1] + (bg_mid[1] - bg_deep[1]) * qmix_v
    b = bg_deep[2] + (bg_mid[2] - bg_deep[2]) * qmix_v

    cx1 = glow_pos[0] + 0.03 * math.sin(t * 0.45)
    cy1 = glow_pos[1] + 0.025 * math.cos(t * 0.35)
    d1 = ((qgx - cx1) * 1.45) ** 2 + ((qgy - cy1) * 1.15) ** 2
    halo1 = np.exp(-d1 * 3.8) * glow_strength

    cx2 = 1.0 - cx1 * 0.7 + 0.02 * math.cos(t * 0.30)
    cy2 = 0.78 + 0.02 * math.sin(t * 0.40)
    d2 = ((qgx - cx2) * 1.30) ** 2 + ((qgy - cy2) * 1.30) ** 2
    halo2 = np.exp(-d2 * 4.5) * (glow_strength * 0.55)

    r = np.clip((r + accent[0] * halo1 + accent2[0] * halo2) * qvig + qgrain, 0, 255).astype(np.uint8)
    g = np.clip((g + accent[1] * halo1 + accent2[1] * halo2) * qvig + qgrain, 0, 255).astype(np.uint8)
    b = np.clip((b + accent[2] * halo1 + accent2[2] * halo2) * qvig + qgrain, 0, 255).astype(np.uint8)

    arr_q = np.stack([r, g, b], axis=-1)
    img = Image.fromarray(arr_q, mode="RGB").resize((w, h), Image.Resampling.BILINEAR).convert("RGBA")

    if show_grid:
        drift = int((t * 4.0) % step)
        x_off = (step - drift) % step
        img.alpha_composite(grid_base, dest=(0, 0), source=(x_off, 0, x_off + w, h))

    return img


def draw_ambient_particles(
    img: Image.Image,
    t: float,
    color: ColorRGB,
    intensity: float = 0.8,
    count: int = 55,
    seed: int = 42,
) -> Image.Image:
    """Overlay drifting bokeh dust / micro-bubble particles."""
    w, h = img.size
    px0, py0, pr, pvy, pphase, palpha = _particle_field(w, h, count=count, seed=seed)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in range(count):
        px = (px0[i] + 18.0 * math.sin(t * 0.55 + pphase[i])) % w
        py = (py0[i] + pvy[i] * t) % h
        twinkle = 0.55 + 0.45 * math.sin(t * 1.4 + pphase[i] * 2.0)
        a = int(clamp(palpha[i] * twinkle * intensity, 0, 255))
        if a < 5:
            continue
        rad = pr[i]
        d.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(color[0], color[1], color[2], a))
    layer = layer.filter(ImageFilter.GaussianBlur(radius=1.2))
    img.alpha_composite(layer)
    return img


def composite_glow(
    base: Image.Image,
    glow_layer: Image.Image,
    blur_big: float = 12.0,
    blur_mid: float = 4.0,
) -> Image.Image:
    """Fast localized multi-stage optical bloom: blurs and composites only the non-empty bounding box."""
    bbox = glow_layer.getbbox()
    if bbox is None:
        return base
    w, h = base.size
    pad = int(max(blur_big * 2.5, 24))
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(w, bbox[2] + pad)
    y1 = min(h, bbox[3] + pad)
    cw, ch = x1 - x0, y1 - y0
    if cw < 4 or ch < 4:
        return base

    crop = glow_layer.crop((x0, y0, x1, y1))
    if blur_big > 0:
        sw, sh = max(2, cw // 4), max(2, ch // 4)
        big = (
            crop.resize((sw, sh), Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(radius=blur_big / 4.0))
            .resize((cw, ch), Image.Resampling.BILINEAR)
        )
        base.alpha_composite(big, dest=(x0, y0))
    if blur_mid > 0:
        mw, mh = max(2, cw // 2), max(2, ch // 2)
        mid = (
            crop.resize((mw, mh), Image.Resampling.BILINEAR)
            .filter(ImageFilter.GaussianBlur(radius=blur_mid / 2.0))
            .resize((cw, ch), Image.Resampling.BILINEAR)
        )
        base.alpha_composite(mid, dest=(x0, y0))
    base.alpha_composite(crop, dest=(x0, y0))
    return base


def draw_glass_card(
    img: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int = 20,
    fill: ColorRGBA = (16, 25, 44, 198),
    border_color: ColorRGB = (120, 150, 200),
    border_alpha: int = 90,
    accent_top: Optional[ColorRGB] = None,
    alpha_scale: float = 1.0,
) -> Image.Image:
    """Draw a localized glassmorphism panel with soft shadow and specular top highlight."""
    alpha_scale = clamp(alpha_scale)
    if alpha_scale <= 0.01:
        return img
    w, h = img.size
    x0, y0, x1, y1 = box
    pad = 16
    lx0, ly0 = max(0, x0 - pad), max(0, y0 - pad)
    lx1, ly1 = min(w, x1 + pad), min(h, y1 + pad)
    cw, ch = lx1 - lx0, ly1 - ly0
    if cw <= 0 or ch <= 0:
        return img
    ox, oy = x0 - lx0, y0 - ly0
    ex, ey = x1 - lx0, y1 - ly0

    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([ox + 4, oy + 8, ex + 4, ey + 12], radius=radius + 2, fill=(0, 0, 0, int(75 * alpha_scale)))
    d.rounded_rectangle(
        [ox, oy, ex, ey],
        radius=radius,
        fill=(fill[0], fill[1], fill[2], int(fill[3] * alpha_scale)),
        outline=(border_color[0], border_color[1], border_color[2], int(border_alpha * alpha_scale)),
        width=2,
    )
    hi = accent_top if accent_top is not None else border_color
    # Softly feathered specular top highlight (fades smoothly to transparent before corners)
    hx0 = int(ox + radius + 4)
    hx1 = int(ex - radius - 4)
    hlen = hx1 - hx0
    if hlen > 8:
        t_arr = np.linspace(0.0, 1.0, hlen, dtype=np.float32)
        env = np.maximum(0.0, np.sin(np.pi * t_arr)) ** 0.85
        bar = np.zeros((2, hlen, 4), dtype=np.uint8)
        bar[:, :, 0] = hi[0]
        bar[:, :, 1] = hi[1]
        bar[:, :, 2] = hi[2]
        bar[:, :, 3] = np.clip(env * 175.0 * alpha_scale, 0, 255).astype(np.uint8)
        layer.alpha_composite(Image.fromarray(bar, mode="RGBA"), dest=(hx0, int(oy + 1)))
    img.alpha_composite(layer, dest=(lx0, ly0))
    return img


def draw_text_shadow(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[float, float],
    text: str,
    font,
    fill: ColorRGBA,
    anchor: str = "la",
    shadow_offset: Tuple[int, int] = (0, 3),
    shadow_alpha: int = 155,
) -> None:
    a = fill[3] if len(fill) == 4 else 255
    if a <= 1:
        return
    sa = int(shadow_alpha * (a / 255.0))
    draw.text((pos[0] + shadow_offset[0], pos[1] + shadow_offset[1]), text, font=font, fill=(4, 7, 14, sa), anchor=anchor)
    draw.text(pos, text, font=font, fill=fill, anchor=anchor)


def draw_badge(
    img: Image.Image,
    cx: float,
    cy: float,
    text: str,
    color: ColorRGB,
    font_size: int = 22,
    alpha: float = 1.0,
    pad_x: int = 20,
    pad_y: int = 9,
    font_role: str = "sans_bold",
) -> Image.Image:
    """Draw a localized glowing pill badge centered at (cx, cy)."""
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img
    font = get_font(font_role, font_size)
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bbox = tmp.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw = int(math.ceil(tw + pad_x * 2 + 8))
    bh = int(math.ceil(th + pad_y * 2 + 8))
    lx0 = int(round(cx - bw / 2))
    ly0 = int(round(cy - bh / 2))

    layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    r = max(4, (bh - 8) // 2)
    d.rounded_rectangle(
        [4, 4, bw - 4, bh - 4],
        radius=r,
        fill=(color[0] // 5, color[1] // 5, color[2] // 5, int(215 * alpha)),
        outline=(color[0], color[1], color[2], int(225 * alpha)),
        width=2,
    )
    d.text((bw / 2, bh / 2 - 1), text, font=font, fill=(248, 250, 252, int(255 * alpha)), anchor="mm")
    img.alpha_composite(layer, dest=(lx0, ly0))
    return img
