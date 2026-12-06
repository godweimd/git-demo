"""
Cinematic photo, portrait, and historical film-still integration for cinekit:
- Smooth Ken Burns camera motion (slow zoom & pan) with Lanczos sub-pixel resampling
- Unified documentary color grading (subtle midnight-blue shadow tint + warm highlights)
- Soft radial/edge feathered backdrop blending so photos melt seamlessly into dark data stages
- Editorial portrait archive cards (rounded glass frame, warm rim light, name/year caption plate)
"""
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from .canvas import composite_glow, draw_text_shadow
from .easing import ColorRGB, clamp, lerp
from .fonts import get_font
from .palette import TEXT_MAIN, TEXT_MUTED


@lru_cache(maxsize=32)
def load_image_cached(path_str: str) -> Image.Image:
    """Load and cache a source photo/portrait as RGB."""
    return Image.open(path_str).convert("RGB")


def apply_film_grade(
    img: Image.Image,
    shadow_tint: ColorRGB = (10, 18, 34),
    highlight_tint: Optional[ColorRGB] = None,
    saturation: float = 0.88,
    contrast: float = 1.06,
    tint_strength: float = 0.22,
) -> Image.Image:
    """Unify any photo/portrait into a cohesive dark cinematic documentary palette."""
    out = ImageEnhance.Color(img.convert("RGB")).enhance(saturation)
    out = ImageEnhance.Contrast(out).enhance(contrast)

    arr = np.asarray(out, dtype=np.float32) / 255.0
    lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]

    # Push shadows gently toward midnight tone so photo integrates seamlessly with dark stage
    sh = np.array(shadow_tint, dtype=np.float32) / 255.0
    sh_mask = (1.0 - lum) ** 1.6
    arr = arr * (1.0 - tint_strength * sh_mask) + sh * (tint_strength * sh_mask)

    if highlight_tint is not None:
        hi = np.array(highlight_tint, dtype=np.float32) / 255.0
        hi_mask = (lum ** 1.8) * (tint_strength * 0.6)
        arr = arr * (1.0 - hi_mask) + hi * hi_mask

    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def ken_burns_crop(
    img: Image.Image,
    target_size: Tuple[int, int],
    progress: float,
    zoom_start: float = 1.02,
    zoom_end: float = 1.12,
    pan_start: Tuple[float, float] = (0.5, 0.45),
    pan_end: Tuple[float, float] = (0.5, 0.40),
) -> Image.Image:
    """
    Smooth documentary Ken Burns camera move (zoom + pan) cropped cleanly to target_size aspect ratio.
    `pan` coordinates are normalized focus points in [0..1] (0.5, 0.5 = center).
    """
    p = clamp(progress)
    tw, th = target_size
    sw, sh = img.size
    target_ar = tw / float(th)
    src_ar = sw / float(sh)

    # Largest base rectangle matching target aspect ratio
    if src_ar >= target_ar:
        base_h = float(sh)
        base_w = base_h * target_ar
    else:
        base_w = float(sw)
        base_h = base_w / target_ar

    zoom = max(1.0, lerp(zoom_start, zoom_end, p))
    cw = base_w / zoom
    ch = base_h / zoom

    fx = lerp(pan_start[0], pan_end[0], p)
    fy = lerp(pan_start[1], pan_end[1], p)

    cx = clamp(fx * sw, cw * 0.5, sw - cw * 0.5)
    cy = clamp(fy * sh, ch * 0.5, sh - ch * 0.5)

    box = (cx - cw * 0.5, cy - ch * 0.5, cx + cw * 0.5, cy + ch * 0.5)
    return img.crop(box).resize((tw, th), Image.Resampling.LANCZOS)


def draw_cinematic_backdrop(
    base: Image.Image,
    image_path: Union[str, Path],
    progress: float = 0.0,
    opacity: float = 0.42,
    blur_radius: float = 0.0,
    zoom_start: float = 1.00,
    zoom_end: float = 1.09,
    pan_start: Tuple[float, float] = (0.50, 0.48),
    pan_end: Tuple[float, float] = (0.52, 0.45),
    fade_right: float = 0.0,
    fade_left: float = 0.0,
    fade_bottom: float = 0.35,
    accent_tint: Optional[ColorRGB] = None,
) -> Image.Image:
    """
    Blend a full-bleed historical scene or movie still into the dark stage with smooth
    Ken Burns drift, directional gradient feathering (so text/charts stay ultra-legible),
    and cohesive film color grading.
    """
    opacity = clamp(opacity)
    if opacity <= 0.005:
        return base

    w, h = base.size
    src = load_image_cached(str(Path(image_path).resolve()))
    frame = ken_burns_crop(src, (w, h), progress, zoom_start, zoom_end, pan_start, pan_end)
    frame = apply_film_grade(frame, highlight_tint=accent_tint, saturation=0.86, contrast=1.08)
    if blur_radius > 0.2:
        frame = frame.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Build directional alpha mask for clean storytelling legibility
    mask = np.full((h, w), opacity, dtype=np.float32)
    if fade_right > 0.01:
        gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        # Smoothly attenuate right side for typography / charts
        start_x = clamp(1.0 - fade_right, 0.0, 0.95)
        ramp = np.clip((gx - start_x) / max(0.05, 1.0 - start_x), 0.0, 1.0)
        mask *= 1.0 - 0.88 * (ramp ** 1.3)
    if fade_left > 0.01:
        gx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        ramp = np.clip((fade_left - gx) / max(0.05, fade_left), 0.0, 1.0)
        mask *= 1.0 - 0.88 * (ramp ** 1.3)
    if fade_bottom > 0.01:
        gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        start_y = clamp(1.0 - fade_bottom, 0.0, 0.95)
        ramp = np.clip((gy - start_y) / max(0.05, 1.0 - start_y), 0.0, 1.0)
        mask *= 1.0 - 0.92 * (ramp ** 1.4)

    rgba = frame.convert("RGBA")
    rgba.putalpha(Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L"))
    base.alpha_composite(rgba)
    return base


def draw_portrait_card(
    img: Image.Image,
    image_path: Union[str, Path],
    box: Tuple[int, int, int, int],
    name: str,
    subtitle: str = "",
    year_tag: str = "",
    accent: ColorRGB = (246, 185, 74),
    progress: float = 0.0,
    alpha: float = 1.0,
    radius: int = 22,
    zoom_start: float = 1.03,
    zoom_end: float = 1.11,
) -> Image.Image:
    """
    Render an editorial documentary portrait frame with live Ken Burns breathing zoom,
    subtle rim glow, soft drop shadow, bottom dark vignette gradient, and crisp biographical plate.
    """
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img

    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    if cw < 20 or ch < 20:
        return img

    src = load_image_cached(str(Path(image_path).resolve()))
    cropped = ken_burns_crop(
        src, (cw, ch), progress,
        zoom_start=zoom_start, zoom_end=zoom_end,
        pan_start=(0.50, 0.36), pan_end=(0.50, 0.33),
    )
    graded = apply_film_grade(cropped, highlight_tint=accent, saturation=0.92, contrast=1.06).convert("RGBA")

    # Add cinematic lower gradient inside the card so bio plate is crystal clear
    grad_h = int(ch * 0.42)
    grad = np.zeros((grad_h, 1, 4), dtype=np.uint8)
    gy = np.linspace(0.0, 1.0, grad_h)
    grad[:, 0, 0] = 7
    grad[:, 0, 1] = 11
    grad[:, 0, 2] = 20
    grad[:, 0, 3] = np.clip((gy ** 1.35) * 232.0, 0, 255).astype(np.uint8)
    graded.alpha_composite(Image.fromarray(np.repeat(grad, cw, axis=1), mode="RGBA"), dest=(0, ch - grad_h))

    # Rounded mask (2x anti-aliased corner rounding)
    mask_hi = Image.new("L", (cw * 2, ch * 2), 0)
    ImageDraw.Draw(mask_hi).rounded_rectangle([0, 0, cw * 2 - 1, ch * 2 - 1], radius=radius * 2, fill=int(255 * alpha))
    mask = mask_hi.resize((cw, ch), Image.Resampling.LANCZOS)
    graded.putalpha(mask)

    # Outer soft drop shadow & subtle accent glow
    pad = 22
    lx0, ly0 = max(0, x0 - pad), max(0, y0 - pad)
    lx1, ly1 = min(img.size[0], x1 + pad), min(img.size[1], y1 + pad)
    ox, oy = x0 - lx0, y0 - ly0
    sh_layer = Image.new("RGBA", (lx1 - lx0, ly1 - ly0), (0, 0, 0, 0))
    ds = ImageDraw.Draw(sh_layer)
    ds.rounded_rectangle([ox + 4, oy + 10, ox + cw + 4, oy + ch + 14], radius=radius + 2, fill=(0, 0, 0, int(115 * alpha)))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=8))
    img.alpha_composite(sh_layer, dest=(lx0, ly0))

    # Composite photo
    img.alpha_composite(graded, dest=(x0, y0))

    # Crisp glass rim border + top specular + biographical caption plate
    overlay = Image.new("RGBA", (cw + 8, ch + 8), (0, 0, 0, 0))
    do = ImageDraw.Draw(overlay)
    a_i = int(255 * alpha)
    do.rounded_rectangle(
        [4, 4, cw + 4, ch + 4],
        radius=radius,
        outline=(accent[0], accent[1], accent[2], int(185 * alpha)),
        width=2,
    )
    do.line([(4 + radius, 5), (cw + 4 - radius, 5)], fill=(255, 250, 240, int(130 * alpha)), width=2)

    # Year tag pill at top-left inside portrait
    if year_tag:
        f_yr = get_font("sans_bold", 17)
        yb = do.textbbox((0, 0), year_tag, font=f_yr)
        yw = yb[2] - yb[0] + 24
        do.rounded_rectangle(
            [22, 22, 22 + yw, 54],
            radius=16,
            fill=(10, 16, 28, int(205 * alpha)),
            outline=(accent[0], accent[1], accent[2], int(210 * alpha)),
            width=2,
        )
        do.text((22 + yw / 2, 38), year_tag, font=f_yr, fill=(accent[0], accent[1], accent[2], a_i), anchor="mm")

    # Biographical name & role at bottom-left
    if name:
        f_name = get_font("serif_heavy", 30)
        f_sub = get_font("sans_med", 19)
        ny = ch - (58 if subtitle else 34)
        draw_text_shadow(do, (26, ny), name, f_name, fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], a_i), anchor="lm")
        if subtitle:
            do.text((26, ch - 26), subtitle, font=f_sub, fill=(TEXT_MUTED[0], TEXT_MUTED[1], TEXT_MUTED[2], int(235 * alpha)), anchor="lm")

    img.alpha_composite(overlay, dest=(x0 - 4, y0 - 4))
    return img


def draw_feathered_portrait_half(
    base: Image.Image,
    image_path: Union[str, Path],
    side: str = "left",
    name: str = "",
    years: str = "",
    progress: float = 0.0,
    alpha: float = 1.0,
    width_frac: float = 0.54,
    feather_frac: float = 0.36,
    crop_top: float = 0.0,
    crop_bottom: float = 0.0,
    headroom_pad: float = 0.14,
    warm_sepia: float = 0.0,
    highlight_compress: float = 0.0,
    zoom_start: float = 1.00,
    zoom_end: float = 1.06,
    pan_start: Tuple[float, float] = (0.50, 0.48),
    pan_end: Tuple[float, float] = (0.50, 0.45),
) -> Image.Image:
    """
    3Blue1Brown-style frameless full-height historical oil portrait melted seamlessly into a pitch-black
    stage via an ultra-wide smooth directional feather, with crisp serif name & lifespan typography at top.
    """
    alpha = clamp(alpha)
    if alpha <= 0.005:
        return base

    w, h = base.size
    pw = int(round(w * clamp(width_frac, 0.35, 0.72)))
    src = load_image_cached(str(Path(image_path).resolve()))
    sw, sh = src.size

    # Optional trim (e.g., remove museum inscription strip at bottom of an oil painting)
    y_c0 = int(round(sh * clamp(crop_top, 0.0, 0.4)))
    y_c1 = int(round(sh * (1.0 - clamp(crop_bottom, 0.0, 0.4))))
    if y_c1 > y_c0 + 20 and (y_c0 > 0 or y_c1 < sh):
        src = src.crop((0, y_c0, sw, y_c1))
        sw, sh = src.size

    # Optional top dark-moody canvas extension so serif title has generous headroom above the portrait's hair
    if headroom_pad > 0.005:
        extra_h = int(round(sh * headroom_pad))
        top_strip = np.asarray(src.crop((0, 0, sw, min(sh, 18))), dtype=np.float32)
        bg_rgb = tuple(int(clamp(v * 0.72, 2, 42)) for v in top_strip.mean(axis=(0, 1)))
        extended = Image.new("RGB", (sw, sh + extra_h), bg_rgb)
        extended.paste(src, (0, extra_h))
        # Blend seam between extended headroom and original top edge
        blend_h = min(extra_h, max(24, sh // 12))
        arr_ext = np.asarray(extended, dtype=np.float32)
        gy = np.linspace(0.0, 1.0, blend_h, dtype=np.float32)[:, None, None]
        bg_arr = np.array(bg_rgb, dtype=np.float32)[None, None, :]
        arr_ext[extra_h : extra_h + blend_h] = bg_arr * (1.0 - gy) + arr_ext[extra_h : extra_h + blend_h] * gy
        src = Image.fromarray(np.clip(arr_ext, 0, 255).astype(np.uint8), mode="RGB")

    frame = ken_burns_crop(src, (pw, h), progress, zoom_start, zoom_end, pan_start, pan_end)

    if warm_sepia > 0.01 or highlight_compress > 0.01:
        arr = np.asarray(frame, dtype=np.float32) / 255.0
        if highlight_compress > 0.01:
            # Gently roll off bright specular forehead highlights for painterly velvet oil warmth
            k = clamp(highlight_compress, 0.0, 0.5)
            over = np.clip((arr - 0.62) / 0.38, 0.0, 1.0)
            arr = arr - over * over * (0.36 * k)
        if warm_sepia > 0.01:
            lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            warm = np.stack([
                np.clip(lum * 1.12 + 0.02, 0, 1),
                np.clip(lum * 0.96 + 0.008, 0, 1),
                np.clip(lum * 0.72, 0, 1),
            ], axis=-1)
            arr = arr * (1.0 - warm_sepia) + warm * warm_sepia
        frame = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    frame = apply_film_grade(
        frame,
        shadow_tint=(6, 5, 4),
        highlight_tint=(242, 210, 165) if warm_sepia > 0.01 else None,
        saturation=0.95,
        contrast=1.08,
        tint_strength=0.18,
    )

    # Ultra-smooth inner edge feather into pitch-black stage + top/bottom dark legibility cushions
    gx = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
    gy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    f_span = clamp(feather_frac, 0.15, 0.65)

    if side == "left":
        # Feather right edge smoothly to 0
        start_x = 1.0 - f_span
        t_x = np.clip((gx - start_x) / max(0.01, f_span), 0.0, 1.0)
        mask_x = 1.0 - (t_x * t_x * (3.0 - 2.0 * t_x)) ** 1.15
        dest_x = 0
        text_cx = pw * 0.44
    else:
        # Feather left edge smoothly to 0
        t_x = np.clip(gx / max(0.01, f_span), 0.0, 1.0)
        mask_x = (t_x * t_x * (3.0 - 2.0 * t_x)) ** 1.15
        dest_x = w - pw
        text_cx = w - pw * 0.44

    # Gentle bottom fade so cinema subtitles sit cleanly on darkness
    bot_t = np.clip((gy - 0.80) / 0.20, 0.0, 1.0)
    mask_bot = 1.0 - 0.82 * (bot_t ** 1.5)
    # Gentle top darken vignette for portrait typography contrast
    top_t = np.clip((0.24 - gy) / 0.24, 0.0, 1.0)
    mask_top = 1.0 - 0.38 * (top_t ** 1.4)

    mask = np.clip(mask_x * mask_bot * mask_top * alpha, 0.0, 1.0)
    rgba = frame.convert("RGBA")
    rgba.putalpha(Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L"))
    base.alpha_composite(rgba, dest=(dest_x, 0))

    # Crisp 3Blue1Brown-style serif name & lifespan above the portrait
    if name or years:
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        a_i = int(252 * alpha)
        a_out = int(215 * alpha)
        if name:
            f_name = get_font("math", 56) if name.isascii() else get_font("serif_heavy", 54)
            ny = 82
            for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-2, 2), (2, 2), (0, 4)):
                d.text((text_cx + ox, ny + oy), name, font=f_name, fill=(0, 0, 0, a_out), anchor="mm")
            d.text((text_cx, ny), name, font=f_name, fill=(248, 248, 246, a_i), anchor="mm")
        if years:
            f_yr = get_font("math", 36)
            yy = 148 if name else 92
            for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (0, 3)):
                d.text((text_cx + ox, yy + oy), years, font=f_yr, fill=(0, 0, 0, a_out), anchor="mm")
            d.text((text_cx, yy), years, font=f_yr, fill=(235, 232, 224, int(242 * alpha)), anchor="mm")
        base.alpha_composite(ov)

    return base
