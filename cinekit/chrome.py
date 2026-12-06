"""Cinema HUD chrome: slim timeline rail, chapter eyebrow, sleek bottom movie subtitles, and dip transitions."""
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .canvas import draw_text_shadow
from .easing import ColorRGB, clamp, smoothstep
from .fonts import get_font
from .palette import TEXT_MAIN


def active_subtitle(t: float, segments: List[Dict]) -> Tuple[str, float]:
    """Resolve currently active subtitle string and smooth fade alpha from an audio_manifest segments list."""
    for seg in segments:
        s0, s1 = seg["start"], seg["end"]
        if s0 - 0.12 <= t <= s1 + 0.28:
            fi = smoothstep(s0 - 0.12, s0 + 0.18, t)
            fo = 1.0 - smoothstep(s1 + 0.02, s1 + 0.28, t)
            return seg.get("subtitle", ""), fi * fo
    return "", 0.0


def draw_cinema_chrome(
    img: Image.Image,
    chapter_tag: str = "",
    chapter_title: str = "",
    accent: ColorRGB = (246, 185, 74),
    subtitle: str = "",
    sub_alpha: float = 0.0,
    total_progress: float = 0.0,
    header_alpha: float = 1.0,
) -> Image.Image:
    """Overlay documentary progress rail, chapter eyebrow/title, and cinema-style bottom gradient subtitles."""
    w, h = img.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Top sleek timeline rail
    d.rectangle([0, 0, w, 3], fill=(255, 255, 255, 22))
    pw = int(w * clamp(total_progress))
    if pw > 0:
        d.rectangle([0, 0, pw, 4], fill=(accent[0], accent[1], accent[2], 235))

    ha = clamp(header_alpha)
    if ha > 0.01 and chapter_title:
        f_tag = get_font("sans_bold", 20)
        f_tit = get_font("serif_heavy", 36)
        d.rounded_rectangle([72, 42, 78, 108], radius=3, fill=(accent[0], accent[1], accent[2], int(245 * ha)))
        if chapter_tag:
            d.text((96, 42), chapter_tag, font=f_tag, fill=(accent[0], accent[1], accent[2], int(235 * ha)), anchor="la")
        draw_text_shadow(
            d,
            (96, 68),
            chapter_title,
            f_tit,
            fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(252 * ha)),
            anchor="la",
            shadow_offset=(0, 3),
            shadow_alpha=155,
        )

    sa = clamp(sub_alpha)
    if sa > 0.01 and subtitle:
        grad_h = int(h * 0.13)
        grad = np.zeros((grad_h, 1, 4), dtype=np.uint8)
        gy = np.linspace(0.0, 1.0, grad_h)
        grad[:, 0, 0] = 6
        grad[:, 0, 1] = 10
        grad[:, 0, 2] = 18
        grad[:, 0, 3] = np.clip((gy ** 1.35) * 205.0 * sa, 0, 255).astype(np.uint8)
        layer.alpha_composite(Image.fromarray(np.repeat(grad, w, axis=1), mode="RGBA"), dest=(0, h - grad_h))

        d = ImageDraw.Draw(layer)
        f_sub = get_font("sans_med", 31)
        sx, sy = w // 2, h - 56
        for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2), (0, 4)):
            d.text((sx + ox, sy + oy), subtitle, font=f_sub, fill=(4, 7, 14, int(190 * sa)), anchor="mm")
        d.text((sx, sy), subtitle, font=f_sub, fill=(248, 249, 252, int(252 * sa)), anchor="mm")

    img.alpha_composite(layer)
    return img


def apply_dip_veil(img: Image.Image, dip: float, color: ColorRGB = (5, 8, 15)) -> Image.Image:
    """Apply a smooth dip-to-dark veil (0 = clear, 1 = opaque) for silky scene transitions."""
    dip = clamp(dip)
    if dip <= 0.005:
        return img
    veil = Image.new("RGBA", img.size, (color[0], color[1], color[2], int(255 * dip)))
    img.alpha_composite(veil)
    return img
