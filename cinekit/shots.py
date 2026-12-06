"""
Parameterized cinematic shot recipe cards, anti-slideshow camera rig, and declarative Shotbook engine.

Design goals:
- Give AI agents & creators battle-tested, content-fitted, safe-area-aware layouts ("pick a shot card
  and pass parameters") without sacrificing cinekit's lighting, optical bloom, or math typesetting.
- Eliminate static "PowerPoint feel" via subtle CameraRig micro-motion applied to stage content BEFORE
  HUD chrome (timeline rail, chapter header, subtitles) is composited on top.
- Provide a Shotbook orchestrator turning declarative ShotSpec objects into a full `render_frame(t, ctx)`
  pipeline with dip-to-dark transitions and automatic QA preview beats.
"""
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

from .canvas import (
    DEFAULT_H,
    DEFAULT_W,
    draw_ambient_particles,
    draw_badge,
    draw_glass_card,
    draw_text_shadow,
    make_cinematic_bg,
)
from .chrome import active_subtitle, apply_dip_veil, draw_cinema_chrome
from .easing import (
    ColorRGB,
    clamp,
    ease_in_out_cubic,
    ease_out_back,
    ease_out_cubic,
    lerp,
    lerp_color,
    smoothstep,
)
from .fonts import get_font
from .math_typeset import draw_badge_rich, draw_math_expr, draw_rich_text, measure_math_expr, measure_rich_text
from .media import draw_cinematic_backdrop, draw_feathered_portrait_half
from .palette import (
    AMBER,
    CERULEAN,
    CORAL,
    EMERALD,
    TEXT_MAIN,
    TEXT_MUTED,
    VIOLET,
)
from .plot import draw_bezier_beam

# Default safe content stage on 1920x1080:
# clears top chapter chrome (y < 136), bottom cinema subtitle zone (y > 940), and side margins (72px).
SAFE_STAGE: Tuple[int, int, int, int] = (72, 136, 1848, 940)

FOCUS_GOLD: ColorRGB = (245, 168, 12)
FOCUS_BRIGHT: ColorRGB = (255, 224, 92)
PAPER_WHITE: ColorRGB = (251, 252, 255)


def get_safe_stage(
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    has_subtitle: bool = True,
) -> Tuple[int, int, int, int]:
    """Compute safe content rectangle (x0, y0, x1, y1) scaled cleanly to any canvas size."""
    w, h = size
    sx = w / float(DEFAULT_W)
    sy = h / float(DEFAULT_H)
    x0 = int(round(72 * sx))
    x1 = int(round((DEFAULT_W - 72) * sx))
    y0 = int(round((138 if has_header else 72) * sy))
    y1 = int(round((940 if has_subtitle else 1012) * sy))
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Text wrapping (with orphan-line balancing) & timeline beat utilities
# ---------------------------------------------------------------------------


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> List[str]:
    """Wrap mixed CJK + ASCII text accurately to pixel width `max_w` without splitting ASCII words/numbers."""
    lines: List[str] = []
    for para in str(text).split("\n"):
        if not para:
            lines.append("")
            continue
        cur = ""
        i = 0
        n = len(para)
        while i < n:
            ch = para[i]
            if ch.isascii() and (ch.isalnum() or ch in "._-+/%^_{}"):
                j = i
                while j < n and para[j].isascii() and (para[j].isalnum() or para[j] in "._-+/%^_{}"):
                    j += 1
                tok = para[i:j]
                i = j
            else:
                tok = ch
                i += 1
            cand = cur + tok
            if cur and draw.textlength(cand, font=font) > max_w:
                lines.append(cur.rstrip())
                cur = tok.lstrip()
            else:
                cur = cand
        if cur:
            lines.append(cur.rstrip())
    return lines


def _try_punct_split(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> Optional[List[str]]:
    """Prefer natural break points after Chinese/ASCII punctuation (or before '(' / '（') for 2-line text."""
    # Candidate split indices: right after closing/pause punctuation, or right before opening paren
    cands: List[int] = []
    for idx, ch in enumerate(text):
        if ch in "，。；：、,;" and 1 < idx < len(text) - 2:
            cands.append(idx + 1)
        elif ch in "（(" and 2 < idx < len(text) - 2:
            cands.append(idx)
    best: Optional[Tuple[float, List[str]]] = None
    for sp in cands:
        a = text[:sp].rstrip()
        b = text[sp:].lstrip()
        if not a or not b:
            continue
        wa = draw.textlength(a, font=font)
        wb = draw.textlength(b, font=font)
        if wa <= max_w and wb <= max_w:
            imbalance = abs(wa - wb)
            if best is None or imbalance < best[0]:
                best = (imbalance, [a, b])
    return best[1] if best is not None else None


def wrap_text_balanced(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> List[str]:
    """
    Balanced multi-line wrapper that prefers natural punctuation breaks and eliminates ugly
    1-3 character orphan trailing lines while preserving the minimum line count.
    """
    raw = str(text)
    if "\n" in raw:
        out: List[str] = []
        for para in raw.split("\n"):
            out.extend(wrap_text_balanced(draw, para, font, max_w) if para else [""])
        return out

    base = wrap_text(draw, raw, font, max_w)
    if len(base) <= 1:
        return base

    if len(base) == 2:
        p_split = _try_punct_split(draw, raw, font, max_w)
        if p_split is not None:
            return p_split

    best = base
    best_last_w = draw.textlength(base[-1], font=font)
    if best_last_w < max_w * 0.48 or len(base[-1].strip()) <= 3:
        target_n = len(base)
        for frac in (0.92, 0.86, 0.80, 0.75, 0.70, 0.65, 0.60, 0.56):
            cand = wrap_text(draw, raw, font, max_w * frac)
            if len(cand) == target_n:
                lw = draw.textlength(cand[-1], font=font)
                widths = [draw.textlength(l, font=font) for l in cand]
                if min(widths) > best_last_w and lw >= best_last_w:
                    best = cand
                    best_last_w = min(widths)
    return best


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[float, float],
    text: str,
    font,
    fill: Tuple[int, int, int, int],
    max_w: float,
    line_gap: float = 8.0,
    max_lines: Optional[int] = None,
    align: str = "left",
    shadow: bool = False,
    balanced: bool = True,
) -> float:
    """
    Draw wrapped text starting at `pos` (`x` is left edge for align='left', center for 'center').
    Returns the bottom Y pixel coordinate.
    """
    x, y = pos
    lines = wrap_text_balanced(draw, text, font, max_w) if balanced else wrap_text(draw, text, font, max_w)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines and len(lines[-1]) > 1:
            lines[-1] = lines[-1].rstrip(" .，。") + "…"
    bb = draw.textbbox((0, 0), "汉Ag", font=font)
    lh = (bb[3] - bb[1]) + line_gap
    anchor = "ma" if align == "center" else ("ra" if align == "right" else "la")
    for ln in lines:
        if shadow:
            draw_text_shadow(draw, (x, y), ln, font, fill=fill, anchor=anchor)
        else:
            draw.text((x, y), ln, font=font, fill=fill, anchor=anchor)
        y += lh
    return y


def _line_height(draw: ImageDraw.ImageDraw, font, line_gap: float = 8.0) -> float:
    bb = draw.textbbox((0, 0), "汉Ag", font=font)
    return (bb[3] - bb[1]) + line_gap


def beat_progress(t: float, segs: Sequence[Dict[str, Any]], seg_id: str, rise: float = 0.55) -> float:
    """Return 0 before segment `seg_id` starts, smooth 0->1 over `rise` seconds, then 1."""
    for s in segs:
        if s.get("id") == seg_id:
            st = float(s["start"])
            return ease_out_cubic(smoothstep(st - 0.10, st - 0.10 + rise, t))
    return 1.0


def beat_active(
    t: float,
    segs: Sequence[Dict[str, Any]],
    start_id: str,
    end_id: Optional[str] = None,
) -> float:
    """Return smooth 0..1 envelope while `t` is within `[start_id.start, end_id.end]`."""
    s0: Optional[float] = None
    s1: Optional[float] = None
    for s in segs:
        if s.get("id") == start_id:
            s0 = float(s["start"])
            if end_id is None:
                s1 = float(s["end"])
        if end_id is not None and s.get("id") == end_id:
            s1 = float(s["end"])
    if s0 is None:
        return 0.0
    fi = smoothstep(s0 - 0.12, s0 + 0.35, t)
    if s1 is None:
        return fi
    fo = 1.0 - smoothstep(s1 + 0.05, s1 + 0.40, t)
    return fi * fo


def current_beat_index(t: float, segs: Sequence[Dict[str, Any]], lead: float = 0.08) -> int:
    """Return 0-based index of the latest segment in `segs` whose start <= t + lead."""
    idx = 0
    for i, s in enumerate(segs):
        if t + lead >= float(s["start"]):
            idx = i
    return idx


# ---------------------------------------------------------------------------
# Anti-Slideshow Camera Rig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraRig:
    """
    Subtle documentary camera motion applied to rendered stage frames BEFORE HUD chrome.
    Prevents long talking-point shots from feeling like frozen PowerPoint slides.

    Presets:
      - "breathe": gentle sinusoidal zoom breath + micro-float drift
      - "push_in": smooth documentary slow zoom-in across shot duration
      - "pull_out": macro-reveal slow zoom-out across shot duration
      - "drift_right": slow pan right with micro-overscan
      - "drift_left": slow pan left with micro-overscan
      - "none": identity (no camera movement)
    """

    preset: str = "breathe"
    zoom_amount: float = 0.028
    pan_px: float = 14.0
    breath_hz: float = 0.14
    focus: Tuple[float, float] = (0.5, 0.5)


def apply_camera_rig(
    img: Image.Image,
    local_t: float,
    duration: float,
    rig: Optional[Union[CameraRig, str]] = "breathe",
) -> Image.Image:
    """Apply subtle anti-slideshow sub-pixel zoom/pan to a frame without black borders."""
    if rig is None:
        return img
    cfg = CameraRig(preset=rig) if isinstance(rig, str) else rig
    preset = (cfg.preset or "none").lower()
    if preset == "none" or duration <= 0.0:
        return img

    w, h = img.size
    u = clamp(local_t / max(0.05, duration))
    u_smooth = ease_in_out_cubic(u)

    zoom = 1.0
    dx = 0.0
    dy = 0.0

    if preset == "breathe":
        wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * cfg.breath_hz * local_t)
        zoom = 1.0 + cfg.zoom_amount * (0.25 + 0.75 * wave)
        dx = math.sin(2.0 * math.pi * cfg.breath_hz * 0.7 * local_t) * (cfg.pan_px * 0.55)
        dy = math.cos(2.0 * math.pi * cfg.breath_hz * 0.5 * local_t) * (cfg.pan_px * 0.40)
    elif preset == "push_in":
        zoom = 1.0 + cfg.zoom_amount * 1.45 * u_smooth
        dx = (cfg.focus[0] - 0.5) * w * (zoom - 1.0) * 0.45
        dy = (cfg.focus[1] - 0.5) * h * (zoom - 1.0) * 0.45
    elif preset == "pull_out":
        zoom = 1.0 + cfg.zoom_amount * 1.45 * (1.0 - u_smooth)
        dx = (cfg.focus[0] - 0.5) * w * (zoom - 1.0) * 0.45
        dy = (cfg.focus[1] - 0.5) * h * (zoom - 1.0) * 0.45
    elif preset == "drift_right":
        zoom = max(1.0 + cfg.zoom_amount, 1.0 + (abs(cfg.pan_px) * 2.2) / float(max(1, w)))
        dx = lerp(-cfg.pan_px, cfg.pan_px, u_smooth)
    elif preset == "drift_left":
        zoom = max(1.0 + cfg.zoom_amount, 1.0 + (abs(cfg.pan_px) * 2.2) / float(max(1, w)))
        dx = lerp(cfg.pan_px, -cfg.pan_px, u_smooth)
    else:
        return img

    if zoom <= 1.0002 and abs(dx) < 0.25 and abs(dy) < 0.25:
        return img

    cw = w / zoom
    ch = h / zoom
    cx = clamp(w * 0.5 + dx, cw * 0.5, w - cw * 0.5)
    cy = clamp(h * 0.5 + dy, ch * 0.5, h - ch * 0.5)
    crop_box = (cx - cw * 0.5, cy - ch * 0.5, cx + cw * 0.5, cy + ch * 0.5)
    return img.resize((w, h), resample=Image.Resampling.BICUBIC, box=crop_box)


# ---------------------------------------------------------------------------
# Reusable Editorial Figure Plate & High-Contrast Focus Callout
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _load_rgba_cached(path_str: str) -> Image.Image:
    return Image.open(path_str).convert("RGBA")


@lru_cache(maxsize=96)
def _build_figure_plate(
    path_str: str,
    cw: int,
    ch: int,
    pad: int,
    header_h: int,
    radius: int,
    crop_frac: Optional[Tuple[float, float, float, float]],
    plate_bg: ColorRGB,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    src = _load_rgba_cached(path_str)
    if crop_frac is not None:
        sw, sh = src.size
        cbox = (
            int(round(sw * crop_frac[0])),
            int(round(sh * crop_frac[1])),
            int(round(sw * crop_frac[2])),
            int(round(sh * crop_frac[3])),
        )
        src = src.crop(cbox)

    avail_w = max(20, cw - pad * 2)
    avail_h = max(20, ch - pad * 2 - header_h)
    sw, sh = src.size
    scale = min(avail_w / float(sw), avail_h / float(sh))
    nw = max(10, int(round(sw * scale)))
    nh = max(10, int(round(sh * scale)))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)

    plate = Image.new("RGBA", (cw, ch), (*plate_bg, 255))
    if header_h > 0:
        dp = ImageDraw.Draw(plate)
        is_light = (0.299 * plate_bg[0] + 0.587 * plate_bg[1] + 0.114 * plate_bg[2]) > 140
        hdr_bg = (241, 245, 252, 255) if is_light else (18, 28, 48, 255)
        div_col = (214, 224, 238, 255) if is_light else (58, 78, 112, 255)
        dp.rectangle([0, 0, cw, header_h], fill=hdr_bg)
        dp.line([(0, header_h), (cw, header_h)], fill=div_col, width=2)

    ix = (cw - nw) // 2
    iy = header_h + pad + (avail_h - nh) // 2
    plate.alpha_composite(resized, dest=(ix, iy))

    mask_hi = Image.new("L", (cw * 2, ch * 2), 0)
    ImageDraw.Draw(mask_hi).rounded_rectangle([0, 0, cw * 2 - 1, ch * 2 - 1], radius=radius * 2, fill=255)
    plate.putalpha(mask_hi.resize((cw, ch), Image.Resampling.LANCZOS))
    return plate, (ix, iy, ix + nw, iy + nh)


def draw_figure_plate(
    img: Image.Image,
    image_path: Union[str, Path],
    box: Tuple[int, int, int, int],
    title: str = "",
    tag: str = "",
    accent: ColorRGB = AMBER,
    alpha: float = 1.0,
    pad: int = 16,
    radius: int = 18,
    crop_frac: Optional[Tuple[float, float, float, float]] = None,
    dark_plate: bool = False,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """
    Composite any scientific figure or product screenshot inside a crisp editorial rounded plate.
    Returns `(img, img_rect)` where `img_rect = (ix0, iy0, ix1, iy1)` is the fitted image rectangle.
    """
    alpha = clamp(alpha)
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    header_h = 44 if (title or tag) else 0
    plate_bg = (14, 22, 38) if dark_plate else PAPER_WHITE
    path_str = str(Path(image_path).resolve())
    plate, rel_rect = _build_figure_plate(path_str, cw, ch, pad, header_h, radius, crop_frac, plate_bg)
    abs_rect = (x0 + rel_rect[0], y0 + rel_rect[1], x0 + rel_rect[2], y0 + rel_rect[3])

    if alpha <= 0.01:
        return img, abs_rect

    sh_pad = 16
    lx0, ly0 = max(0, x0 - sh_pad), max(0, y0 - sh_pad)
    lx1, ly1 = min(img.size[0], x1 + sh_pad), min(img.size[1], y1 + sh_pad)
    ox, oy = x0 - lx0, y0 - ly0
    sh = Image.new("RGBA", (lx1 - lx0, ly1 - ly0), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        [ox + 4, oy + 10, ox + cw + 4, oy + ch + 12],
        radius=radius + 2,
        fill=(0, 0, 0, int(118 * alpha)),
    )
    img.alpha_composite(sh, dest=(lx0, ly0))

    if alpha < 0.995:
        p_copy = plate.copy()
        p_copy.putalpha(p_copy.getchannel("A").point(lambda v: int(v * alpha)))
        img.alpha_composite(p_copy, dest=(x0, y0))
    else:
        img.alpha_composite(plate, dest=(x0, y0))

    ov = Image.new("RGBA", (cw + 8, ch + 8), (0, 0, 0, 0))
    do = ImageDraw.Draw(ov)
    do.rounded_rectangle(
        [4, 4, cw + 4, ch + 4],
        radius=radius,
        outline=(accent[0], accent[1], accent[2], int(185 * alpha)),
        width=2,
    )
    if header_h > 0:
        cur_x = 20
        if tag:
            f_tag = get_font("sans_bold", 16)
            tw = do.textlength(tag, font=f_tag)
            do.rounded_rectangle(
                [cur_x, 12, cur_x + tw + 18, 36],
                radius=12,
                fill=(accent[0], accent[1], accent[2], int(230 * alpha)),
            )
            lum = 0.299 * accent[0] + 0.587 * accent[1] + 0.114 * accent[2]
            tcol = (14, 20, 34, int(255 * alpha)) if lum > 150 else (250, 252, 255, int(255 * alpha))
            do.text((cur_x + (tw + 18) / 2, 24), tag, font=f_tag, fill=tcol, anchor="mm")
            cur_x += int(tw) + 28
        if title:
            f_tit = get_font("sans_bold", 19)
            t_col = (242, 246, 252, int(245 * alpha)) if dark_plate else (24, 34, 52, int(245 * alpha))
            do.text((cur_x, 24), title, font=f_tit, fill=t_col, anchor="lm")

    img.alpha_composite(ov, dest=(x0 - 4, y0 - 4))
    return img, abs_rect


def draw_focus_box(
    img: Image.Image,
    img_rect: Tuple[int, int, int, int],
    rel_box: Tuple[float, float, float, float],
    label: str = "",
    color: ColorRGB = FOCUS_GOLD,
    alpha: float = 1.0,
    pulse_t: float = 0.0,
    label_pos: str = "top",
) -> Image.Image:
    """
    High-contrast pulsing callout box over a figure or UI plate.
    `rel_box` is normalized `(rx0, ry0, rx1, ry1)` inside `img_rect`.
    `label_pos`: `"top"` | `"bottom"` | `"left"` | `"right"` | `"inside_top"`.
    """
    alpha = clamp(alpha)
    if alpha <= 0.02:
        return img
    ix0, iy0, ix1, iy1 = img_rect
    iw, ih = ix1 - ix0, iy1 - iy0
    bx0 = int(round(ix0 + rel_box[0] * iw))
    by0 = int(round(iy0 + rel_box[1] * ih))
    bx1 = int(round(ix0 + rel_box[2] * iw))
    by1 = int(round(iy0 + rel_box[3] * ih))

    pulse = 1.0 + 0.010 * math.sin(pulse_t * 4.0)
    cx, cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    hw, hh = (bx1 - bx0) * 0.5 * pulse, (by1 - by0) * 0.5 * pulse
    x0, y0, x1, y1 = int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh)

    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow)
    dg.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(color[0], color[1], color[2], int(22 * alpha)))
    dg.rounded_rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], radius=12, outline=(18, 22, 32, int(190 * alpha)), width=6)
    dg.rounded_rectangle([x0, y0, x1, y1], radius=10, outline=(color[0], color[1], color[2], int(250 * alpha)), width=4)
    dg.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], radius=8, outline=(255, 240, 165, int(200 * alpha)), width=1)

    if label:
        f_lbl = get_font("sans_bold", 18)
        tw = dg.textlength(label, font=f_lbl)
        pw = int(tw + 26)
        ph = 32
        if label_pos == "bottom":
            px0 = int(clamp(cx - pw / 2, ix0 + 8, ix1 - pw - 8))
            py0 = min(img.size[1] - ph - 12, y1 + 10)
        elif label_pos == "right":
            px0 = min(img.size[0] - pw - 24, x1 + 12)
            py0 = int(clamp(cy - ph / 2, iy0 + 8, iy1 - ph - 8))
        elif label_pos == "left":
            px0 = max(ix0 + 8, x0 - pw - 12)
            py0 = int(clamp(cy - ph / 2, iy0 + 8, iy1 - ph - 8))
        elif label_pos == "inside_top":
            px0 = int(clamp(cx - pw / 2, ix0 + 8, ix1 - pw - 8))
            py0 = y0 + 10
        else:  # top
            px0 = int(clamp(cx - pw / 2, ix0 + 8, ix1 - pw - 8))
            py0 = max(iy0 + 6, y0 - ph - 10)
        dg.rounded_rectangle(
            [px0, py0, px0 + pw, py0 + ph],
            radius=16,
            fill=(14, 20, 34, int(242 * alpha)),
            outline=(color[0], color[1], color[2], int(245 * alpha)),
            width=2,
        )
        dg.text((px0 + pw / 2, py0 + ph / 2), label, font=f_lbl, fill=(255, 232, 130, int(255 * alpha)), anchor="mm")

    img.alpha_composite(glow)
    return img


# ---------------------------------------------------------------------------
# Shot Recipe Card Registry & 7 Core Recipes
# ---------------------------------------------------------------------------

SHOT_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register_shot(name: str, summary: str, params_hint: str):
    """Decorator registering a shot recipe card into `SHOT_REGISTRY`."""
    def _wrap(fn: Callable):
        SHOT_REGISTRY[name] = {
            "name": name,
            "fn": fn,
            "summary": summary,
            "params": params_hint,
        }
        return fn
    return _wrap


def list_shots() -> List[Dict[str, str]]:
    """Return human- and AI-readable catalog of all registered shot recipe cards."""
    return [
        {"name": meta["name"], "summary": meta["summary"], "params": meta["params"]}
        for meta in SHOT_REGISTRY.values()
    ]


def _make_stage_base(
    local_t: float,
    accent: ColorRGB,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    accent2: ColorRGB = (28, 48, 88),
    glow_pos: Tuple[float, float] = (0.36, 0.36),
    particles: bool = True,
    show_grid: bool = True,
    backdrop_path: Optional[Union[str, Path]] = None,
    backdrop_opacity: float = 0.28,
    duration: float = 6.0,
) -> Image.Image:
    img = make_cinematic_bg(local_t, accent, accent2=accent2, glow_pos=glow_pos, show_grid=show_grid, size=size)
    if backdrop_path is not None and Path(backdrop_path).exists():
        img = draw_cinematic_backdrop(
            img,
            backdrop_path,
            progress=clamp(local_t / max(0.1, duration)),
            opacity=backdrop_opacity,
            fade_bottom=0.45,
            accent_tint=accent,
        )
    if particles:
        bright = lerp_color(accent, (255, 255, 255), 0.48)
        img = draw_ambient_particles(img, local_t, bright, intensity=0.65)
    return img


def _draw_badge_row(
    img: Image.Image,
    cx: float,
    cy: float,
    labels: Sequence[str],
    color: ColorRGB,
    max_row_w: float,
    font_size: int = 20,
    alpha: float = 1.0,
    pad_x: int = 20,
    pad_y: int = 10,
    gap: int = 20,
) -> Image.Image:
    """Lay out a centered horizontal row of rich badges with automatic font scaling to prevent overlap."""
    items = [str(x) for x in labels if str(x).strip()]
    if not items or alpha <= 0.01:
        return img
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    fs = font_size
    while fs >= 15:
        widths = [measure_rich_text(tmp, s, "sans_bold", fs) + pad_x * 2 + 8 for s in items]
        total_w = sum(widths) + gap * (len(items) - 1)
        if total_w <= max_row_w:
            break
        fs -= 1
    widths = [measure_rich_text(tmp, s, "sans_bold", fs) + pad_x * 2 + 8 for s in items]
    total_w = sum(widths) + gap * (len(items) - 1)
    cur_x = cx - total_w * 0.5
    for s, bw in zip(items, widths):
        img = draw_badge_rich(img, cur_x + bw * 0.5, cy, s, color, font_size=fs, alpha=alpha, pad_x=pad_x, pad_y=pad_y)
        cur_x += bw + gap
    return img


@register_shot(
    "hero_title",
    "开场/章节主标题大卡：眉标胶囊 + 衬线主标题 + 发光分割线 + 副标题 + 紧凑底部标签行",
    "title, subtitle='', eyebrow='', tags=(), accent=AMBER, backdrop_path=None",
)
def shot_hero_title(
    local_t: float,
    duration: float,
    title: str,
    subtitle: str = "",
    eyebrow: str = "",
    tags: Sequence[str] = (),
    accent: ColorRGB = AMBER,
    backdrop_path: Optional[Union[str, Path]] = None,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    **_extra,
) -> Image.Image:
    img = _make_stage_base(
        local_t,
        accent,
        size=size,
        glow_pos=(0.50, 0.44),
        backdrop_path=backdrop_path,
        backdrop_opacity=0.32,
        duration=duration,
    )
    w, h = size
    cx = w * 0.5
    p_eye = ease_out_cubic(smoothstep(0.05, 0.55, local_t))
    p_tit = ease_out_cubic(smoothstep(0.18, 0.85, local_t))
    p_line = ease_in_out_cubic(smoothstep(0.45, 1.05, local_t))
    p_sub = ease_out_cubic(smoothstep(0.55, 1.15, local_t))
    p_tags = ease_out_cubic(smoothstep(0.82, 1.40, local_t))

    # Measure total vertical block height so hero elements cluster cohesively near optical center
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    max_tw = w * 0.76
    f_size = 76
    f_tit = get_font("serif_heavy", f_size)
    t_lines = wrap_text_balanced(tmp, title, f_tit, max_tw)
    if len(t_lines) > 2:
        f_size = 62
        f_tit = get_font("serif_heavy", f_size)
        t_lines = wrap_text_balanced(tmp, title, f_tit, max_tw)
    t_lh = _line_height(tmp, f_tit, 14.0)
    tit_h = len(t_lines[:3]) * t_lh

    f_sub = get_font("sans_med", 31)
    s_lines = wrap_text_balanced(tmp, subtitle, f_sub, w * 0.72) if subtitle else []
    sub_h = len(s_lines[:3]) * _line_height(tmp, f_sub, 10.0) if s_lines else 0.0

    total_h = (64 if eyebrow else 0) + tit_h + 44 + (sub_h + 18 if subtitle else 0) + (82 if tags else 0)
    # Optical center slightly above geometric center (clears bottom subtitle zone cleanly)
    top_y = max(140.0, (h * 0.46) - total_h * 0.5)
    cur_y = top_y

    if eyebrow:
        if p_eye > 0.01:
            img = draw_badge(img, cx, cur_y + 20 + (1.0 - p_eye) * 16, eyebrow, accent, font_size=22, alpha=p_eye)
        cur_y += 68

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    end_y = draw_wrapped_text(
        d,
        (cx, cur_y + (1.0 - p_tit) * 24),
        title,
        f_tit,
        fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(255 * p_tit)),
        max_w=max_tw,
        line_gap=14.0,
        max_lines=3,
        align="center",
        shadow=True,
    )

    rule_y = end_y + 20
    half_w = 240 * p_line
    if half_w > 2:
        bright = lerp_color(accent, (255, 255, 255), 0.45)
        d.line([(cx - half_w, rule_y), (cx + half_w, rule_y)], fill=(accent[0], accent[1], accent[2], int(225 * p_line)), width=4)
        d.ellipse([cx - 5, rule_y - 5, cx + 5, rule_y + 5], fill=(bright[0], bright[1], bright[2], int(255 * p_line)))

    after_sub_y = rule_y + 30
    if subtitle and p_sub > 0.01:
        after_sub_y = draw_wrapped_text(
            d,
            (cx, rule_y + 30 + (1.0 - p_sub) * 14),
            subtitle,
            f_sub,
            fill=(196, 210, 230, int(248 * p_sub)),
            max_w=w * 0.72,
            line_gap=10.0,
            max_lines=3,
            align="center",
            shadow=True,
        )

    img.alpha_composite(ov)

    if tags and p_tags > 0.01:
        ty = min(h - 175.0, after_sub_y + 58.0) + (1.0 - p_tags) * 14
        img = _draw_badge_row(img, cx, ty, list(tags[:4]), accent, max_row_w=w * 0.82, font_size=20, alpha=p_tags)

    return img


@register_shot(
    "kpi_metrics",
    "核心指标/数字冲击卡：2~4 列内容自适应玻璃大数卡 + 计数动效 + 趋势胶囊 + 底部结论条",
    "metrics=[{'label','value','unit','delta','desc','highlight','target_num'}], heading='', takeaway='', accent=CERULEAN",
)
def shot_kpi_metrics(
    local_t: float,
    duration: float,
    metrics: Sequence[Dict[str, Any]],
    heading: str = "",
    takeaway: str = "",
    accent: ColorRGB = CERULEAN,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    **_extra,
) -> Image.Image:
    img = _make_stage_base(local_t, accent, size=size, glow_pos=(0.50, 0.36), duration=duration)
    x0, y0, x1, y1 = get_safe_stage(size, has_header=has_header)
    w, h = size
    cx = (x0 + x1) * 0.5

    items = list(metrics[:4])
    n = max(1, len(items))
    gap = 30
    card_w = int(((x1 - x0) - gap * (n - 1)) / n)
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    f_desc = get_font("sans_med", 22 if n <= 3 else 19)
    desc_lh = _line_height(tmp, f_desc, 8.0)

    # Content-fitted card height so there is zero empty bottom void
    max_desc_lines = 0
    has_any_delta = any(bool(m.get("delta")) for m in items)
    for m in items:
        desc_s = str(m.get("desc", ""))
        if desc_s:
            lns = wrap_text_balanced(tmp, desc_s, f_desc, card_w - 64)[:3]
            max_desc_lines = max(max_desc_lines, len(lns))

    # Internal vertical anatomy:
    # top pad (38) + label (30) + gap (34) + big value (84) + gap (38) + [delta pill 40 + gap 30] + desc + bottom pad (38)
    card_h = int(38 + 30 + 34 + 84 + 38 + (70 if has_any_delta else 8) + max_desc_lines * desc_lh + 38)
    card_h = max(340, min(card_h, y1 - y0 - (180 if (heading and takeaway) else 110)))

    heading_h = 68 if heading else 0
    takeaway_h = 92 if takeaway else 0
    group_h = heading_h + card_h + takeaway_h
    start_y = y0 + max(10, int(((y1 - y0) - group_h) * 0.46))

    cur_y = start_y
    if heading:
        ov_h = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dh = ImageDraw.Draw(ov_h)
        p_h = ease_out_cubic(smoothstep(0.05, 0.55, local_t))
        draw_text_shadow(
            dh,
            (cx, cur_y + (1.0 - p_h) * 14),
            heading,
            get_font("serif_heavy", 40),
            fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(252 * p_h)),
            anchor="ma",
        )
        img.alpha_composite(ov_h)
        cur_y += heading_h

    card_y0 = cur_y
    card_y1 = card_y0 + card_h

    for i, m in enumerate(items):
        p = ease_out_cubic(smoothstep(0.14 + i * 0.16, 0.76 + i * 0.16, local_t))
        if p <= 0.01:
            continue
        is_hi = bool(m.get("highlight", False))
        col = m.get("color", AMBER if is_hi else accent)
        bright = lerp_color(col, (255, 255, 255), 0.45)

        cx0 = x0 + i * (card_w + gap)
        dy_in = int((1.0 - p) * 24)
        box = (cx0, card_y0 + dy_in, cx0 + card_w, card_y1 + dy_in)

        img = draw_glass_card(
            img,
            box,
            radius=22,
            fill=(20, 31, 54, 224) if is_hi else (14, 22, 40, 208),
            border_color=col,
            border_alpha=195 if is_hi else 120,
            accent_top=col,
            alpha_scale=p,
        )

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        mid_x = (box[0] + box[2]) * 0.5

        # Subtle luminous indicator dot & micro-bar above label
        bar_w = int((64 if is_hi else 40) * p)
        d.rounded_rectangle(
            [mid_x - bar_w / 2, box[1] + 22, mid_x + bar_w / 2, box[1] + 26],
            radius=2,
            fill=(col[0], col[1], col[2], int(225 * p)),
        )

        # Label
        lbl_y = box[1] + 54
        d.text(
            (mid_x, lbl_y),
            str(m.get("label", "")),
            font=get_font("sans_bold", 24),
            fill=(208, 220, 238, int(248 * p)),
            anchor="mm",
        )

        # Animated count-up numeric value
        val_str = str(m.get("value", ""))
        if "target_num" in m and m["target_num"] is not None:
            cp = ease_out_cubic(smoothstep(0.24 + i * 0.16, 1.30 + i * 0.16, local_t))
            num = float(m["target_num"]) * cp
            fmt = str(m.get("num_fmt", "{:.1f}"))
            val_str = fmt.format(num) + str(m.get("unit", ""))
        elif m.get("unit"):
            val_str = f"{val_str}{m['unit']}"

        v_size = 76 if n <= 3 else 58
        f_val = get_font("serif_heavy", v_size)
        while v_size > 36 and d.textlength(val_str, font=f_val) > (card_w - 56):
            v_size -= 4
            f_val = get_font("serif_heavy", v_size)

        val_y = lbl_y + 72
        draw_text_shadow(
            d,
            (mid_x, val_y),
            val_str,
            f_val,
            fill=(bright[0], bright[1], bright[2], int(255 * p)),
            anchor="mm",
        )

        # Generous breathing gap between big number and delta pill
        delta = str(m.get("delta", ""))
        desc_y = val_y + 72
        if delta:
            img.alpha_composite(ov)
            pill_y = val_y + 78
            img = draw_badge(img, mid_x, pill_y, delta, col, font_size=19, alpha=p, pad_x=18, pad_y=7)
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            desc_y = pill_y + 42

        desc = str(m.get("desc", ""))
        if desc:
            draw_wrapped_text(
                d,
                (mid_x, desc_y),
                desc,
                f_desc,
                fill=(196, 210, 228, int(244 * p)),
                max_w=card_w - 64,
                line_gap=8.0,
                max_lines=3,
                align="center",
            )
        img.alpha_composite(ov)

    if takeaway:
        p_tk = ease_out_cubic(smoothstep(0.65, 1.25, local_t))
        if p_tk > 0.01:
            tk_y = min(y1 - 36, card_y1 + 56)
            img = draw_badge_rich(img, cx, tk_y, takeaway, accent, font_size=22, alpha=p_tk, pad_x=28, pad_y=12)

    return img


@register_shot(
    "split_compare",
    "双栏对比卡（传统 vs 新方法 / 优势 vs 局限）：内容驱动自适应双栏 + 宽裕居中 VS 徽章 + 错峰要点",
    "left={'title','subtitle','points','color'}, right={'title','subtitle','points','color'}, center_badge='VS', takeaway=''",
)
def shot_split_compare(
    local_t: float,
    duration: float,
    left: Dict[str, Any],
    right: Dict[str, Any],
    center_badge: str = "VS",
    takeaway: str = "",
    accent: ColorRGB = AMBER,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    **_extra,
) -> Image.Image:
    l_col: ColorRGB = left.get("color", CORAL)
    r_col: ColorRGB = right.get("color", EMERALD)
    img = _make_stage_base(local_t, r_col, accent2=l_col, size=size, glow_pos=(0.68, 0.42), duration=duration)
    x0, y0, x1, y1 = get_safe_stage(size, has_header=has_header)
    w, h = size
    cx = (x0 + x1) // 2

    # Wide center gap (>= 96px) so the VS badge breathes with >= 18px clearance on both sides
    col_gap = 100
    card_w = (x1 - x0 - col_gap) // 2
    inner_w = card_w - 112

    f_pt = get_font("sans_bold", 23)
    f_bd = get_font("sans_med", 21)
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    bd_lh = _line_height(tmp, f_bd, 7.0)

    def _measure_side(side: Dict[str, Any]) -> Tuple[int, List[Tuple[str, List[str], int]]]:
        parsed = []
        tot = 128  # header + divider + top gap
        for pt in side.get("points", ()):
            if isinstance(pt, (tuple, list)) and len(pt) >= 2:
                pt_t, pt_b = str(pt[0]), str(pt[1])
            elif isinstance(pt, dict):
                pt_t, pt_b = str(pt.get("title", "")), str(pt.get("body", ""))
            else:
                pt_t, pt_b = str(pt), ""
            lns = wrap_text_balanced(tmp, pt_b, f_bd, inner_w)[:3] if pt_b else []
            ih = (38 if pt_t else 0) + int(len(lns) * bd_lh) + 32
            parsed.append((pt_t, lns, ih))
            tot += ih + 16
        return tot + 14, parsed

    lh_px, l_parsed = _measure_side(left)
    rh_px, r_parsed = _measure_side(right)
    takeaway_reserve = 96 if takeaway else 12
    avail_h = (y1 - y0) - takeaway_reserve
    card_h = min(avail_h - 12, max(lh_px, rh_px, 360))
    group_h = card_h + takeaway_reserve
    card_y0 = y0 + max(8, int(((y1 - y0) - group_h) * 0.45))
    card_y1 = card_y0 + card_h

    sides = [
        (left, l_parsed, l_col, (x0, card_y0, x0 + card_w, card_y1), 0.08, "×"),
        (right, r_parsed, r_col, (x0 + card_w + col_gap, card_y0, x1, card_y1), 0.30, "✓"),
    ]

    for side, parsed_pts, col, box, delay, default_icon in sides:
        p = ease_out_cubic(smoothstep(delay, delay + 0.58, local_t))
        if p <= 0.01:
            continue
        img = draw_glass_card(
            img,
            box,
            radius=22,
            fill=(14, 22, 38, 220),
            border_color=col,
            border_alpha=160,
            accent_top=col,
            alpha_scale=p,
        )
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        bx0, by0, bx1, by1 = box
        bright = lerp_color(col, (255, 255, 255), 0.44)

        d.rounded_rectangle([bx0 + 28, by0 + 26, bx0 + 35, by0 + 88], radius=3, fill=(col[0], col[1], col[2], int(248 * p)))
        draw_text_shadow(
            d,
            (bx0 + 50, by0 + 24),
            str(side.get("title", "")),
            get_font("serif_heavy", 32),
            fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(255 * p)),
            anchor="la",
        )
        if side.get("subtitle"):
            d.text(
                (bx0 + 50, by0 + 68),
                str(side["subtitle"]),
                font=get_font("sans_med", 20),
                fill=(bright[0], bright[1], bright[2], int(240 * p)),
                anchor="la",
            )
        d.line([(bx0 + 28, by0 + 106), (bx1 - 28, by0 + 106)], fill=(col[0], col[1], col[2], int(85 * p)), width=1)

        cur_y = by0 + 126
        icon_char = str(side.get("icon", default_icon))
        f_ico = get_font("sans_bold", 17)

        for idx, (pt_t, lns, item_h) in enumerate(parsed_pts):
            pp = ease_out_cubic(smoothstep(delay + 0.24 + idx * 0.20, delay + 0.72 + idx * 0.20, local_t))
            if pp <= 0.01 or cur_y + item_h > by1 - 10:
                continue

            d.rounded_rectangle(
                [bx0 + 26, cur_y, bx1 - 26, cur_y + item_h],
                radius=14,
                fill=(col[0] // 7 + 13, col[1] // 7 + 17, col[2] // 7 + 26, int(168 * pp)),
                outline=(col[0], col[1], col[2], int(115 * pp)),
                width=1,
            )
            # Crisp circular status marker
            icx, icy = bx0 + 52, cur_y + 28
            d.ellipse(
                [icx - 13, icy - 13, icx + 13, icy + 13],
                fill=(col[0] // 4, col[1] // 4, col[2] // 4, int(230 * pp)),
                outline=(col[0], col[1], col[2], int(235 * pp)),
                width=2,
            )
            d.text((icx, icy), icon_char, font=f_ico, fill=(bright[0], bright[1], bright[2], int(255 * pp)), anchor="mm")

            ty = cur_y + 16
            if pt_t:
                d.text((bx0 + 78, ty), pt_t, font=f_pt, fill=(248, 250, 255, int(255 * pp)), anchor="la")
                ty += 36
            for ln in lns:
                d.text((bx0 + 78, ty), ln, font=f_bd, fill=(204, 218, 236, int(246 * pp)), anchor="la")
                ty += int(bd_lh)
            cur_y += item_h + 16

        img.alpha_composite(ov)

    if center_badge:
        p_vs = ease_out_back(smoothstep(0.28, 0.82, local_t))
        if p_vs > 0.01:
            # Align vertically with the points body region
            cy_mid = card_y0 + 106 + (card_y1 - (card_y0 + 106)) * 0.5
            img = draw_badge(img, cx, cy_mid, center_badge, accent, font_size=22, alpha=clamp(p_vs), pad_x=16, pad_y=11)

    if takeaway:
        p_tk = ease_out_cubic(smoothstep(0.72, 1.30, local_t))
        if p_tk > 0.01:
            tk_y = min(y1 - 34, card_y1 + 54)
            img = draw_badge_rich(img, cx, tk_y, takeaway, accent, font_size=22, alpha=p_tk, pad_x=28, pad_y=11)

    return img


@register_shot(
    "figure_spotlight",
    "论文图表/截图聚焦解读卡：左洁白画板（含局部裁剪+防碰撞脉动聚焦框）+ 右侧高对比内容自适应要点栈",
    "image_path, figure_title='', figure_tag='', points=[(title,body)], focus_boxes=[{'rel_box','label','label_pos'}], summary='', active_idx=None, crop_frac=None",
)
def shot_figure_spotlight(
    local_t: float,
    duration: float,
    image_path: Union[str, Path],
    figure_title: str = "",
    figure_tag: str = "FIGURE",
    sidebar_heading: str = "关键解读",
    points: Sequence[Tuple[str, str]] = (),
    focus_boxes: Sequence[Dict[str, Any]] = (),
    summary: str = "",
    active_idx: Optional[int] = None,
    crop_frac: Optional[Tuple[float, float, float, float]] = None,
    dark_plate: bool = False,
    accent: ColorRGB = AMBER,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    **_extra,
) -> Image.Image:
    img = _make_stage_base(local_t, accent, size=size, glow_pos=(0.30, 0.45), duration=duration)
    x0, y0, x1, y1 = get_safe_stage(size, has_header=has_header)
    w, h = size
    stage_w = x1 - x0

    fig_w = int(stage_w * 0.60)
    gap = 28
    fig_box = (x0, y0 + 10, x0 + fig_w, y1 - 10)
    sx0, sx1 = x0 + fig_w + gap, x1

    p_fig = ease_out_cubic(smoothstep(0.05, 0.55, local_t))
    img, img_rect = draw_figure_plate(
        img,
        image_path=image_path,
        box=fig_box,
        title=figure_title,
        tag=figure_tag,
        accent=accent,
        alpha=p_fig,
        crop_frac=crop_frac,
        dark_plate=dark_plate,
    )

    n_pts = max(1, len(points))
    if active_idx is None:
        auto_idx = min(n_pts - 1, int(clamp(local_t / max(0.1, duration), 0.0, 0.999) * n_pts))
    else:
        auto_idx = int(active_idx)

    if focus_boxes:
        for idx, fb in enumerate(focus_boxes):
            is_target = fb.get("always", False) or (idx == min(auto_idx, len(focus_boxes) - 1))
            if not is_target:
                continue
            p_fb = ease_out_cubic(smoothstep(0.35, 0.80, local_t))
            img = draw_focus_box(
                img,
                img_rect,
                rel_box=tuple(fb["rel_box"]),
                label=str(fb.get("label", "")),
                color=fb.get("color", FOCUS_GOLD),
                alpha=p_fb,
                pulse_t=local_t,
                label_pos=str(fb.get("label_pos", "top")),
            )

    # Content-fitted right sidebar with accessible contrast on both active & inactive items
    p_side = ease_out_cubic(smoothstep(0.18, 0.72, local_t))
    if p_side > 0.01:
        tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        f_it = get_font("sans_bold", 23)
        f_bd = get_font("sans_med", 21)
        bd_lh = _line_height(tmp, f_bd, 7.0)
        inner_w = (sx1 - sx0) - 76

        parsed_pts = []
        tot_h = 92  # heading + divider
        for pt in points:
            pt_t, pt_b = (str(pt[0]), str(pt[1])) if isinstance(pt, (tuple, list)) else (str(pt.get("title", "")), str(pt.get("body", "")))
            lns = wrap_text_balanced(tmp, pt_b, f_bd, inner_w)[:4]
            bh = 44 + int(len(lns) * bd_lh) + 28
            parsed_pts.append((pt_t, lns, bh))
            tot_h += bh + 16
        if summary:
            tot_h += 76
        tot_h += 14

        max_side_h = (y1 - y0) - 20
        side_h = min(max_side_h, max(360, tot_h))
        sy0 = y0 + 10 + max(0, (max_side_h - side_h) // 2)
        sy1 = sy0 + side_h
        side_box = (sx0, sy0, sx1, sy1)

        img = draw_glass_card(
            img,
            side_box,
            radius=20,
            fill=(14, 22, 38, 220),
            border_color=accent,
            border_alpha=135,
            accent_top=accent,
            alpha_scale=p_side,
        )
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        draw_text_shadow(
            d,
            (sx0 + 28, sy0 + 26),
            sidebar_heading,
            get_font("serif_heavy", 29),
            fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(255 * p_side)),
            anchor="la",
        )
        d.line([(sx0 + 26, sy0 + 72), (sx1 - 26, sy0 + 72)], fill=(accent[0], accent[1], accent[2], int(90 * p_side)), width=1)

        cur_y = sy0 + 90
        limit_y = sy1 - (84 if summary else 16)
        for idx, (pt_t, lns, bh) in enumerate(parsed_pts):
            if cur_y + bh > limit_y:
                break
            is_act = idx == auto_idx
            # Keep inactive cards clearly legible (>= 4.5:1 contrast) while active card pops unmistakably
            card_bg = (
                (accent[0] // 5 + 16, accent[1] // 5 + 20, accent[2] // 5 + 30, int(218 * p_side))
                if is_act
                else (20, 30, 48, int(172 * p_side))
            )
            card_out = (accent[0], accent[1], accent[2], int((235 if is_act else 95) * p_side))
            d.rounded_rectangle([sx0 + 22, cur_y, sx1 - 22, cur_y + bh], radius=14, fill=card_bg, outline=card_out, width=2 if is_act else 1)
            if is_act:
                d.rounded_rectangle([sx0 + 22, cur_y + 10, sx0 + 29, cur_y + bh - 10], radius=3, fill=(accent[0], accent[1], accent[2], int(252 * p_side)))

            t_col = (255, 248, 224, int(255 * p_side)) if is_act else (210, 222, 238, int(242 * p_side))
            b_col = (232, 240, 250, int(250 * p_side)) if is_act else (178, 194, 214, int(235 * p_side))
            d.text((sx0 + 42, cur_y + 16), pt_t, font=f_it, fill=t_col, anchor="la")
            ty = cur_y + 52
            for ln in lns:
                d.text((sx0 + 42, ty), ln, font=f_bd, fill=b_col, anchor="la")
                ty += int(bd_lh)
            cur_y += bh + 16

        img.alpha_composite(ov)
        if summary:
            img = draw_badge_rich(img, (sx0 + sx1) * 0.5, sy1 - 42, summary, accent, font_size=19, alpha=p_side, pad_x=20, pad_y=9)

    return img


@register_shot(
    "step_pipeline",
    "方法流程/原理步骤流：3~5 步内容自适应玻璃卡片 + 舒展发光贝塞尔连线 + 可选底部闭环回线 + 比喻横幅",
    "steps=[(title, body), ...], heading='', metaphor='', loop_label='', active_step=None, accent=EMERALD",
)
def shot_step_pipeline(
    local_t: float,
    duration: float,
    steps: Sequence[Tuple[str, str]],
    heading: str = "",
    metaphor: str = "",
    loop_label: str = "",
    active_step: Optional[int] = None,
    accent: ColorRGB = EMERALD,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    **_extra,
) -> Image.Image:
    img = _make_stage_base(local_t, accent, size=size, glow_pos=(0.50, 0.48), duration=duration)
    x0, y0, x1, y1 = get_safe_stage(size, has_header=has_header)
    w, h = size
    cx = (x0 + x1) * 0.5
    bright = lerp_color(accent, (255, 255, 255), 0.45)

    step_list = list(steps[:5])
    n = max(1, len(step_list))
    auto_active = (
        min(n - 1, int(clamp(local_t / max(0.1, duration), 0.0, 0.999) * n))
        if active_step is None
        else int(active_step)
    )

    # Generous inter-card gap so Bezier connectors show a real graceful arc
    gap = 68 if n <= 4 else 46
    card_w = int(((x1 - x0) - gap * (n - 1)) / n)
    f_st = get_font("serif_heavy", 26 if n <= 4 else 22)
    f_sb = get_font("sans_med", 21 if n <= 4 else 18)
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    st_lh = _line_height(tmp, f_st, 6.0)
    sb_lh = _line_height(tmp, f_sb, 8.0)

    # Content-fitted card height (no giant half-empty boxes)
    max_t_lines = 1
    max_b_lines = 1
    for st in step_list:
        st_t, st_b = (str(st[0]), str(st[1])) if isinstance(st, (tuple, list)) else (str(st.get("title", "")), str(st.get("body", "")))
        max_t_lines = max(max_t_lines, len(wrap_text_balanced(tmp, st_t, f_st, card_w - 44)[:2]))
        max_b_lines = max(max_b_lines, len(wrap_text_balanced(tmp, st_b, f_sb, card_w - 48)[:5]))

    card_h = int(34 + 52 + 20 + max_t_lines * st_lh + 22 + max_b_lines * sb_lh + 34)
    card_h = max(250, min(card_h, 380))

    heading_h = 58 if heading else 0
    metaphor_h = 68 if metaphor else 0
    loop_h = 135 if loop_label else 16
    group_h = heading_h + metaphor_h + 18 + card_h + loop_h
    cur_y = y0 + max(8, int(((y1 - y0) - group_h) * 0.45))

    if heading:
        ov_h = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dh = ImageDraw.Draw(ov_h)
        p_h = ease_out_cubic(smoothstep(0.05, 0.50, local_t))
        draw_text_shadow(
            dh,
            (cx, cur_y),
            heading,
            get_font("serif_heavy", 38),
            fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(252 * p_h)),
            anchor="ma",
        )
        img.alpha_composite(ov_h)
        cur_y += heading_h

    if metaphor:
        p_m = ease_out_cubic(smoothstep(0.12, 0.65, local_t))
        img = draw_badge_rich(img, cx, cur_y + 22, f"核心直觉：{metaphor}", accent, font_size=21, alpha=p_m, pad_x=24, pad_y=10)
        cur_y += metaphor_h

    card_y0 = cur_y + 18
    card_y1 = card_y0 + card_h
    mid_y = (card_y0 + card_y1) * 0.5

    # Horizontal curved glowing Bezier connectors
    for i in range(n - 1):
        p_beam = ease_in_out_cubic(smoothstep(0.30 + i * 0.22, 0.85 + i * 0.22, local_t))
        sx = x0 + i * (card_w + gap) + card_w + 4
        ex = x0 + (i + 1) * (card_w + gap) - 6
        is_lit = i < auto_active
        img = draw_bezier_beam(
            img,
            (sx, mid_y),
            ((sx + ex) * 0.5, mid_y - 26),
            (ex, mid_y),
            accent,
            progress=p_beam,
            t=local_t,
            alpha=1.0 if is_lit else 0.78,
        )

    # Optional closed-loop return arc beneath the step cards
    if loop_label and n >= 2:
        p_loop = ease_in_out_cubic(smoothstep(0.65, 1.35, local_t))
        if p_loop > 0.02:
            last_cx = x0 + (n - 1) * (card_w + gap) + card_w * 0.5
            first_cx = x0 + card_w * 0.5
            arc_y = min(y1 - 22, card_y1 + 116)
            img = draw_bezier_beam(
                img,
                (last_cx, card_y1 + 10),
                (cx, arc_y + 24),
                (first_cx, card_y1 + 10),
                accent,
                progress=p_loop,
                t=local_t,
                alpha=0.92,
            )
            img = draw_badge_rich(
                img,
                cx,
                min(y1 - 36, card_y1 + 78),
                f"←  {loop_label}",
                accent,
                font_size=20,
                alpha=p_loop,
                pad_x=24,
                pad_y=9,
            )

    for i, st in enumerate(step_list):
        st_t, st_b = (str(st[0]), str(st[1])) if isinstance(st, (tuple, list)) else (str(st.get("title", "")), str(st.get("body", "")))
        p = ease_out_cubic(smoothstep(0.10 + i * 0.18, 0.68 + i * 0.18, local_t))
        if p <= 0.01:
            continue
        is_cur = i == auto_active
        is_done = i <= auto_active

        bx0 = x0 + i * (card_w + gap)
        lift = -8 if is_cur else 0
        dy_in = int((1.0 - p) * 22) + lift
        by0 = card_y0 + dy_in
        by1 = card_y1 + dy_in

        img = draw_glass_card(
            img,
            (bx0, by0, bx0 + card_w, by1),
            radius=20,
            fill=(18, 32, 54, 228) if is_cur else (15, 24, 42, 212),
            border_color=accent,
            border_alpha=215 if is_cur else (130 if is_done else 100),
            accent_top=accent,
            alpha_scale=p,
        )

        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        card_cx = bx0 + card_w * 0.5

        # High-contrast step medallion (solid bright on active/done; dark-fill + bright rim + light text on pending)
        nr = 25
        ny = by0 + 50
        if is_done:
            d.ellipse([card_cx - nr, ny - nr, card_cx + nr, ny + nr], fill=(accent[0], accent[1], accent[2], int(242 * p)))
            num_col = (12, 18, 30, int(255 * p))
        else:
            d.ellipse(
                [card_cx - nr, ny - nr, card_cx + nr, ny + nr],
                fill=(20, 34, 54, int(240 * p)),
                outline=(accent[0], accent[1], accent[2], int(210 * p)),
                width=2,
            )
            num_col = (bright[0], bright[1], bright[2], int(250 * p))
        d.text((card_cx, ny), f"{i + 1:02d}", font=get_font("sans_bold", 20), fill=num_col, anchor="mm")

        tit_col = (250, 252, 255, int(255 * p)) if is_done else (216, 228, 244, int(244 * p))
        body_col = (212, 224, 240, int(248 * p)) if is_done else (182, 198, 218, int(236 * p))

        end_ty = draw_wrapped_text(
            d,
            (card_cx, ny + 44),
            st_t,
            f_st,
            fill=tit_col,
            max_w=card_w - 44,
            line_gap=6.0,
            max_lines=2,
            align="center",
            shadow=True,
        )
        draw_wrapped_text(
            d,
            (card_cx, end_ty + 16),
            st_b,
            f_sb,
            fill=body_col,
            max_w=card_w - 48,
            line_gap=8.0,
            max_lines=5,
            align="center",
        )
        img.alpha_composite(ov)

    return img


@register_shot(
    "formula_explainer",
    "数学公式/核心机理拆解卡：出版级正斜体智能混排公式舞台 + 内容自适应符号解码卡 + 结论胶囊",
    "formula_expr='', formula_fn=None, heading='', symbols=[(sym, meaning), ...], takeaway='', smart_math=True, accent=VIOLET",
)
def shot_formula_explainer(
    local_t: float,
    duration: float,
    formula_expr: str = "",
    formula_fn: Optional[Callable[[ImageDraw.ImageDraw, float, float, float], None]] = None,
    heading: str = "",
    symbols: Sequence[Tuple[str, str]] = (),
    takeaway: str = "",
    smart_math: bool = True,
    accent: ColorRGB = VIOLET,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    **_extra,
) -> Image.Image:
    img = _make_stage_base(local_t, accent, size=size, glow_pos=(0.50, 0.36), duration=duration)
    x0, y0, x1, y1 = get_safe_stage(size, has_header=has_header)
    w, h = size
    cx = (x0 + x1) * 0.5
    bright = lerp_color(accent, (255, 255, 255), 0.45)

    sym_list = list(symbols[:4])
    n = len(sym_list)
    sx0, sx1 = x0 + 32, x1 - 32
    sym_gap = 26
    sw = int(((sx1 - sx0) - sym_gap * max(0, n - 1)) / max(1, n))

    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    f_sym_desc = get_font("sans_med", 21)
    sym_lh = _line_height(tmp, f_sym_desc, 8.0)

    max_sym_lines = 1
    for item in sym_list:
        sym_v = str(item[1]) if isinstance(item, (tuple, list)) else str(item.get("meaning", ""))
        max_sym_lines = max(max_sym_lines, len(wrap_text_balanced(tmp, sym_v, f_sym_desc, sw - 64)[:4]))

    main_h = 248 if heading else 210
    sym_h = int(78 + max_sym_lines * sym_lh + 32) if sym_list else 0
    sym_h = max(168, min(sym_h, 240)) if sym_list else 0
    takeaway_h = 88 if takeaway else 0
    total_h = main_h + (30 + sym_h if sym_list else 0) + takeaway_h
    top_y = y0 + max(10, int(((y1 - y0) - total_h) * 0.46))

    p_card = ease_out_cubic(smoothstep(0.08, 0.65, local_t))
    main_box = (x0 + 56, top_y, x1 - 56, top_y + main_h)
    img = draw_glass_card(
        img,
        main_box,
        radius=24,
        fill=(15, 23, 42, 226),
        border_color=accent,
        border_alpha=180,
        accent_top=accent,
        alpha_scale=p_card,
    )

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    if heading:
        d.text(
            (cx, main_box[1] + 44),
            heading,
            font=get_font("sans_bold", 24),
            fill=(bright[0], bright[1], bright[2], int(248 * p_card)),
            anchor="mm",
        )

    f_cy = (main_box[1] + main_box[3]) * 0.5 + (20 if heading else 0)
    p_form = ease_out_cubic(smoothstep(0.24, 0.88, local_t))
    if formula_fn is not None:
        formula_fn(d, cx, f_cy, p_form)
    elif formula_expr:
        max_fw = (main_box[2] - main_box[0]) - 96
        f_sz = 54
        while f_sz > 26 and measure_rich_text(d, formula_expr, "math_it", f_sz, smart_math=smart_math) > max_fw:
            f_sz -= 2
        draw_rich_text(
            d,
            (cx, f_cy),
            formula_expr,
            "math_it",
            f_sz,
            (TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(255 * p_form)),
            anchor="mm",
            smart_math=smart_math,
        )
    img.alpha_composite(ov)

    cur_bottom = main_box[3]
    if sym_list:
        sy0 = main_box[3] + 30
        sy1 = sy0 + sym_h
        cur_bottom = sy1

        for i, item in enumerate(sym_list):
            sym_k, sym_v = (str(item[0]), str(item[1])) if isinstance(item, (tuple, list)) else (str(item.get("symbol", "")), str(item.get("meaning", "")))
            ps = ease_out_cubic(smoothstep(0.42 + i * 0.16, 0.96 + i * 0.16, local_t))
            if ps <= 0.01:
                continue
            bx0 = sx0 + i * (sw + sym_gap)
            dy_in = int((1.0 - ps) * 18)
            box = (bx0, sy0 + dy_in, bx0 + sw, sy1 + dy_in)
            img = draw_glass_card(img, box, radius=18, fill=(14, 22, 38, 212), border_color=accent, border_alpha=125, accent_top=accent, alpha_scale=ps)

            ov2 = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d2 = ImageDraw.Draw(ov2)
            mcx = (box[0] + box[2]) * 0.5
            draw_rich_text(
                d2,
                (mcx, box[1] + 44),
                sym_k,
                "math_bold",
                34,
                (bright[0], bright[1], bright[2], int(255 * ps)),
                anchor="mm",
                smart_math=smart_math,
            )
            draw_wrapped_text(
                d2,
                (mcx, box[1] + 84),
                sym_v,
                f_sym_desc,
                fill=(202, 216, 234, int(246 * ps)),
                max_w=sw - 64,
                line_gap=8.0,
                max_lines=4,
                align="center",
            )
            img.alpha_composite(ov2)

    if takeaway:
        p_tk = ease_out_cubic(smoothstep(0.80, 1.38, local_t))
        if p_tk > 0.01:
            tk_y = min(y1 - 36, cur_bottom + 54)
            img = draw_badge_rich(img, cx, tk_y, takeaway, accent, font_size=22, alpha=p_tk, pad_x=28, pad_y=11)

    return img


@register_shot(
    "quote_takeaway",
    "金句/结论收束卡：内容自适应杂志卡片 + 紧邻正文装饰引号 + 均衡断行金句 + 底部要点胶囊",
    "quote, attribution='', bullets=(), eyebrow='CORE TAKEAWAY', accent=AMBER",
)
def shot_quote_takeaway(
    local_t: float,
    duration: float,
    quote: str,
    attribution: str = "",
    bullets: Sequence[str] = (),
    eyebrow: str = "CORE TAKEAWAY",
    accent: ColorRGB = AMBER,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
    **_extra,
) -> Image.Image:
    img = _make_stage_base(local_t, accent, size=size, glow_pos=(0.50, 0.45), duration=duration)
    x0, y0, x1, y1 = get_safe_stage(size, has_header=has_header)
    w, h = size
    cx = (x0 + x1) * 0.5
    p_card = ease_out_cubic(smoothstep(0.08, 0.68, local_t))
    p_txt = ease_out_cubic(smoothstep(0.22, 0.90, local_t))
    p_bul = ease_out_cubic(smoothstep(0.62, 1.25, local_t))

    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    card_w = min(x1 - x0 - 180, 1420)
    q_max_w = min(card_w - 220, 1140)
    f_q = get_font("serif_heavy", 44)
    q_lines = wrap_text_balanced(tmp, quote, f_q, q_max_w)
    if len(q_lines) > 3:
        f_q = get_font("serif_heavy", 37)
        q_lines = wrap_text_balanced(tmp, quote, f_q, q_max_w)

    q_lines = q_lines[:4]
    line_h = 62 if len(q_lines) <= 3 else 52
    block_h = len(q_lines) * line_h
    card_h = int(96 + block_h + (74 if attribution else 44) + 38)
    card_h = max(300, min(card_h, (y1 - y0) - (136 if bullets else 40)))

    bul_h = 98 if bullets else 0
    total_h = card_h + bul_h
    cy0 = y0 + max(18, int(((y1 - y0) - total_h) * 0.45))
    card_box = (int(cx - card_w * 0.5), cy0, int(cx + card_w * 0.5), cy0 + card_h)

    img = draw_glass_card(
        img,
        card_box,
        radius=26,
        fill=(14, 22, 40, 222),
        border_color=accent,
        border_alpha=170,
        accent_top=accent,
        alpha_scale=p_card,
    )

    if eyebrow and p_card > 0.01:
        img = draw_badge(img, cx, card_box[1], eyebrow, accent, font_size=19, alpha=p_card, pad_x=22, pad_y=8)

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    qy = (card_box[1] + card_box[3]) * 0.5 - block_h * 0.5 - (14 if attribution else 0) + (1.0 - p_txt) * 16
    first_w = d.textlength(q_lines[0], font=f_q) if q_lines else 0.0
    # Anchor decorative quote glyph cleanly to top-left of the actual first line with ~14px clearance
    qmark_x = max(card_box[0] + 24, cx - first_w * 0.5 - 106)
    qmark_y = max(card_box[1] + 20, qy - 62)
    d.text(
        (qmark_x, qmark_y),
        "“",
        font=get_font("serif_heavy", 104),
        fill=(accent[0], accent[1], accent[2], int(125 * p_card)),
        anchor="la",
    )

    for idx, ln in enumerate(q_lines):
        lp = ease_out_cubic(smoothstep(0.22 + idx * 0.14, 0.85 + idx * 0.14, local_t))
        draw_text_shadow(
            d,
            (cx, qy + idx * line_h),
            ln,
            f_q,
            fill=(TEXT_MAIN[0], TEXT_MAIN[1], TEXT_MAIN[2], int(255 * lp)),
            anchor="ma",
        )

    if attribution:
        d.text(
            (cx, card_box[3] - 42),
            f"—  {attribution}",
            font=get_font("sans_med", 22),
            fill=(accent[0], accent[1], accent[2], int(242 * p_txt)),
            anchor="mm",
        )

    img.alpha_composite(ov)

    if bullets and p_bul > 0.01:
        by = min(y1 - 38, card_box[3] + 58) + (1.0 - p_bul) * 14
        img = _draw_badge_row(img, cx, by, list(bullets[:3]), accent, max_row_w=card_w, font_size=20, alpha=p_bul, pad_x=22, pad_y=10)

    return img


# ---------------------------------------------------------------------------
# 3Blue1Brown-Style Frameless Pitch-Black Cinema Primitives & Shot Recipes
# ---------------------------------------------------------------------------


def make_pitch_black_bg(size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H)) -> Image.Image:
    """Create a pure pitch-black void canvas (zero grid, zero card clutter) for 3B1B-style visual storytelling."""
    return Image.new("RGBA", size, (0, 0, 0, 255))


@lru_cache(maxsize=16)
def _shaded_sphere_sprite(radius: int, color: ColorRGB) -> Image.Image:
    """Pre-render an anti-aliased 3D-lit sphere sprite with soft diffuse shading and crisp specular dot."""
    d = max(6, radius * 2 + 2)
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    c = (d - 1) * 0.5
    nx = (xx - c) / max(1.0, float(radius))
    ny = (yy - c) / max(1.0, float(radius))
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    # Key light from upper-left-front
    lx, ly, lz = -0.38, -0.45, 0.81
    diff = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    shade = 0.28 + 0.72 * (diff ** 0.85)
    # Specular highlight
    hx, hy, hz = -0.22, -0.28, 0.93
    spec = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0) ** 14.0

    edge_aa = np.clip((1.0 - np.sqrt(np.maximum(0.0, r2))) * radius * 1.4, 0.0, 1.0)
    rgba = np.zeros((d, d, 4), dtype=np.uint8)
    for ch_i in range(3):
        val = color[ch_i] * shade + 255.0 * spec * 0.55
        rgba[:, :, ch_i] = np.clip(val, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.where(inside, np.clip(edge_aa * 255.0, 0, 255), 0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def draw_wireframe_cube_3d(
    img: Image.Image,
    center: Tuple[float, float],
    scale: float = 250.0,
    yaw: float = 0.48,
    pitch: float = 0.24,
    edge_color: ColorRGB = (118, 206, 248),
    particles: Optional[Sequence[Tuple[float, float, float, ColorRGB]]] = None,
    particle_radius: float = 9.0,
    alpha: float = 1.0,
) -> Image.Image:
    """
    Draw a crisp 3D perspective wireframe cube on a dark stage with optional depth-sorted
    3D-shaded spherical particles inside (inspired by 3Blue1Brown's Maxwell velocity box / Bernoulli urn).
    Particle coords are normalized in `[-1, 1]^3`.
    """
    alpha = clamp(alpha)
    if alpha <= 0.01:
        return img

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam_dist = 4.2

    def project(x: float, y: float, z: float) -> Tuple[float, float, float]:
        # Yaw around Y, pitch around X
        rx = x * cy + z * sy
        rz = -x * sy + z * cy
        ry = y * cp - rz * sp
        rz2 = y * sp + rz * cp
        persp = cam_dist / max(0.8, cam_dist - rz2)
        sx = center[0] + rx * scale * persp
        sy_px = center[1] - ry * scale * persp
        return sx, sy_px, rz2

    verts = [(sx, sy_v, sz) for sx in (-1.0, 1.0) for sy_v in (-1.0, 1.0) for sz in (-1.0, 1.0)]
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    proj_v = [project(*v) for v in verts]

    # Split edges into back edges (drawn behind particles) and front edges (drawn after)
    back_edges = []
    front_edges = []
    for a, b in edges:
        z_avg = 0.5 * (proj_v[a][2] + proj_v[b][2])
        if z_avg < 0.0:
            back_edges.append((a, b, z_avg))
        else:
            front_edges.append((a, b, z_avg))

    # 2x supersampled localized anti-aliased edge drawing (silky Manim/Cairo-grade lines, zero jaggies)
    xs_v = [p[0] for p in proj_v]
    ys_v = [p[1] for p in proj_v]
    bx0 = max(0, int(math.floor(min(xs_v) - 18)))
    by0 = max(0, int(math.floor(min(ys_v) - 18)))
    bx1 = min(img.size[0], int(math.ceil(max(xs_v) + 18)))
    by1 = min(img.size[1], int(math.ceil(max(ys_v) + 18)))
    cw, ch = max(2, bx1 - bx0), max(2, by1 - by0)

    def _draw_aa_edges(edge_list, line_alpha: int, line_w: int):
        hi = Image.new("RGBA", (cw * 2, ch * 2), (0, 0, 0, 0))
        dh = ImageDraw.Draw(hi)
        col = (edge_color[0], edge_color[1], edge_color[2], line_alpha)
        for a, b, _ in edge_list:
            p0 = ((proj_v[a][0] - bx0) * 2.0, (proj_v[a][1] - by0) * 2.0)
            p1 = ((proj_v[b][0] - bx0) * 2.0, (proj_v[b][1] - by0) * 2.0)
            dh.line([p0, p1], fill=col, width=line_w * 2)
        lo = hi.resize((cw, ch), Image.Resampling.LANCZOS)
        img.alpha_composite(lo, dest=(bx0, by0))

    _draw_aa_edges(back_edges, int(125 * alpha), 2)

    if particles:
        projected_pts = []
        for px, py, pz, pcol in particles:
            sx, sy_px, rz = project(px, py, pz)
            projected_pts.append((rz, sx, sy_px, pcol))
        projected_pts.sort(key=lambda item: item[0])
        for rz, sx, sy_px, pcol in projected_pts:
            depth_scale = clamp((cam_dist / max(0.8, cam_dist - rz)), 0.72, 1.32)
            rad = max(3, int(round(particle_radius * depth_scale)))
            depth_dim = clamp(0.68 + 0.32 * ((rz + 1.2) / 2.4), 0.58, 1.0)
            c_lit = (int(pcol[0] * depth_dim), int(pcol[1] * depth_dim), int(pcol[2] * depth_dim))
            spr = _shaded_sphere_sprite(rad, c_lit)
            if alpha < 0.99:
                spr = spr.copy()
                spr.putalpha(spr.getchannel("A").point(lambda v: int(v * alpha)))
            dx = int(round(sx - spr.width * 0.5))
            dy = int(round(sy_px - spr.height * 0.5))
            if -spr.width < dx < img.size[0] and -spr.height < dy < img.size[1]:
                img.alpha_composite(spr, dest=(dx, dy))

    _draw_aa_edges(front_edges, int(238 * alpha), 3)
    return img


@register_shot(
    "portrait_math_split",
    "3Blue1Brown 极简无框人物+数学对半舞台：无边框羽化油画肖像 + 衬线生卒年 + 对侧纯黑公式/曲线/提问",
    "portrait_path, name, years='', side='left', formula='', color_map=None, prompt_text='', custom_fn=None, crop_bottom=0.0, warm_sepia=0.0",
)
def shot_portrait_math_split(
    local_t: float,
    duration: float,
    portrait_path: Union[str, Path],
    name: str,
    years: str = "",
    side: str = "left",
    formula: str = "",
    color_map: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    prompt_text: str = "",
    custom_fn: Optional[Callable[[Image.Image, float, float, Tuple[int, int, int, int]], Image.Image]] = None,
    crop_top: float = 0.0,
    crop_bottom: float = 0.0,
    headroom_pad: float = 0.14,
    warm_sepia: float = 0.0,
    formula_size: int = 56,
    formula_y_frac: float = 0.44,
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    **_extra,
) -> Image.Image:
    w, h = size
    img = make_pitch_black_bg(size)
    p_in = ease_out_cubic(smoothstep(0.05, 0.75, local_t))
    prog = clamp(local_t / max(0.1, duration))

    img = draw_feathered_portrait_half(
        img,
        image_path=portrait_path,
        side=side,
        name=name,
        years=years,
        progress=prog,
        alpha=p_in,
        crop_top=crop_top,
        crop_bottom=crop_bottom,
        headroom_pad=headroom_pad,
        warm_sepia=warm_sepia,
    )

    # Opposite pure-black math stage region
    stage_box = (int(w * 0.50), 60, w - 56, h - 130) if side == "left" else (56, 60, int(w * 0.50), h - 130)
    scx = (stage_box[0] + stage_box[2]) * 0.5

    if custom_fn is not None:
        img = custom_fn(img, local_t, duration, stage_box)

    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    if formula:
        p_f = ease_out_cubic(smoothstep(0.35, 1.05, local_t))
        if p_f > 0.01:
            max_fw = (stage_box[2] - stage_box[0]) - 36
            fsz = formula_size
            while fsz > 28 and measure_math_expr(d, formula, fsz)[0] > max_fw:
                fsz -= 2
            draw_math_expr(
                d,
                (scx, h * formula_y_frac),
                formula,
                size=fsz,
                fill=(248, 250, 252, int(255 * p_f)),
                anchor="mm",
                color_map=color_map,
            )

    if prompt_text:
        p_q = ease_out_cubic(smoothstep(0.75, 1.45, local_t))
        if p_q > 0.01:
            f_q = get_font("math", 46) if prompt_text.isascii() else get_font("serif_heavy", 42)
            draw_wrapped_text(
                d,
                (scx, h * (formula_y_frac + 0.16)),
                prompt_text,
                f_q,
                fill=(242, 244, 248, int(250 * p_q)),
                max_w=(stage_box[2] - stage_box[0]) - 60,
                line_gap=14.0,
                max_lines=3,
                align="center",
            )

    img.alpha_composite(ov)
    return img


@register_shot(
    "minimal_thesis",
    "纯黑极简电影开场/核心命题：零卡片零边框，纯粹衬线排版 + 可选语义着色真分式 + 极细发光视觉线",
    "title, subtitle='', formula='', color_map=None, accent=CERULEAN",
)
def shot_minimal_thesis(
    local_t: float,
    duration: float,
    title: str,
    subtitle: str = "",
    formula: str = "",
    color_map: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    accent: ColorRGB = (118, 206, 248),
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    **_extra,
) -> Image.Image:
    w, h = size
    cx = w * 0.5
    img = make_pitch_black_bg(size)
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    p_tit = ease_out_cubic(smoothstep(0.10, 0.85, local_t))
    p_line = ease_in_out_cubic(smoothstep(0.45, 1.15, local_t))
    p_form = ease_out_cubic(smoothstep(0.55, 1.25, local_t))
    p_sub = ease_out_cubic(smoothstep(0.80, 1.45, local_t))

    f_tit = get_font("serif_heavy", 68)
    tit_y = h * (0.28 if formula else 0.36) + (1.0 - p_tit) * 20
    end_y = draw_wrapped_text(
        d,
        (cx, tit_y),
        title,
        f_tit,
        fill=(248, 250, 252, int(255 * p_tit)),
        max_w=w * 0.78,
        line_gap=16.0,
        max_lines=2,
        align="center",
    )

    rule_y = end_y + 24
    hw = 220 * p_line
    if hw > 2:
        d.line([(cx - hw, rule_y), (cx + hw, rule_y)], fill=(accent[0], accent[1], accent[2], int(215 * p_line)), width=2)

    cur_y = rule_y + 38
    if formula and p_form > 0.01:
        fsz = 60
        while fsz > 30 and measure_math_expr(d, formula, fsz)[0] > w * 0.82:
            fsz -= 2
        _, fh = draw_math_expr(
            d,
            (cx, cur_y + 66),
            formula,
            size=fsz,
            fill=(248, 250, 252, int(255 * p_form)),
            anchor="mm",
            color_map=color_map,
        )
        cur_y += fh + 56

    if subtitle and p_sub > 0.01:
        draw_wrapped_text(
            d,
            (cx, cur_y + 12 + (1.0 - p_sub) * 14),
            subtitle,
            get_font("sans_med", 30),
            fill=(190, 200, 214, int(242 * p_sub)),
            max_w=w * 0.70,
            line_gap=12.0,
            max_lines=2,
            align="center",
        )

    img.alpha_composite(ov)
    return img


def render_shot(
    shot_type: str,
    local_t: float,
    duration: float,
    params: Optional[Dict[str, Any]] = None,
    camera: Optional[Union[CameraRig, str]] = "breathe",
    size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
    has_header: bool = True,
) -> Image.Image:
    """Render any registered shot recipe card by name and apply the anti-slideshow CameraRig."""
    if shot_type not in SHOT_REGISTRY:
        avail = ", ".join(sorted(SHOT_REGISTRY.keys()))
        raise KeyError(f"Unknown shot recipe {shot_type!r}. Available shots: {avail}")
    fn = SHOT_REGISTRY[shot_type]["fn"]
    kwargs = dict(params or {})
    kwargs.setdefault("size", size)
    kwargs.setdefault("has_header", has_header)
    img = fn(local_t, duration, **kwargs)
    return apply_camera_rig(img, local_t, duration, rig=camera)


# ---------------------------------------------------------------------------
# Declarative Shotbook Timeline Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class ShotSpec:
    """One declarative shot entry inside a Shotbook timeline."""

    shot_id: str
    shot_type: str
    duration: float
    params: Dict[str, Any] = field(default_factory=dict)
    chapter_tag: str = ""
    chapter_title: str = ""
    accent: ColorRGB = AMBER
    camera: Optional[Union[CameraRig, str]] = "breathe"
    show_header: bool = True
    transition_in: float = 0.35
    transition_out: float = 0.35


class Shotbook:
    """
    Declarative multi-shot timeline engine built on cinekit shot recipe cards.
    Automatically handles:
    - Exact start/end timestamps per shot
    - Anti-slideshow CameraRig applied beneath HUD chrome
    - Silky dip-to-dark transitions between shots
    - Cinema progress rail, chapter header, and audio_manifest subtitle sync
    - Automatic representative QA preview beat extraction (`sample_beats()`)
    """

    def __init__(
        self,
        shots: Sequence[ShotSpec],
        size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
        segments: Optional[Sequence[Dict[str, Any]]] = None,
    ):
        if not shots:
            raise ValueError("Shotbook requires at least one ShotSpec")
        self.shots: List[ShotSpec] = list(shots)
        self.size = size
        self.segments: List[Dict[str, Any]] = list(segments or [])
        self._spans: List[Tuple[float, float, ShotSpec]] = []
        cursor = 0.0
        for s in self.shots:
            dur = max(0.2, float(s.duration))
            self._spans.append((cursor, cursor + dur, s))
            cursor += dur
        self.total_duration: float = cursor

    @classmethod
    def from_dicts(
        cls,
        specs: Sequence[Dict[str, Any]],
        size: Tuple[int, int] = (DEFAULT_W, DEFAULT_H),
        segments: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> "Shotbook":
        """Construct a Shotbook from JSON-friendly dictionaries."""
        shot_objs = []
        for idx, raw in enumerate(specs):
            d = dict(raw)
            accent = tuple(d.get("accent", AMBER))
            cam_raw = d.get("camera", "breathe")
            cam = CameraRig(**cam_raw) if isinstance(cam_raw, dict) else cam_raw
            shot_objs.append(
                ShotSpec(
                    shot_id=str(d.get("shot_id", f"shot_{idx + 1:02d}")),
                    shot_type=str(d["shot_type"]),
                    duration=float(d["duration"]),
                    params=dict(d.get("params", {})),
                    chapter_tag=str(d.get("chapter_tag", "")),
                    chapter_title=str(d.get("chapter_title", "")),
                    accent=accent,  # type: ignore[arg-type]
                    camera=cam,
                    show_header=bool(d.get("show_header", True)),
                    transition_in=float(d.get("transition_in", 0.35)),
                    transition_out=float(d.get("transition_out", 0.35)),
                )
            )
        return cls(shot_objs, size=size, segments=segments)

    def locate(self, t: float) -> Tuple[int, float, float, ShotSpec]:
        """Locate `(index, start_t, local_t, shot_spec)` for global timestamp `t`."""
        tc = clamp(t, 0.0, max(0.0, self.total_duration - 1e-6))
        for idx, (s0, s1, spec) in enumerate(self._spans):
            if s0 <= tc < s1 or idx == len(self._spans) - 1:
                return idx, s0, tc - s0, spec
        s0, _, spec = self._spans[-1]
        return len(self._spans) - 1, s0, max(0.0, tc - s0), spec

    def sample_beats(self, fractions: Sequence[float] = (0.35, 0.78)) -> List[Tuple[str, float]]:
        """Generate representative `(label, timestamp)` beats for rapid QA previews across every shot."""
        beats: List[Tuple[str, float]] = []
        for idx, (s0, s1, spec) in enumerate(self._spans):
            dur = s1 - s0
            for j, frac in enumerate(fractions):
                ts = round(s0 + dur * clamp(frac, 0.05, 0.95), 3)
                suffix = f"_{j + 1}" if len(fractions) > 1 else ""
                beats.append((f"{idx + 1:02d}_{spec.shot_id}{suffix}", ts))
        return beats

    def collect_texts(self) -> List[str]:
        """Extract all user-visible text strings across shots & subtitles for pre-render glyph checks."""
        texts: List[str] = []

        def _walk(obj: Any):
            if isinstance(obj, str):
                if "/" not in obj and "\\" not in obj and not obj.endswith((".png", ".jpg", ".jpeg", ".mp4", ".wav", ".m4a")):
                    texts.append(obj)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("image_path", "backdrop_path", "file", "shot_type", "label_pos", "num_fmt"):
                        continue
                    _walk(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _walk(item)

        for spec in self.shots:
            texts.append(spec.chapter_tag)
            texts.append(spec.chapter_title)
            _walk(spec.params)
        for seg in self.segments:
            if seg.get("subtitle"):
                texts.append(str(seg["subtitle"]))
        return [t for t in texts if t]

    def render_frame(self, t: float, ctx: Optional[Dict[str, Any]] = None) -> Image.Image:
        """Standard `render_fn(t, ctx)` compatible with `cinekit.render_previews` and `cinekit.render_video`."""
        ctx = ctx or {}
        idx, _, local_t, spec = self.locate(t)
        dur = max(0.2, float(spec.duration))
        params = dict(spec.params)
        params.setdefault("accent", spec.accent)

        img = render_shot(
            spec.shot_type,
            local_t=local_t,
            duration=dur,
            params=params,
            camera=spec.camera,
            size=self.size,
            has_header=spec.show_header and bool(spec.chapter_title),
        )

        dip = 0.0
        if spec.transition_in > 0.01 and local_t < spec.transition_in:
            dip = max(dip, 1.0 - smoothstep(0.0, spec.transition_in, local_t))
        if spec.transition_out > 0.01 and local_t > dur - spec.transition_out:
            dip = max(dip, smoothstep(dur - spec.transition_out, dur, local_t))
        if dip > 0.005:
            img = apply_dip_veil(img, dip)

        segs = ctx.get("segments", self.segments)
        sub_txt, sub_a = active_subtitle(t, segs) if segs else ("", 0.0)
        header_a = 1.0 - dip if spec.show_header else 0.0

        return draw_cinema_chrome(
            img,
            chapter_tag=spec.chapter_tag,
            chapter_title=spec.chapter_title,
            accent=spec.accent,
            subtitle=sub_txt,
            sub_alpha=sub_a,
            total_progress=t / max(0.01, self.total_duration),
            header_alpha=header_a,
        )
