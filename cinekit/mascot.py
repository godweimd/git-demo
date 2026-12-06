"""
3Blue1Brown-inspired pure flat-vector mathematical mascot for statistics & data science videos:
`SigmaCreature` — the lowercase σ ("Little Sigma") host character.

Design DNA (refined via independent art-director blind review):
- Pure matte flat-vector 3B1B aesthetic (zero glossy 2005 3D sphere gradients, zero floor gray-blot shadows).
- Authentic italic lowercase σ silhouette: smooth closed oval bowl + crisp tangent-horizontal calligraphic
  top crossbar extending rightward (mood tilt strictly restrained within ±12° so it ALWAYS reads as σ!).
- Single signature brand colorway (`SIGMA_TEAL = (58, 166, 206)`) kept constant across moods so the mascot
  retains unmistakable identity and never clashes with red σ / gold ε / ice-blue n inside formulas.
- Seamless flat-masked eyelids (zero patch seams, zero harsh black lid borders), true parallel gaze vector
  `look_at=(x, y)` (zero cross-eye), joyful crescent-arc happy eyes, and audio-RMS-driven organic speech cadence.
- Signature statistical gag: ground-anchored volume-preserving `sigma_scale` squeeze/stretch that keeps the
  horizontal σ crossbar intact while demonstrating variance shrinking by 1/√n!
"""
import math
import wave
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .easing import ColorRGB, clamp, lerp
from .fonts import get_font
from .math_typeset import draw_math_expr, measure_math_expr
from .shots import wrap_text_balanced

# Signature 3B1B-grade matte flat-vector brand colors (default: distinctive slate-teal, distinct from formula ice-blue/coral/gold)
SIGMA_BLUE: ColorRGB = (56, 162, 204)     # Signature 3B1B matte cerulean-teal (default brand identity)
SIGMA_GOLD: ColorRGB = (226, 178, 76)     # Optional accent variant
SIGMA_CORAL: ColorRGB = (218, 92, 88)
SIGMA_MINT: ColorRGB = (64, 188, 148)
SIGMA_VIOLET: ColorRGB = (152, 124, 224)

MOODS = (
    "neutral",
    "explain",
    "curious",
    "think",
    "eureka",
    "shocked",
    "happy",
    "skeptical",
)


# ---------------------------------------------------------------------------
# Audio-driven speech envelope helper
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _resolve_wav_path(fpath: str) -> Optional[str]:
    p = Path(fpath)
    return str(p.resolve()) if p.exists() else None


@lru_cache(maxsize=256)
def _wav_rms_envelope(wav_path_str: str, hop_ms: int = 20) -> Tuple[np.ndarray, float]:
    with wave.open(wav_path_str, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    hop = max(1, int(sr * hop_ms / 1000.0))
    n_hops = max(1, len(arr) // hop)
    trimmed = arr[: n_hops * hop].reshape(n_hops, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-8)
    p92 = float(np.percentile(rms, 92)) + 1e-5
    norm = np.clip((rms - p92 * 0.12) / (p92 * 0.88), 0.0, 1.0)
    if len(norm) >= 3:
        norm = np.convolve(norm, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
    return norm, hop_ms / 1000.0


def speech_level_at(t: float, segments: Sequence[Dict], use_wav_rms: bool = True) -> float:
    """Return smooth 0..1 speaking intensity at timestamp `t` from an `audio_manifest` segments list."""
    for seg in segments:
        s0 = float(seg.get("start", 0.0))
        s1 = float(seg.get("end", 0.0))
        if s0 <= t <= s1:
            local = t - s0
            fpath = seg.get("file")
            if use_wav_rms and fpath:
                resolved = _resolve_wav_path(str(fpath))
                if resolved is not None:
                    env, dt = _wav_rms_envelope(resolved)
                    idx = int(clamp(local / dt, 0, len(env) - 1))
                    return float(env[idx])
            cad = 0.50 + 0.32 * math.sin(local * 14.5) + 0.18 * math.sin(local * 23.0 + 0.7)
            fade = clamp(min(local / 0.12, (s1 - t) / 0.12), 0.0, 1.0)
            return clamp(cad * fade, 0.0, 1.0)
    return 0.0


# ---------------------------------------------------------------------------
# Cubic Bezier & Calligraphy Ribbon Primitives
# ---------------------------------------------------------------------------


def _eval_cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    n: int = 48,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(n + 1):
        u = i / float(n)
        m = 1.0 - u
        x = (m ** 3) * p0[0] + 3 * (m ** 2) * u * p1[0] + 3 * m * (u ** 2) * p2[0] + (u ** 3) * p3[0]
        y = (m ** 3) * p0[1] + 3 * (m ** 2) * u * p1[1] + 3 * m * (u ** 2) * p2[1] + (u ** 3) * p3[1]
        pts.append((x, y))
    return pts


def _tapered_ribbon_polygon(
    spine: Sequence[Tuple[float, float]],
    radii: Sequence[float],
) -> List[Tuple[float, float]]:
    n = len(spine)
    left_pts: List[Tuple[float, float]] = []
    right_pts: List[Tuple[float, float]] = []
    for i in range(n):
        p_prev = spine[max(0, i - 1)]
        p_next = spine[min(n - 1, i + 1)]
        tx = p_next[0] - p_prev[0]
        ty = p_next[1] - p_prev[1]
        ln = math.hypot(tx, ty) + 1e-6
        nx, ny = -ty / ln, tx / ln
        r = radii[i]
        left_pts.append((spine[i][0] + nx * r, spine[i][1] + ny * r))
        right_pts.append((spine[i][0] - nx * r, spine[i][1] - ny * r))
    end_p = spine[-1]
    end_r = radii[-1]
    p_prev = spine[-2]
    ang = math.atan2(end_p[1] - p_prev[1], end_p[0] - p_prev[0])
    cap_pts = []
    for k in range(1, 9):
        a = ang + math.pi * 0.5 - (math.pi * k / 9.0)
        cap_pts.append((end_p[0] + math.cos(a) * end_r, end_p[1] + math.sin(a) * end_r))
    return left_pts + cap_pts + list(reversed(right_pts))


def _blink_closure(t: float, seed_offset: float = 0.0) -> float:
    cycle = 3.75
    u = (t + seed_offset) % cycle
    if 3.20 <= u <= 3.36:
        return math.sin(math.pi * (u - 3.20) / 0.16) ** 1.4
    cycle_idx = int((t + seed_offset) // cycle)
    if cycle_idx % 3 == 1 and 3.44 <= u <= 3.58:
        return math.sin(math.pi * (u - 3.44) / 0.14) ** 1.4
    return 0.0


def _erode5_binary(mask_u8: np.ndarray) -> np.ndarray:
    """Bit-exact 5x5 binary morphological erosion (matches PIL MinFilter(5)) using separable bitwise AND."""
    h = mask_u8[:, :-4].copy()
    h &= mask_u8[:, 1:-3]
    h &= mask_u8[:, 2:-2]
    h &= mask_u8[:, 3:-1]
    h &= mask_u8[:, 4:]
    out = np.zeros_like(mask_u8)
    v = h[:-4, :].copy()
    v &= h[1:-3, :]
    v &= h[2:-2, :]
    v &= h[3:-1, :]
    v &= h[4:, :]
    out[2:-2, 2:-2] = v
    return out


def _composite_rgba(dst: Image.Image, src: Image.Image, dest: Tuple[int, int]) -> None:
    if dst.mode == "RGBA":
        dst.alpha_composite(src, dest=dest)
    else:
        dst.paste(src, dest, src)


def _draw_four_point_spark(
    d: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    outer_r: float,
    inner_r: float,
    color: Tuple[int, int, int, int],
    rot: float = 0.0,
) -> None:
    pts = []
    for i in range(8):
        ang = rot + i * (math.pi / 4.0)
        r = outer_r if i % 2 == 0 else inner_r
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    d.polygon(pts, fill=color)


# ---------------------------------------------------------------------------
# Main SigmaCreature Renderer (Pure 3B1B Matte Flat-Vector Style)
# ---------------------------------------------------------------------------


def draw_sigma_creature(
    img: Image.Image,
    pos: Tuple[float, float],
    scale: float = 1.0,
    t: float = 0.0,
    mood: str = "neutral",
    color: ColorRGB = SIGMA_BLUE,
    facing: str = "right",
    look_at: Optional[Tuple[float, float]] = None,
    talk_level: float = 0.0,
    sigma_scale: float = 1.0,
    alpha: float = 1.0,
    show_mouth: bool = True,
    rim_glow: bool = False,
    blink_seed: float = 0.0,
) -> Image.Image:
    """
    Draw the pure 3Blue1Brown-style matte flat-vector lowercase `σ` ("Little Sigma") host creature.

    Parameters:
      - `pos`: bottom-center ground anchor `(x, y)` (guarantees strict baseline alignment).
      - `scale`: overall size multiplier (1.0 ≈ 158px tall on 1920×1080).
      - `t`: timeline timestamp in seconds (drives breathing, gentle crossbar micro-sway, blinking).
      - `mood`: `neutral`, `explain`, `curious`, `think`, `eureka`, `shocked`, `happy`, `skeptical`.
      - `color`: signature matte flat-vector RGB fill (keep consistent across scenes for brand identity!).
      - `facing`: `"right"` (classic italic σ flowing right) or `"left"`.
      - `look_at`: optional `(target_x, target_y)` on full canvas for true parallel gaze tracking.
      - `talk_level`: 0..1 speaking intensity from `speech_level_at(t, segments)`.
      - `sigma_scale`: 0.60..1.40 horizontal variance squash/stretch factor (preserving horizontal σ crossbar!).
      - `alpha`: 0..1 opacity.
      - `show_mouth`: draw a delicate minimalist mouth (soft arc / audio-synced rounded D-shape).
    """
    alpha = clamp(alpha)
    if alpha <= 0.01 or scale <= 0.05:
        return img

    mood = mood.lower()
    talk = clamp(talk_level)
    sig_s = clamp(sigma_scale, 0.58, 1.45)

    SS = 3
    base_r = 66.0 * scale
    # Generous padding on all four sides (especially bottom!) so curves are NEVER clipped flat
    local_w = int(math.ceil(base_r * 5.2))
    local_h = int(math.ceil(base_r * 4.4))
    hw, hh = local_w * SS, local_h * SS

    ground_y = (local_h - 48.0 * scale) * SS
    R = base_r * SS

    # Organic breathing + speech bounce + volume-preserving squash & stretch
    breath = math.sin(t * 2.1)
    talk_bounce = talk * (0.042 + 0.022 * math.sin(t * 15.5))
    sx_mod = sig_s * (1.0 - 0.014 * breath - talk_bounce * 0.45)
    sy_mod = (1.0 / math.sqrt(sig_s)) * (1.0 + 0.016 * breath + talk_bounce * 0.75)

    hop_y = 0.0
    tilt_rad = 0.0
    if mood == "happy":
        hop_y = abs(math.sin(t * 4.5)) * (8.5 * scale * SS)
        sx_mod *= 1.02
        sy_mod *= 0.99
    elif mood == "shocked":
        hop_y = 6.0 * scale * SS
        sx_mod *= 0.92
        sy_mod *= 1.09
    elif mood == "curious":
        tilt_rad = 0.048
    elif mood == "think":
        tilt_rad = -0.042
    elif mood == "eureka":
        hop_y = (0.5 + 0.5 * math.sin(t * 5.0)) * (7.5 * scale * SS)
        sx_mod *= 0.96
        sy_mod *= 1.05
    elif mood == "explain":
        hop_y = talk * (4.0 * scale * SS)

    rx = R * 1.00 * sx_mod
    ry = R * 0.96 * sy_mod
    cx = hw * 0.40
    cy = ground_y - ry - hop_y

    # 1) Authentic italic lowercase σ vector silhouette (smooth closed oval + horizontal calligraphic crossbar)
    mask_img = Image.new("L", (hw, hh), 0)
    dm = ImageDraw.Draw(mask_img)

    body_pts: List[Tuple[float, float]] = []
    n_body = 120
    for i in range(n_body):
        ang = (2.0 * math.pi * i) / n_body
        ca, sa = math.cos(ang), math.sin(ang)
        # Subtle Computer-Modern italic lowercase σ oval tilt (strictly smooth & closed at bottom!)
        px = ca * rx - sa * rx * 0.075
        py = sa * ry
        if abs(tilt_rad) > 1e-4:
            ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
            px, py = px * ct - py * st, px * st + py * ct
        body_pts.append((cx + px, cy + py))
    dm.polygon(body_pts, fill=255)

    # 2) Signature lowercase σ horizontal top crossbar (kept unmistakably horizontal within ±12° across ALL moods!)
    # Starts tangentially along the top crown and extends smoothly rightward with calligraphic uniform-taper stroke.
    bar_len = max(R * 1.48, rx * 1.38)
    sway_y = math.sin(t * 2.2 - 0.5) * (3.2 * scale * SS)
    talk_lag = math.sin(t * 14.0 - 0.8) * talk * (3.0 * scale * SS)

    # Restrained angle offset in radians (max ±11° so silhouette ALWAYS reads unmistakably as lowercase σ!)
    mood_tip_dy = {
        "neutral": 0.0,
        "explain": -0.04 * R,
        "curious": -0.16 * R,    # Slight inquisitive lift (+9°)
        "think": -0.10 * R,
        "eureka": -0.20 * R,     # Crisp upbeat lift (+11°) holding the tiny golden star
        "shocked": -0.22 * R,    # Alert stiff lift (+12°) with micro jitter
        "happy": -0.12 * R,
        "skeptical": 0.06 * R,   # Flat deadpan crossbar (-3°)
    }.get(mood, 0.0)
    jit = math.sin(t * 26.0) * (2.2 * scale * SS) if mood == "shocked" else 0.0

    # Smooth horizontal tangent along top of the σ bowl (y ≈ cy - ry * 0.84)
    bar_y0 = cy - ry * 0.84
    t_p0 = (cx - rx * 0.14, bar_y0 + ry * 0.04)
    t_p1 = (cx + rx * 0.42, bar_y0 - ry * 0.03)
    t_p2 = (cx + bar_len * 0.72, bar_y0 + mood_tip_dy * 0.55 + sway_y * 0.6 + talk_lag * 0.5)
    t_p3 = (cx + bar_len, bar_y0 + mood_tip_dy + sway_y + talk_lag + jit)

    spine = _eval_cubic_bezier(t_p0, t_p1, t_p2, t_p3, n=48)
    # Clean calligraphic thickness (sturdy mathematical stroke, gently tapered at tip—never spindly)
    radii = [R * lerp(0.185, 0.115, (i / 48.0) ** 0.9) for i in range(49)]
    dm.polygon(_tapered_ribbon_polygon(spine, radii), fill=255)

    # Crisp anti-aliased silhouette edge (no muddy blur)
    mask_u8 = np.asarray(mask_img)

    # 3) Pure 3Blue1Brown matte flat-vector fill (with ONLY an ultra-subtle inner counter hint + whisper rim)
    body_rgba = np.empty((hh, hw, 4), dtype=np.uint8)
    body_rgba[:, :, 0] = color[0]
    body_rgba[:, :, 1] = color[1]
    body_rgba[:, :, 2] = color[2]
    body_rgba[:, :, 3] = mask_u8

    # Ultra-subtle 1-step darker matte inner oval subtly echoing the counter (hollow interior) of mathematical σ
    canvas = Image.fromarray(body_rgba, mode="RGBA")
    dc = ImageDraw.Draw(canvas)
    inner_col = (
        int(clamp(color[0] * 0.86, 0, 255)),
        int(clamp(color[1] * 0.86, 0, 255)),
        int(clamp(color[2] * 0.86, 0, 255)),
        255,
    )
    inner_pts = []
    for i in range(96):
        ang = (2.0 * math.pi * i) / 96
        ca, sa = math.cos(ang), math.sin(ang)
        px = ca * rx * 0.74 - sa * rx * 0.055
        py = sa * ry * 0.72 + ry * 0.04
        if abs(tilt_rad) > 1e-4:
            ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
            px, py = px * ct - py * st, px * st + py * ct
        inner_pts.append((cx + px, cy + py))
    dc.polygon(inner_pts, fill=inner_col)

    # Optional whisper-thin lighter top edge accent (stays flat & modern, never 3D glossy)
    eroded = _erode5_binary(mask_u8)
    rim_a = np.where(mask_u8 > eroded, np.uint8(75), np.uint8(0))
    if rim_a.any():
        rim_rgb = (min(255, color[0] + 42), min(255, color[1] + 42), min(255, color[2] + 42))
        canvas.paste(rim_rgb, mask=Image.fromarray(rim_a, mode="L"))

    # 4) 3B1B-Proportioned Expressive Eyes + True Parallel Gaze Tracking + Seamless Flat Eyelids
    eye_y = cy - ry * 0.06
    e1_rx, e1_ry = R * 0.235, R * 0.275
    e2_rx, e2_ry = R * 0.245, R * 0.285
    # Harmonious 3/4 gaze spacing (balanced close-set without crowding)
    e1_x = cx - e1_rx * 0.76
    e2_x = cx + e2_rx * 1.12

    if mood == "shocked":
        e1_rx *= 1.10
        e1_ry *= 1.12
        e2_rx *= 1.10
        e2_ry *= 1.12

    # True parallel gaze direction from eye-pair midpoint to `look_at` (ZERO cross-eye!)
    if look_at is not None:
        world_eye_x = pos[0]
        world_eye_y = pos[1] - (ground_y - eye_y) / SS
        vx = look_at[0] - world_eye_x
        if facing == "left":
            vx = -vx
        vy = look_at[1] - world_eye_y
        vlen = math.hypot(vx, vy) + 1e-6
        mag = clamp(vlen / (190.0 * max(0.6, scale)), 0.0, 1.0)
        gaze_x = (vx / vlen) * mag
        gaze_y = (vy / vlen) * mag
    else:
        default_gaze = {
            "neutral": (0.28, -0.04),
            "explain": (0.42, -0.08),
            "curious": (0.48, -0.22),
            "think": (-0.28, -0.45),
            "eureka": (0.36, -0.28),
            "shocked": (0.26, 0.0),
            "happy": (0.20, -0.14),
            "skeptical": (0.46, -0.02),
        }
        gaze_x, gaze_y = default_gaze.get(mood, (0.26, -0.04))

    blink = _blink_closure(t, seed_offset=blink_seed)
    pupil_scale = 0.40 if mood == "shocked" else (0.55 if mood == "eureka" else 0.52)

    # Pure joyful crescent-arc happy eyes (warm, charismatic, zero eerie bottom-cut sclera!)
    if mood == "happy" and blink < 0.35:
        lw_h = max(3, int(4.2 * scale * SS))
        arc_col = (12, 22, 34, 240)
        for ex, erx, ery in ((e1_x, e1_rx, e1_ry), (e2_x, e2_rx, e2_ry)):
            # Clean joyful upside-down U smile arcs
            dc.arc(
                [ex - erx * 0.88, eye_y - ery * 0.45, ex + erx * 0.88, eye_y + ery * 0.72],
                start=198,
                end=342,
                fill=arc_col,
                width=lw_h,
            )
    else:
        # Render eyes on a tight local bounding box (~25x fewer pixels than full canvas)
        ebx0 = max(0, int(math.floor(min(e1_x - e1_rx, e2_x - e2_rx) - 10)))
        eby0 = max(0, int(math.floor(eye_y - max(e1_ry, e2_ry) - 12)))
        ebx1 = min(hw, int(math.ceil(max(e1_x + e1_rx, e2_x + e2_rx) + 10)))
        eby1 = min(hh, int(math.ceil(eye_y + max(e1_ry, e2_ry) + 12)))
        ew, eh = max(1, ebx1 - ebx0), max(1, eby1 - eby0)

        eyes_layer = Image.new("RGBA", (ew, eh), (0, 0, 0, 0))
        de = ImageDraw.Draw(eyes_layer)
        open_arr = np.zeros((eh, ew), dtype=np.uint8)

        for idx_e, (ex_g, erx, ery) in enumerate(((e1_x, e1_rx, e1_ry), (e2_x, e2_rx, e2_ry))):
            ex = ex_g - ebx0
            ey = eye_y - eby0
            de.ellipse([ex - erx, ey - ery, ex + erx, ey + ery], fill=(248, 250, 254, 255))

            pr_x = erx * pupil_scale
            pr_y = ery * pupil_scale
            # Strict identical parallel shift for both pupils (capped cleanly inside sclera margin)
            max_dx = (erx - pr_x) * 0.68
            max_dy = (ery - pr_y) * 0.68
            px = ex + gaze_x * max_dx
            py = ey + gaze_y * max_dy
            de.ellipse([px - pr_x, py - pr_y, px + pr_x, py + pr_y], fill=(10, 14, 24, 255))

            hl_r = max(3.0, pr_x * 0.28)
            de.ellipse(
                [px - pr_x * 0.34 - hl_r, py - pr_y * 0.36 - hl_r, px - pr_x * 0.34 + hl_r, py - pr_y * 0.36 + hl_r],
                fill=(255, 255, 255, 248),
            )
            if mood == "eureka":
                hl2 = max(2.0, pr_x * 0.15)
                de.ellipse(
                    [px + pr_x * 0.32 - hl2, py + pr_y * 0.28 - hl2, px + pr_x * 0.32 + hl2, py + pr_y * 0.28 + hl2],
                    fill=(255, 244, 196, 235),
                )

            eye_ap = Image.new("L", (ew, eh), 0)
            da = ImageDraw.Draw(eye_ap)
            da.ellipse([ex - erx, ey - ery, ex + erx, ey + ery], fill=255)

            top_cut = 0.0
            bot_cut = 0.0
            slant = 0.0
            if mood == "skeptical":
                top_cut = 0.36 if idx_e == 0 else 0.22
                slant = 0.08 if idx_e == 0 else -0.05
            elif mood == "think":
                top_cut = 0.22 if idx_e == 0 else 0.05
                bot_cut = 0.12
            elif mood == "curious":
                top_cut = 0.14 if idx_e == 0 else 0.0
            elif mood == "explain":
                bot_cut = 0.06 + talk * 0.04

            eff_top = clamp(max(top_cut, blink * 0.97), 0.0, 0.98)
            eff_bot = clamp(max(bot_cut, blink * 0.20), 0.0, 0.55)

            if eff_top > 0.01:
                y_lid = ey - ery + (2.0 * ery) * eff_top
                dy_s = ery * slant
                da.polygon(
                    [
                        (ex - erx - 6, ey - ery - 8),
                        (ex + erx + 6, ey - ery - 8),
                        (ex + erx + 6, y_lid + dy_s),
                        (ex - erx - 6, y_lid - dy_s),
                    ],
                    fill=0,
                )
            if eff_bot > 0.01:
                y_blid = ey + ery - (2.0 * ery) * eff_bot
                da.rectangle([ex - erx - 6, y_blid, ex + erx + 6, ey + ery + 8], fill=0)

            np.maximum(open_arr, np.asarray(eye_ap, dtype=np.uint8), out=open_arr)

        # Pure seamless flat-mask composite (ZERO border seams or mismatched eyelid rectangles!)
        eyes_alpha = np.minimum(np.asarray(eyes_layer.getchannel("A")), open_arr)
        eyes_layer.putalpha(Image.fromarray(eyes_alpha, mode="L"))
        canvas.alpha_composite(eyes_layer, dest=(ebx0, eby0))

    # 5) Soft minimalist mouth (gentle rounded D-shape when speaking, warm understated curves at rest)
    if show_mouth:
        mx = cx + rx * 0.10
        my = cy + ry * 0.42
        mw = R * 0.20
        m_col = (14, 24, 38, 225)
        lw_m = max(2, int(2.8 * scale * SS))
        if talk > 0.15:
            # Friendly rounded D-mouth opening proportional to live voice RMS
            mh = R * (0.06 + 0.12 * talk)
            mw_t = mw * (0.72 + 0.26 * talk)
            dc.chord(
                [mx - mw_t, my - mh * 0.6, mx + mw_t, my + mh * 1.4],
                start=0,
                end=180,
                fill=(16, 26, 40, 225),
            )
            dc.line([(mx - mw_t, my + mh * 0.4), (mx + mw_t, my + mh * 0.4)], fill=(16, 26, 40, 225), width=max(2, int(2.0 * scale * SS)))
        elif mood == "shocked":
            mh = R * 0.105
            dc.ellipse([mx - mh * 0.85, my - mh, mx + mh * 0.85, my + mh], fill=(16, 26, 40, 230))
        elif mood in ("happy", "eureka"):
            dc.arc([mx - mw * 1.10, my - R * 0.14, mx + mw * 1.10, my + R * 0.15], start=16, end=164, fill=m_col, width=lw_m)
        elif mood == "skeptical":
            dc.line([(mx - mw * 0.78, my + 3), (mx + mw * 0.78, my - 4)], fill=m_col, width=lw_m)
        elif mood in ("curious", "think"):
            dc.arc([mx - mw * 0.58, my - R * 0.03, mx + mw * 0.58, my + R * 0.10], start=205, end=335, fill=m_col, width=lw_m)
        else:
            dc.arc([mx - mw * 0.82, my - R * 0.10, mx + mw * 0.82, my + R * 0.10], start=20, end=160, fill=m_col, width=lw_m)

    # 6) Subtle eureka 4-point golden spark right beside the σ crossbar tip
    if mood == "eureka":
        tip_x, tip_y = spine[-1]
        sp_r = R * (0.24 + 0.05 * math.sin(t * 7.0))
        _draw_four_point_spark(
            dc,
            tip_x + R * 0.20,
            tip_y - R * 0.18,
            outer_r=sp_r,
            inner_r=sp_r * 0.28,
            color=(255, 224, 118, 252),
            rot=t * 0.8,
        )

    sprite = canvas.reduce(SS)

    if facing == "left":
        sprite = sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        anchor_x = local_w - (cx / SS)
    else:
        anchor_x = cx / SS
    anchor_y = ground_y / SS

    if alpha < 0.995:
        sprite.putalpha(sprite.getchannel("A").point(lambda v: int(v * alpha)))

    dest_x = int(round(pos[0] - anchor_x))
    dest_y = int(round(pos[1] - anchor_y))

    if rim_glow:
        glow = sprite.filter(ImageFilter.GaussianBlur(radius=max(3.0, 5.5 * scale)))
        glow.putalpha(glow.getchannel("A").point(lambda v: int(v * 0.18)))
        _composite_rgba(img, glow, (dest_x, dest_y))

    _composite_rgba(img, sprite, (dest_x, dest_y))
    return img


# ---------------------------------------------------------------------------
# Minimalist 3Blue1Brown-Style Speech & Thought Bubbles
# ---------------------------------------------------------------------------


def draw_speech_bubble(
    img: Image.Image,
    anchor_pos: Tuple[float, float],
    text: str = "",
    math_expr: str = "",
    kind: str = "speech",
    side: str = "top_right",
    accent: ColorRGB = (232, 240, 250),
    color_map: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
    max_width: int = 440,
    font_size: int = 24,
    alpha: float = 1.0,
) -> Image.Image:
    """Draw an understated 3Blue1Brown-style hairline speech or thought bubble near Little Sigma."""
    alpha = clamp(alpha)
    if alpha <= 0.02 or (not text and not math_expr):
        return img

    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    f_txt = get_font("sans_med", font_size)
    pad_x, pad_y = 28, 22
    lines = wrap_text_balanced(tmp, text, f_txt, max_width - pad_x * 2) if text else []
    bb = tmp.textbbox((0, 0), "汉Ag", font=f_txt)
    lh = (bb[3] - bb[1]) + 8

    txt_w = max((tmp.textlength(l, font=f_txt) for l in lines), default=0.0)
    txt_h = len(lines) * lh
    math_sz = font_size + 10
    math_w, math_h = measure_math_expr(tmp, math_expr, math_sz) if math_expr else (0.0, 0.0)
    gap_tm = 14 if (lines and math_expr) else 0

    bw = int(math.ceil(max(txt_w, math_w, 96.0) + pad_x * 2))
    bh = int(math.ceil(txt_h + math_h + gap_tm + pad_y * 2))

    ax, ay = anchor_pos
    if side == "top_left":
        bx0 = int(clamp(ax - bw + 34, 24, img.size[0] - bw - 24))
    elif side == "top":
        bx0 = int(clamp(ax - bw * 0.5, 24, img.size[0] - bw - 24))
    else:
        bx0 = int(clamp(ax - 34, 24, img.size[0] - bw - 24))
    by1 = int(max(bh + 24, ay - 28))
    by0 = by1 - bh

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bg_col = (8, 12, 20, int(226 * alpha))
    out_col = (accent[0], accent[1], accent[2], int(210 * alpha))

    if kind == "thought":
        px_base = clamp(ax, bx0 + 34, bx0 + bw - 34)
        for frac, rad in ((0.18, 4), (0.50, 6), (0.84, 9)):
            dx = lerp(ax, px_base, frac)
            dy = lerp(ay, by1 + 4, frac)
            d.ellipse([dx - rad, dy - rad, dx + rad, dy + rad], fill=bg_col, outline=out_col, width=2)
    else:
        px_base = clamp(ax + 12, bx0 + 40, bx0 + bw - 40)
        tri = [(px_base - 10, by1 - 2), (px_base + 12, by1 - 2), (ax, ay)]
        d.polygon(tri, fill=bg_col)
        d.line([(px_base - 10, by1), (ax, ay), (px_base + 12, by1)], fill=out_col, width=2)

    d.rounded_rectangle([bx0, by0, bx0 + bw, by1], radius=22, fill=bg_col, outline=out_col, width=2)
    if kind != "thought":
        d.line([(px_base - 8, by1), (px_base + 10, by1)], fill=bg_col, width=3)

    cur_y = by0 + pad_y
    bcx = bx0 + bw * 0.5
    if lines:
        for ln in lines:
            d.text((bcx, cur_y), ln, font=f_txt, fill=(244, 248, 252, int(250 * alpha)), anchor="ma")
            cur_y += lh
        cur_y += gap_tm

    if math_expr:
        draw_math_expr(
            d,
            (bcx, cur_y + math_h * 0.5),
            math_expr,
            size=math_sz,
            fill=(248, 250, 252, int(252 * alpha)),
            anchor="mm",
            color_map=color_map,
        )

    img.alpha_composite(ov)
    return img
