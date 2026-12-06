"""Archival portrait isolation and smooth Ken Burns feathering onto pure pitch black for S1E04.

Sources (Wikimedia Commons, Public Domain):
- assets/gosset_1908.jpg: William Sealy Gosset (~1908), File:William_Sealy_Gosset.jpg (PD)
- assets/pearson_1910.jpg: Karl Pearson (1910 photogravure), File:Karl_Pearson,_1910.jpg (PD)
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

import cinekit as ck

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
WORK = HERE / "work"

GOSSET_RAW = ASSETS / "gosset_1908.jpg"
PEARSON_RAW = ASSETS / "pearson_1910.jpg"


def _smoothstep_arr(a: float, b: float, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - a) / max(1e-6, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=1)
def gosset_isolated_path() -> Path:
    """Precisely isolate Gosset's silhouette onto pure #000000 with filmic silver-gelatin chiaroscuro."""
    out = WORK / "gosset_isolated_v3.png"
    if out.is_file() and out.stat().st_size > 16384:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = 1000, 1288
    src_l = Image.open(GOSSET_RAW).convert("L").resize((w, h), Image.Resampling.LANCZOS)
    lum = np.asarray(src_l, dtype=np.float32)
    ys_grid, xs_grid = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xs_grid / w
    yn = ys_grid / h

    # Fit smooth planar studio-grey background luminance from upper & outer margins
    bg_sample = (yn < 0.13) | ((yn < 0.45) & ((xn < 0.18) | (xn > 0.82)))
    a_mat = np.stack([xn[bg_sample], yn[bg_sample], np.ones(bg_sample.sum(), dtype=np.float32)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(a_mat, lum[bg_sample], rcond=None)
    bg_plane = coef[0] * xn + coef[1] * yn + coef[2]

    # Tight silhouette polygon hugging Gosset's hair, ear, jaw, collar, and wool jacket shoulders
    poly_norm = [
        (0.415, 0.215), (0.460, 0.184), (0.515, 0.175), (0.578, 0.178), (0.635, 0.195),
        (0.680, 0.228), (0.706, 0.270), (0.710, 0.315), (0.705, 0.345),
        (0.719, 0.352), (0.716, 0.388), (0.696, 0.418), (0.665, 0.432),
        (0.652, 0.455), (0.642, 0.495), (0.650, 0.528),
        (0.708, 0.562), (0.790, 0.588), (0.875, 0.620), (0.945, 0.668), (0.980, 0.780),
        (0.980, 0.990), (0.020, 0.990), (0.020, 0.780),
        (0.065, 0.668), (0.135, 0.616), (0.230, 0.585), (0.318, 0.560), (0.382, 0.530),
        (0.398, 0.495), (0.392, 0.452), (0.380, 0.405), (0.376, 0.355), (0.378, 0.305), (0.392, 0.258),
    ]
    env_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(env_img).polygon([(x * w, y * h) for x, y in poly_norm], fill=255)
    env_arr = np.asarray(env_img, dtype=np.float32) / 255.0
    core_arr = np.asarray(env_img.filter(ImageFilter.MinFilter(size=25)), dtype=np.float32) / 255.0

    # Suppress any residual studio-grey pixels along the narrow head/neck/ear outer rim
    lum_s = np.asarray(src_l.filter(ImageFilter.GaussianBlur(radius=1.8)), dtype=np.float32)
    diff_bg = np.abs(lum_s - bg_plane)
    rim_head = (env_arr > 0.5) & (core_arr < 0.5) & (yn < 0.545)
    bg_like = 1.0 - _smoothstep_arr(8.0, 24.0, diff_bg)
    subject_bin = env_arr * np.where(rim_head, 1.0 - 0.96 * bg_like, 1.0)

    subj_img = Image.fromarray(np.clip(subject_bin * 255.0, 0, 255).astype(np.uint8), mode="L")
    subj_soft = np.asarray(subj_img.filter(ImageFilter.GaussianBlur(radius=3.6)), dtype=np.float32) / 255.0

    # Graceful chiaroscuro dissolve on lower suit & far edges so torso emerges cleanly from #000000
    edge_left = _smoothstep_arr(0.06, 0.24, xn)
    edge_right = 1.0 - _smoothstep_arr(0.76, 0.94, xn)
    edge_bot = 1.0 - _smoothstep_arr(0.62, 0.90, yn)
    torso_vig = 1.0 - 0.55 * _smoothstep_arr(0.56, 0.88, yn) * _smoothstep_arr(0.28, 0.50, np.abs(xn - 0.51))
    final_mask = np.clip(subj_soft * edge_left * edge_right * edge_bot * torso_vig, 0.0, 1.0)

    # Filmic highlight compression + warm documentary silver-gelatin palette (zero forehead blow-out)
    l01 = np.clip((lum - 18.0) / 237.0, 0.0, 1.0)
    l_filmic = (l01 ** 1.16) / (1.0 + 0.16 * (l01 ** 2.2)) * 234.0
    l_filmic = np.where(l_filmic > 178.0, 178.0 + (l_filmic - 178.0) * 0.62, l_filmic)
    warm = np.stack(
        [
            np.clip(l_filmic * 1.04, 0, 255),
            np.clip(l_filmic * 0.94, 0, 255),
            np.clip(l_filmic * 0.80, 0, 255),
        ],
        axis=-1,
    )
    cleaned = np.clip(warm * final_mask[:, :, None], 0.0, 255.0).astype(np.uint8)

    tmp = out.with_name(f"gosset_isolated_v3.{os.getpid()}.tmp.png")
    Image.fromarray(cleaned, mode="RGB").save(tmp)
    os.replace(tmp, out)
    return out


@lru_cache(maxsize=1)
def pearson_isolated_path() -> Path:
    """Feather Karl Pearson's 1910 desk photogravure into pure pitch black with zero flat top-edge band."""
    out = WORK / "pearson_isolated_v3.png"
    if out.is_file() and out.stat().st_size > 16384:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)

    src = Image.open(PEARSON_RAW).convert("RGB")
    src = ImageEnhance.Contrast(src).enhance(1.16)
    arr = np.asarray(src, dtype=np.float32)
    h, w, _ = arr.shape
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    lum_crushed = np.clip((lum - 14.0) * 1.08, 0.0, 255.0)
    warm = np.stack(
        [
            np.clip(lum_crushed * 1.05 + 1.0, 0, 255),
            np.clip(lum_crushed * 0.95, 0, 255),
            np.clip(lum_crushed * 0.81, 0, 255),
        ],
        axis=-1,
    )

    focus_r = np.sqrt(((xs - 0.44) / 0.34) ** 2 + ((ys - 0.52) / 0.35) ** 2)
    radial = (1.0 - _smoothstep_arr(0.54, 1.05, focus_r)) ** 1.32
    top_fade = _smoothstep_arr(0.20, 0.33, ys) ** 1.25
    bot_fade = 1.0 - _smoothstep_arr(0.74, 0.95, ys)
    left_fade = _smoothstep_arr(0.11, 0.28, xs)
    right_fade = 1.0 - _smoothstep_arr(0.73, 0.95, xs)

    mask = np.clip(radial * top_fade * bot_fade * left_fade * right_fade, 0.0, 1.0)
    cleaned = np.clip(warm * mask[:, :, None], 0.0, 255.0).astype(np.uint8)

    tmp = out.with_name(f"pearson_isolated_v3.{os.getpid()}.tmp.png")
    Image.fromarray(cleaned, mode="RGB").save(tmp)
    os.replace(tmp, out)
    return out


def _apply_stage_matte(img: Image.Image, side: str) -> Image.Image:
    """Keep portraits strictly inside the clean stage (above subtitle band and clear of Sigma)."""
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]

    bot_mask = 1.0 - _smoothstep_arr(775.0, 915.0, ys)
    top_mask = _smoothstep_arr(155.0, 260.0, ys)
    mask = bot_mask * top_mask
    if side == "left":
        left_mask = _smoothstep_arr(24.0, 120.0, xs)
        right_mask = 1.0 - _smoothstep_arr(710.0, 920.0, xs)
        mask = mask * left_mask * right_mask
    else:
        top_pearson = _smoothstep_arr(265.0, 395.0, ys)
        left_mask = _smoothstep_arr(990.0, 1200.0, xs)
        right_mask = 1.0 - _smoothstep_arr(1785.0, 1900.0, xs)
        sigma_d = np.sqrt(((xs - 1816.0) / 150.0) ** 2 + ((ys - 902.0) / 140.0) ** 2)
        sigma_mask = _smoothstep_arr(0.74, 1.28, sigma_d)
        mask = mask * top_pearson * left_mask * right_mask * sigma_mask

    arr[:, :, :3] *= mask[:, :, None]
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGBA")


@lru_cache(maxsize=64)
def portrait_frame(who: str, camera_step: int, width: int = 1920, height: int = 1080) -> Image.Image:
    """Render cached pitch-black stage with feathered historical portrait at quantized Ken Burns step."""
    frame = ck.make_pitch_black_bg((width, height))
    cam = ck.clamp(camera_step / 48.0, 0.0, 1.0)
    if who == "gosset":
        base = ck.draw_feathered_portrait_half(
            frame,
            gosset_isolated_path(),
            side="left",
            progress=cam,
            width_frac=0.48,
            feather_frac=0.48,
            crop_bottom=0.04,
            headroom_pad=0.14,
            warm_sepia=0.04,
            zoom_start=1.00,
            zoom_end=1.06,
            pan_start=(0.51, 0.44),
            pan_end=(0.51, 0.40),
        )
        return _apply_stage_matte(base, "left")

    base = ck.draw_feathered_portrait_half(
        frame,
        pearson_isolated_path(),
        side="right",
        progress=cam,
        width_frac=0.52,
        feather_frac=0.46,
        crop_bottom=0.04,
        headroom_pad=0.12,
        warm_sepia=0.04,
        zoom_start=1.02,
        zoom_end=1.09,
        pan_start=(0.44, 0.46),
        pan_end=(0.45, 0.42),
    )
    return _apply_stage_matte(base, "right")
