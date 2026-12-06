"""
Shared 3B1B dark-stage helpers, narration/soundtrack pipeline, chapter muxer,
and unified episode render/audit CLI for BeyondTheBell episodes.

Eliminates the ~500 lines of repeated boilerplate across episode `styles.py`,
`episode_audio.py`, and `render_episode.py` modules while keeping every scene's
creative drawing code 100% episode-local.
"""
import argparse
import json
import math
import subprocess
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .easing import clamp, smoothstep
from .fonts import get_font
from .mascot import draw_sigma_creature, speech_level_at
from .math_typeset import draw_math_expr
from .qa import build_review_packet, run_hard_audit
from .renderer import render_previews, render_video
from .shots import CameraRig, apply_camera_rig
from .voice import generate_voiceover
from .audio import mix_soundtrack

# ---------------------------------------------------------------------------
# Standard 3B1B Dark-Stage Canvas & Palette
# ---------------------------------------------------------------------------

STAGE_W = 1280
STAGE_H = 720

INK = (4, 7, 13)
WHITE = (244, 247, 252)
MUTED = (158, 174, 197)
FAINT = (56, 72, 96)
BLUE = (123, 200, 255)
GOLD = (255, 199, 109)
CORAL = (247, 133, 128)
MINT = (116, 224, 176)
VIOLET = (178, 152, 255)

DEFAULT_STYLE_RULES: Tuple[str, ...] = (
    "纯黑极简舞台（3Blue1Brown 风格），绝不出现廉价卡片盒或杂乱背景。",
    "所有数学公式必须无重叠、无截断、无缺字豆腐块，符号语义着色统一。",
    "右下角小 σ 周围保持绝对净空，不得与任何公式、坐标轴刻度或图注相撞。",
    "底部字幕单行 ≤ 24 字，清晰可读，与正文元素保持充分垂直留白。",
)

DEFAULT_REFERENCE_CANDIDATES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("S3E02_multiple_testing_fdr/work/episode/stills", ("contact_sheet.jpg", "01_salmon_hook.jpg")),
    ("S2E06_markov_chain_mcmc/work/episode/stills", ("contact_sheet.jpg",)),
)


# ---------------------------------------------------------------------------
# Drawing & Typography Primitives
# ---------------------------------------------------------------------------


def label(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    size: int,
    fill: Tuple[int, ...] = WHITE,
    role: str = "sans",
    anchor: str = "lt",
) -> None:
    """Draw text with automatic CJK fallback when a `math*` role receives CJK characters."""
    if role.startswith("math") and any(ord(ch) > 0x2E80 for ch in text):
        role = "sans_bold" if "bold" in role else "sans"
    draw.text(xy, text, font=get_font(role, size), fill=fill, anchor=anchor)


def formula(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    expression: str,
    size: int,
    fill: Tuple[int, ...] = WHITE,
    anchor: str = "lm",
    color_map: Optional[Dict[str, Tuple[int, int, int]]] = None,
):
    """Draw a vector math expression with optional per-symbol semantic coloring."""
    rgba = fill if len(fill) == 4 else (*fill, 255)
    return draw_math_expr(draw, xy, expression, size=size, fill=rgba, anchor=anchor, color_map=color_map)


def color(base: Tuple[int, int, int], intensity: float, bg: Tuple[int, int, int] = INK) -> Tuple[int, int, int]:
    """Blend `base` toward dark background `bg` by `intensity` in [0, 1]."""
    t = clamp(float(intensity), 0.0, 1.0)
    return tuple(round(a + (b - a) * t) for a, b in zip(bg, base))


def progress(elapsed: float, span: float = 0.55) -> float:
    return smoothstep(0.0, span, elapsed)


def aa_overlay(
    draw: ImageDraw.ImageDraw,
    box: Tuple[float, float, float, float],
    painter: Callable[[ImageDraw.ImageDraw, Callable[[float, float], Tuple[float, float]], int], None],
    scale: int = 3,
    width: int = STAGE_W,
    height: int = STAGE_H,
) -> None:
    """Render smooth supersampled antialiased curves/shapes onto the canvas inside `box`."""
    canvas = getattr(draw, "_canvas", None)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if canvas is None or x1 <= x0 or y1 <= y0:
        painter(draw, lambda px, py: (px, py), 1)
        return
    w, h = x1 - x0, y1 - y0
    hi = Image.new("RGBA", (w * scale, h * scale), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    painter(d, lambda px, py: ((px - x0) * scale, (py - y0) * scale), scale)
    lo = hi.reduce(scale) if scale > 1 else hi
    if canvas.mode == "RGBA":
        canvas.alpha_composite(lo, (x0, y0))
    else:
        canvas.paste(lo, (x0, y0), lo)


@lru_cache(maxsize=4)
def stage(width: int = STAGE_W, height: int = STAGE_H, bg: Tuple[int, int, int] = INK) -> Image.Image:
    """Cached dark 3B1B stage background with subtle off-center radial vignette."""
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    cx, cy = 630.0 * (width / STAGE_W), 410.0 * (height / STAGE_H)
    rx, ry = 790.0 * (width / STAGE_W), 570.0 * (height / STAGE_H)
    field = np.exp(-(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
    pixels = np.asarray(bg) + field[:, :, None] * np.asarray((3, 5, 11))
    return Image.fromarray(pixels.astype("uint8")).convert("RGBA")


def heading(draw: ImageDraw.ImageDraw, text: str, size: int = 44) -> None:
    label(draw, (84, 112), text, size, WHITE, role="serif_heavy")


def subheading(draw: ImageDraw.ImageDraw, text: str, right_text: Optional[str] = None) -> None:
    label(draw, (86, 166), text, 20, MUTED, role="sans")
    if right_text:
        label(draw, (1192, 167), right_text, 18, MUTED, role="sans", anchor="rt")


def draw_axis(
    draw: ImageDraw.ImageDraw,
    box: Tuple[float, float, float, float],
    x_ticks: Sequence[Tuple[float, str]] = (),
    y_ticks: Sequence[Tuple[float, str]] = (),
    x_label: str = "",
    y_label: str = "",
    show_y: bool = True,
) -> None:
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y1), fill=FAINT, width=2)
    if show_y:
        draw.line((x0, y0, x0, y1), fill=FAINT, width=2)
    for ratio, legend in x_ticks:
        x = x0 + (x1 - x0) * ratio
        draw.line((x, y1, x, y1 + 6), fill=FAINT, width=2)
        label(draw, (x, y1 + 24), legend, 16, MUTED, role="sans", anchor="ms")
    for ratio, legend in y_ticks:
        y = y1 - (y1 - y0) * ratio
        draw.line((x0 - 6, y, x0, y), fill=FAINT, width=2)
        label(draw, (x0 - 12, y), legend, 16, MUTED, role="sans", anchor="rm")
    if x_label:
        label(draw, (x1, y1 + 44), x_label, 17, MUTED, role="sans", anchor="rt")
    if y_label:
        label(draw, (x0, y0 - 12), y_label, 17, MUTED, role="sans", anchor="lb")


def draw_dashed_line(
    d: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    fill: Tuple[int, ...],
    width: int = 2,
    dash: float = 10,
    gap: float = 7,
) -> None:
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


def draw_arrow_hi(
    d: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    fill: Tuple[int, ...],
    width: int = 3,
    head_len: float = 14,
    head_ang: float = 0.42,
) -> None:
    d.line((*p0, *p1), fill=fill, width=width)
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    w1 = (p1[0] - head_len * math.cos(ang - head_ang), p1[1] - head_len * math.sin(ang - head_ang))
    w2 = (p1[0] - head_len * math.cos(ang + head_ang), p1[1] - head_len * math.sin(ang + head_ang))
    d.polygon([p1, w1, w2], fill=fill)


# ---------------------------------------------------------------------------
# Archival Portraits
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _load_archival_portrait_cached(
    path_str: str,
    crop: Optional[Tuple[float, float, float, float]],
    centering: Tuple[float, float],
    width: int,
    height: int,
) -> Image.Image:
    img = Image.open(path_str).convert("RGB")
    if crop is not None:
        w, h = img.size
        img = img.crop((int(w * crop[0]), int(h * crop[1]), int(w * crop[2]), int(h * crop[3])))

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


def load_archival_portrait(
    path: Union[str, Path],
    crop: Optional[Tuple[float, float, float, float]] = None,
    centering: Tuple[float, float] = (0.5, 0.38),
    width: int = 172,
    height: int = 202,
) -> Image.Image:
    """Load, crop, harmonize into archival warm-silver duotone, and vignette-blend a portrait."""
    crop_key = tuple(float(v) for v in crop) if crop is not None else None
    cent_key = (float(centering[0]), float(centering[1]))
    return _load_archival_portrait_cached(str(Path(path).resolve()), crop_key, cent_key, int(width), int(height))


def paste_portrait(
    draw: ImageDraw.ImageDraw,
    portrait: Union[Image.Image, str, Path],
    cx: float,
    cy: float,
    *,
    width: int = 172,
    height: int = 202,
    alpha: float = 1.0,
    ring_color: Optional[Tuple[int, int, int]] = None,
    ring_alpha: int = 175,
    crop: Optional[Tuple[float, float, float, float]] = None,
    centering: Tuple[float, float] = (0.5, 0.38),
) -> None:
    """Composite an archival portrait centered at (cx, cy) with an optional oval halo ring."""
    canvas = getattr(draw, "_canvas", None)
    if canvas is None or alpha <= 0.01:
        return
    if isinstance(portrait, Image.Image):
        port = portrait
        width, height = port.size
    else:
        port = load_archival_portrait(portrait, crop=crop, centering=centering, width=width, height=height)
    if alpha < 0.999:
        port = port.copy()
        a = port.getchannel("A").point(lambda v: int(round(v * alpha)))
        port.putalpha(a)
    x0 = int(round(cx - width / 2))
    y0 = int(round(cy - height / 2))
    if canvas.mode == "RGBA":
        canvas.alpha_composite(port, dest=(x0, y0))
    else:
        canvas.paste(port, (x0, y0), port)
    if ring_color is not None:
        def _paint_ring(d, m, s):
            p0 = m(cx - width * 0.45, cy - height * 0.45)
            p1 = m(cx + width * 0.45, cy + height * 0.45)
            d.ellipse((*p0, *p1), outline=(*ring_color, int(ring_alpha * alpha)), width=2 * s)
        aa_overlay(draw, (x0 - 6, y0 - 6, x0 + width + 6, y0 + height + 6), _paint_ring, width=canvas.width, height=canvas.height)


# ---------------------------------------------------------------------------
# Stage Frame Compositor (CameraRig + HUD + Mascot + Subtitles + Fades)
# ---------------------------------------------------------------------------


def default_mascot_mood_and_gaze(scene: str, step: int) -> Tuple[str, Tuple[int, int]]:
    if scene == "outro":
        return "happy", (640, 300)
    return "explain", (590, 355)


def render_scene_frame(
    t: float,
    context: Dict[str, Any],
    scene_titles: Dict[str, str],
    scene_drawers: Dict[str, Callable],
    *,
    episode_code: str,
    brand: str = "钟形之外",
    mascot_fn: Optional[Callable[[str, int], Tuple[str, Tuple[int, int]]]] = None,
    accent: Tuple[int, int, int] = BLUE,
    width: int = STAGE_W,
    height: int = STAGE_H,
    rig: Optional[CameraRig] = None,
    stage_fn: Optional[Callable[[], Image.Image]] = None,
) -> Image.Image:
    """Render one complete episode frame with breathing camera, locked HUD chrome, Little Sigma, and subtitles."""
    segments = context["segments"]
    cue = segments[max(0, bisect_right(context["starts"], t) - 1)]
    step, scene = cue["step"], cue["scene"]
    elapsed = max(0.0, t - cue["start"])

    image = (stage_fn() if stage_fn is not None else stage(width, height)).copy()
    draw = ImageDraw.Draw(image)
    draw._canvas = image
    scene_drawers[scene](draw, step, elapsed, t)

    cam = rig if rig is not None else CameraRig(preset="breathe", zoom_amount=0.018, pan_px=9.0, breath_hz=0.22)
    # Convert opaque stage to RGB once before camera rig so Pillow skips RGBA<->RGBa premultiply conversions
    # and the video renderer receives RGB directly (bit-exact with RGBA BICUBIC).
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = apply_camera_rig(image, local_t=t, duration=context["duration"], rig=cam)

    # Pure-black locked HUD bands so chrome & subtitles stay rock-solid
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 86), fill=INK)
    draw.rectangle((0, 628, width, height), fill=INK)

    label(draw, (84, 44), brand, 22, WHITE, "serif_heavy")
    label(draw, (204, 46), episode_code, 18, accent, "math_bold")
    label(draw, (1196, 46), scene_titles[scene], 19, MUTED, anchor="rt")
    draw.line((84, 82, 1196, 82), fill=FAINT, width=1)
    prog_w = 1112.0 * clamp(t / max(1e-6, context["duration"]), 0.0, 1.0)
    draw.line((84, 82, 84 + prog_w, 82), fill=accent, width=2)

    mood, eyes = (mascot_fn or default_mascot_mood_and_gaze)(scene, step)
    image = draw_sigma_creature(
        image,
        (1186, 618),
        scale=0.54,
        t=t,
        mood=mood,
        look_at=eyes,
        talk_level=speech_level_at(t, segments),
        facing="left",
    )

    if cue["start"] <= t <= cue["end"]:
        draw = ImageDraw.Draw(image)
        draw.line((84, 633, 1196, 633), fill=(31, 43, 62), width=1)
        label(draw, (width / 2, 665), cue["subtitle"], 27, WHITE, role="sans", anchor="mm")

    first_light = progress(t, 0.42)
    last_light = progress(context["duration"] - t, 0.65)
    if first_light * last_light < 1.0:
        image = Image.blend(Image.new("RGB", image.size, INK), image, first_light * last_light)
    return image


# ---------------------------------------------------------------------------
# Narration, Subtitle Validation, & Soundtrack Pipeline
# ---------------------------------------------------------------------------


def validate_subtitles(scenes: Dict[str, Sequence[Tuple[str, str]]], max_chars: int = 24) -> int:
    """Verify every on-screen subtitle obeys the <= `max_chars` hard rule. Returns total cue count."""
    violations: List[str] = []
    total = 0
    for scene, cues in scenes.items():
        for step, (_, subtitle) in enumerate(cues):
            total += 1
            if len(subtitle) > max_chars:
                violations.append(f"{scene}_{step:02d} ({len(subtitle)}>{max_chars}): {subtitle}")
    if violations:
        raise ValueError("Subtitle length violations:\n" + "\n".join(violations))
    return total


def build_episode_audio(
    scenes: Dict[str, Sequence[Tuple[str, str]]],
    work_dir: Union[str, Path],
    *,
    voice: str = "zh-CN-YunyangNeural",
    rate: str = "-3%",
    voice_only: bool = False,
    mix_only: bool = False,
    check_only: bool = False,
    max_chars: int = 24,
    lead_in: float = 0.85,
    step_pause: float = 0.34,
    scene_pause: float = 0.60,
    tail_pause: float = 2.40,
    bgm_idle_gain: float = 0.28,
    bgm_ducked_gain: float = 0.085,
) -> Optional[Dict[str, Any]]:
    """Validate subtitles, reuse cached TTS takes, synthesize new cues, write audio_manifest.json, and mix BGM."""
    work = Path(work_dir)
    total_cues = validate_subtitles(scenes, max_chars=max_chars)
    if check_only:
        print(f"Validated {total_cues} cues across {len(scenes)} scenes (all <= {max_chars} chars).", flush=True)
        return None

    segments = [
        {
            "id": f"{scene}_{step:02d}",
            "scene": scene,
            "step": step,
            "text": text,
            "subtitle": subtitle,
            "pause_after": scene_pause if step + 1 == len(cues) else step_pause,
        }
        for scene, cues in scenes.items()
        for step, (text, subtitle) in enumerate(cues)
    ]
    if not segments:
        raise ValueError("SCENES is empty")
    segments[-1]["pause_after"] = tail_pause

    takes: Dict[str, Dict[str, Any]] = {}
    for path in (work / "audio_manifest.json", work / "voice" / "audio_manifest.json"):
        if path.is_file():
            archive = json.loads(path.read_text(encoding="utf-8"))
            if (archive.get("voice"), archive.get("rate")) == (voice, rate):
                takes.update(
                    {cue["text"]: cue for cue in archive["segments"] if Path(cue["file"]).is_file()}
                )

    if not mix_only:
        new = [cue for cue in segments if cue["text"] not in takes]
        if new:
            print(f"Synthesizing {len(new)} cues via edge-tts...", flush=True)
            recorded = generate_voiceover(new, work / "voice", voice=voice, rate=rate)
            takes.update({cue["text"]: cue for cue in recorded["segments"]})

    cursor = lead_in
    for cue in segments:
        take = takes[cue["text"]]
        cue.update(
            file=take["file"],
            duration=take["duration"],
            start=round(cursor, 3),
            end=round(cursor + take["duration"], 3),
        )
        cursor += take["duration"] + cue["pause_after"]

    manifest = {
        "voice": voice,
        "rate": rate,
        "total_duration": round(cursor, 3),
        "segments": segments,
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "audio_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Recorded {len(segments)} cues. Duration: {manifest['total_duration']:.2f}s.", flush=True)

    if not voice_only:
        mix_soundtrack(manifest, work / "soundtrack.m4a", bgm_idle_gain=bgm_idle_gain, bgm_ducked_gain=bgm_ducked_gain)
        print(f"Mixed soundtrack: {work / 'soundtrack.m4a'}", flush=True)
    return manifest


def run_audio_cli(
    scenes: Dict[str, Sequence[Tuple[str, str]]],
    work_dir: Union[str, Path],
    argv: Optional[Sequence[str]] = None,
    **kwargs,
) -> Optional[Dict[str, Any]]:
    """Drop-in CLI entry point for an episode's `episode_audio.py`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice-only", action="store_true")
    parser.add_argument("--mix-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate cues without TTS")
    args = parser.parse_args(argv)
    return build_episode_audio(
        scenes,
        work_dir,
        voice_only=args.voice_only,
        mix_only=args.mix_only,
        check_only=args.check_only,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Chapter Muxing, Review Proxy, & Episode CLI
# ---------------------------------------------------------------------------


def _escape_ffmeta(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
    )


def build_chapters_ffmeta(
    segments: Sequence[Dict[str, Any]],
    duration: float,
    scene_titles: Dict[str, str],
) -> str:
    """Build FFMETADATA1 chapter text from timed episode segments (`step == 0` marks chapter starts)."""
    starts = [(cue["scene"], round(float(cue["start"]) * 1000)) for cue in segments if cue.get("step") == 0]
    if not starts:
        raise ValueError("No chapter start cues (step == 0) found in segments")
    starts[0] = (starts[0][0], 0)
    ends = [ms for _, ms in starts[1:]] + [round(float(duration) * 1000)]
    entries = [
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle={_escape_ffmeta(scene_titles[scene])}\n"
        for (scene, start), end in zip(starts, ends)
    ]
    return ";FFMETADATA1\n" + "".join(entries)


def export_with_chapters(
    video: Union[str, Path],
    segments: Sequence[Dict[str, Any]],
    duration: float,
    scene_titles: Dict[str, str],
    out_mp4: Union[str, Path],
    meta_path: Union[str, Path],
) -> Path:
    """Write `chapters.ffmeta` and losslessly mux chapters + `+faststart` into `out_mp4`."""
    meta = Path(meta_path)
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(build_chapters_ffmeta(segments, duration, scene_titles), encoding="utf-8")

    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video),
            "-i", str(meta),
            "-map", "0:v", "-map", "0:a",
            "-map_metadata", "1", "-map_chapters", "1",
            "-c", "copy", "-movflags", "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def build_review_proxy(
    src_mp4: Union[str, Path],
    proxy_mp4: Union[str, Path],
    crf: int = 26,
    preset: str = "veryfast",
) -> Path:
    """Transcode a compact review copy (< 80 MB) while keeping audio stream bit-identical."""
    out = Path(proxy_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(src_mp4),
            "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-c:a", "copy", "-movflags", "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def find_reference_stills(
    episodes_root: Union[str, Path],
    candidates: Sequence[Tuple[str, Sequence[str]]] = DEFAULT_REFERENCE_CANDIDATES,
    limit: int = 3,
) -> List[Path]:
    root = Path(episodes_root)
    refs: List[Path] = []
    for rel_dir, names in candidates:
        cand_dir = root / rel_dir
        if cand_dir.is_dir():
            for ref_name in names:
                rp = cand_dir / ref_name
                if rp.is_file() and rp not in refs:
                    refs.append(rp)
                    if len(refs) >= limit:
                        return refs
    return refs


@dataclass
class EpisodeSpec:
    """Declarative specification for an episode's preview, QA, render, and chapter export workflow."""

    episode_code: str
    episode_dir: Path
    work_dir: Path
    final_mp4_name: str
    titles: Dict[str, str]
    still_beats: Sequence[Tuple[str, str, int]]
    render_fn: Callable[[float, Dict[str, Any]], Image.Image]
    render_spec: Optional[str] = None
    context_notes: str = ""
    style_rules: Sequence[str] = field(default_factory=lambda: list(DEFAULT_STYLE_RULES))
    extra_texts: Sequence[str] = ()
    width: int = STAGE_W
    height: int = STAGE_H
    fps: int = 24
    crf: int = 17
    preset: str = "veryfast"
    workers: int = 8
    target_score: float = 8.8
    min_dim_score: float = 8.0
    proxy_threshold_mb: float = 80.0
    keep_raw_video: bool = False
    reference_stills: Optional[Sequence[Path]] = None
    fingerprint_paths: Sequence[Union[str, Path]] = ()


def run_episode_cli(spec: EpisodeSpec, argv: Optional[Sequence[str]] = None) -> None:
    """Drop-in CLI entry point for an episode's `render_episode.py`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true", help="Render keyframe previews + contact sheet")
    parser.add_argument("--audit-preview", action="store_true", help="Run preview hard audit + build critic packet")
    parser.add_argument("--round", type=int, default=1, help="Critic review round index")
    parser.add_argument("--audit-final", action="store_true", help="Run final MP4 hard audit + build final critic packet")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing shards and render from scratch")
    parser.add_argument("--workers", type=int, default=spec.workers, help="Parallel render workers")
    parser.add_argument("--keep-raw", action="store_true", default=spec.keep_raw_video, help="Keep work/episode.mp4 after chapter mux")
    args = parser.parse_args(argv)

    work = Path(spec.work_dir)
    ep_dir = Path(spec.episode_dir)
    manifest = json.loads((work / "audio_manifest.json").read_text(encoding="utf-8"))
    duration = manifest["total_duration"]
    segments = manifest["segments"]
    context = {"segments": segments, "starts": [s["start"] for s in segments], "duration": duration}

    visible_texts = list(spec.titles.values()) + [cue["subtitle"] for cue in segments] + list(spec.extra_texts)

    if args.stills or args.audit_preview:
        by_key = {(cue["scene"], cue["step"]): cue for cue in segments}
        beats = []
        for name, sc, st in spec.still_beats:
            cue = by_key[(sc, st)]
            ts = cue["start"] + min(cue["duration"] * 0.78, max(2.0, cue["duration"] - 0.35))
            beats.append((name, ts))
        stills_dir = work / "stills"
        sheet = render_previews(spec.render_fn, beats, stills_dir, context=context, thumb_size=(480, 270))
        print(f"Contact sheet: {sheet}", flush=True)

        if args.audit_preview:
            hard = run_hard_audit(
                stage="preview",
                texts=visible_texts,
                segments=segments,
                preview_dir=stills_dir,
                render_fn=spec.render_fn,
                duration=duration,
                context=context,
            )
            print(hard.to_markdown(), flush=True)
            media_paths = [sheet] + sorted(p for p in stills_dir.glob("*.jpg") if p.stem != "contact_sheet")
            refs = (
                list(spec.reference_stills)
                if spec.reference_stills is not None
                else find_reference_stills(ep_dir.parent)
            )
            packet = build_review_packet(
                stage="preview",
                media_paths=media_paths,
                hard_audit=hard,
                out_dir=work / "review",
                round_idx=args.round,
                target_score=spec.target_score,
                min_dim_score=spec.min_dim_score,
                reference_images=refs[:3],
                style_rules=list(spec.style_rules),
                context_notes=spec.context_notes,
            )
            print(f"Review packet ready: {packet['critic_prompt']}", flush=True)
        return

    if args.audit_final:
        final_mp4 = ep_dir / spec.final_mp4_name
        hard_final = run_hard_audit(
            stage="final",
            texts=visible_texts,
            segments=segments,
            mp4_path=final_mp4,
            duration=duration,
            expected_size=(spec.width, spec.height),
            expected_fps=spec.fps,
        )
        print(hard_final.to_markdown(), flush=True)
        review_video = final_mp4
        if final_mp4.is_file() and final_mp4.stat().st_size > spec.proxy_threshold_mb * 1e6:
            review_video = build_review_proxy(final_mp4, work / "review_proxy.mp4")
        packet = build_review_packet(
            stage="final",
            media_paths=[review_video, work / "stills" / "contact_sheet.jpg"],
            hard_audit=hard_final,
            out_dir=work / "review_final",
            round_idx=args.round,
            target_score=spec.target_score,
            min_dim_score=spec.min_dim_score,
        )
        suffix = f" (proxy: {review_video.stat().st_size / 1e6:.1f} MB)" if review_video != final_mp4 else ""
        print(f"Final review packet ready: {packet['critic_prompt']}{suffix}", flush=True)
        return

    fn_target: Union[Callable, str] = (
        spec.render_spec
        if spec.render_spec
        else f"episodes.{ep_dir.name}.render_episode:render_frame"
    )
    raw_video = work / "episode.mp4"
    video = render_video(
        fn_target,
        duration,
        raw_video,
        work_dir=work / "video",
        audio_path=work / "soundtrack.m4a",
        audio_codec="copy",
        context=context,
        width=spec.width,
        height=spec.height,
        fps=spec.fps,
        crf=spec.crf,
        preset=spec.preset,
        workers=args.workers,
        resume=not args.no_resume,
        search_dirs=[ep_dir.parents[1]],
        fingerprint_paths=spec.fingerprint_paths,
    )
    out = export_with_chapters(
        video,
        segments,
        duration,
        spec.titles,
        ep_dir / spec.final_mp4_name,
        work / "chapters.ffmeta",
    )
    if not args.keep_raw and raw_video.exists() and out.exists() and out.stat().st_size > 1024:
        raw_video.unlink()
    print(f"Exported final episode: {out}", flush=True)
