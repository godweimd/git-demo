"""
Automated hard quality gates & independent critic-subagent review loop for cinekit.

Architecture (inspired by production video QA pipelines):
  Tier 1 (Pre-render, <50ms):  Glyph/tofu check + subtitle length/CPS/overlap checks.
  Tier 2 (Preview frames):     Frame exposure/blank check, edge-clipping safety check,
                               subtitle band contrast check, and anti-slideshow freeze detection.
  Tier 3 (Final MP4/audio):    FFprobe stream/codec/sync verification + FFmpeg loudness/clipping/silence audit.
  Tier 4 (Critic Subagent):    Generates a blind-review packet (`critic_prompt.md`, `rubric.json`, `hard_audit.json`)
                               for an isolated read-only critic subagent, parses its JSON scorecard,
                               evaluates pass/retry thresholds, and logs round-by-round convergence.
"""
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .fonts import TextCapture, capture_drawn_text, verify_glyphs


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class AuditIssue:
    gate: str
    severity: str  # "fail" | "warn" | "info"
    message: str
    location: str = ""
    metric: Optional[Dict[str, Any]] = None


@dataclass
class HardAuditReport:
    stage: str
    issues: List[AuditIssue] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @property
    def fail_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "fail")

    @property
    def warn_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warn")

    @property
    def passed(self) -> bool:
        return self.fail_count == 0

    def extend(self, other: "HardAuditReport") -> "HardAuditReport":
        self.issues.extend(other.issues)
        self.metrics.update(other.metrics)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "fail_count": self.fail_count,
            "warn_count": self.warn_count,
            "created_at": self.created_at,
            "metrics": self.metrics,
            "issues": [asdict(i) for i in self.issues],
        }

    def to_markdown(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [
            f"### Hard QA Audit ({self.stage}) — **{status}**",
            f"- Fails: `{self.fail_count}` | Warnings: `{self.warn_count}`",
        ]
        if not self.issues:
            lines.append("- All automated hard gates passed with 0 issues.")
        else:
            for item in self.issues:
                loc = f" `{item.location}`" if item.location else ""
                lines.append(f"- **[{item.severity.upper()}]** `{item.gate}`{loc}: {item.message}")
        return "\n".join(lines)

    def save_json(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p


@dataclass(frozen=True)
class RubricDimension:
    key: str
    label: str
    weight: float
    criteria: str
    stages: Tuple[str, ...] = ("preview", "final")


DEFAULT_RUBRIC: Tuple[RubricDimension, ...] = (
    RubricDimension(
        key="composition_layout",
        label="构图与安全区排版",
        weight=0.20,
        criteria="元素是否居中平衡、留白充分、无撞边裁切、无卡片/文字/图注/字幕相互遮挡重叠。",
        stages=("preview", "final"),
    ),
    RubricDimension(
        key="legibility_typography",
        label="字号对比度与排版可读性",
        weight=0.20,
        criteria="中英文与数学公式是否清晰易读、无缺字豆腐块、深浅背景对比充足、单屏文字不过载。",
        stages=("preview", "final"),
    ),
    RubricDimension(
        key="visual_polish",
        label="视觉美学与层次感",
        weight=0.15,
        criteria="光影配色是否高级克制、主次视觉焦点是否明确、图表清晰度与整体电影级风格是否统一。",
        stages=("preview", "final"),
    ),
    RubricDimension(
        key="motion_pacing",
        label="动效节奏与防 PPT 呼吸感",
        weight=0.15,
        criteria="镜头推进与微动是否自然不卡顿、有无超过 3 秒的死静帧 PPT 感、转场与信息揭示节奏是否舒服。",
        stages=("preview", "final"),
    ),
    RubricDimension(
        key="audio_sync",
        label="音画同步与声音母带",
        weight=0.15,
        criteria="旁白语速与画面揭示/字幕时间轴是否严丝合缝、人声是否清晰温暖、BGM 闪避是否自然无爆音断音。",
        stages=("final",),
    ),
    RubricDimension(
        key="content_accuracy",
        label="信息准确度与叙事清晰度",
        weight=0.15,
        criteria="标题、数据、公式、图注和结论是否前后一致无事实笔误，观众看一眼就能抓住当前镜头的核心观点。",
        stages=("preview", "final"),
    ),
)


@dataclass
class ReviewDecision:
    round_idx: int
    stage: str
    passed: bool
    weighted_score: float
    target_score: float
    min_dim_score: float
    dimension_scores: Dict[str, float]
    blocking_issues: List[Dict[str, Any]]
    all_issues: List[Dict[str, Any]]
    summary: str
    next_action: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Tier 1: Text, Glyph & Subtitle Timeline Gates
# ---------------------------------------------------------------------------


def check_text_glyphs(
    texts: Sequence[str],
    roles: Sequence[str] = ("serif_heavy", "sans_bold", "sans_med"),
) -> List[AuditIssue]:
    """Verify zero missing-glyph tofu boxes across all visible strings and font roles."""
    issues: List[AuditIssue] = []
    joined = "\n".join(str(t) for t in texts if t)
    if not joined.strip():
        return issues

    # Strip inline math_typeset control tokens (_ ^ { }) before checking CJK/UI fonts
    cleaned = re.sub(r"[_^{}]", "", joined)
    for role in roles:
        missing = verify_glyphs(role, cleaned)
        if missing:
            issues.append(
                AuditIssue(
                    gate="glyph_coverage",
                    severity="fail",
                    location=f"font:{role}",
                    message=f"字体角色 {role!r} 缺少 {len(missing)} 个字形（会渲染成豆腐块）: {''.join(missing[:20])}",
                    metric={"missing_count": len(missing), "missing_chars": missing[:30]},
                )
            )
    return issues


def _format_font_key(path: str, index: int) -> str:
    name = Path(path).name if not path.startswith("<") else path
    return f"{name}#{index}" if index else name


def check_drawn_glyphs(capture: TextCapture) -> Tuple[List[AuditIssue], Dict[str, Any]]:
    """
    Glyph gate over text that was *actually painted* (see `capture_drawn_text`), checked against the
    exact font each string was drawn with. Catches tofu in strings missing from hand-written text lists
    and characters drawn with a font that lacks them (e.g. CJK in a Latin math font).
    """
    issues: List[AuditIssue] = []
    for (path, index), missing in sorted(capture.find_missing().items()):
        font_name = _format_font_key(path, index)
        firsts = capture.chars[(path, index)]
        examples = []
        for ch in missing[:5]:
            tag, sample = firsts.get(ch, (None, ""))
            clean_sample = " ".join(sample.split())[:24]
            examples.append(f"{ch!r}@{tag or '?'}「{clean_sample}」")
        issues.append(
            AuditIssue(
                gate="drawn_glyph_coverage",
                severity="fail",
                location=f"font:{font_name}",
                message=(
                    f"画面实际绘制的文字中有 {len(missing)} 个字符在字体 {font_name} 里缺字形（会显示为豆腐块）: "
                    f"{''.join(missing[:20])}；首次出现: {'; '.join(examples)}"
                ),
                metric={
                    "missing_count": len(missing),
                    "missing_chars": missing[:30],
                    "first_seen": {ch: firsts.get(ch, (None, ""))[0] for ch in missing[:30]},
                },
            )
        )
    metrics = {
        "fonts_used": sorted(_format_font_key(p, idx) for p, idx in capture.chars),
        "unique_strings": len(capture.strings),
        "unique_chars": len({ch for chars in capture.chars.values() for ch in chars}),
    }
    return issues, metrics


def check_subtitle_readability(
    segments: Sequence[Dict[str, Any]],
    max_chars: int = 30,
    max_cps: float = 8.5,
    min_duration: float = 0.55,
) -> List[AuditIssue]:
    """Audit audio_manifest segments for overly long subtitles, rushed pacing, or timestamp overlaps."""
    issues: List[AuditIssue] = []
    prev_end: Optional[float] = None
    prev_id = ""

    for idx, seg in enumerate(segments):
        sid = str(seg.get("id", f"seg_{idx + 1:02d}"))
        sub = str(seg.get("subtitle", seg.get("text", ""))).strip()
        s0 = float(seg.get("start", 0.0))
        s1 = float(seg.get("end", s0))
        dur = s1 - s0

        if dur <= 0.0:
            issues.append(
                AuditIssue(
                    gate="subtitle_timeline",
                    severity="fail",
                    location=sid,
                    message=f"字幕时间区间非法: start={s0:.2f}s >= end={s1:.2f}s",
                )
            )
            continue

        if dur < min_duration:
            issues.append(
                AuditIssue(
                    gate="subtitle_timeline",
                    severity="warn",
                    location=sid,
                    message=f"单条字幕时长过短 ({dur:.2f}s < {min_duration:.2f}s)，可能一闪而过",
                    metric={"duration": round(dur, 3)},
                )
            )

        if prev_end is not None and s0 < prev_end - 0.02:
            issues.append(
                AuditIssue(
                    gate="subtitle_overlap",
                    severity="fail",
                    location=f"{prev_id}->{sid}",
                    message=f"相邻字幕时间重叠: {prev_id} 结束于 {prev_end:.2f}s，但 {sid} 开始于 {s0:.2f}s",
                )
            )
        prev_end = s1
        prev_id = sid

        char_len = len(sub)
        if char_len > max_chars:
            issues.append(
                AuditIssue(
                    gate="subtitle_length",
                    severity="warn",
                    location=sid,
                    message=f"字幕偏长 ({char_len} 字 > {max_chars} 字)，在 1920 宽底部可能拥挤或超边: {sub[:36]}…",
                    metric={"chars": char_len, "max_chars": max_chars},
                )
            )

        cps = char_len / max(0.1, dur)
        if cps > max_cps:
            issues.append(
                AuditIssue(
                    gate="subtitle_pacing",
                    severity="warn",
                    location=sid,
                    message=f"字幕阅读速度过快 ({cps:.1f} 字/秒 > {max_cps:.1f} 字/秒)，建议拆句或加长停顿",
                    metric={"cps": round(cps, 2), "duration": round(dur, 2)},
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Tier 2: Frame-Level Visual & Anti-Slideshow Motion Gates
# ---------------------------------------------------------------------------


def check_frame_quality(
    img: Image.Image,
    label: str = "frame",
    has_subtitle: bool = True,
    edge_margin_px: int = 18,
) -> Tuple[List[AuditIssue], Dict[str, float]]:
    """
    Fast deterministic visual gate on a single rendered frame:
    - Detects accidental black/blank/flat frames
    - Detects bright foreground elements colliding with outer edge margins (clipping risk)
    - Checks bottom subtitle band luminance so white cinema subtitles remain legible
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    mean_lum = float(lum.mean())
    std_lum = float(lum.std())
    p99_lum = float(np.percentile(lum, 99))
    issues: List[AuditIssue] = []

    # Allow pure pitch-black minimalist cinema frames (low mean_lum but high std_lum from crisp curves/math)
    if mean_lum < 1.5 or std_lum < 2.5 or (mean_lum < 4.5 and std_lum < 6.0):
        issues.append(
            AuditIssue(
                gate="frame_blank_or_black",
                severity="fail",
                location=label,
                message=f"疑似黑屏或空白帧 (mean_lum={mean_lum:.1f}, std_lum={std_lum:.1f})",
                metric={"mean_lum": round(mean_lum, 2), "std_lum": round(std_lum, 2)},
            )
        )
    elif mean_lum > 235.0:
        issues.append(
            AuditIssue(
                gate="frame_overexposed",
                severity="warn",
                location=label,
                message=f"画面整体过曝 (mean_lum={mean_lum:.1f})",
                metric={"mean_lum": round(mean_lum, 2)},
            )
        )

    # Check left/right outer strips (skip top 6px timeline rail and bottom 12px) for high-luminance edge collisions
    m = max(4, min(edge_margin_px, w // 20))
    left_strip = lum[8 : h - 12, :m]
    right_strip = lum[8 : h - 12, w - m :]
    left_bright = float((left_strip > 170.0).mean())
    right_bright = float((right_strip > 170.0).mean())
    if left_bright > 0.025 or right_bright > 0.025:
        issues.append(
            AuditIssue(
                gate="edge_clipping",
                severity="warn",
                location=label,
                message=(
                    f"左右安全边距 ({m}px) 内检测到高亮内容，可能存在文字或卡片撞边/裁切 "
                    f"(left={left_bright * 100:.1f}%, right={right_bright * 100:.1f}%)"
                ),
                metric={"left_bright_ratio": round(left_bright, 4), "right_bright_ratio": round(right_bright, 4)},
            )
        )

    # Subtitle band contrast check (bottom 10% excluding outer 15% horizontal margins)
    sub_band = lum[int(h * 0.90) : int(h * 0.985), int(w * 0.15) : int(w * 0.85)]
    sub_band_p85 = float(np.percentile(sub_band, 85)) if sub_band.size else 0.0
    if has_subtitle and sub_band_p85 > 155.0:
        issues.append(
            AuditIssue(
                gate="subtitle_contrast",
                severity="warn",
                location=label,
                message=f"底部字幕带背景过亮 (p85_lum={sub_band_p85:.1f})，可能降低白色电影字幕可读性",
                metric={"subtitle_band_p85": round(sub_band_p85, 1)},
            )
        )

    metrics = {
        "mean_lum": round(mean_lum, 2),
        "std_lum": round(std_lum, 2),
        "p99_lum": round(p99_lum, 2),
        "left_edge_bright": round(left_bright, 4),
        "right_edge_bright": round(right_bright, 4),
        "subtitle_band_p85": round(sub_band_p85, 2),
    }
    return issues, metrics


def audit_preview_dir(
    preview_dir: Union[str, Path],
    has_subtitle: bool = True,
    exclude_contact_sheet: bool = True,
) -> HardAuditReport:
    """Run deterministic frame quality gates over all preview images in `preview_dir`."""
    pdir = Path(preview_dir)
    report = HardAuditReport(stage="preview_frames")
    if not pdir.exists():
        report.issues.append(
            AuditIssue(gate="preview_dir", severity="fail", location=str(pdir), message="预览图目录不存在")
        )
        return report

    img_files = sorted(
        p for p in pdir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        and (not exclude_contact_sheet or p.stem.lower() != "contact_sheet")
    )
    if not img_files:
        report.issues.append(
            AuditIssue(gate="preview_dir", severity="fail", location=str(pdir), message="预览图目录中未找到图片文件")
        )
        return report

    frame_stats: Dict[str, Dict[str, float]] = {}
    for fp in img_files:
        with Image.open(fp) as im:
            issues, m = check_frame_quality(im, label=fp.name, has_subtitle=has_subtitle)
            report.issues.extend(issues)
            frame_stats[fp.name] = m

    report.metrics["preview_frame_count"] = len(img_files)
    report.metrics["frames"] = frame_stats
    return report


def check_motion_liveness(
    render_fn: Callable[[float, Dict[str, Any]], Image.Image],
    duration: float,
    context: Optional[Dict[str, Any]] = None,
    sample_interval: float = 0.5,
    max_freeze_sec: float = 3.0,
    diff_threshold: float = 0.28,
    text_capture: Optional[TextCapture] = None,
) -> Tuple[List[AuditIssue], Dict[str, Any]]:
    """
    Anti-slideshow liveness gate: samples frames across the timeline and flags frozen segments
    where consecutive downsampled frames differ by less than `diff_threshold` (0..255 MAD)
    for longer than `max_freeze_sec`. If `text_capture` is given, each sample is tagged with its
    timestamp so drawn-glyph issues can report where a character first appears.
    """
    ctx = context or {}
    step = max(0.2, float(sample_interval))
    ts = list(np.arange(0.15, max(0.2, duration - 0.10), step))
    if len(ts) < 2:
        return [], {"sampled_frames": len(ts), "max_freeze_span_sec": 0.0}

    prev_arr: Optional[np.ndarray] = None
    prev_t: float = float(ts[0])
    freeze_start: Optional[float] = None
    freeze_spans: List[Tuple[float, float]] = []
    mads: List[float] = []

    for cur_t in ts:
        if text_capture is not None:
            text_capture.tag = f"{float(cur_t):.1f}s"
        im = render_fn(float(cur_t), ctx).convert("RGB").resize((320, 180), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        if prev_arr is not None:
            mad = float(np.abs(arr - prev_arr).mean())
            mads.append(mad)
            if mad < diff_threshold:
                if freeze_start is None:
                    freeze_start = prev_t
            else:
                if freeze_start is not None:
                    if prev_t - freeze_start >= max_freeze_sec:
                        freeze_spans.append((round(freeze_start, 2), round(prev_t, 2)))
                    freeze_start = None
        prev_arr = arr
        prev_t = float(cur_t)

    if freeze_start is not None and prev_t - freeze_start >= max_freeze_sec:
        freeze_spans.append((round(freeze_start, 2), round(prev_t, 2)))

    issues: List[AuditIssue] = []
    max_span = 0.0
    for s0, s1 in freeze_spans:
        span = s1 - s0
        max_span = max(max_span, span)
        issues.append(
            AuditIssue(
                gate="freeze_frame",
                severity="warn",
                location=f"{s0:.1f}s-{s1:.1f}s",
                message=f"检测到持续 {span:.1f}s 画面几乎静止（易显 PPT 呆板感），建议启用 CameraRig 微动或增加节奏变化",
                metric={"start_s": s0, "end_s": s1, "span_s": round(span, 2)},
            )
        )

    return issues, {
        "sampled_frames": len(ts),
        "mean_frame_mad": round(float(np.mean(mads)) if mads else 0.0, 3),
        "min_frame_mad": round(float(np.min(mads)) if mads else 0.0, 3),
        "freeze_spans": freeze_spans,
        "max_freeze_span_sec": round(max_span, 2),
    }


# ---------------------------------------------------------------------------
# Tier 3: Final MP4 & Audio Track Gates (FFprobe / FFmpeg)
# ---------------------------------------------------------------------------


def audit_audio_track(
    media_path: Union[str, Path],
    silence_noise_db: float = -45.0,
    max_silence_sec: float = 3.5,
) -> Tuple[List[AuditIssue], Dict[str, Any]]:
    """Run FFmpeg `volumedetect` and `silencedetect` to catch clipping, weak loudness, or mid-track dropouts."""
    p = Path(media_path)
    issues: List[AuditIssue] = []
    metrics: Dict[str, Any] = {}
    if not p.exists():
        issues.append(AuditIssue(gate="audio_exists", severity="fail", location=str(p), message="音视频文件不存在"))
        return issues, metrics

    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(p),
        "-vn",
        "-af", f"volumedetect,silencedetect=noise={silence_noise_db}dB:d={max_silence_sec}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    log = res.stderr or ""

    m_mean = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", log)
    m_max = re.search(r"max_volume:\s*([-\d.]+)\s*dB", log)
    mean_db = float(m_mean.group(1)) if m_mean else None
    max_db = float(m_max.group(1)) if m_max else None
    metrics["mean_volume_db"] = mean_db
    metrics["max_volume_db"] = max_db

    if mean_db is None or max_db is None:
        issues.append(
            AuditIssue(gate="audio_stream", severity="fail", location=p.name, message="未能检测到有效音频轨或音轨解析失败")
        )
        return issues, metrics

    if max_db >= -0.2:
        issues.append(
            AuditIssue(
                gate="audio_clipping",
                severity="warn",
                location=p.name,
                message=f"音频峰值过高 (max_volume={max_db:.1f} dB)，存在削波爆音风险",
                metric={"max_volume_db": max_db},
            )
        )
    if mean_db < -34.0:
        issues.append(
            AuditIssue(
                gate="audio_too_quiet",
                severity="warn",
                location=p.name,
                message=f"整体平均音量过低 (mean_volume={mean_db:.1f} dB)，建议检查母带响度归一化",
                metric={"mean_volume_db": mean_db},
            )
        )

    silences: List[Dict[str, float]] = []
    starts = [float(x) for x in re.findall(r"silence_start:\s*([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", log)]
    for i, (e_t, dur) in enumerate(ends):
        st = starts[i] if i < len(starts) else max(0.0, e_t - dur)
        silences.append({"start": round(st, 2), "end": round(e_t, 2), "duration": round(dur, 2)})
        # Ignore gentle opening lead-in (< 1.5s)
        if st > 1.5 and dur >= max_silence_sec:
            issues.append(
                AuditIssue(
                    gate="audio_silence_dropout",
                    severity="warn",
                    location=f"{st:.1f}s-{e_t:.1f}s",
                    message=f"音轨中段检测到长达 {dur:.1f}s 的静音段，请确认是否意外断音或漏混旁白",
                    metric={"start": round(st, 2), "end": round(e_t, 2), "duration": round(dur, 2)},
                )
            )
    metrics["long_silences"] = silences
    return issues, metrics


def audit_video_file(
    mp4_path: Union[str, Path],
    expected_duration: Optional[float] = None,
    expected_fps: Optional[float] = None,
    expected_size: Optional[Tuple[int, int]] = None,
    check_audio: bool = True,
) -> HardAuditReport:
    """Comprehensive FFprobe + FFmpeg audit on a rendered MP4 deliverable."""
    p = Path(mp4_path)
    report = HardAuditReport(stage="final_video")
    if not p.exists():
        report.issues.append(AuditIssue(gate="video_exists", severity="fail", location=str(p), message="成品视频文件不存在"))
        return report

    fsize = p.stat().st_size
    report.metrics["file_size_mb"] = round(fsize / (1024 * 1024), 2)
    if fsize < 4096:
        report.issues.append(AuditIssue(gate="video_size", severity="fail", location=p.name, message=f"视频文件过小 ({fsize} bytes)"))
        return report

    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)],
        text=True,
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if v_stream is None:
        report.issues.append(AuditIssue(gate="video_stream", severity="fail", location=p.name, message="缺少视频流"))
        return report

    w = int(v_stream.get("width", 0))
    h = int(v_stream.get("height", 0))
    pix_fmt = str(v_stream.get("pix_fmt", ""))
    v_codec = str(v_stream.get("codec_name", ""))
    v_dur = float(v_stream.get("duration") or info.get("format", {}).get("duration") or 0.0)

    fps_str = str(v_stream.get("r_frame_rate", "0/1"))
    num, den = (fps_str.split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))

    report.metrics["video"] = {
        "codec": v_codec,
        "pix_fmt": pix_fmt,
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "duration": round(v_dur, 3),
    }

    if pix_fmt and pix_fmt != "yuv420p":
        report.issues.append(
            AuditIssue(
                gate="video_pix_fmt",
                severity="warn",
                location=p.name,
                message=f"像素格式为 {pix_fmt!r}（非 yuv420p），部分播放器/微信/PPT 可能无法兼容播放",
            )
        )
    if expected_size is not None and (w, h) != tuple(expected_size):
        report.issues.append(
            AuditIssue(
                gate="video_resolution",
                severity="fail",
                location=p.name,
                message=f"分辨率不匹配: 实际 {w}x{h} != 预期 {expected_size[0]}x{expected_size[1]}",
            )
        )
    if expected_fps is not None and abs(fps - expected_fps) > 0.5:
        report.issues.append(
            AuditIssue(
                gate="video_fps",
                severity="warn",
                location=p.name,
                message=f"帧率偏差: 实际 {fps:.2f}fps != 预期 {expected_fps:.2f}fps",
            )
        )
    if expected_duration is not None and abs(v_dur - expected_duration) > 0.6:
        report.issues.append(
            AuditIssue(
                gate="video_duration",
                severity="warn",
                location=p.name,
                message=f"总时长偏差: 实际 {v_dur:.2f}s vs 预期 {expected_duration:.2f}s",
            )
        )

    if check_audio:
        if a_stream is None:
            report.issues.append(AuditIssue(gate="audio_missing", severity="fail", location=p.name, message="成品视频缺少音频流"))
        else:
            a_dur = float(a_stream.get("duration") or v_dur)
            report.metrics["audio"] = {
                "codec": str(a_stream.get("codec_name", "")),
                "sample_rate": int(a_stream.get("sample_rate", 0)),
                "channels": int(a_stream.get("channels", 0)),
                "duration": round(a_dur, 3),
            }
            if abs(v_dur - a_dur) > 0.45:
                report.issues.append(
                    AuditIssue(
                        gate="av_sync_length",
                        severity="warn",
                        location=p.name,
                        message=f"音画时长差异偏大: 视频 {v_dur:.2f}s vs 音频 {a_dur:.2f}s",
                    )
                )
            a_issues, a_metrics = audit_audio_track(p)
            report.issues.extend(a_issues)
            report.metrics["audio"].update(a_metrics)

    return report


def run_hard_audit(
    stage: str = "preview",
    texts: Optional[Sequence[str]] = None,
    segments: Optional[Sequence[Dict[str, Any]]] = None,
    preview_dir: Optional[Union[str, Path]] = None,
    render_fn: Optional[Callable[[float, Dict[str, Any]], Image.Image]] = None,
    duration: Optional[float] = None,
    context: Optional[Dict[str, Any]] = None,
    mp4_path: Optional[Union[str, Path]] = None,
    has_subtitle: bool = True,
    expected_size: Optional[Tuple[int, int]] = None,
    expected_fps: Optional[float] = None,
    capture_glyphs: bool = True,
) -> HardAuditReport:
    """
    Unified entry point running all applicable deterministic QA gates in one call.
    `texts`: optional hand-listed strings checked against the default font roles.
    `capture_glyphs`: when `render_fn` is given, also record every string actually drawn during the
    timeline liveness sweep (every 0.5 s) and verify it against the exact font used.
    """
    report = HardAuditReport(stage=stage)

    if texts:
        report.issues.extend(check_text_glyphs(texts))
        report.metrics["checked_text_blocks"] = len(texts)

    if segments:
        report.issues.extend(check_subtitle_readability(segments))
        report.metrics["checked_segments"] = len(segments)

    if preview_dir is not None:
        report.extend(audit_preview_dir(preview_dir, has_subtitle=has_subtitle))

    if render_fn is not None and duration is not None and duration > 0.5:
        if capture_glyphs:
            with capture_drawn_text() as cap:
                m_issues, m_metrics = check_motion_liveness(render_fn, duration=duration, context=context, text_capture=cap)
            g_issues, g_metrics = check_drawn_glyphs(cap)
            report.issues.extend(g_issues)
            report.metrics["drawn_text"] = g_metrics
        else:
            m_issues, m_metrics = check_motion_liveness(render_fn, duration=duration, context=context)
        report.issues.extend(m_issues)
        report.metrics["motion_liveness"] = m_metrics

    if mp4_path is not None:
        report.extend(
            audit_video_file(
                mp4_path,
                expected_duration=duration,
                expected_fps=expected_fps,
                expected_size=expected_size,
                check_audio=True,
            )
        )

    return report


# ---------------------------------------------------------------------------
# Tier 4: Independent Critic Subagent Review Loop Protocol
# ---------------------------------------------------------------------------


def _active_rubric(stage: str, rubric: Optional[Sequence[RubricDimension]] = None) -> List[RubricDimension]:
    base = list(rubric or DEFAULT_RUBRIC)
    return [d for d in base if stage in d.stages]


def build_review_packet(
    stage: str,
    media_paths: Sequence[Union[str, Path]],
    hard_audit: HardAuditReport,
    out_dir: Union[str, Path],
    round_idx: int = 1,
    target_score: float = 8.5,
    min_dim_score: float = 7.5,
    prev_issues: Optional[Sequence[Dict[str, Any]]] = None,
    context_notes: str = "",
    rubric: Optional[Sequence[RubricDimension]] = None,
    reference_images: Optional[Sequence[Union[str, Path]]] = None,
    style_rules: Optional[Sequence[str]] = None,
) -> Dict[str, Path]:
    """
    Create a self-contained blind-review packet for an isolated read-only critic subagent:
      - `hard_audit.json`: deterministic QA results
      - `rubric.json`: active weighted dimensions for this stage (`"preview"` or `"final"`)
      - `critic_prompt.md`: ready-to-send prompt instructing the critic subagent to inspect the
        media files (and optional `reference_images` style anchors) directly and reply with a
        strict structured JSON scorecard.
    """
    if stage not in ("preview", "final"):
        raise ValueError(f"stage must be 'preview' or 'final', got {stage!r}")

    round_dir = Path(out_dir) / f"round_{round_idx:02d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    audit_path = hard_audit.save_json(round_dir / "hard_audit.json")
    dims = _active_rubric(stage, rubric)
    total_w = sum(d.weight for d in dims) or 1.0
    rubric_payload = {
        "stage": stage,
        "round": round_idx,
        "target_score": target_score,
        "min_dim_score": min_dim_score,
        "reference_images": [str(Path(r).resolve()) for r in (reference_images or ())],
        "style_rules": list(style_rules or ()),
        "dimensions": [
            {
                "key": d.key,
                "label": d.label,
                "weight": round(d.weight / total_w, 4),
                "criteria": d.criteria,
            }
            for d in dims
        ],
    }
    rubric_path = round_dir / "rubric.json"
    rubric_path.write_text(json.dumps(rubric_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    abs_media = [str(Path(m).resolve()) for m in media_paths]
    media_list_md = "\n".join(f"- `{p}`" for p in abs_media)
    rubric_md = "\n".join(
        f"- **`{d['key']}`**（{d['label']}，权重 {d['weight'] * 100:.0f}%）：{d['criteria']}"
        for d in rubric_payload["dimensions"]
    )
    score_schema = ",\n".join(f'    "{d["key"]}": 0.0' for d in rubric_payload["dimensions"])

    ref_block = ""
    if reference_images:
        abs_refs = [str(Path(r).resolve()) for r in reference_images]
        refs_md = "\n".join(f"- `{p}`" for p in abs_refs)
        ref_block = f"""
## 视觉标杆锚点（Reference Anchors — 必须先读取并与待审帧并排对比！）
下列图片代表本片追求的**顶流商业/纪录片级美学标杆**（请忽略截图边缘可能残留的播放器/平台 UI，只关注核心画面的构图、黑场纯度、无框羽化质感、字体排版、公式精致度与极简呼吸感）：
{refs_md}

> **锚定打分规则**：将我们的待审帧与上述标杆图直接并排比较。如果画面仍带有“廉价卡片盒堆砌 / 网格底纹噪音 / 生硬边框 / 字体发糊 / 配色杂乱”等与标杆脱节的质感差距，`visual_polish` 与 `composition_layout` **不得超过 7.2 分**。
"""

    rules_block = ""
    if style_rules:
        r_md = "\n".join(f"- {rule}" for rule in style_rules)
        rules_block = f"""
## 本片硬性审美红线
{r_md}
"""

    prev_block = ""
    if prev_issues:
        items_md = "\n".join(
            f"- [{it.get('severity', 'major')}] `{it.get('location', '?')}`: {it.get('problem', '')}"
            for it in prev_issues
        )
        prev_block = f"""
## 上一轮遗留问题（本轮必须逐条复查是否彻底修好）
{items_md}
"""

    extra_notes = f"\n## 背景说明（仅作事实校对，不代表可以降低视觉标准）\n{context_notes.strip()}\n" if context_notes.strip() else ""

    prompt_md = f"""# 独立只读视频审片官任务书（第 {round_idx} 轮 · {stage.upper()} 验收）

你是一名**完全独立、只读权限、标准严苛的科学可视化与纪录片审片官**。
你没有参与本视频的代码编写；你的唯一职责是**亲自用文件读取工具打开并审阅下方媒体文件**，给出客观、零客套、可定位修改的专业打分与整改清单。

> 严格纪律：
> 1. **禁止盲打分**：必须先实际读取下列每一个标杆图与待审图片/视频文件后再评分。
> 2. **拒绝虚高分**：8.5 分代表“可直接对外发布/学术汇报”，有明显重叠、裁切、糊图、PPT 呆板感或音画错位时，对应维度**不得高于 7.0 分**。
> 3. **修改意见必须可落地**：每个问题必须指明具体 `location`（帧文件名或 `MM:SS` 时间戳）、画面区域（如左上/右栏/底部字幕带）以及精确改法。
{ref_block}{rules_block}
## 必须亲自审阅的待审媒体文件
{media_list_md}

## 自动化硬质检结果（已由程序跑完）
{hard_audit.to_markdown()}
{prev_block}{extra_notes}
## 评分维度（满分 10 分，通过门槛：加权总分 ≥ {target_score} 且所有单项 ≥ {min_dim_score} 且无 critical 问题）
{rubric_md}

## 输出格式（必须严格返回合法 JSON，可包裹在 ```json 代码块中）
```json
{{
  "round": {round_idx},
  "stage": "{stage}",
  "scores": {{
{score_schema}
  }},
  "issues": [
    {{
      "dimension": "composition_layout",
      "severity": "critical | major | minor",
      "location": "02_kpi_1.jpg 或 00:12-00:16",
      "region": "右侧卡片底部 / 底部字幕区 / 全画幅",
      "problem": "精确描述视觉或音画缺陷",
      "fix_suggestion": "精确到参数/字号/坐标/时长的修改建议"
    }}
  ],
  "strengths": ["值得保留的亮点 1", "亮点 2"],
  "summary": "一句直击要害的总评与本轮最优先修改方向"
}}
```
"""
    prompt_path = round_dir / "critic_prompt.md"
    prompt_path.write_text(prompt_md, encoding="utf-8")

    return {
        "round_dir": round_dir,
        "hard_audit": audit_path,
        "rubric": rubric_path,
        "critic_prompt": prompt_path,
    }


def _extract_json_object(raw: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    txt = str(raw).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL)
    if m:
        txt = m.group(1)
    else:
        first = txt.find("{")
        last = txt.rfind("}")
        if first != -1 and last != -1 and last > first:
            txt = txt[first : last + 1]
    return json.loads(txt)


def parse_and_evaluate_review(
    raw_review: Union[str, Dict[str, Any]],
    stage: str = "preview",
    target_score: float = 8.5,
    min_dim_score: float = 7.5,
    hard_audit: Optional[HardAuditReport] = None,
    rubric: Optional[Sequence[RubricDimension]] = None,
    history_path: Optional[Union[str, Path]] = None,
    round_idx: int = 1,
) -> ReviewDecision:
    """
    Parse a critic subagent's JSON response, compute weighted score against active rubric,
    enforce hard-gate & blocking-issue constraints, and optionally append to `review_history.jsonl`.
    """
    data = _extract_json_object(raw_review)
    dims = _active_rubric(stage, rubric)
    raw_scores = data.get("scores", {})

    dim_scores: Dict[str, float] = {}
    weighted_sum = 0.0
    weight_total = 0.0
    low_dims: List[str] = []

    for d in dims:
        if d.key not in raw_scores:
            raise ValueError(f"Critic review JSON missing required dimension score: {d.key!r}")
        val = float(raw_scores[d.key])
        val = max(0.0, min(10.0, val))
        dim_scores[d.key] = round(val, 2)
        weighted_sum += val * d.weight
        weight_total += d.weight
        if val < min_dim_score:
            low_dims.append(f"{d.key}={val:.1f}<{min_dim_score:.1f}")

    weighted_score = round(weighted_sum / max(1e-6, weight_total), 2)
    all_issues = list(data.get("issues", []))
    blocking = [
        it for it in all_issues
        if str(it.get("severity", "")).lower() in ("critical", "major")
    ]
    critical = [
        it for it in all_issues
        if str(it.get("severity", "")).lower() == "critical"
    ]

    hard_failed = hard_audit is not None and not hard_audit.passed
    if hard_failed and hard_audit is not None:
        for h_it in hard_audit.issues:
            if h_it.severity == "fail":
                blocking.insert(
                    0,
                    {
                        "dimension": "hard_gate",
                        "severity": "critical",
                        "location": h_it.location or h_it.gate,
                        "region": "automated_gate",
                        "problem": f"[{h_it.gate}] {h_it.message}",
                        "fix_suggestion": "必须先修复自动化硬质检失败项后再复审。",
                    },
                )

    passed = (
        (not hard_failed)
        and (weighted_score >= target_score)
        and (not low_dims)
        and (not critical)
    )

    if passed:
        next_action = "ACCEPT: 达到验收标准，可进入下一阶段渲染或最终交付。"
    else:
        reasons = []
        if hard_failed:
            reasons.append("硬质检存在 FAIL")
        if critical:
            reasons.append(f"存在 {len(critical)} 个 critical 问题")
        if weighted_score < target_score:
            reasons.append(f"加权分 {weighted_score:.2f} < {target_score:.2f}")
        if low_dims:
            reasons.append("低分维度: " + ", ".join(low_dims))
        next_action = f"ITERATE: 未达标（{'；'.join(reasons)}），请按 blocking_issues 逐项修改后发起第 {round_idx + 1} 轮复审。"

    decision = ReviewDecision(
        round_idx=int(data.get("round", round_idx)),
        stage=stage,
        passed=passed,
        weighted_score=weighted_score,
        target_score=target_score,
        min_dim_score=min_dim_score,
        dimension_scores=dim_scores,
        blocking_issues=blocking,
        all_issues=all_issues,
        summary=str(data.get("summary", "")),
        next_action=next_action,
    )

    if history_path is not None:
        hp = Path(history_path)
        hp.parent.mkdir(parents=True, exist_ok=True)
        record = decision.to_dict()
        record["recorded_at"] = datetime.now(timezone.utc).isoformat()
        with hp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return decision
