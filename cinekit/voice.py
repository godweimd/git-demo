"""
Documentary voiceover synthesis & studio mastering chain.
Converts raw TTS (or recorded voice) into warm, non-robotic broadcast narration and builds an
exact-duration audio_manifest.json timeline.
"""
import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

# Default calm, natural documentary voice (avoids overused short-video marketing voices)
DEFAULT_VOICE = "zh-CN-YunyangNeural"
DEFAULT_RATE = "-4%"

# Broadcast EQ + de-essing + gentle optical compression + microscopic studio early reflection
STUDIO_VOICE_AF = (
    "highpass=f=70,"
    "equalizer=f=165:width_type=q:w=1.1:g=2.4,"
    "equalizer=f=320:width_type=q:w=1.4:g=-1.0,"
    "equalizer=f=2800:width_type=q:w=1.6:g=0.8,"
    "equalizer=f=5200:width_type=q:w=2.0:g=-2.6,"
    "equalizer=f=7800:width_type=q:w=1.8:g=-3.2,"
    "lowpass=f=11800,"
    "acompressor=threshold=-20dB:ratio=2.4:attack=12:release=140:makeup=2.2,"
    "aecho=0.92:0.95:14:0.06,"
    "alimiter=limit=0.92"
)


def probe_duration(path: Union[str, Path]) -> float:
    """Measure exact media duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    return float(subprocess.check_output(cmd, text=True).strip())


def master_voice_file(
    raw_path: Union[str, Path],
    out_wav: Union[str, Path],
    sample_rate: int = 48000,
    af_chain: str = STUDIO_VOICE_AF,
) -> Path:
    """Apply studio documentary voice mastering to any TTS or recorded speech clip."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(raw_path),
        "-af", af_chain,
        "-ar", str(sample_rate), "-ac", "2",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


async def _generate_async(
    segments: Sequence[Dict[str, Any]],
    work_dir: Path,
    voice: str,
    rate: str,
    opening_silence: float,
    default_pause: float,
) -> Dict[str, Any]:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "edge-tts is required for online TTS synthesis. Install with: pip install edge-tts (or uv run --with edge-tts ...)"
        ) from exc

    raw_dir = work_dir / "audio_raw"
    wav_dir = work_dir / "audio"
    raw_dir.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)

    manifest_segs: List[Dict[str, Any]] = []
    cursor = opening_silence

    manifest_path = work_dir / "audio_manifest.json"
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (prev.get("voice"), prev.get("rate")) == (voice, rate):
                for seg_prev in prev.get("segments", []):
                    if seg_prev.get("file") and Path(seg_prev["file"]).is_file():
                        existing_by_id[seg_prev["text"]] = seg_prev
        except Exception:
            pass

    for idx, seg in enumerate(segments):
        seg_id = seg.get("id", f"s{idx + 1:02d}")
        raw_path = raw_dir / f"{seg_id}.mp3"
        wav_path = wav_dir / f"{seg_id}.wav"

        reused = existing_by_id.get(seg["text"])
        if reused and Path(reused["file"]).is_file():
            wav_path = Path(reused["file"])
            dur = float(reused["duration"])
        else:
            last_err: Optional[Exception] = None
            for attempt in range(1, 6):
                try:
                    comm = edge_tts.Communicate(seg["text"], voice=seg.get("voice", voice), rate=seg.get("rate", rate))
                    buf = bytearray()
                    async for chunk in comm.stream():
                        if chunk["type"] == "audio":
                            buf.extend(chunk["data"])
                    if not buf:
                        raise RuntimeError(f"Empty TTS audio buffer for {seg_id}")
                    raw_path.write_bytes(bytes(buf))
                    master_voice_file(raw_path, wav_path)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    wait_s = min(12.0, 1.5 * (2 ** (attempt - 1)))
                    await asyncio.sleep(wait_s)
            if last_err is not None:
                raise last_err
            dur = probe_duration(wav_path)
            await asyncio.sleep(0.18)

        pause = float(seg.get("pause_after", default_pause))
        item = dict(seg)
        item["id"] = seg_id
        item["subtitle"] = seg.get("subtitle", seg["text"])
        item["file"] = str(wav_path).replace("\\", "/")
        item["start"] = round(cursor, 3)
        item["duration"] = round(dur, 3)
        item["end"] = round(cursor + dur, 3)
        cursor += dur + pause
        manifest_segs.append(item)

        # Checkpoint partial manifest so transient network errors resume seamlessly
        partial = {
            "voice": voice,
            "rate": rate,
            "total_duration": round(cursor, 3),
            "segments": manifest_segs,
        }
        manifest_path.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")

    timeline = {
        "voice": voice,
        "rate": rate,
        "total_duration": round(cursor, 3),
        "segments": manifest_segs,
    }
    manifest_path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    return timeline


def generate_voiceover(
    segments: Sequence[Dict[str, Any]],
    work_dir: Union[str, Path],
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    opening_silence: float = 0.75,
    default_pause: float = 0.45,
) -> Dict[str, Any]:
    """
    Generate mastered documentary voiceover clips and save `<work_dir>/audio_manifest.json`.
    Each segment dict requires: `{"text": "..."}` and optionally `id`, `scene`, `subtitle`, `pause_after`.
    """
    return asyncio.run(
        _generate_async(
            segments=segments,
            work_dir=Path(work_dir),
            voice=voice,
            rate=rate,
            opening_silence=opening_silence,
            default_pause=default_pause,
        )
    )
