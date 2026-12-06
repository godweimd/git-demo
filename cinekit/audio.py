"""
Acoustic cinematic soundtrack synthesizer & sidechain voiceover mixer.
- Physical-inspired felt upright piano + lush velvet stereo string pad
- Subtle chapter transition chimes & low swells
- Automatic smooth RMS sidechain ducking when narration is active
- Final EBU R128 broadcast loudness normalization (-15 LUFS)
"""
import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

SR = 48000

# Harmonic chord palettes: each bar is (pad_midi_notes, arpeggio_midi_notes)
MOOD_PROGRESSIONS: Dict[str, List[Tuple[List[int], List[int]]]] = {
    "contemplative": [
        ([50, 57, 62, 65], [50, 57, 62, 65, 69, 65, 62, 57]),  # Dm
        ([46, 53, 58, 62], [46, 53, 58, 62, 65, 62, 58, 53]),  # Bbmaj7
        ([41, 48, 57, 60], [41, 48, 57, 60, 64, 60, 57, 48]),  # Fmaj7
        ([48, 55, 60, 62], [48, 55, 60, 62, 67, 62, 60, 55]),  # Csus2
    ],
    "uplifting": [
        ([41, 53, 57, 64], [41, 53, 57, 64, 69, 64, 57, 53]),  # Fmaj7
        ([48, 55, 60, 64], [48, 55, 60, 64, 67, 64, 60, 55]),  # C
        ([46, 53, 57, 62], [46, 53, 57, 62, 65, 62, 57, 53]),  # Bbmaj7
        ([50, 57, 62, 64], [50, 57, 62, 64, 69, 64, 62, 57]),  # Dm9
    ],
    "mystery": [
        ([45, 52, 57, 60], [45, 52, 57, 60, 64, 60, 57, 52]),  # Am
        ([41, 48, 53, 57], [41, 48, 53, 57, 60, 57, 53, 48]),  # F
        ([43, 50, 55, 59], [43, 50, 55, 59, 62, 59, 55, 50]),  # G
        ([40, 47, 52, 55], [40, 47, 52, 55, 59, 55, 52, 47]),  # Em
    ],
}


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def synth_felt_piano_note(freq: float, dur: float, vel: float = 0.7, sr: int = SR) -> np.ndarray:
    """Warm upright felt piano note with soft hammer attack & gentle string stiffness."""
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    B = 0.00018
    sig = np.zeros(n, dtype=np.float64)
    harmonics = [(1, 1.00, 1.05), (2, 0.44, 1.55), (3, 0.19, 2.35), (4, 0.08, 3.30), (5, 0.032, 4.50)]
    for k, amp, decay_mul in harmonics:
        fk = freq * k * math.sqrt(1.0 + B * k * k)
        if fk > 11000:
            continue
        tau = max(0.35, 3.4 / (decay_mul * ((freq / 261.6) ** 0.35)))
        sig += amp * np.exp(-t / tau) * np.sin(2.0 * math.pi * fk * t + 0.15 * k)

    atk_n = max(1, int(0.016 * sr))
    sig[:atk_n] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(atk_n) / atk_n))
    rel_n = min(n, int(0.18 * sr))
    sig[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)
    return (sig * vel * 0.22).astype(np.float32)


def synth_velvet_pad_chord(freqs: Sequence[float], dur: float, vel: float = 0.20, sr: int = SR) -> np.ndarray:
    """Warm stereo string pad voiced to leave a clean midrange pocket for narration."""
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    for idx, f in enumerate(freqs):
        for dt, pan_l, pan_r in ((-0.0022, 0.72, 0.28), (0.0024, 0.28, 0.72), (0.0, 0.5, 0.5)):
            ph = 2.0 * math.pi * f * (1.0 + dt) * t + idx * 1.1
            w = 0.72 * np.sin(ph) + 0.22 * np.sin(2.0 * ph) + 0.06 * np.sin(3.0 * ph)
            left += w * pan_l
            right += w * pan_r

    atk = min(n // 2, int(1.5 * sr))
    rel = min(n // 2, int(1.8 * sr))
    env = np.ones(n, dtype=np.float64)
    if atk > 0:
        env[:atk] = 0.5 * (1.0 - np.cos(np.pi * np.arange(atk) / atk))
    if rel > 0:
        env[-rel:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(rel) / rel))
    env *= 0.90 + 0.10 * np.sin(2.0 * math.pi * 0.18 * t)

    norm = max(1.0, len(freqs) * 1.6)
    return (np.stack([left * env, right * env], axis=-1) * (vel / norm)).astype(np.float32)


def synth_chime(freq: float, dur: float = 1.8, amp: float = 0.08, sr: int = SR) -> np.ndarray:
    """Delicate glass/bell chapter transition chime."""
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    sig = (
        1.00 * np.exp(-t / 0.65) * np.sin(2.0 * math.pi * freq * t)
        + 0.35 * np.exp(-t / 0.32) * np.sin(2.0 * math.pi * freq * 2.002 * t)
        + 0.12 * np.exp(-t / 0.18) * np.sin(2.0 * math.pi * freq * 2.998 * t)
    )
    atk = min(n, int(0.012 * sr))
    sig[:atk] *= np.linspace(0.0, 1.0, atk)
    sig *= amp
    pan_l = sig * (0.55 + 0.15 * np.sin(2.0 * math.pi * 1.5 * t))
    pan_r = sig * (0.55 - 0.15 * np.sin(2.0 * math.pi * 1.5 * t))
    return np.stack([pan_l, pan_r], axis=-1).astype(np.float32)


def synth_warm_swell(dur: float = 1.2, base_hz: float = 87.3, amp: float = 0.08, sr: int = SR) -> np.ndarray:
    """Gentle low cinematic transition swell."""
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    env = np.sin(np.pi * t / dur) ** 1.7
    f_sweep = base_hz * (1.0 + 0.08 * (t / dur))
    ph = 2.0 * math.pi * np.cumsum(f_sweep) / sr
    sig = (0.75 * np.sin(ph) + 0.25 * np.sin(2.0 * ph)) * env * amp
    return np.stack([sig, sig], axis=-1).astype(np.float32)


def _add_stereo(buf: np.ndarray, clip: np.ndarray, start_sec: float, sr: int = SR) -> None:
    s0 = int(start_sec * sr)
    if s0 >= len(buf) or s0 + len(clip) <= 0:
        return
    c0 = max(0, -s0)
    b0 = max(0, s0)
    length = min(len(buf) - b0, len(clip) - c0)
    if length > 0:
        buf[b0 : b0 + length] += clip[c0 : c0 + length]


def read_wav_stereo(path: Union[str, Path], sr: int = SR) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != sr:
            raise ValueError(f"Expected {sr}Hz wav, got {wf.getframerate()}Hz in {path}")
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch == 1:
        return np.stack([data, data], axis=-1)
    return data.reshape(-1, nch)[:, :2]


def write_wav_stereo(path: Union[str, Path], data: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(data, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def generate_bgm(
    total_dur: float,
    scene_boundaries: Sequence[float] = (0.0,),
    mood: str = "contemplative",
    uplift_after: Optional[float] = None,
    bar_dur: float = 4.0,
    seed: int = 2026,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize a full-length stereo documentary acoustic score (felt piano + velvet pad + chimes)."""
    n_total = int(math.ceil(total_dur * sr)) + sr
    bgm = np.zeros((n_total, 2), dtype=np.float32)

    base_prog = MOOD_PROGRESSIONS.get(mood, MOOD_PROGRESSIONS["contemplative"])
    up_prog = MOOD_PROGRESSIONS["uplifting"]
    rng = np.random.default_rng(seed)

    num_bars = int(total_dur / bar_dur) + 1
    for b in range(num_bars):
        t0 = b * bar_dur
        if t0 > max(0.0, total_dur - 0.8):
            break
        prog = up_prog if (uplift_after is not None and t0 >= uplift_after) else base_prog
        pad_notes, arp_notes = prog[b % len(prog)]

        pad_clip = synth_velvet_pad_chord([midi_to_hz(m) for m in pad_notes], min(bar_dur + 1.4, total_dur - t0 + 0.5), vel=0.19, sr=sr)
        _add_stereo(bgm, pad_clip, t0, sr=sr)

        step = bar_dur / 8.0
        for i, m in enumerate(arp_notes):
            if b % 2 == 0 and i in (3, 6):
                continue
            if b % 2 == 1 and i in (2, 5):
                continue
            note_t = t0 + i * step + float(rng.uniform(-0.014, 0.014))
            if note_t < 0 or note_t > max(0.2, total_dur - 1.2):
                continue
            vel = float(rng.uniform(0.50, 0.72)) * (1.15 if i == 0 else 0.85)
            tone = synth_felt_piano_note(midi_to_hz(m), dur=min(2.9, max(0.8, total_dur - note_t)), vel=vel, sr=sr)
            pan = float(np.clip((m - 58) / 28.0, -0.42, 0.42))
            _add_stereo(bgm, np.stack([tone * math.sqrt(0.5 * (1 - pan)), tone * math.sqrt(0.5 * (1 + pan))], axis=-1), note_t, sr=sr)

    # Transition cues
    chime_notes = [74, 76, 77, 79, 81, 84]
    for idx, t_b in enumerate(scene_boundaries):
        if t_b <= 0.1:
            _add_stereo(bgm, synth_warm_swell(dur=min(1.6, total_dur), base_hz=73.4, amp=0.09, sr=sr), 0.0, sr=sr)
        elif t_b < total_dur - 0.5:
            _add_stereo(bgm, synth_warm_swell(dur=1.0, base_hz=87.3, amp=0.07, sr=sr), max(0.0, t_b - 0.35), sr=sr)
            _add_stereo(bgm, synth_chime(midi_to_hz(chime_notes[idx % len(chime_notes)]), dur=1.9, amp=0.065, sr=sr), t_b, sr=sr)

    end_idx = int(math.ceil(total_dur * sr))
    bgm = bgm[:end_idx]

    # Gentle stereo room diffusion
    rev = np.zeros_like(bgm)
    for d_ms, g, swap in ((37, 0.16, False), (79, 0.12, True), (131, 0.08, False), (211, 0.05, True)):
        d_s = int(d_ms * sr / 1000.0)
        if d_s < len(bgm):
            src = bgm[:-d_s, ::-1] if swap else bgm[:-d_s]
            rev[d_s:] += src * g
    bgm = bgm + rev

    # Smooth fade in & fade out
    fi = min(len(bgm) // 3, int(1.4 * sr))
    fo = min(len(bgm) // 2, int(2.2 * sr))
    if fi > 0:
        bgm[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    if fo > 0:
        bgm[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
    return bgm


def mix_soundtrack(
    manifest_or_path: Union[Dict, str, Path],
    out_m4a: Union[str, Path],
    mood: str = "contemplative",
    uplift_ratio: float = 0.65,
    bgm_idle_gain: float = 0.42,
    bgm_ducked_gain: float = 0.15,
    voice_gain: float = 0.94,
    target_lufs: float = -15.0,
    audio_codec: str = "aac",
) -> Path:
    """
    Build a complete mixed stereo AAC soundtrack from an `audio_manifest.json` (or dict):
    - Places all voiceover wavs on their exact start timestamps
    - Synthesizes organic felt-piano + string pad BGM with chapter transition chimes
    - Smoothly ducks BGM beneath speech and normalizes to broadcast EBU R128 loudness
    """
    data = json.loads(Path(manifest_or_path).read_text(encoding="utf-8")) if not isinstance(manifest_or_path, dict) else manifest_or_path
    total_dur = float(data["total_duration"])
    segs = data.get("segments", [])
    n_total = int(math.ceil(total_dur * SR))

    voice = np.zeros((n_total, 2), dtype=np.float32)
    speech_mask = np.zeros(n_total, dtype=np.float32)

    scene_boundaries = [0.0]
    last_scene = segs[0].get("scene") if segs else None
    for seg in segs:
        sc = seg.get("scene")
        if sc and sc != last_scene and sc != "outro":
            scene_boundaries.append(max(0.0, float(seg["start"]) - 0.42))
            last_scene = sc
        if seg.get("file") and Path(seg["file"]).exists():
            clip = read_wav_stereo(seg["file"])
            _add_stereo(voice, clip, float(seg["start"]))
            s0 = max(0, int(float(seg["start"]) * SR))
            e0 = min(n_total, s0 + len(clip))
            speech_mask[s0:e0] = 1.0

    uplift_at = total_dur * uplift_ratio if total_dur >= 45.0 else None
    bgm = generate_bgm(total_dur, scene_boundaries=scene_boundaries, mood=mood, uplift_after=uplift_at)
    if len(bgm) < n_total:
        bgm = np.pad(bgm, ((0, n_total - len(bgm)), (0, 0)))
    else:
        bgm = bgm[:n_total]

    # Silky sidechain ducking envelope (10ms hop)
    hop = 480
    n_hops = max(1, n_total // hop)
    m_ds = speech_mask[: n_hops * hop].reshape(n_hops, hop).max(axis=1)
    env_ds = np.zeros_like(m_ds)
    cur = 0.0
    for i, v in enumerate(m_ds):
        cur += (v - cur) * (0.14 if v > cur else 0.022)
        env_ds[i] = cur
    env_full = np.interp(np.arange(n_total), np.arange(len(env_ds)) * hop, env_ds).astype(np.float32)

    bgm_gain = (bgm_idle_gain - (bgm_idle_gain - bgm_ducked_gain) * env_full)[:, None]
    mixed = voice * voice_gain + bgm * bgm_gain

    peak = float(np.max(np.abs(mixed))) + 1e-6
    if peak > 0.92:
        mixed *= 0.92 / peak

    out_m4a = Path(out_m4a)
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_m4a.with_suffix(".pre_mix.wav")
    write_wav_stereo(tmp_wav, mixed)

    ac = (audio_codec or "aac").lower()
    codec_flags = ["-c:a", "libmp3lame", "-b:a", "256k"] if ac == "mp3" else ["-c:a", "aac", "-b:a", "256k"]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(tmp_wav),
        "-af", f"loudnorm=I={target_lufs}:TP=-1.2:LRA=11",
        "-ar", str(SR), "-ac", "2",
        *codec_flags,
        str(out_m4a),
    ]
    subprocess.run(cmd, check=True)
    tmp_wav.unlink(missing_ok=True)
    return out_m4a
