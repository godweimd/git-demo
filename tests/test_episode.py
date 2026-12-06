"""
Tests for cinekit.episode: shared 3B1B stage helpers, portrait loading, subtitle validation,
chapter ffmeta/muxing, render_scene_frame, and end-to-end EpisodeSpec + run_episode_cli.
Run directly (`python tests/test_episode.py`) or with pytest.
"""
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck
from cinekit import episode as ep

OUT = ROOT / "out" / "test_episode"


def _write_dummy_wav(path: Path, seconds: float = 1.6, freq: float = 220.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 48000
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (0.25 * np.sin(2 * math.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


def _draw_demo_scene(draw, step, elapsed, t):
    ep.heading(draw, "中心极限定理演示")
    ep.subheading(draw, "cinekit.episode 公共原语回归", right_text="STEP " + str(step))
    box = (120, 230, 620, 520)
    ep.draw_axis(draw, box, x_ticks=[(0.0, "0"), (0.5, "1"), (1.0, "2")], y_ticks=[(0.0, "0"), (1.0, "1")], x_label="t", y_label="p(t)")

    def _paint(d, m, s):
        ep.draw_dashed_line(d, m(120, 375), m(620, 375), (*ep.GOLD, 210), width=2 * s, dash=8 * s, gap=5 * s)
        ep.draw_arrow_hi(d, m(180, 460), m(540, 290), (*ep.MINT, 240), width=3 * s, head_len=12 * s)
        pts = [m(120 + i * 5, 500 - 190 * math.sin(i / 30.0 + t)) for i in range(100)]
        d.line(pts, fill=(*ep.BLUE, 255), width=3 * s)

    ep.aa_overlay(draw, (110, 220, 635, 535), _paint)
    ep.formula(draw, (760, 360), "E[X] = \u03bc", size=40, fill=ep.WHITE, color_map={"X": ep.BLUE, "\u03bc": ep.GOLD})


def _draw_outro_scene(draw, step, elapsed, t):
    ep.heading(draw, "结语")
    ep.label(draw, (120, 300), "公共模块测试完成", 32, ep.MINT, role="serif_heavy")


DEMO_TITLES = {"intro": "中心极限定理演示", "outro": "结语"}
DEMO_DRAWERS = {"intro": _draw_demo_scene, "outro": _draw_outro_scene}


def demo_render_frame(t, context):
    return ep.render_scene_frame(t, context, DEMO_TITLES, DEMO_DRAWERS, episode_code="S9E99")


def test_validate_subtitles():
    ok = {"a": [("spoken", "一二三四五六七八九十一二三四五六七八九十一二三四"), ("spoken2", "短字幕")]}
    assert ep.validate_subtitles(ok, max_chars=24) == 2

    bad = {"a": [("spoken", "这是一条明显超过二十四个字的屏幕底部字幕肯定应该被拦截")]}
    try:
        ep.validate_subtitles(bad, max_chars=24)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "a_00" in str(exc)


def test_chapters_ffmeta_and_escaping():
    segs = [
        {"scene": "s1", "step": 0, "start": 0.85, "end": 3.0},
        {"scene": "s1", "step": 1, "start": 3.34, "end": 5.0},
        {"scene": "s2", "step": 0, "start": 5.60, "end": 8.0},
    ]
    meta = ep.build_chapters_ffmeta(segs, 10.0, {"s1": "开篇：A=B", "s2": "结语;收束"})
    assert "START=0\nEND=5600\ntitle=开篇：A\\=B\n" in meta, meta
    assert "START=5600\nEND=10000\ntitle=结语\\;收束\n" in meta, meta


def test_portrait_helper():
    shutil.rmtree(OUT / "portrait", ignore_errors=True)
    src = OUT / "portrait" / "sample.jpg"
    src.parent.mkdir(parents=True, exist_ok=True)
    grad = np.tile(np.linspace(30, 220, 240, dtype=np.uint8), (240, 1))
    Image.fromarray(np.stack([grad, grad, grad], axis=-1), mode="RGB").save(src)

    port = ep.load_archival_portrait(src, crop=(0.1, 0.1, 0.9, 0.9), width=120, height=150)
    assert port.mode == "RGBA" and port.size == (120, 150)
    # Vignette corners should be transparent
    assert port.getpixel((0, 0))[3] == 0

    canvas = ep.stage().copy()
    d = ImageDraw.Draw(canvas)
    d._canvas = canvas
    ep.paste_portrait(d, port, 300, 300, alpha=0.85, ring_color=ep.GOLD)
    assert canvas.getpixel((300, 300))[:3] != ep.INK


def test_episode_cli_end_to_end():
    shutil.rmtree(OUT / "cli", ignore_errors=True)
    ep_dir = OUT / "cli"
    work = ep_dir / "work" / "episode"
    w1 = _write_dummy_wav(work / "voice" / "intro_00.wav", 1.2, 220.0)
    w2 = _write_dummy_wav(work / "voice" / "outro_00.wav", 1.2, 330.0)

    manifest = {
        "voice": "test",
        "rate": "0%",
        "total_duration": 3.0,
        "segments": [
            {"id": "intro_00", "scene": "intro", "step": 0, "text": "a", "subtitle": "开场演示字幕", "start": 0.2, "end": 1.4, "duration": 1.2, "file": str(w1)},
            {"id": "outro_00", "scene": "outro", "step": 0, "text": "b", "subtitle": "结语测试字幕", "start": 1.6, "end": 2.8, "duration": 1.2, "file": str(w2)},
        ],
    }
    work.mkdir(parents=True, exist_ok=True)
    (work / "audio_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    ck.mix_soundtrack(manifest, work / "soundtrack.m4a", bgm_idle_gain=0.2, bgm_ducked_gain=0.06)

    spec = ep.EpisodeSpec(
        episode_code="S9E99",
        episode_dir=ep_dir,
        work_dir=work,
        final_mp4_name="S9E99_demo.mp4",
        titles=DEMO_TITLES,
        still_beats=[("01_intro", "intro", 0), ("02_outro", "outro", 0)],
        render_fn=demo_render_frame,
        render_spec="tests.test_episode:demo_render_frame",
        fps=12,
        preset="ultrafast",
        workers=1,
        keep_raw_video=False,
    )

    # 1) Preview stills + preview hard audit packet
    ep.run_episode_cli(spec, ["--audit-preview", "--round", "1"])
    assert (work / "stills" / "contact_sheet.jpg").is_file()
    assert (work / "review" / "round_01" / "critic_prompt.md").is_file()
    hard_preview = json.loads((work / "review" / "round_01" / "hard_audit.json").read_text(encoding="utf-8"))
    assert hard_preview["passed"], hard_preview
    assert hard_preview["metrics"]["drawn_text"]["unique_chars"] >= 10

    # 2) Full render + chapter mux + automatic raw episode.mp4 cleanup
    ep.run_episode_cli(spec, [])
    final_mp4 = ep_dir / "S9E99_demo.mp4"
    assert final_mp4.is_file() and final_mp4.stat().st_size > 10_000
    assert not (work / "episode.mp4").exists(), "duplicate raw episode.mp4 should be cleaned up"
    assert (work / "chapters.ffmeta").is_file()

    # Verify chapters are embedded in the MP4 via ffprobe
    probe = json.loads(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(final_mp4)], text=True
    ))
    titles = [c["tags"]["title"] for c in probe["chapters"]]
    assert titles == ["中心极限定理演示", "结语"], titles

    # 3) Final MP4 audit packet
    ep.run_episode_cli(spec, ["--audit-final", "--round", "1"])
    assert (work / "review_final" / "round_01" / "critic_prompt.md").is_file()


if __name__ == "__main__":
    test_validate_subtitles()
    test_chapters_ffmeta_and_escaping()
    test_portrait_helper()
    test_episode_cli_end_to_end()
    print("\nEPISODE SHARED MODULE TESTS PASSED!")
