"""
Regression test for cinekit.renderer resume safety:
finished shards are reused only when the render fingerprint is unchanged.
Run directly (`python tests/test_renderer_resume.py`) or with pytest.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck
from cinekit.renderer import MANIFEST_NAME

W, H, FPS, DUR = 160, 90, 30, 2.0
OUT = ROOT / "out" / "test_renderer_resume"


def solid_frame(t, ctx):
    return Image.new("RGB", (W, H), tuple(ctx["color"]))


def _render(ctx, extra=()):
    return ck.render_video(
        solid_frame, DUR, OUT / "clip.mp4", work_dir=OUT / "work", context=ctx,
        width=W, height=H, fps=FPS, crf=18, preset="ultrafast", workers=1,
        resume=True, cleanup_parts=False, fingerprint_paths=extra,
    )


def _part_mtimes():
    return {p.name: p.stat().st_mtime_ns for p in sorted((OUT / "work" / "parts").glob("part_*.mp4"))}


def _first_pixel(mp4):
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(mp4), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    return tuple(raw[(H // 2 * W + W // 2) * 3:(H // 2 * W + W // 2) * 3 + 3])


def _close(px, ref, tol=12):
    return all(abs(a - b) <= tol for a, b in zip(px, ref))


def test_resume_fingerprint():
    shutil.rmtree(OUT, ignore_errors=True)
    extra = OUT / "asset.txt"
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text("v1", encoding="utf-8")

    red, blue = {"color": [220, 30, 30]}, {"color": [30, 30, 220]}

    # 1) Fresh render writes a manifest next to the shards.
    _render(red, [extra])
    m1 = _part_mtimes()
    assert len(m1) == 2, m1
    assert (OUT / "work" / "parts" / MANIFEST_NAME).exists()

    # 2) Identical rerun reuses every shard untouched.
    _render(red, [extra])
    assert _part_mtimes() == m1, "unchanged fingerprint must reuse shards"

    # 3) Context change (e.g. re-timed narration) discards stale shards -> new pixels.
    out = _render(blue, [extra])
    m3 = _part_mtimes()
    assert all(m3[k] != m1[k] for k in m1), "context change must re-render all shards"
    assert _close(_first_pixel(out), blue["color"]), _first_pixel(out)

    # 4) Change in an extra fingerprint path invalidates as well.
    extra.write_text("v2", encoding="utf-8")
    _render(blue, [extra])
    m4 = _part_mtimes()
    assert all(m4[k] != m3[k] for k in m3), "fingerprint_paths change must re-render"

    # 5) Shards without a manifest (legacy / foreign) are never trusted.
    (OUT / "work" / "parts" / MANIFEST_NAME).unlink()
    _render(blue, [extra])
    m5 = _part_mtimes()
    assert all(m5[k] != m4[k] for k in m4), "missing manifest must re-render"

    # 6) Fingerprint is deterministic, and CRLF-only source edits (git autocrlf) do not count as a change.
    fp_a = ck.compute_render_fingerprint(solid_frame, blue, {"fps": FPS})
    fp_b = ck.compute_render_fingerprint(solid_frame, json.loads(json.dumps(blue)), {"fps": FPS})
    assert fp_a["fingerprint"] == fp_b["fingerprint"]
    from cinekit.renderer import _hash_paths
    lf, crlf = OUT / "lf" / "scene.py", OUT / "crlf" / "scene.py"
    for p, data in ((lf, b"x = 1\ny = 2\n"), (crlf, b"x = 1\r\ny = 2\r\n")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    assert _hash_paths([lf.parent]) == _hash_paths([crlf.parent])


if __name__ == "__main__":
    test_resume_fingerprint()
    print("\nRENDERER RESUME FINGERPRINT TEST PASSED!")
