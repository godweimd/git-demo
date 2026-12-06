"""
Tests for automatic drawn-text glyph capture (`capture_drawn_text`, `check_drawn_glyphs`,
and `run_hard_audit(..., capture_glyphs=True)`).
Run directly (`python tests/test_drawn_glyphs.py`) or with pytest.
"""
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck

OUT = ROOT / "out" / "test_drawn_glyphs"


def _clean_frame(t, ctx):
    img = Image.new("RGB", (640, 360), (8, 12, 20))
    d = ImageDraw.Draw(img)
    x = int(40 + t * 80)
    d.text((x, 60), "大数定律与中心极限定理", font=ck.get_font("serif_heavy", 28), fill=(255, 255, 255))
    d.multiline_text((x, 120), "第一行\n第二行 123", font=ck.get_font("sans", 22), fill=(210, 220, 235))
    d.text((x, 210), "E[X] = \u03bc, \u03c3^2", font=ck.get_font("math", 24), fill=(255, 200, 90))
    return img


def _tofu_frame(t, ctx):
    img = _clean_frame(t, ctx)
    d = ImageDraw.Draw(img)
    # 1) Unlisted emoji drawn with sans font -> missing glyph
    if t >= 0.8:
        d.text((40, 270), "未登记字符 \U0001f680", font=ck.get_font("sans", 22), fill=(255, 180, 120))
    # 2) Chinese drawn with Latin math_it font -> missing glyphs even though sans has them
    if t >= 1.2:
        d.text((260, 270), "误用数学字体", font=ck.get_font("math_it", 22), fill=(255, 120, 120))
    return img


def test_clean_capture_and_hard_audit():
    # Even with texts=None, run_hard_audit captures and verifies every drawn glyph.
    report = ck.run_hard_audit(
        stage="preview",
        texts=None,
        render_fn=_clean_frame,
        duration=2.0,
        capture_glyphs=True,
    )
    assert report.passed, report.to_markdown()
    dt = report.metrics["drawn_text"]
    assert dt["unique_strings"] >= 3, dt
    assert dt["unique_chars"] >= 15, dt
    assert any("cambria.ttc#1" in f or "georgia" in f.lower() or "arial" in f.lower() for f in dt["fonts_used"]), dt


def test_unlisted_tofu_and_wrong_font_caught():
    report = ck.run_hard_audit(
        stage="preview",
        texts=["大数定律"],  # intentionally omits the bad strings on screen
        render_fn=_tofu_frame,
        duration=2.0,
        capture_glyphs=True,
    )
    assert not report.passed, "expected tofu failure"
    drawn_fails = [i for i in report.issues if i.gate == "drawn_glyph_coverage" and i.severity == "fail"]
    assert len(drawn_fails) == 2, drawn_fails
    all_missing = {ch for i in drawn_fails for ch in i.metric["missing_chars"]}
    assert "\U0001f680" in all_missing, all_missing
    assert {"误", "用", "数", "学", "字", "体"}.issubset(all_missing), all_missing
    # Timestamps from check_motion_liveness should be attached.
    for iss in drawn_fails:
        assert all(ts and ts.endswith("s") for ts in iss.metric["first_seen"].values()), iss.metric


def test_render_previews_tags_and_exception_cleanup():
    shutil.rmtree(OUT, ignore_errors=True)
    orig_text = ImageDraw.ImageDraw.text

    with ck.capture_drawn_text() as cap:
        ck.render_previews(
            _tofu_frame,
            [("beat_early", 0.3), ("beat_bad", 1.5)],
            OUT / "previews",
            make_contact_sheet=False,
        )
    assert ImageDraw.ImageDraw.text is orig_text, "ImageDraw.text must be restored"
    issues, _ = ck.check_drawn_glyphs(cap)
    assert issues, "expected missing glyph in beat_bad"
    first_seen = {ch: tag for i in issues for ch, tag in i.metric["first_seen"].items()}
    assert first_seen["\U0001f680"] == "beat_bad@1.5s", first_seen

    # Exception inside context must still restore ImageDraw.ImageDraw.text cleanly.
    try:
        with ck.capture_drawn_text():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert ImageDraw.ImageDraw.text is orig_text, "ImageDraw.text must be restored after exception"


def test_capture_can_be_disabled():
    report = ck.run_hard_audit(
        stage="preview",
        render_fn=_tofu_frame,
        duration=2.0,
        capture_glyphs=False,
    )
    assert not any(i.gate == "drawn_glyph_coverage" for i in report.issues)
    assert "drawn_text" not in report.metrics


if __name__ == "__main__":
    test_clean_capture_and_hard_audit()
    test_unlisted_tofu_and_wrong_font_caught()
    test_render_previews_tags_and_exception_cleanup()
    test_capture_can_be_disabled()
    print("\nDRAWN GLYPH CAPTURE TESTS PASSED!")
