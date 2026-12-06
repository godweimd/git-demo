"""End-to-end smoke test verifying every cinekit subsystem (fonts, bloom, math, audio, sharded MP4)."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck


def demo_frame(t: float, ctx: dict) -> Image.Image:
    dur = float(ctx["duration"])
    img = ck.make_cinematic_bg(t, ck.palette.CERULEAN, accent2=(34, 42, 78))
    img = ck.draw_ambient_particles(img, t, ck.palette.CERULEAN_BRIGHT, intensity=0.7)

    plot = ck.PlotArea(120, 220, 1220, 790, -4.0, 4.0, 0.0, 0.48)
    img = ck.draw_axes(
        img, plot,
        [(-3, "-3"), (-2, "-2"), (-1, "-1"), (0, "0"), (1, "+1"), (2, "+2"), (3, "+3")],
        xlabel="标准分 Z", ylabel="概率密度", zero_line=True,
    )

    xs = np.linspace(-4.0, 4.0, 260)
    ys = np.exp(-0.5 * xs * xs) / math.sqrt(2.0 * math.pi)
    prog = ck.ease_in_out_cubic(ck.smoothstep(0.1, 2.2, t))
    img = ck.draw_glow_curve(img, plot, xs, ys, ck.palette.AMBER, ck.palette.AMBER_BRIGHT, progress=prog, fill_alpha=0.26)

    # Glass formula card demonstrating vector fraction, overbar, radical, and rich subscripts
    img = ck.draw_glass_card(img, (1285, 220, 1835, 620), border_color=ck.palette.CERULEAN, border_alpha=155, accent_top=ck.palette.CERULEAN)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.text((1325, 260), "cinekit 矢量数学排版验证", font=ck.get_font("sans_bold", 24), fill=(*ck.palette.CERULEAN_BRIGHT, 255), anchor="la")

    ck.draw_fraction(
        d, 1555, 385,
        lambda cx, cy: ck.draw_overbar_symbol(d, cx, cy, "X", 44, (*ck.palette.TEXT_MAIN, 255), suffix=" − μ"),
        lambda cx, cy: (
            ck.draw_radical_sign(d, cx - 50, cy - 22, cx + 60, cy + 22, (*ck.palette.CORAL_BRIGHT, 255)),
            ck.draw_rich_text(d, (cx + 8, cy + 4), "χ^2_1 / ν", "math_it", 34, (*ck.palette.CORAL_BRIGHT, 255), anchor="mm"),
        ),
        bar_half_w=95,
        bar_color=(220, 232, 248, 255),
        num_dy=-30,
        den_dy=36,
    )
    ck.draw_rich_text(d, (1555, 535), "F(d_1, d_2) · t(n)^2 ~ F(1, n)", "sans_bold", 23, (*ck.palette.EMERALD_BRIGHT, 255), anchor="mm")
    img.alpha_composite(ov)

    img = ck.draw_badge_rich(img, 1560, 710, "独立平方和  Σ Z^2_i  ·  零缺字自检通过", ck.palette.EMERALD, font_size=21)
    img = ck.draw_bezier_beam(img, (1220, 500), (1252, 460), (1282, 420), ck.palette.CERULEAN, progress=prog, t=t)

    return ck.draw_cinema_chrome(
        img,
        chapter_tag="CINEKIT · SELF-TEST",
        chapter_title="纯 Python 本地电影级动效引擎自检",
        accent=ck.palette.CERULEAN,
        subtitle="光影、矢量公式、原声配乐与多核分片渲染全部验证就绪。",
        sub_alpha=1.0,
        total_progress=t / dur,
    )


def main():
    # 1. Verify glyph coverage (zero tofu boxes!)
    sample_txt = "纯 Python 本地电影级动效引擎自检，独立平方和 Σ χ² σ μ ν α √ ∞ → ≥ ÷"
    miss_serif = ck.verify_glyphs("serif_heavy", sample_txt)
    miss_sans = ck.verify_glyphs("sans_bold", sample_txt)
    assert not miss_serif, f"Missing serif glyphs: {miss_serif}"
    assert not miss_sans, f"Missing sans glyphs: {miss_sans}"
    print("[OK] Glyph verification passed (0 missing characters)")

    work_dir = Path("out/cinekit_smoke")
    work_dir.mkdir(parents=True, exist_ok=True)
    dur = 3.0

    # 2. Preview rendering
    sheet = ck.render_previews(
        demo_frame,
        [("t05", 0.5), ("t15", 1.5), ("t25", 2.5)],
        work_dir / "previews",
        context={"duration": dur},
    )
    assert sheet.exists(), "Preview contact sheet missing"
    print(f"[OK] Preview sheet generated -> {sheet}")

    # 3. Synthesize acoustic soundtrack
    audio_m4a = ck.mix_soundtrack(
        {"total_duration": dur, "segments": []},
        work_dir / "smoke_audio.m4a",
        mood="uplifting",
    )
    assert audio_m4a.exists(), "Soundtrack m4a missing"
    print(f"[OK] Acoustic soundtrack generated -> {audio_m4a}")

    # 4. Sharded zero-IPC MP4 render + mux
    out_mp4 = ck.render_video(
        demo_frame,
        duration=dur,
        out_mp4=work_dir / "smoke_test.mp4",
        work_dir=work_dir,
        audio_path=audio_m4a,
        context={"duration": dur},
        workers=3,
        shards=3,
        resume=False,
        search_dirs=[ROOT, Path(__file__).resolve().parent],
    )
    assert out_mp4.exists(), "Smoke MP4 missing"

    # 5. Probe final MP4
    probe = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,duration",
            str(out_mp4),
        ],
        text=True,
    )
    print(probe.strip())
    print("\nALL CINEKIT SMOKE TESTS PASSED!")


def test_smoke():
    main()


if __name__ == "__main__":
    main()
