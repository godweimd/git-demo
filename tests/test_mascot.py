"""
Character sheet, real-scene integration preview, and animated demo renderer for
`cinekit.mascot.draw_sigma_creature` ("Little Sigma", lowercase σ statistics host mascot).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck

OUT_DIR = ROOT / "out" / "mascot_sigma"

MATH_COLORS = {
    "σ": (238, 92, 90, 255),
    "ε": (246, 198, 92, 255),
    "μ": (255, 232, 164, 255),
    "n": (116, 206, 248, 255),
}


def render_character_sheet() -> Path:
    """Render a 1920x1080 3B1B-style character sheet showing all 8 moods + variance squash/stretch gag."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = ck.make_pitch_black_bg((1920, 1080))
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Minimal header
    d.text((960, 56), "Little Sigma (σ) · 数理统计专属讲课宠物设定表", font=ck.get_font("serif_heavy", 40), fill=(248, 250, 252, 255), anchor="mm")
    d.text((960, 102), "3Blue1Brown 极简矢量美学 · 8 种情绪表情 · 眼神实时盯公式 · 方差物理形变", font=ck.get_font("sans_med", 22), fill=(166, 178, 196, 235), anchor="mm")
    img.alpha_composite(ov)

    mood_grid = [
        ("neutral", "平静 / 倾听", ck.SIGMA_BLUE, 0.0, None),
        ("explain", "讲课 / 同步口型", ck.SIGMA_BLUE, 0.65, (860, 220)),
        ("curious", "好奇 / 抛出悬念", ck.SIGMA_BLUE, 0.0, (1450, 160)),
        ("think", "沉思 / 推演中", ck.SIGMA_BLUE, 0.0, None),
        ("eureka", "顿悟 / 发现绝杀", ck.SIGMA_BLUE, 0.0, None),
        ("shocked", "震惊 / 遇到悖论", ck.SIGMA_BLUE, 0.0, None),
        ("happy", "开心 / 证明落定", ck.SIGMA_BLUE, 0.0, None),
        ("skeptical", "怀疑 / 真的吗？", ck.SIGMA_BLUE, 0.0, None),
    ]

    cols = 4
    x_starts = [285, 735, 1185, 1635]
    y_rows = [375, 675]

    ov2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d2 = ImageDraw.Draw(ov2)
    f_en = ck.get_font("math", 22)
    f_cn = ck.get_font("sans_med", 21)

    for idx, (mood, label, col, talk, look) in enumerate(mood_grid):
        r, c = divmod(idx, cols)
        px = x_starts[c]
        py = y_rows[r]
        img = ck.draw_sigma_creature(
            img,
            pos=(px, py),
            scale=0.92,
            t=0.8 + idx * 0.4,
            mood=mood,
            color=col,
            talk_level=talk,
            look_at=look,
        )
        d2.text((px, py + 24), mood, font=f_en, fill=(col[0], col[1], col[2], 240), anchor="mm")
        d2.text((px, py + 52), label, font=f_cn, fill=(214, 222, 234, 240), anchor="mm")

    # Bottom strip: signature variance squash/stretch physical gag (σ = 0.62 vs 1.00 vs 1.38)
    d2.line([(160, 760), (1760, 760)], fill=(65, 76, 94, 150), width=1)
    d2.text((960, 792), "专属数理统计物理梗：用身体实时演示方差 σ 大小变化", font=ck.get_font("sans_bold", 22), fill=(246, 198, 92, 240), anchor="mm")
    img.alpha_composite(ov2)

    ov3 = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d3 = ImageDraw.Draw(ov3)
    gag_items = [
        (460, 0.66, ck.SIGMA_BLUE, r"\sigma / \sqrt{n} \text{ （极小方差：紧绷小针团）}"),
        (960, 1.00, ck.SIGMA_BLUE, r"\sigma = 1 \text{ （标准状态）}"),
        (1460, 1.34, ck.SIGMA_BLUE, r"2\sigma \text{ （大方差：膨胀波动团）}"),
    ]
    for gx, s_scale, col, expr in gag_items:
        img = ck.draw_sigma_creature(
            img,
            pos=(gx, 985),
            scale=0.78,
            t=1.2,
            mood="happy" if s_scale < 0.8 else ("shocked" if s_scale > 1.2 else "neutral"),
            color=col,
            sigma_scale=s_scale,
        )
        ck.draw_math_expr(d3, (gx, 1030), expr, size=23, fill=(224, 232, 242, 245), anchor="mm", color_map=MATH_COLORS)
    img.alpha_composite(ov3)

    out_path = OUT_DIR / "sigma_character_sheet.jpg"
    img.convert("RGB").save(out_path, quality=94)
    print(f"[mascot] Character sheet saved -> {out_path}")
    return out_path


def render_in_scene_preview() -> Path:
    """Composite Little Sigma into a real 3B1B pitch-black math derivation stage so host chemistry is visible."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img = ck.make_pitch_black_bg((1920, 1080))

    # Right-side 3B1B ice-blue bell curve + Chebyshev formula (no boxes!)
    plot = ck.PlotArea(700, 390, 1740, 815, -3.5, 3.5, 0.0, 0.45)
    xs = np.linspace(-3.5, 3.5, 420)
    ys = np.exp(-0.5 * xs * xs) / math.sqrt(2 * math.pi)
    eps = 1.65
    img = ck.fill_curve_gradient(img, plot, xs[xs <= -eps], ys[xs <= -eps], (238, 92, 90), max_alpha=0.60)
    img = ck.fill_curve_gradient(img, plot, xs[xs >= eps], ys[xs >= eps], (238, 92, 90), max_alpha=0.60)
    img = ck.draw_glow_curve(img, plot, xs, ys, (116, 206, 248), (196, 238, 255), width=3, fill_alpha=0.0)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.line([(plot.x0, plot.y1), (plot.x1 + 14, plot.y1)], fill=(128, 138, 154, 200), width=2)
    formula_pos = (1220.0, 210.0)
    ck.draw_math_expr(
        d,
        formula_pos,
        r"P(|\bar{X}_n - \mu| \ge \varepsilon) \le \frac{\sigma^2}{n\varepsilon^2}",
        size=64,
        fill=(248, 250, 252, 255),
        anchor="mm",
        color_map=MATH_COLORS,
    )
    img.alpha_composite(ov)

    # Little Sigma standing bottom-left, gazing straight up at the denominator `n` in the formula!
    host_pos = (310.0, 815.0)
    img = ck.draw_sigma_creature(
        img,
        pos=host_pos,
        scale=1.08,
        t=1.25,
        mood="curious",
        color=ck.SIGMA_BLUE,
        facing="right",
        look_at=(1460.0, 250.0),
        talk_level=0.38,
    )
    img = ck.draw_speech_bubble(
        img,
        anchor_pos=(host_pos[0] + 64, host_pos[1] - 165),
        text="分母 n 变大，红尾瞬间压扁！",
        math_expr=r"n \to \infty \;\Rightarrow\; \frac{\sigma^2}{n\varepsilon^2} \to 0",
        kind="speech",
        side="top_right",
        accent=(146, 214, 252),
        color_map=MATH_COLORS,
        max_width=450,
        font_size=23,
    )

    # Clean cinema subtitle at bottom
    ov_sub = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ds = ImageDraw.Draw(ov_sub)
    ds.text((960, 1024), "只要抽样次数 n 足够大，跑偏的概率就会被彻底碾压归零。", font=ck.get_font("sans_med", 31), fill=(248, 249, 252, 252), anchor="mm")
    img.alpha_composite(ov_sub)

    out_path = OUT_DIR / "sigma_in_scene_preview.jpg"
    img.convert("RGB").save(out_path, quality=94)
    print(f"[mascot] In-scene preview saved -> {out_path}")
    return out_path


def demo_video_frame(t: float, ctx: dict) -> Image.Image:
    """5-second 1080p animated showcase: Little Sigma talks, blinks, tracks formula, and shrinks with 1/√n."""
    dur = float(ctx.get("duration", 5.0))
    img = ck.make_pitch_black_bg((1920, 1080))

    # Timeline choreography:
    # 0.0-1.8s: Curious gazing at formula & speaking
    # 1.8-3.6s: Variance shrinks live (n: 1 -> 100), Little Sigma physically squeezes from 1.25 -> 0.68!
    # 3.6-5.0s: Eureka sparkle + happy bounce!
    if t < 1.8:
        mood = "curious"
        sig_s = 1.18
        n_val = 1.0
        col = ck.SIGMA_BLUE
        talk = 0.50 + 0.35 * math.sin(t * 15.0)
        bubble_txt = "如果方差很大，我会胖得晃来晃去…"
    elif t < 3.6:
        u = ck.ease_in_out_cubic(ck.clamp((t - 1.8) / 1.8))
        mood = "explain" if u < 0.7 else "shocked"
        sig_s = ck.lerp(1.22, 0.66, u)
        n_val = 1.0 * (100.0 ** u)
        col = ck.lerp_color(ck.SIGMA_CORAL, ck.SIGMA_BLUE, u)
        talk = 0.45 + 0.30 * math.sin(t * 17.0)
        bubble_txt = f"抽样 n = {int(round(n_val))} 次，看我怎么被压缩！"
    else:
        mood = "eureka"
        sig_s = 0.72 + 0.24 * ck.ease_out_cubic(ck.clamp((t - 3.6) / 0.6))
        n_val = 100.0
        col = ck.SIGMA_GOLD
        talk = 0.25 if t < 4.4 else 0.0
        bubble_txt = "大数定律生效，秩序出现啦！"

    plot = ck.PlotArea(720, 410, 1740, 825, -3.2, 3.2, 0.0, 1.15)
    xs = np.linspace(-3.2, 3.2, 420)
    sigma_n = 1.0 / math.sqrt(n_val)
    vis_peak = 0.42 + 0.58 * (math.log10(max(1.0, n_val)) / 2.0) ** 0.72
    ys = vis_peak * np.exp(-0.5 * (xs / sigma_n) ** 2)
    eps = 1.0
    img = ck.fill_curve_gradient(img, plot, xs[xs <= -eps], ys[xs <= -eps], (238, 92, 90), max_alpha=0.62)
    img = ck.fill_curve_gradient(img, plot, xs[xs >= eps], ys[xs >= eps], (238, 92, 90), max_alpha=0.62)
    img = ck.draw_glow_curve(img, plot, xs, ys, (116, 206, 248), (196, 238, 255), width=3, fill_alpha=0.14)

    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.line([(plot.x0, plot.y1), (plot.x1 + 14, plot.y1)], fill=(128, 138, 154, 200), width=2)
    target_pt = (1230.0, 215.0)
    ck.draw_math_expr(
        d,
        target_pt,
        rf"\text{{Std}}(\bar{{X}}_n) = \frac{{\sigma}}{{\sqrt{{n}}}} \quad (n = {int(round(n_val))})",
        size=54,
        fill=(248, 250, 252, 255),
        anchor="mm",
        color_map=MATH_COLORS,
    )
    img.alpha_composite(ov)

    host_pos = (330.0, 845.0)
    img = ck.draw_sigma_creature(
        img,
        pos=host_pos,
        scale=1.18,
        t=t,
        mood=mood,
        color=col,
        facing="right",
        look_at=target_pt,
        talk_level=talk,
        sigma_scale=sig_s,
    )
    img = ck.draw_speech_bubble(
        img,
        anchor_pos=(host_pos[0] + 62, host_pos[1] - 210),
        text=bubble_txt,
        kind="speech",
        side="top_right",
        accent=col,
        max_width=450,
        font_size=23,
    )
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true", help="Also render 5s 1080p animated showcase MP4")
    args = parser.parse_args()

    sheet = render_character_sheet()
    scene = render_in_scene_preview()
    assert sheet.exists() and scene.exists()

    if args.video:
        dur = 5.0
        audio_m4a = ck.mix_soundtrack({"total_duration": dur, "segments": []}, OUT_DIR / "demo_audio.m4a", mood="uplifting")
        out_mp4 = ck.render_video(
            demo_video_frame,
            duration=dur,
            out_mp4=OUT_DIR / "sigma_mascot_demo.mp4",
            work_dir=OUT_DIR,
            audio_path=audio_m4a,
            context={"duration": dur},
            workers=4,
            shards=4,
            resume=False,
            search_dirs=[ROOT, Path(__file__).resolve().parent],
        )
        hard = ck.run_hard_audit(stage="final", mp4_path=out_mp4, duration=dur, expected_size=(1920, 1080), expected_fps=30)
        print(hard.to_markdown())
        assert hard.passed
        print(f"[mascot] Demo video ready -> {out_mp4}")


def test_mascot_renders():
    sheet = render_character_sheet()
    scene = render_in_scene_preview()
    assert sheet.exists() and scene.exists()


if __name__ == "__main__":
    main()
