"""Animate, audit, generate cover, and export the full CineKit S3E05 episode.

Usage (from repository root):
    python -m episodes.S3E05_bootstrap_permutation.episode_audio
    python -m episodes.S3E05_bootstrap_permutation.render_episode --stills
    python -m episodes.S3E05_bootstrap_permutation.render_episode --audit-preview
    python -m episodes.S3E05_bootstrap_permutation.render_episode --cover
    python -m episodes.S3E05_bootstrap_permutation.render_episode
    python -m episodes.S3E05_bootstrap_permutation.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_bootstrap_paradox,
    draw_compare_and_limits,
    draw_fisher_darwin_perm,
    draw_magic_368_proof,
    draw_percentile_ci,
    draw_plug_in_ecdf,
)
from .scenes_act3_4 import (
    draw_bagging_rf_oob,
    draw_biomarker_roc_auc,
    draw_felsenstein_phylo,
    draw_llm_eval_resampling,
    draw_outro,
    draw_takeaway,
)
from .sim_check import darwin_permutation_exact, skewed_median_bootstrap
from .styles import (
    BLUE,
    CORAL,
    FAINT,
    GOLD,
    HEIGHT,
    INK,
    MINT,
    MUTED,
    VIOLET,
    WHITE,
    WIDTH,
    aa_overlay,
    draw_axis,
    draw_dashed_line,
    draw_histogram_hi,
    label,
    render_scene_frame,
    stage,
)

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E05_Bootstrap与置换检验_钟形之外.mp4"

TITLES = {
    "bootstrap_paradox": "拔靴带自举与百年重抽样",
    "fisher_darwin_perm": "1935 费雪置换检验：达尔文玉米",
    "plug_in_ecdf": "经验分布插件原理",
    "magic_368_proof": "36.8% 袋外魔术推导",
    "percentile_ci": "偏态样本与百分位置信区间",
    "compare_and_limits": "置换 vs 自助法与失效边界",
    "bagging_rf_oob": "Bagging、随机森林与 OOB",
    "llm_eval_resampling": "大模型配对重抽样评测",
    "biomarker_roc_auc": "肿瘤早筛 ROC-AUC 置信带",
    "felsenstein_phylo": "进化树支持率：Felsenstein 1985",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "bootstrap_paradox": draw_bootstrap_paradox,
    "fisher_darwin_perm": draw_fisher_darwin_perm,
    "plug_in_ecdf": draw_plug_in_ecdf,
    "magic_368_proof": draw_magic_368_proof,
    "percentile_ci": draw_percentile_ci,
    "compare_and_limits": draw_compare_and_limits,
    "bagging_rf_oob": draw_bagging_rf_oob,
    "llm_eval_resampling": draw_llm_eval_resampling,
    "biomarker_roc_auc": draw_biomarker_roc_auc,
    "felsenstein_phylo": draw_felsenstein_phylo,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S3E05
STILL_BEATS = [
    ("01_bootstrap_loop", "bootstrap_paradox", 2),
    ("02_history_timeline", "bootstrap_paradox", 3),
    ("03_darwin_perm", "fisher_darwin_perm", 2),
    ("04_plug_in_ecdf", "plug_in_ecdf", 3),
    ("05_magic_368", "magic_368_proof", 3),
    ("06_percentile_ci", "percentile_ci", 2),
    ("07_perm_vs_boot", "compare_and_limits", 1),
    ("08_bootstrap_limits", "compare_and_limits", 3),
    ("09_bagging_oob", "bagging_rf_oob", 3),
    ("10_llm_eval", "llm_eval_resampling", 2),
    ("11_biomarker_roc", "biomarker_roc_auc", 3),
    ("12_felsenstein_phylo", "felsenstein_phylo", 3),
    ("13_takeaway", "takeaway", 1),
    ("14_outro", "outro", 1),
]


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


def generate_cover():
    """Render clean 16:9 dark-minimalist cover matching S3E04 brand aesthetic."""
    img = stage().copy()
    draw = ImageDraw.Draw(img)
    draw._canvas = img

    # Top-left pill badge
    def _paint_pill(d, m, s):
        d.rounded_rectangle(
            (*m(60, 56), *m(370, 114)),
            radius=int(29 * s),
            outline=(*BLUE, 215),
            width=max(2, int(2.4 * s)),
        )

    aa_overlay(draw, (52, 48, 378, 122), _paint_pill)
    label(draw, (215, 85), "钟形之外  ·  S3E05", 28, BLUE, role="sans_bold", anchor="mm")

    # Left 3-line stacked headline
    label(draw, (64, 178), "用数据自己", 74, WHITE, role="serif_heavy")
    label(draw, (64, 290), "给自己估误差？", 74, GOLD, role="serif_heavy")
    label(draw, (64, 404), "自助法与置换检验", 64, BLUE, role="serif_heavy")

    # Bottom-left keywords with gold bar
    draw.rounded_rectangle((62, 588, 68, 636), radius=3, fill=GOLD)
    label(draw, (86, 612), "36.8% 袋外极限  ·  随机森林  ·  进化树", 25, WHITE, role="sans", anchor="lm")

    # Right hero graphic: Exact 32,768 Darwin-Fisher Permutation Null Distribution + Bootstrap OOB Highlights
    dar = darwin_permutation_exact()
    obs = dar["obs_mean"]

    px0, py0, px1, py1 = 674, 152, 1210, 468
    draw_axis(
        draw,
        (px0, py0, px1, py1),
        x_ticks=[(0.0, "-40"), (0.25, "-20"), (0.5, "0"), (0.75, "+20"), (1.0, "+40")],
        y_ticks=[(0.0, "0"), (1.0, "密度")],
        y_label="32,768 种精确置换零分布（Darwin-Fisher 1935）",
    )

    def _paint_cover_hist(d, m, s):
        draw_histogram_hi(
            d,
            dar["perm_means"],
            (px0, py0 + 82, px1, py1),
            xmin=-40.0,
            xmax=40.0,
            bins=42,
            m=m,
            s=s,
            base_fill=(*MINT, 195),
            highlight_fn=lambda v: abs(v) >= obs,
            highlight_fill=(*CORAL, 235),
            reveal=1.0,
        )
        # Cutoff dashed gold lines cleanly stopping below top legend band (zero text overlap!)
        y_line_top = py0 + 86
        for sgn in (-1.0, 1.0):
            vx = px0 + (px1 - px0) * ((sgn * obs + 40.0) / 80.0)
            draw_dashed_line(
                d,
                m(vx, y_line_top),
                m(vx, py1),
                (*GOLD, 245),
                width=max(2, int(2.6 * s)),
                dash=int(8 * s),
                gap=int(5 * s),
            )

    aa_overlay(draw, (px0 - 8, py0 - 8, px1 + 8, py1 + 8), _paint_cover_hist)
    label(draw, (px1 - 6, py0 + 6), "■ 精确置换双侧尾部：p = 0.0527", 18, CORAL, role="sans_bold", anchor="rt")
    label(draw, (px1 - 6, py0 + 34), "-- 实测均值差 ±20.93（15 对玉米）", 18, GOLD, role="sans_bold", anchor="rt")
    label(draw, (px1 - 6, py0 + 62), "■ 自助法袋外极限：e^-1 ≈ 36.8%", 18, MINT, role="sans_bold", anchor="rt")

    # Bottom-right Little Sigma mascot (clean clearance below x-axis ticks)
    img = ck.draw_sigma_creature(
        img,
        (1168, 616),
        scale=0.82,
        t=0.4,
        mood="happy",
        look_at=(520, 320),
        talk_level=0.0,
        facing="left",
    )
    out = HERE / "cover.jpg"
    img.convert("RGB").save(out, quality=94, subsampling=0)
    print(f"Saved cover: {out}", flush=True)
    return out


def export_with_chapters(video, segments, duration):
    starts = [(cue["scene"], round(cue["start"] * 1000)) for cue in segments if cue["step"] == 0]
    starts[0] = (starts[0][0], 0)
    ends = [ms for _, ms in starts[1:]] + [round(duration * 1000)]
    metadata = WORK / "chapters.ffmeta"
    entries = [
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle={TITLES[scene]}\n"
        for (scene, start), end in zip(starts, ends)
    ]
    metadata.write_text(";FFMETADATA1\n" + "".join(entries), encoding="utf-8")
    out = HERE / FINAL_MP4_NAME
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video),
            "-i", str(metadata),
            "-map", "0:v", "-map", "0:a",
            "-map_metadata", "1", "-map_chapters", "1",
            "-c", "copy", "-movflags", "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def collect_visible_texts(segments):
    texts = list(TITLES.values())
    texts.extend(cue["subtitle"] for cue in segments)
    texts.extend([
        "钟形之外", "S3E05", "拔靴带自举与百年重抽样", "1935 费雪置换检验：达尔文 15 对玉米",
        "经验分布插件原理：用数据替代总体", "36.8% 袋外魔术：零跳步极限推导",
        "偏态样本与百分位置信区间", "一字之差：置换检验 vs Bootstrap",
        "什么时候 Bootstrap 会翻车？", "Bagging、随机森林与免费袋外误差",
        "大模型评测：复杂指标与配对重抽样", "肿瘤早筛：ROC 曲线与 AUC 置信带",
        "进化树分支上的数字：Felsenstein 1985", "一张蓝图，三个世界",
        "不必幻想无限次重来，",
        "只要诚实对待手头的数据，它自己就会告诉你结论有多稳固。",
    ])
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true", help="Render keyframe previews + contact sheet")
    parser.add_argument("--audit-preview", action="store_true", help="Run preview hard audit + build critic packet")
    parser.add_argument("--cover", action="store_true", help="Generate 16:9 cover.jpg")
    parser.add_argument("--round", type=int, default=1, help="Critic review round index")
    parser.add_argument("--audit-final", action="store_true", help="Run final MP4 hard audit + build final critic packet")
    args = parser.parse_args()

    if args.cover:
        generate_cover()
        return

    manifest = json.loads((WORK / "audio_manifest.json").read_text(encoding="utf-8"))
    duration = manifest["total_duration"]
    segments = manifest["segments"]
    context = {"segments": segments, "starts": [s["start"] for s in segments], "duration": duration}

    if args.stills or args.audit_preview:
        by_key = {(cue["scene"], cue["step"]): cue for cue in segments}
        beats = []
        for name, sc, st in STILL_BEATS:
            cue = by_key[(sc, st)]
            ts = cue["start"] + min(cue["duration"] * 0.78, max(2.0, cue["duration"] - 0.35))
            beats.append((name, ts))
        stills_dir = WORK / "stills"
        sheet = ck.render_previews(render_frame, beats, stills_dir, context=context, thumb_size=(480, 270))
        print(f"Contact sheet: {sheet}", flush=True)

        if args.audit_preview:
            hard = ck.run_hard_audit(
                stage="preview",
                texts=collect_visible_texts(segments),
                segments=segments,
                preview_dir=stills_dir,
                render_fn=render_frame,
                duration=duration,
                context=context,
            )
            print(hard.to_markdown(), flush=True)
            media_paths = [sheet] + sorted(p for p in stills_dir.glob("*.jpg") if p.stem != "contact_sheet")
            s3e04_stills = HERE.parent / "S3E04_survival_analysis" / "work" / "episode" / "stills"
            s3e02_stills = HERE.parent / "S3E02_multiple_testing_fdr" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s3e04_stills, ("contact_sheet.jpg", "02_history_timeline.jpg")),
                (s3e02_stills, ("contact_sheet.jpg",)),
            ):
                if cand_dir.is_dir():
                    for ref_name in names:
                        rp = cand_dir / ref_name
                        if rp.is_file() and rp not in refs:
                            refs.append(rp)
            packet = ck.build_review_packet(
                stage="preview",
                media_paths=media_paths,
                hard_audit=hard,
                out_dir=WORK / "review",
                round_idx=args.round,
                target_score=8.8,
                min_dim_score=8.0,
                reference_images=refs[:3],
                style_rules=[
                    "纯黑极简舞台（3Blue1Brown 风格），绝不出现廉价卡片盒或杂乱背景。",
                    "所有数学公式必须无重叠、无截断、无缺字豆腐块，符号语义着色统一。",
                    "右下角小 σ 周围保持绝对净空，不得与任何公式、坐标轴刻度或图注相撞。",
                    "底部字幕单行 ≤ 24 字，清晰可读，与正文元素保持充分垂直留白。",
                ],
                context_notes=(
                    "S3E05《Bootstrap 与置换检验：用数据自己给自己估误差》：包含 1979 Efron 拔靴带自举循环徽章、"
                    "1935 Fisher / 1979 Efron / 1985 Felsenstein 百年时间轴；"
                    "Darwin (1876) 15 对玉米杂交减自交株高差与全部 2^15=32,768 种符号翻转精确零分布（p=0.0527 vs t 检验 0.0497）；"
                    "经验分布插件原理 F_n 替代 F 与平行宇宙映射；"
                    "n=10 袋外抽样演示与零跳步微积分推导 (1-1/n)^n → e^-1 ≈ 36.8% 袋外极限；"
                    "偏态生物标志物中位数（n=40, B=2,000）95% 百分位 CI (4.86, 7.93) 覆盖真值 7.39 而对称正态 (4.42, 7.32) 失手；"
                    "置换检验 vs Bootstrap 双栏辨析，以及均匀分布 U(0,10) 最大值 64.3% 卡死失效反例与三大红线；"
                    "Bagging / 随机森林方差公式与免费 OOB 误差紧贴测试误差（0.561 → 0.418, OOB 0.448）；"
                    "500 题大模型 F1 配对重抽样（+1.15% CI 跨 0, p=0.512, SE 降 41%）；"
                    "240 例肿瘤早筛分层 Bootstrap ROC 95% 置信带与 AUC CI (0.822, 0.915) 吻合 DeLong；"
                    "Felsenstein (1985) 重抽 200 DNA 位点列建 1,000 棵进化树分支支持率（100% / 89.7% / 55.2%）。"
                ),
            )
            print(f"Review packet ready: {packet['critic_prompt']}", flush=True)
        return

    if args.audit_final:
        final_mp4 = HERE / FINAL_MP4_NAME
        hard_final = ck.run_hard_audit(
            stage="final",
            texts=collect_visible_texts(segments),
            segments=segments,
            mp4_path=final_mp4,
            duration=duration,
            expected_size=(WIDTH, HEIGHT),
            expected_fps=24,
        )
        print(hard_final.to_markdown(), flush=True)
        proxy_mp4 = WORK / "review_proxy.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(final_mp4),
                "-c:v", "libx264", "-crf", "26", "-preset", "veryfast",
                "-c:a", "copy", "-movflags", "+faststart",
                str(proxy_mp4),
            ],
            check=True,
        )
        packet = ck.build_review_packet(
            stage="final",
            media_paths=[proxy_mp4, WORK / "stills" / "contact_sheet.jpg"],
            hard_audit=hard_final,
            out_dir=WORK / "review_final",
            round_idx=args.round,
            target_score=8.8,
            min_dim_score=8.0,
        )
        print(f"Final review packet ready: {packet['critic_prompt']} (proxy: {proxy_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
        return

    video = ck.render_video(
        f"episodes.{HERE.name}.render_episode:render_frame",
        duration,
        WORK / "episode.mp4",
        work_dir=WORK / "video",
        audio_path=WORK / "soundtrack.m4a",
        audio_codec="copy",
        context=context,
        width=WIDTH,
        height=HEIGHT,
        fps=24,
        crf=17,
        preset="veryfast",
        workers=8,
        resume=True,
        search_dirs=[HERE.parents[1]],
    )
    out = export_with_chapters(video, segments, duration)
    print(f"Exported final episode: {out}", flush=True)


if __name__ == "__main__":
    main()
