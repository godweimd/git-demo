"""Animate, audit, and export the full CineKit S2E02 episode.

Usage (from repository root, after storyboard approval and audio generation):
    python -m episodes.S2E02_fisher_information_cramer_rao.episode_audio
    python -m episodes.S2E02_fisher_information_cramer_rao.render_episode --stills
    python -m episodes.S2E02_fisher_information_cramer_rao.render_episode --audit-preview
    python -m episodes.S2E02_fisher_information_cramer_rao.render_episode
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_cr_proof,
    draw_fisher_info,
    draw_history,
    draw_multi_geometry,
    draw_puzzle,
    draw_score,
    draw_sharp_or_not,
)
from .scenes_act3_4 import (
    draw_kfac_ewc,
    draw_natural_gradient,
    draw_outro,
    draw_pk_design,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E02_Fisher信息与CramerRao下界_钟形之外.mp4"

TITLES = {
    "history": "三个人，一个下界",
    "puzzle": "同一批数据，两把尺",
    "score": "得分函数",
    "fisher_info": "Fisher 信息",
    "cr_proof": "下界证明",
    "sharp_or_not": "取等与反例",
    "multi_geometry": "矩阵与几何",
    "natural_gradient": "自然梯度",
    "kfac_ewc": "K-FAC 与 EWC",
    "pk_design": "药代采血设计",
    "takeaway": "三种用法",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "puzzle": draw_puzzle,
    "score": draw_score,
    "fisher_info": draw_fisher_info,
    "cr_proof": draw_cr_proof,
    "sharp_or_not": draw_sharp_or_not,
    "multi_geometry": draw_multi_geometry,
    "natural_gradient": draw_natural_gradient,
    "kfac_ewc": draw_kfac_ewc,
    "pk_design": draw_pk_design,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) pairs for full visual QA inspection
STILL_BEATS = [
    ("01_history_timeline", "history", 2),
    ("02_puzzle_cauchy", "puzzle", 2),
    ("03_score_zero", "score", 2),
    ("04_fisher_curvature", "fisher_info", 2),
    ("05_fisher_examples", "fisher_info", 4),
    ("06_cr_proof_bound", "cr_proof", 3),
    ("07_cr_proof_geom", "cr_proof", 4),
    ("08_sharp_equality", "sharp_or_not", 1),
    ("09_sharp_cauchy", "sharp_or_not", 2),
    ("10_sharp_uniform", "sharp_or_not", 4),
    ("11_multi_ellipse", "multi_geometry", 1),
    ("12_multi_kl_taylor", "multi_geometry", 4),
    ("13_natgrad_step", "natural_gradient", 3),
    ("14_kfac_kronecker", "kfac_ewc", 1),
    ("15_ewc_springs", "kfac_ewc", 3),
    ("16_pk_formula", "pk_design", 2),
    ("17_pk_table", "pk_design", 3),
    ("18_takeaway", "takeaway", 1),
    ("19_outro", "outro", 1),
]


def render_frame(t, context):
    return render_scene_frame(t, context, TITLES, DRAWERS)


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
        "钟形之外", "S2E02", "三个人，一个误差的底线", "同一批数据，两把尺",
        "得分函数：平均值恒为零", "Fisher 信息：方差等于曲率",
        "柯西-施瓦茨三步，推出下界", "何时取等？何时失效？",
        "多个参数：矩阵与几何", "自然梯度：换一把尺走下坡",
        "K-FAC 与 EWC：信息矩阵走向大模型", "抽几次血、何时抽，才能把剂量估得最准",
        "一个数，三种用法", "信息决定精度的上限，也决定下一步该往哪里走",
    ])
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true", help="Render keyframe previews + contact sheet")
    parser.add_argument("--audit-preview", action="store_true", help="Run preview hard audit + build critic packet")
    parser.add_argument("--round", type=int, default=1, help="Critic review round index")
    parser.add_argument("--audit-final", action="store_true", help="Run final MP4 hard audit + build final critic packet")
    args = parser.parse_args()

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
            s1e03_stills = HERE.parent / "S1E03_central_limit_theorem" / "work" / "historical_cut" / "stills"
            refs = []
            if s1e03_stills.is_dir():
                for ref_name in ("contact_sheet.jpg", "variance.jpg", "interval.jpg"):
                    rp = s1e03_stills / ref_name
                    if rp.is_file():
                        refs.append(rp)
            packet = ck.build_review_packet(
                stage="preview",
                media_paths=media_paths,
                hard_audit=hard,
                out_dir=WORK / "review",
                round_idx=args.round,
                target_score=8.8,
                min_dim_score=8.0,
                reference_images=refs,
                style_rules=[
                    "纯黑极简舞台（3Blue1Brown 风格），绝不出现廉价卡片盒或杂乱背景。",
                    "所有数学公式必须无重叠、无截断、无缺字豆腐块，符号语义着色统一。",
                    "右下角小 σ 周围保持绝对净空，不得与任何公式、坐标轴刻度或图注相撞。",
                    "底部字幕单行 ≤ 24 字，清晰可读，与正文元素保持充分垂直留白。",
                ],
                context_notes=(
                    "S2E02《Fisher 信息与 Cramér-Rao 下界》：包含 1925 Fisher / 1945 Rao / 1946 Cramér 史料、"
                    "高斯与柯西位置估计谜题、得分函数期望为零、Fisher 信息方差=曲率等价推导、"
                    "柯西-施瓦茨三步证明与 L² 几何、取等条件/柯西回归/Uniform(0,θ) 反例、"
                    "多参数矩阵与 KL 局部度量、Amari 自然梯度、K-FAC 与 EWC、药代动力学单室模型 D-最优采样设计。"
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
        packet = ck.build_review_packet(
            stage="final",
            media_paths=[final_mp4, WORK / "stills" / "contact_sheet.jpg"],
            hard_audit=hard_final,
            out_dir=WORK / "review_final",
            round_idx=args.round,
            target_score=8.8,
            min_dim_score=8.0,
        )
        print(f"Final review packet ready: {packet['critic_prompt']}", flush=True)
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
