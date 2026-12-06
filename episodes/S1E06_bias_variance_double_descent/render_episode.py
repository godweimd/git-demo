"""Animate, audit, and export the full CineKit S1E06 episode."""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_dartboard,
    draw_decompose,
    draw_exact_formula,
    draw_history,
    draw_linear_setup,
    draw_singular,
    draw_smooth_interp,
)
from .scenes_act3_4 import (
    draw_deep_dd,
    draw_llm_implication,
    draw_outro,
    draw_single_cell,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S1E06_偏差方差权衡与双下降_钟形之外.mp4"

TITLES = {
    "history": "两条误差曲线",
    "dartboard": "偏与晃",
    "decompose": "正交分解",
    "linear_setup": "最小范数解",
    "singular": "奇异值塌陷",
    "exact_formula": "精确双曲线",
    "smooth_interp": "平滑插值",
    "deep_dd": "深度双下降",
    "llm_implication": "大模型启示",
    "single_cell": "单细胞图谱整合",
    "takeaway": "双图合看",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "dartboard": draw_dartboard,
    "decompose": draw_decompose,
    "linear_setup": draw_linear_setup,
    "singular": draw_singular,
    "exact_formula": draw_exact_formula,
    "smooth_interp": draw_smooth_interp,
    "deep_dd": draw_deep_dd,
    "llm_implication": draw_llm_implication,
    "single_cell": draw_single_cell,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) pairs for full visual QA inspection
STILL_BEATS = [
    ("01_history_u", "history", 2),
    ("02_history_dd", "history", 5),
    ("03_dartboard_bias", "dartboard", 3),
    ("04_dartboard_var", "dartboard", 4),
    ("05_decompose_final", "decompose", 6),
    ("06_linear_regimes", "linear_setup", 2),
    ("07_linear_minnorm", "linear_setup", 5),
    ("08_singular_eq", "singular", 2),
    ("09_singular_collapse", "singular", 4),
    ("10_singular_rebound", "singular", 5),
    ("11_exact_formula", "exact_formula", 3),
    ("12_smooth_peak", "smooth_interp", 2),
    ("13_smooth_overparam", "smooth_interp", 4),
    ("14_deep_dd_ridge", "deep_dd", 3),
    ("15_llm_implication", "llm_implication", 2),
    ("16_single_cell_kpi", "single_cell", 2),
    ("17_single_cell_cells", "single_cell", 4),
    ("18_single_cell_scib", "single_cell", 6),
    ("19_takeaway", "takeaway", 1),
    ("20_outro", "outro", 1),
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
        "钟形之外", "S1E06", "两条互相打架的误差曲线", "误差的两种面孔：偏与晃",
        "三行正交分解：误差从哪来？", "参数超过样本后，选了哪一个解？",
        "尖峰从哪来？奇异值在 p = n 处塌陷", "有限样本精确公式：两条对称双曲线",
        "多出的参数，为什么反而磨平了曲线？", "深度双下降与有效模型复杂度",
        "大模型的启示：为什么百亿参数没有崩？", "单细胞图谱整合：去批次与保信号的走钢丝",
        "把两张图放在一起看", "参数越多未必越乱，关键看你选了哪一个解",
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
            ts = cue["start"] + min(cue["duration"] * 0.78, max(2.2, cue["duration"] - 0.35))
            if name == "16_single_cell_kpi":
                ts = max(cue["start"] + 1.2, ts - 0.35)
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
            # Include S1E03 stills as visual reference anchor if present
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
                    "S1E06《偏差-方差权衡与双下降》：包含 1992 Geman vs 2019 Belkin 对比、"
                    "多项式靶心直觉、偏差-方差正交分解、最小范数解几何、高斯矩阵 SVD 奇异值塌陷、"
                    "有限样本精确双曲线公式与 400 轮 MC 模拟、真实 15 点随机 ReLU 双下降、"
                    "Nakkiran 2020 深度双下降 + 岭回归、大模型隐式偏置、以及 Luecken 2022 (Nature Methods) scIB 单细胞整合。"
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
