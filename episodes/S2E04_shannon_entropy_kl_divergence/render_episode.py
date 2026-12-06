"""Animate, audit, and export the full CineKit S2E04 episode.

Usage (from repository root):
    python -m episodes.S2E04_shannon_entropy_kl_divergence.episode_audio
    python -m episodes.S2E04_shannon_entropy_kl_divergence.render_episode --stills
    python -m episodes.S2E04_shannon_entropy_kl_divergence.render_episode --audit-preview
    python -m episodes.S2E04_shannon_entropy_kl_divergence.render_episode
    python -m episodes.S2E04_shannon_entropy_kl_divergence.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_coding_puzzle,
    draw_cross_entropy_kl,
    draw_gibbs_proof,
    draw_history,
    draw_kl_asymmetry,
    draw_mutual_info,
    draw_shannon_entropy,
)
from .scenes_act3_4 import (
    draw_dpo_bridge,
    draw_kl_leash,
    draw_outro,
    draw_rlhf_hacking,
    draw_single_cell,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E04_香农熵与KL散度_钟形之外.mp4"

TITLES = {
    "history": "从热力学到比特",
    "coding_puzzle": "四个符号怎么编",
    "shannon_entropy": "香农熵的定义",
    "cross_entropy_kl": "交叉熵与 KL 散度",
    "gibbs_proof": "Gibbs 不等式证明",
    "kl_asymmetry": "前向与反向 KL",
    "mutual_info": "互信息的几何",
    "rlhf_hacking": "奖励黑客与过优化",
    "kl_leash": "给大模型套上缰绳",
    "dpo_bridge": "从 KL 闭式解到 DPO",
    "single_cell": "单细胞分化熵",
    "takeaway": "一把尺，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "coding_puzzle": draw_coding_puzzle,
    "shannon_entropy": draw_shannon_entropy,
    "cross_entropy_kl": draw_cross_entropy_kl,
    "gibbs_proof": draw_gibbs_proof,
    "kl_asymmetry": draw_kl_asymmetry,
    "mutual_info": draw_mutual_info,
    "rlhf_hacking": draw_rlhf_hacking,
    "kl_leash": draw_kl_leash,
    "dpo_bridge": draw_dpo_bridge,
    "single_cell": draw_single_cell,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S2E04
STILL_BEATS = [
    ("01_history_timeline", "history", 3),
    ("02_coding_puzzle", "coding_puzzle", 3),
    ("03_shannon_entropy", "shannon_entropy", 3),
    ("04_cross_entropy_kl", "cross_entropy_kl", 3),
    ("05_gibbs_proof", "gibbs_proof", 4),
    ("06_kl_asymmetry_disc", "kl_asymmetry", 0),
    ("07_kl_asymmetry_bimodal", "kl_asymmetry", 4),
    ("08_mutual_info", "mutual_info", 3),
    ("09_rlhf_hacking_ood", "rlhf_hacking", 2),
    ("10_rlhf_hacking_collapse", "rlhf_hacking", 3),
    ("11_kl_leash_reverse", "kl_leash", 1),
    ("12_kl_leash_curve", "kl_leash", 3),
    ("13_dpo_bridge", "dpo_bridge", 3),
    ("14_single_cell_intro", "single_cell", 0),
    ("15_single_cell_entropy", "single_cell", 4),
    ("16_takeaway", "takeaway", 1),
    ("17_outro", "outro", 1),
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
        "钟形之外", "S2E04", "从热力学到比特", "四个符号怎么编？",
        "香农熵：不确定性的度量", "交叉熵与 KL 散度",
        "Gibbs 不等式：零跳步证明", "前向 KL 与反向 KL：截然相反的性格",
        "互信息：KL 散度的几何化身", "奖励黑客：代理高分与真实崩塌",
        "给大模型套上 KL 缰绳", "从 KL 闭式解到 DPO",
        "单细胞测序里的香农熵", "一把尺，三个世界",
        "熵衡量未知的广度，KL 衡量偏离的代价。",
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
            s2e03_stills = HERE.parent / "S2E03_bayes_prior_regularization" / "work" / "episode" / "stills"
            s2e02_stills = HERE.parent / "S2E02_fisher_information_cramer_rao" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s2e03_stills, ("contact_sheet.jpg", "01_history_timeline.jpg")),
                (s2e02_stills, ("contact_sheet.jpg", "13_natgrad_step.jpg")),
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
                    "S2E04《香农熵与 KL 散度：给大模型套上缰绳》：包含 1902 吉布斯 / 1948 香农 / 1951 库尔贝克史料、"
                    "4 符号编码直觉冲突 (2.00 vs 1.75 vs 2.625 bit)、香农熵公理推导与二元熵凹曲线、"
                    "交叉熵与 KL 散度拆解 (衔接 S2E01)、Gibbs 不等式 ln u ≤ u-1 切线零跳步证明、"
                    "离散不对称性与双峰高斯前向/反向 KL 对照、互信息韦恩图与 BSC(0.1) 数值、"
                    "RLHF 奖励黑客与反向 KL 过优化拱形仿真、Gibbs 闭式解推导 DPO、单细胞 64 基因分化熵教学模拟。"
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
