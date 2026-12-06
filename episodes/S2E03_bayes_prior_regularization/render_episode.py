"""Animate, audit, and export the full CineKit S2E03 episode.

Usage (from repository root):
    python -m episodes.S2E03_bayes_prior_regularization.episode_audio
    python -m episodes.S2E03_bayes_prior_regularization.render_episode --stills
    python -m episodes.S2E03_bayes_prior_regularization.render_episode --audit-preview
    python -m episodes.S2E03_bayes_prior_regularization.render_episode
    python -m episodes.S2E03_bayes_prior_regularization.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_bayes_rule,
    draw_history,
    draw_l1_laplace,
    draw_l2_gaussian,
    draw_map_bridge,
    draw_puzzle,
)
from .scenes_act3_4 import (
    draw_bnn_lora,
    draw_cancer_screening,
    draw_icl_bayes,
    draw_outro,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E03_贝叶斯定理先验与正则化_钟形之外.mp4"

TITLES = {
    "history": "遗稿与明天的太阳",
    "puzzle": "连抛三次正面",
    "bayes_rule": "贝叶斯定理",
    "map_bridge": "从 MAP 到损失函数",
    "l2_gaussian": "高斯先验与 L2",
    "l1_laplace": "拉普拉斯先验与 L1",
    "bnn_lora": "BNN 与 Laplace-LoRA",
    "icl_bayes": "上下文学习的贝叶斯解释",
    "cancer_screening": "癌症早筛与序贯复核",
    "takeaway": "一条公式，三种模样",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "puzzle": draw_puzzle,
    "bayes_rule": draw_bayes_rule,
    "map_bridge": draw_map_bridge,
    "l2_gaussian": draw_l2_gaussian,
    "l1_laplace": draw_l1_laplace,
    "bnn_lora": draw_bnn_lora,
    "icl_bayes": draw_icl_bayes,
    "cancer_screening": draw_cancer_screening,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S2E03
STILL_BEATS = [
    ("01_history_timeline", "history", 3),
    ("02_puzzle_coins", "puzzle", 2),
    ("03_bayes_beta41", "bayes_rule", 2),
    ("04_bayes_converge", "bayes_rule", 3),
    ("05_map_bridge", "map_bridge", 3),
    ("06_l2_prior_curve", "l2_gaussian", 2),
    ("07_l2_circle_geom", "l2_gaussian", 3),
    ("08_l1_laplace_prior", "l1_laplace", 1),
    ("09_l1_diamond_duel", "l1_laplace", 2),
    ("10_l1_sparse_sim", "l1_laplace", 3),
    ("11_bnn_uncertainty", "bnn_lora", 2),
    ("12_laplace_lora", "bnn_lora", 3),
    ("13_icl_posterior", "icl_bayes", 2),
    ("14_screening_tree", "cancer_screening", 3),
    ("15_screening_seq", "cancer_screening", 4),
    ("16_takeaway", "takeaway", 2),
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
        "钟形之外", "S2E03", "遗稿、牧师与明天的太阳", "连抛三次正面，硬币真的全正面吗？",
        "一行条件概率，变成更新信念的引擎", "取负对数：后验峰值长成损失函数",
        "高斯先验 ⇒ L2 正则化（岭回归）", "拉普拉斯先验 ⇒ L1 稀疏性与 Lasso",
        "超越单点估计：BNN 与 Laplace-LoRA", "少样本上下文学习：隐式贝叶斯推断",
        "“双 99%”早筛阳性，为何九成是虚惊？", "一条公式，三种模样",
        "先验不是偏见，而是把不确定性写进方程的起点。",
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
            s2e02_stills = HERE.parent / "S2E02_fisher_information_cramer_rao" / "work" / "episode" / "stills"
            refs = []
            if s2e02_stills.is_dir():
                for ref_name in ("contact_sheet.jpg", "01_history_timeline.jpg", "13_natgrad_step.jpg"):
                    rp = s2e02_stills / ref_name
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
                    "S2E03《贝叶斯定理：先验、正则化与不确定性》：包含 1761 贝叶斯遗稿（无确凿存世肖像）/"
                    "1763 普莱斯 / 1774 & 1814 拉普拉斯日出问题、连抛 3 次硬币直觉冲突、"
                    "贝叶斯定理推导与 Beta-二项共轭收敛、MAP 负对数桥梁、高斯先验⇒L2 岭回归与圆形约束几何、"
                    "拉普拉斯先验⇒L1 稀疏性与菱形尖角及 20 特征真实模拟、1D 贝叶斯 RBF 不确定带与 Laplace-LoRA、"
                    "ICL 隐式贝叶斯概念后验、低患病率癌症早筛自然频率树与序贯复核。"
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
