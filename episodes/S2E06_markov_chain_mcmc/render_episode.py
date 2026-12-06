"""Animate, audit, and export the full CineKit S2E06 episode.

Usage (from repository root):
    python -m episodes.S2E06_markov_chain_mcmc.episode_audio
    python -m episodes.S2E06_markov_chain_mcmc.render_episode --stills
    python -m episodes.S2E06_markov_chain_mcmc.render_episode --audit-preview
    python -m episodes.S2E06_markov_chain_mcmc.render_episode
    python -m episodes.S2E06_markov_chain_mcmc.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_detailed_balance,
    draw_history,
    draw_intractable_z,
    draw_mh_derivation,
    draw_mh_visual_sim,
    draw_pushkin_chain,
    draw_stationary_ergodic,
)
from .scenes_act3_4 import (
    draw_ebm_langevin,
    draw_llm_decoding,
    draw_outro,
    draw_protein_landscape,
    draw_replica_exchange,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E06_马尔可夫链与MCMC_钟形之外.mp4"

TITLES = {
    "history": "打破独立性教条",
    "pushkin_chain": "普希金长诗里的链条",
    "stationary_ergodic": "平稳分布与收敛",
    "intractable_z": "天文数字配分函数",
    "detailed_balance": "细致平衡条件",
    "mh_derivation": "Metropolis-Hastings",
    "mh_visual_sim": "双峰寻宝与诊断",
    "ebm_langevin": "能量模型与梯度加速",
    "llm_decoding": "大模型采样解码",
    "protein_landscape": "构象空间与能垒",
    "replica_exchange": "副本交换与药物设计",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "pushkin_chain": draw_pushkin_chain,
    "stationary_ergodic": draw_stationary_ergodic,
    "intractable_z": draw_intractable_z,
    "detailed_balance": draw_detailed_balance,
    "mh_derivation": draw_mh_derivation,
    "mh_visual_sim": draw_mh_visual_sim,
    "ebm_langevin": draw_ebm_langevin,
    "llm_decoding": draw_llm_decoding,
    "protein_landscape": draw_protein_landscape,
    "replica_exchange": draw_replica_exchange,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S2E06
STILL_BEATS = [
    ("01_history_timeline", "history", 3),
    ("02_pushkin_chain", "pushkin_chain", 3),
    ("03_stationary_ergodic", "stationary_ergodic", 3),
    ("04_intractable_z", "intractable_z", 3),
    ("05_detailed_balance", "detailed_balance", 3),
    ("06_mh_derivation", "mh_derivation", 4),
    ("07_mh_sim_burnin", "mh_visual_sim", 0),
    ("08_mh_sim_diagnostics", "mh_visual_sim", 3),
    ("09_ebm_langevin", "ebm_langevin", 3),
    ("10_llm_decoding_high_t", "llm_decoding", 2),
    ("11_llm_decoding_top_p", "llm_decoding", 3),
    ("12_protein_landscape", "protein_landscape", 3),
    ("13_replica_exchange", "replica_exchange", 3),
    ("14_takeaway", "takeaway", 1),
    ("15_outro", "outro", 1),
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
        "钟形之外", "S2E06", "打破独立性教条", "普希金长诗里的链条",
        "忘掉起点：平稳分布与收敛", "天文数字的墙：配分函数 Z",
        "反过来造链：细致平衡条件", "Metropolis-Hastings：拒绝的艺术",
        "亲眼看见 MCMC 寻宝与诊断", "能量模型与梯度加速",
        "大语言模型解码：Temperature 与 Top-p", "在天文数字构象空间里寻宝",
        "翻越能垒：副本交换与药物设计", "一张蓝图，三个世界",
        "算不出全宇宙的总和，也能靠局部比较走出真相。",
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
            s2e04_stills = HERE.parent / "S2E04_shannon_entropy_kl_divergence" / "work" / "episode" / "stills"
            s2e03_stills = HERE.parent / "S2E03_bayes_prior_regularization" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s2e04_stills, ("contact_sheet.jpg", "01_history_timeline.jpg")),
                (s2e03_stills, ("contact_sheet.jpg",)),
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
                    "S2E06《马尔可夫链与 MCMC：在天文数字空间里寻宝》：包含 1913 马尔可夫 / 1949 乌拉姆 / "
                    "1953 梅特罗波利斯（1970 黑斯廷斯推广）史料、普希金《叶甫盖尼·奥涅金》20,000 字母真实统计"
                    "（VV 独立 3,731 vs 实测 1,104）与 2×2 转移矩阵、三条起点 6 步收敛至 π=(0.432, 0.568)、"
                    "配分函数 Z 维度爆炸与比值约去、细致平衡双水池与三行零跳步证明、Metropolis-Hastings 接受率阀门推导、"
                    "4,500 步双峰真实仿真与步长诊断、能量模型与朗之万/HMC 梯度滑行、LLM 温度与 Top-p 核采样、"
                    "莱文塔尔构象能垒与双阱副本交换 REMC（单冷链 0.0% vs 副本交换 91.1% 精准命中真值）。"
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
