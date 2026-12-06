"""Animate, audit, and export the full CineKit S3E01 episode.

Usage (from repository root):
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.episode_audio
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.render_episode --stills
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.render_episode --audit-preview
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.render_episode
    python -m episodes.S3E01_hypothesis_testing_lady_tasting_tea.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_century_debate,
    draw_history,
    draw_np_lemma,
    draw_pvalue_trap,
    draw_sample_size,
    draw_tea_combinatorics,
    draw_two_errors,
)
from .scenes_act3_4 import (
    draw_ab_testing,
    draw_outro,
    draw_peeking_disaster,
    draw_phase3_rct,
    draw_sequential_fix,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E01_女士品茶与假设检验_钟形之外.mp4"

TITLES = {
    "history": "一场午茶引发的统计革命",
    "tea_combinatorics": "八杯奶茶与超几何分布",
    "pvalue_trap": "费雪的 p 值与最大误解",
    "two_errors": "两类错误与检验效能",
    "np_lemma": "奈曼-皮尔逊引理",
    "sample_size": "样本量公式推导",
    "century_debate": "百年之争与 ASA 声明",
    "ab_testing": "AI 在线 A/B 测试",
    "peeking_disaster": "偷看数据的假阳性灾难",
    "sequential_fix": "合法早停：序贯边界",
    "phase3_rct": "新药 III 期双盲 RCT",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "tea_combinatorics": draw_tea_combinatorics,
    "pvalue_trap": draw_pvalue_trap,
    "two_errors": draw_two_errors,
    "np_lemma": draw_np_lemma,
    "sample_size": draw_sample_size,
    "century_debate": draw_century_debate,
    "ab_testing": draw_ab_testing,
    "peeking_disaster": draw_peeking_disaster,
    "sequential_fix": draw_sequential_fix,
    "phase3_rct": draw_phase3_rct,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S3E01
STILL_BEATS = [
    ("01_history_timeline", "history", 3),
    ("02_tea_combinatorics", "tea_combinatorics", 3),
    ("03_pvalue_trap", "pvalue_trap", 3),
    ("04_two_errors", "two_errors", 3),
    ("05_np_lemma", "np_lemma", 4),
    ("06_sample_size", "sample_size", 3),
    ("07_century_debate", "century_debate", 3),
    ("08_ab_testing", "ab_testing", 3),
    ("09_peeking_disaster", "peeking_disaster", 3),
    ("10_sequential_fix", "sequential_fix", 2),
    ("11_phase3_rct", "phase3_rct", 3),
    ("12_takeaway", "takeaway", 1),
    ("13_outro", "outro", 1),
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
        "钟形之外", "S3E01", "一场午茶引发的统计革命", "八杯奶茶与超几何分布",
        "费雪的 p 值与最大误解", "两类错误与检验效能", "奈曼-皮尔逊引理：最优检验的证明",
        "破除跷跷板：样本量公式推导", "百年之争与教科书缝合怪", "AI 上线前的在线 A/B 测试",
        "偷看数据（Peeking）的假阳性灾难", "合法“边看边停”：动态序贯边界",
        "新药 III 期双盲 RCT 与 FDA 红线", "一张蓝图，三个世界",
        "显著性检验不是真理的印章，而是我们在不确定性里给自己定下的犯错上限。",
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
            s2e06_stills = HERE.parent / "S2E06_markov_chain_mcmc" / "work" / "episode" / "stills"
            s2e04_stills = HERE.parent / "S2E04_shannon_entropy_kl_divergence" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s2e06_stills, ("contact_sheet.jpg", "01_history_timeline.jpg")),
                (s2e04_stills, ("contact_sheet.jpg",)),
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
                    "S3E01《女士品茶与假设检验的百年之争》：包含 1920s 罗桑斯特德午茶（缪丽尔·布里斯托尔）、"
                    "1925/1935 罗纳德·费雪与 1933 耶日·奈曼 / 埃贡·皮尔逊史料；8 杯奶茶超几何分布 C(8,4)=70 与 p=1/70≈1.43%；"
                    "p 值定义辨析 P(数据|H0) ≠ P(H0|数据)；2×2 决策矩阵与双钟形曲线 α/β/Power 跷跷板；"
                    "奈曼-皮尔逊引理四行零跳步积分不等式证明与韦恩差集图；两独立样本样本量公式 n=2(z_α/2+z_β)²σ²/δ² "
                    "及 16/d² 速算（效应减半样本量翻四倍）；费雪 vs 奈曼-皮尔逊对比与 2016 ASA 声明；"
                    "AI 在线 A/B 测试样本量（5.0%→5.2% 需 189,938/组，仅 1 万/组效能跌至 9.9%）；"
                    "10,000 次零假设蒙特卡洛 Peeking 灾难（1→100 次假阳性 4.9%→37.8%）与 O'Brien-Fleming（4.87%）/"
                    "mSPRT（2.15%）合法序贯边界；STEP 1（NEJM 2021, N=1,961, -14.9% vs -2.4%）与 FDA 两试验 0.025²=0.000625 红线。"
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
