"""Animate, audit, and export the full CineKit S3E02 episode.

Usage (from repository root):
    python -m episodes.S3E02_multiple_testing_fdr.episode_audio
    python -m episodes.S3E02_multiple_testing_fdr.render_episode --stills
    python -m episodes.S3E02_multiple_testing_fdr.render_episode --audit-preview
    python -m episodes.S3E02_multiple_testing_fdr.render_episode
    python -m episodes.S3E02_multiple_testing_fdr.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_bh_intuition,
    draw_bh_proof,
    draw_bh_stepup,
    draw_bonferroni_proof,
    draw_fwer_explosion,
    draw_fwer_vs_fdr,
    draw_salmon_hook,
)
from .scenes_act3_4 import (
    draw_ai_benchmarks,
    draw_gwas_manhattan,
    draw_outro,
    draw_rnaseq_volcano,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E02_多重检验灾难与FDR_钟形之外.mp4"

TITLES = {
    "salmon_hook": "死三文鱼的“显著情绪”",
    "fwer_explosion": "多重检验的假阳性爆炸",
    "bonferroni_proof": "Bonferroni 校正与保守代价",
    "fwer_vs_fdr": "从 FWER 到 FDR",
    "bh_stepup": "BH 阶梯排序法与最大 k*",
    "bh_intuition": "为什么恰好是这条斜线？",
    "bh_proof": "留一法四行零跳步证明",
    "ai_benchmarks": "AI 多榜单刷 SOTA 陷阱",
    "rnaseq_volcano": "20,000 基因转录组火山图",
    "gwas_manhattan": "GWAS 全基因组显著红线",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "salmon_hook": draw_salmon_hook,
    "fwer_explosion": draw_fwer_explosion,
    "bonferroni_proof": draw_bonferroni_proof,
    "fwer_vs_fdr": draw_fwer_vs_fdr,
    "bh_stepup": draw_bh_stepup,
    "bh_intuition": draw_bh_intuition,
    "bh_proof": draw_bh_proof,
    "ai_benchmarks": draw_ai_benchmarks,
    "rnaseq_volcano": draw_rnaseq_volcano,
    "gwas_manhattan": draw_gwas_manhattan,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S3E02
STILL_BEATS = [
    ("01_salmon_hook", "salmon_hook", 3),
    ("02_fwer_explosion", "fwer_explosion", 3),
    ("03_bonferroni_proof", "bonferroni_proof", 3),
    ("04_fwer_vs_fdr", "fwer_vs_fdr", 2),
    ("05_bh_stepup", "bh_stepup", 3),
    ("06_bh_intuition", "bh_intuition", 2),
    ("07_bh_proof", "bh_proof", 4),
    ("08_bh_proof_mc", "bh_proof", 5),
    ("09_ai_benchmarks", "ai_benchmarks", 3),
    ("10_rnaseq_volcano", "rnaseq_volcano", 3),
    ("11_gwas_manhattan", "gwas_manhattan", 2),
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
        "钟形之外", "S3E02", "死三文鱼的“显著情绪”", "多重检验的假阳性爆炸",
        "Bonferroni 校正与保守代价", "范式革命：从 FWER 到 FDR",
        "BH 阶梯排序法与最大 k*", "为什么恰好是这条斜线？",
        "留一法四行零跳步证明", "AI 多榜单刷 SOTA 与胜者诅咒",
        "20,000 基因转录组差异表达火山图", "GWAS 百万 SNP 与全基因组显著红线",
        "一张蓝图，三个世界",
        "把望远镜扫过整片星空，总会有几颗噪点恰好闪烁；",
        "多重检验校正，是分辨星辰与幻觉的滤光片。",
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
                    "S3E02《多重检验灾难与 FDR（假发现率）》：包含 2009/2010 Bennett 死三文鱼 fMRI（8,064 体素、"
                    "16 个未校正活跃体素、2012 搞笑诺贝尔神经科学奖）、1936/1961 Bonferroni-Dunn 校正与 1995 Benjamini-Hochberg；"
                    "FWER 爆炸曲线 1-(1-α)^m（20次 64.2%、50次 92.3%、100次 99.4%、两万基因期望 1,000 假阳性）；"
                    "Bonferroni 并集界证明与效能坍塌（Z~N(3.5,1) 从 93.8% 暴跌至 11.3% 与 2.6%）；"
                    "2×2 结果表（V, S, R=V+S）与 FWER=P(V≥1) vs FDR=E[V/max(R,1)]；"
                    "m=10, q=0.10 BH 阶梯斜线算例（k=4 略超但 k*=5 捞回前 5 个 vs Bonferroni 仅 2 个）；"
                    "p 值混合直方图几何推导 mt/R(t)≤q ⇒ p_(k)≤(k/m)q；"
                    "独立情形留一法四行零跳步证明（R^(-i) 上下消元得 FDR=(m0/m)q≤q）及 5,000 次蒙特卡洛验算（3.97% vs 4.00%）；"
                    "AI 50 榜单 10,000 次空模拟（92.3% 假 SOTA → BH 压回 5.2%）与 100 组超参胜者诅咒（+2.52% → +0.05%）；"
                    "20,000 基因 RNA-seq 火山图（未校正 FDP 67.8% vs Bonferroni 召回 42.2% vs BH 召回 77.0% / FDP 4.9%）；"
                    "22 染色体 GWAS 曼哈顿图与 Pe'er 2008 5×10^-8 红线及探索/确证双轨法则。"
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
