"""Animate, audit, and export the full CineKit S2E01 episode."""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_closed_form,
    draw_fisher_1912,
    draw_inverse_prob,
    draw_kl_bridge,
    draw_likelihood,
)
from .scenes_act3_4 import (
    draw_closing,
    draw_next_token,
    draw_phylogeny,
    draw_scaling_law,
    draw_tumor_vaf,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E01_最大似然估计与交叉熵_钟形之外.mp4"

TITLES = {
    "fisher_1912": "1912 绝对准则",
    "inverse_prob": "逆概率与不变性",
    "likelihood": "乘积与对数似然",
    "closed_form": "频率与最小二乘",
    "kl_bridge": "KL 散度与交叉熵",
    "next_token": "下一词预测",
    "scaling_law": "规模定律与熵底线",
    "phylogeny": "DNA 进化树",
    "tumor_vaf": "肿瘤纯度与曲率",
    "closing": "概率与似然",
}

DRAWERS = {
    "fisher_1912": draw_fisher_1912,
    "inverse_prob": draw_inverse_prob,
    "likelihood": draw_likelihood,
    "closed_form": draw_closed_form,
    "kl_bridge": draw_kl_bridge,
    "next_token": draw_next_token,
    "scaling_law": draw_scaling_law,
    "phylogeny": draw_phylogeny,
    "tumor_vaf": draw_tumor_vaf,
    "closing": draw_closing,
}

# Representative (scene, step) pairs covering every visual state for QA inspection
STILL_BEATS = [
    ("01_fisher_1912", "fisher_1912", 3),
    ("02_fisher_thesis", "fisher_1912", 4),
    ("03_inverse_paradox", "inverse_prob", 3),
    ("04_invariance", "inverse_prob", 5),
    ("05_underflow", "likelihood", 2),
    ("06_log_aligned", "likelihood", 4),
    ("07_closed_bern", "closed_form", 1),
    ("08_closed_gauss", "closed_form", 5),
    ("09_kl_jensen", "kl_bridge", 4),
    ("10_kl_misspec", "kl_bridge", 5),
    ("11_next_token_loss", "next_token", 4),
    ("12_next_token_grad", "next_token", 5),
    ("13_scaling_law", "scaling_law", 2),
    ("14_scaling_decomp", "scaling_law", 4),
    ("15_phylogeny_jc", "phylogeny", 4),
    ("16_phylogeny_tree", "phylogeny", 5),
    ("17_tumor_wide_ci", "tumor_vaf", 4),
    ("18_tumor_sharp_ci", "tumor_vaf", 5),
    ("19_closing_s2e02", "closing", 2),
    ("20_closing_maxim", "closing", 3),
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
        "钟形之外", "S2E01", "一条 1912 年的绝对准则", "为什么“参数的概率”靠不住？",
        "乘积、对数与负对数似然", "两个闭式解：频率与最小二乘",
        "最大似然 = 最小化 KL 散度 = 交叉熵", "下一个词预测：一份巨大的最大似然问题",
        "损失下降的曲线，就是 KL 在缩小", "进化树：用最大似然给 DNA 量时间",
        "肿瘤测序：峰有多尖，估计就有多准", "同一把尺，跨越百年",
        "概率问：参数已知，数据会长什么样。", "似然问：数据已见，参数是什么。",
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
            ts = cue["start"] + min(cue["duration"] * 0.80, max(2.2, cue["duration"] - 0.30))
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
            s1e06_stills = HERE.parent / "S1E06_bias_variance_double_descent" / "work" / "episode" / "stills"
            refs = []
            if s1e06_stills.is_dir():
                for ref_name in ("contact_sheet.jpg", "05_decompose_final.jpg", "11_exact_formula.jpg"):
                    rp = s1e06_stills / ref_name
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
                    "S2E01《最大似然估计与交叉熵》：1912-1922 费雪建立似然（1913 肖像）、"
                    "逆概率均匀先验换元悖论 vs 似然不变性、下溢演示与对数似然对齐、"
                    "伯努利与高斯闭式解（MSE 等价与分母 n）、大数定律 + KL 散度 + Jensen 证明与模型误设、"
                    "LLM 下一词预测交叉熵/梯度/困惑度、Kaplan 2020 规模定律与熵底座、"
                    "DNA Jukes-Cantor 距离校正与 Felsenstein 1981 进化树、以及肿瘤测序 VAF 纯度与似然曲率。"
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
