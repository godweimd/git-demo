"""Animate, audit, and export the full CineKit S3E04 episode.

Usage (from repository root):
    python -m episodes.S3E04_survival_analysis.episode_audio
    python -m episodes.S3E04_survival_analysis.render_episode --stills
    python -m episodes.S3E04_survival_analysis.render_episode --audit-preview
    python -m episodes.S3E04_survival_analysis.render_episode
    python -m episodes.S3E04_survival_analysis.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_censoring_trap,
    draw_cox_model,
    draw_cox_partial_likelihood,
    draw_km_derivation,
    draw_km_walkthrough,
    draw_survival_hazard,
    draw_wald_bomber,
)
from .scenes_act3_4 import (
    draw_ai_survival,
    draw_keynote024_clinical,
    draw_outro,
    draw_ph_check_rmst,
    draw_takeaway,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S3E04_生存分析与右删失_钟形之外.mp4"

TITLES = {
    "wald_bomber": "弹孔、幸存者与右删失",
    "censoring_trap": "失访的人为什么不能删？",
    "survival_hazard": "生存函数与瞬时风险率",
    "km_derivation": "Kaplan-Meier 乘积极限推导",
    "km_walkthrough": "手算演练：10 人队列画阶梯",
    "cox_model": "Cox 比例风险模型",
    "cox_partial_likelihood": "偏似然消元与 Softmax",
    "ai_survival": "AI 与大模型里的生存分析",
    "keynote024_clinical": "抗癌实战：KEYNOTE-024",
    "ph_check_rmst": "交叉曲线诊断与 RMST",
    "takeaway": "一张蓝图，三个世界",
    "outro": "结语",
}

DRAWERS = {
    "wald_bomber": draw_wald_bomber,
    "censoring_trap": draw_censoring_trap,
    "survival_hazard": draw_survival_hazard,
    "km_derivation": draw_km_derivation,
    "km_walkthrough": draw_km_walkthrough,
    "cox_model": draw_cox_model,
    "cox_partial_likelihood": draw_cox_partial_likelihood,
    "ai_survival": draw_ai_survival,
    "keynote024_clinical": draw_keynote024_clinical,
    "ph_check_rmst": draw_ph_check_rmst,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S3E04
STILL_BEATS = [
    ("01_wald_bomber", "wald_bomber", 2),
    ("02_history_timeline", "wald_bomber", 3),
    ("03_censoring_trap", "censoring_trap", 3),
    ("04_survival_hazard", "survival_hazard", 3),
    ("05_km_derivation", "km_derivation", 3),
    ("06_km_walkthrough", "km_walkthrough", 3),
    ("07_cox_model", "cox_model", 3),
    ("08_cox_partial_lik", "cox_partial_likelihood", 3),
    ("09_ai_survival", "ai_survival", 3),
    ("10_keynote024", "keynote024_clinical", 3),
    ("11_ph_check_rmst", "ph_check_rmst", 2),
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
        "钟形之外", "S3E04", "弹孔、幸存者与右删失", "失访的人为什么不能删？",
        "生存函数与瞬时风险率", "Kaplan-Meier 乘积极限推导",
        "手算演练：10 人队列画阶梯", "Cox 比例风险模型：拆开时间与特征",
        "偏似然绝杀：不知 h0(t) 怎么估 β？", "AI、工程与大模型里的生存分析",
        "抗癌实战：KEYNOTE-024 生存曲线", "比例风险失效时：交叉曲线与 RMST",
        "一张蓝图，三个世界",
        "没有走完的故事，不是无效的数据；",
        "生存分析教会我们，在时间尚未落幕时，依然诚实地丈量生命。",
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
            s3e02_stills = HERE.parent / "S3E02_multiple_testing_fdr" / "work" / "episode" / "stills"
            s2e06_stills = HERE.parent / "S2E06_markov_chain_mcmc" / "work" / "episode" / "stills"
            refs = []
            for cand_dir, names in (
                (s3e02_stills, ("contact_sheet.jpg", "01_salmon_hook.jpg")),
                (s2e06_stills, ("contact_sheet.jpg",)),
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
                    "S3E04《生存分析：失访的人为什么不能删？》：包含 1943 Abraham Wald 二战轰炸机弹孔图与幸存者偏差、"
                    "1958 Kaplan-Meier 与 1972 David Cox 历史时间轴；10 人随访泳道图与 2,000 人队列模拟（真实中位 18.0 月 / S(24)=39.7%，"
                    "删掉失访暴跌至 7.9 月，当作存活虚高至 51.0%，KM 精准 17.6 月 / 39.0%）；"
                    "生存函数 S(t) 与风险率 h(t)=f(t)/S(t)=-d/dt ln S(t) ⇒ S(t)=exp(-H(t)) 三种风险形态联动；"
                    "KM 条件概率链式法则、乘积极限公式与非参数极大似然（NPMLE）推导；"
                    "10 人手算演练阶梯曲线（中位 18 月）、Greenwood 95% 置信带与删失错解对比；"
                    "Cox 半参数比例风险模型 h(t|x)=h0(t)exp(β^T x)、HR 恒定与误区提醒（HR=0.5 非寿命翻倍）；"
                    "偏似然绝杀推导（分子分母消去 h0(tj) 得到风险集 Softmax）与 1,000 人牛顿法拟合（HR̂=0.472 覆盖真值 0.50）；"
                    "AI 工程映射（用户留存、万卡 GPU 寿命、LLM <EOS> 离散风险 h(t) 与 DeepSurv Cox 损失）；"
                    "KEYNOTE-024 真实肿瘤临床试验（Reck NEJM 2016 / JCO 2021，305 例：PFS 10.3 vs 6.0 月 HR=0.50，5 年 OS 31.9% vs 16.3% HR=0.62）；"
                    "非比例风险交叉曲线、ln(-ln S) 诊断图与 RMST(60m) 曲线下面积净获益 +4.7 月。"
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
        # Also build a compact < 80 MB review proxy so read-only critic tools can inspect full video + audio stream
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
