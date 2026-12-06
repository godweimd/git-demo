"""Animate, audit, and export the full CineKit S2E05 episode.

Usage (from repository root):
    python -m episodes.S2E05_em_variational_inference.episode_audio
    python -m episodes.S2E05_em_variational_inference.render_episode --stills
    python -m episodes.S2E05_em_variational_inference.render_episode --audit-preview
    python -m episodes.S2E05_em_variational_inference.render_episode
    python -m episodes.S2E05_em_variational_inference.render_episode --audit-final
"""

import argparse
import json
import subprocess
from pathlib import Path

import cinekit as ck

from .episode_audio import WORK
from .scenes_act1_2 import (
    draw_elbo_derivation,
    draw_em_ascent,
    draw_gmm_em_live,
    draw_hidden_puzzle,
    draw_history,
    draw_jensen_key,
    draw_vi_bridge,
)
from .scenes_act3_4 import (
    draw_diffusion_elbo,
    draw_outro,
    draw_reparam_trick,
    draw_scvi_single_cell,
    draw_takeaway,
    draw_vae_arch,
)
from .styles import HEIGHT, WIDTH, render_scene_frame

HERE = Path(__file__).resolve().parent
FINAL_MP4_NAME = "S2E05_EM算法与变分推断_钟形之外.mp4"

TITLES = {
    "history": "从混杂螃蟹到 EM",
    "hidden_puzzle": "鸡生蛋的死锁",
    "jensen_key": "詹森不等式这把钥匙",
    "elbo_derivation": "零跳步推 ELBO 恒等式",
    "em_ascent": "EM 交替抬升下界",
    "gmm_em_live": "亲眼看 GMM 拆出双峰",
    "vi_bridge": "当后验算不出：变分推断",
    "vae_arch": "VAE：把推断装进神经网络",
    "reparam_trick": "重参数化：让梯度穿过随机",
    "diffusion_elbo": "从 VAE 到扩散模型的 ELBO",
    "scvi_single_cell": "单细胞 scVI：洗去批次迷雾",
    "takeaway": "看不见的变量，看得见的下界",
    "outro": "结语",
}

DRAWERS = {
    "history": draw_history,
    "hidden_puzzle": draw_hidden_puzzle,
    "jensen_key": draw_jensen_key,
    "elbo_derivation": draw_elbo_derivation,
    "em_ascent": draw_em_ascent,
    "gmm_em_live": draw_gmm_em_live,
    "vi_bridge": draw_vi_bridge,
    "vae_arch": draw_vae_arch,
    "reparam_trick": draw_reparam_trick,
    "diffusion_elbo": draw_diffusion_elbo,
    "scvi_single_cell": draw_scvi_single_cell,
    "takeaway": draw_takeaway,
    "outro": draw_outro,
}

# Representative (scene, step) beats covering every visual layout in S2E05
STILL_BEATS = [
    ("01_history_timeline", "history", 3),
    ("02_hidden_puzzle_lock", "hidden_puzzle", 3),
    ("03_jensen_key", "jensen_key", 3),
    ("04_elbo_derivation", "elbo_derivation", 4),
    ("05_em_ascent_step1", "em_ascent", 2),
    ("06_em_ascent_full", "em_ascent", 4),
    ("07_gmm_em_iter1", "gmm_em_live", 1),
    ("08_gmm_em_converged", "gmm_em_live", 3),
    ("09_vi_bridge", "vi_bridge", 4),
    ("10_vae_arch", "vae_arch", 3),
    ("11_reparam_trick", "reparam_trick", 3),
    ("12_diffusion_elbo", "diffusion_elbo", 3),
    ("13_scvi_raw", "scvi_single_cell", 1),
    ("14_scvi_corrected", "scvi_single_cell", 4),
    ("15_takeaway", "takeaway", 1),
    ("16_outro", "outro", 1),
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
        "钟形之外", "S2E05", "从混杂螃蟹到 EM", "鸡生蛋的死锁",
        "詹森不等式：撬开对数的钥匙", "ELBO 恒等式：零跳步推导",
        "EM 算法：交替抬升证据下界", "亲眼看 GMM 拆出双峰",
        "变分推断：用简单分布逼近后验", "VAE：把变分推断装进神经网络",
        "重参数化：让梯度穿过随机节点", "从 VAE 到扩散模型的 ELBO",
        "单细胞 scVI：洗去批次迷雾", "看不见的变量，看得见的下界",
        "看不见隐变量时，抬高下界，就是逼近真相。",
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
            if name == "11_reparam_trick":
                ts = cue["start"] + min(cue["duration"] * 0.68, max(2.2, cue["duration"] - 0.85))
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
                (s2e04_stills, ("contact_sheet.jpg", "01_history_timeline.jpg", "05_gibbs_proof.jpg")),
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
                    "S2E05《EM 算法与变分推断：看不见的变量怎么估？》：包含 1894 皮尔逊 / 1906 詹森 / 1977 登普斯特-莱尔德-鲁宾史料、"
                    "60 点双峰混合无标签鸡生蛋死锁、詹森不等式几何弦与 0.824 vs 0.530 验算、"
                    "ELBO 恒等式 log p(x)=ELBO+D_KL 零跳步推导与离散堆叠条、"
                    "1D 参数切片 EM 交替贴合抬升曲线与三连单调性证明、60 点 GMM-EM 实时收敛 (-137.9→-99.7)、"
                    "变分推断流形投影与重构-KL 两项拆解、VAE 编码解码与潜空间对比、"
                    "重参数化计算图与 21.1 倍方差下降、DDPM 多步层级 ELBO 铺路 S2E07、单细胞 scVI 批次校正模拟 (生物轮廓 0.345→0.807)。"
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
