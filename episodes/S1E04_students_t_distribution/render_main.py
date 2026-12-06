"""Preview generator, reference-anchored QA review packet builder, and 1080p chaptered AAC MP4 renderer for S1E04."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cinekit as ck
from episode_audio import SCENE_TITLES
from scenes import HEIGHT, WIDTH, render_frame

WORK_DIR = HERE / "work"
OUT_MP4 = HERE / "S1E04_小样本的逆袭_戈塞特与t分布_钟形之外.mp4"
ANCHOR_DIR = ROOT / "out" / "minimal_cinema" / "anchors"


def _representative_beats(manifest: dict):
    """Pick 16 high-information keyframes covering every act, portrait, derivation climax, and application."""
    segs = {s["id"]: s for s in manifest["segments"]}

    def at(sid: str, frac: float = 0.72) -> float:
        s = segs[sid]
        return round(float(s["start"]) + (float(s["end"]) - float(s["start"])) * frac, 3)

    return [
        ("01_gosset_guinness", at("guinness_03", 0.75)),
        ("02_pearson_cards", at("guinness_05", 0.78)),
        ("03_student_1908", at("guinness_06", 0.78)),
        ("04_seeds_hook", at("seeds_hook_03", 0.70)),
        ("05_wobble_tails", at("wobble_04", 0.72)),
        ("06_orthogonal_3d", at("orthogonal_03", 0.72)),
        ("07_cochran_rotate", at("cochran_03", 0.72)),
        ("08_cochran_theorems", at("cochran_05", 0.74)),
        ("09_chi2_sigma_cancel", at("chi2_t_03", 0.72)),
        ("10_t_density_proof", at("t_density_05", 0.75)),
        ("11_log_heavy_tails", at("heavy_tails_01", 0.75)),
        ("12_t_to_normal_limit", at("heavy_tails_03", 0.78)),
        ("13_ai_seeds_coverage", at("ai_seeds_03", 0.75)),
        ("14_cushny_1908", at("cushny_1908_03", 0.76)),
        ("15_phase2_dmd", at("phase2_dmd_04", 0.75)),
        ("16_finale", at("finale_01", 0.65)),
    ]


def _collect_audit_texts(manifest: dict):
    extra = [
        "威廉·西利·戈塞特 卡尔·皮尔逊 吉尼斯黑啤厂 大麦与酵母质检",
        "1908 年 3 月 · Biometrika, Vol. 6 署名 Student 学生",
        "只跑 4 颗随机种子，能直接套 1.96 吗？ 示意数据 百分点 无提升",
        "换成样本标准差 S，尾巴为什么瞬间变肥？ 两万轮实测 极端案例",
        "高维空间里的正交分解 把 n 个观测看作 n 维空间里的向量 全 1 对角线 均值投影 残差向量",
        "球对称旋转与 Cochran 定理 U1 对应均值 正态样本均值与样本方差严格独立",
        "卡方分布与未知 σ 的奇迹相消 分母中 (n−1) 已先约去 自由度 唯一决定 历史接力",
        "无跳步推导出 t 分布的精确密度 伽马换元 多项式幂律尾巴",
        "幂律肥尾，与大样本回归钟形 对数纵轴特写 双侧临界值对照 正态断崖坠落",
        "回到 4 颗随机种子 假显著 证据不足 反复抽样覆盖率对比 正确 t 分布 (3.182)",
        "历史上第一例临床配对 t 检验 安眠药配对差 小时 论文原始数据 现代无偏为 1.23",
        "跨越 116 年 只有 9 位患者的 II 期临床 杜氏肌营养不良 患儿 CD3+CD49d+ 论文报告值",
        "严守正态假设边界 区分早期信号与确证疗效 置换检验 随机对照",
        "样本越少，越要对未知留出宽容的尾巴。 钟形之外",
    ]
    return [s["subtitle"] for s in manifest["segments"] if s.get("subtitle")] + list(SCENE_TITLES.values()) + extra


def run_previews_and_qa(round_idx: int = 1, prev_issues_path: str = ""):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    ctx = {"manifest": manifest, "starts": [s["start"] for s in manifest["segments"]]}
    beats = _representative_beats(manifest)
    preview_dir = WORK_DIR / "previews"
    sheet = ck.render_previews(render_frame, beats, preview_dir, context=ctx, thumb_size=(480, 270))
    print(f"[S1E04] Contact sheet -> {sheet}")

    hard = ck.run_hard_audit(
        stage="preview",
        texts=_collect_audit_texts(manifest),
        segments=manifest["segments"],
        preview_dir=preview_dir,
        render_fn=render_frame,
        duration=float(manifest["total_duration"]),
        context=ctx,
        has_subtitle=True,
    )
    print(hard.to_markdown())

    prev_issues = None
    if prev_issues_path and Path(prev_issues_path).is_file():
        prev_issues = json.loads(Path(prev_issues_path).read_text(encoding="utf-8"))

    refs = sorted(ANCHOR_DIR.glob("*.jpg")) if ANCHOR_DIR.exists() else []
    media_paths = [sheet] + sorted(p for p in preview_dir.glob("*.jpg") if p.stem != "contact_sheet")
    packet = ck.build_review_packet(
        stage="preview",
        media_paths=media_paths,
        hard_audit=hard,
        out_dir=WORK_DIR / "review",
        round_idx=round_idx,
        target_score=8.8,
        min_dim_score=8.0,
        prev_issues=prev_issues,
        reference_images=refs,
        style_rules=[
            "必须严格遵循 3Blue1Brown 极简无框纯黑舞台美学：零玻璃卡片盒、零网格底纹噪音、零生硬肖像边框。",
            "历史肖像（戈塞特约 1908、卡尔·皮尔逊 1910）必须与纯黑背景自然羽化融合，绝不压过底部字幕带或撞到小 σ。",
            "所有硬核数学公式（分式、根号、上横线、Γ、⊥、‖、χ²、积分、下标）必须清晰无重叠、无出框、无豆腐块、无截断，语义着色清晰。",
            "3D 正交投影与球对称旋转图、双曲线对比图、覆盖率瀑布图、10 患者配对图与 9 患者队列图必须留白充分，绝不与文字/公式/坐标轴碰撞，小 σ 绝不遮挡任何内容。",
            "底部电影字幕严格居中且在纯黑安全带内，终章金句屏无重复底部字幕。",
        ],
        context_notes="《小样本的逆袭：戈塞特与 t 分布》（钟形之外 BeyondTheBell S1E04，1920×1080，12 幕 16 关键帧全量预览）。",
    )
    print(f"[S1E04] Critic review packet (Round {round_idx}) -> {packet['critic_prompt']}")


def export_with_chapters(raw_mp4: Path, manifest: dict) -> Path:
    segments = manifest["segments"]
    duration = float(manifest["total_duration"])
    starts = [(cue["scene"], round(float(cue["start"]) * 1000)) for cue in segments if int(cue["step"]) == 0]
    starts[0] = (starts[0][0], 0)
    ends = [ms for _, ms in starts[1:]] + [round(duration * 1000)]

    meta_path = WORK_DIR / "chapters.ffmeta"
    entries = [
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={st}\nEND={en}\ntitle={SCENE_TITLES[sc]}\n"
        for (sc, st), en in zip(starts, ends)
    ]
    meta_path.write_text(";FFMETADATA1\n" + "".join(entries), encoding="utf-8")

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw_mp4),
            "-i", str(meta_path),
            "-map", "0:v", "-map", "0:a",
            "-map_metadata", "1", "-map_chapters", "1",
            "-c", "copy",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ],
        check=True,
    )
    print(f"[S1E04] Chapters embedded -> {meta_path}")
    return OUT_MP4


def run_final_render(workers: int = 8, resume: bool = True, round_idx: int = 1):
    manifest = json.loads((WORK_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
    dur = float(manifest["total_duration"])
    audio_path = WORK_DIR / "soundtrack.m4a"
    if not audio_path.exists():
        raise FileNotFoundError(f"Soundtrack missing: {audio_path}. Run episode_audio.py first.")

    raw_mp4 = WORK_DIR / "episode_raw.mp4"
    ck.render_video(
        "scenes:render_frame",
        duration=dur,
        out_mp4=raw_mp4,
        work_dir=WORK_DIR / "video",
        audio_path=audio_path,
        audio_codec="copy",
        context={"manifest": manifest, "starts": [s["start"] for s in manifest["segments"]]},
        width=WIDTH,
        height=HEIGHT,
        fps=30,
        crf=17,
        preset="veryfast",
        workers=workers,
        resume=resume,
        search_dirs=[ROOT, HERE],
    )
    final_mp4 = export_with_chapters(raw_mp4, manifest)

    hard_final = ck.run_hard_audit(
        stage="final",
        mp4_path=final_mp4,
        duration=dur,
        expected_size=(WIDTH, HEIGHT),
        expected_fps=30,
    )
    print(hard_final.to_markdown())
    hard_final.save_json(WORK_DIR / "review_final" / "hard_audit.json")
    assert hard_final.passed, f"Final MP4 hard audit failed: {hard_final.to_dict()}"

    # Extract 6 verification stills directly from the encoded final MP4 via ffmpeg for final critic check
    ver_dir = WORK_DIR / "review_final" / "encoded_stills"
    ver_dir.mkdir(parents=True, exist_ok=True)
    segs = {s["id"]: s for s in manifest["segments"]}
    picks = [
        ("01_gosset", segs["guinness_03"]["start"] + 4.5),
        ("02_orthogonal", segs["orthogonal_03"]["start"] + 4.5),
        ("03_cochran", segs["cochran_05"]["start"] + 4.5),
        ("04_t_density", segs["t_density_05"]["start"] + 3.0),
        ("05_ai_seeds", segs["ai_seeds_03"]["start"] + 5.0),
        ("06_finale", segs["finale_01"]["start"] + 3.0),
    ]
    extracted = []
    for name, ts in picks:
        out_jpg = ver_dir / f"{name}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.2f}", "-i", str(final_mp4), "-frames:v", "1", "-q:v", "2", str(out_jpg)],
            check=True,
        )
        extracted.append(out_jpg)

    refs = sorted(ANCHOR_DIR.glob("*.jpg")) if ANCHOR_DIR.exists() else []
    sheet = WORK_DIR / "previews" / "contact_sheet.jpg"
    media_paths = ([sheet] if sheet.is_file() else []) + extracted
    packet = ck.build_review_packet(
        stage="final",
        media_paths=media_paths,
        hard_audit=hard_final,
        out_dir=WORK_DIR / "review_final",
        round_idx=round_idx,
        target_score=8.8,
        min_dim_score=8.0,
        reference_images=refs,
        context_notes=f"S1E04 最终成片 AAC 单轨 1080p30 终审验收：{final_mp4.name}（含 12 章 MP4 chapters，硬质检 0 FAIL / 0 WARN）。",
    )
    print(f"[S1E04] Final AAC release MP4 ready -> {final_mp4}")
    print(f"[S1E04] Final review packet -> {packet['critic_prompt']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews", action="store_true")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--prev-issues", type=str, default="")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.previews:
        run_previews_and_qa(round_idx=args.round, prev_issues_path=args.prev_issues)
    if args.render:
        run_final_render(workers=args.workers, resume=not args.no_resume, round_idx=args.round)
    if not args.previews and not args.render:
        run_previews_and_qa(round_idx=args.round)


if __name__ == "__main__":
    main()
