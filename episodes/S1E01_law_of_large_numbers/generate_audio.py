"""
Generate broadcast-mastered documentary voiceover (`audio_manifest.json`) and
acoustic felt-piano + velvet-string soundtrack (`soundtrack.m4a`) with sidechain ducking.
Run via:
  uv run --with edge-tts python episodes/S1E01_law_of_large_numbers/generate_audio.py
  python episodes/S1E01_law_of_large_numbers/generate_audio.py --mix-only
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (episodes/<ep>/file.py)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cinekit as ck
from script_data import SEGMENTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix-only", action="store_true", help="Reuse existing audio_manifest.json and only mix BGM")
    args = parser.parse_args()

    work_dir = Path(__file__).resolve().parent / "work"
    manifest_path = work_dir / "audio_manifest.json"

    if args.mix_only and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[lln-audio] Reusing manifest ({manifest['total_duration']:.2f}s)")
    else:
        print(f"[lln-audio] Synthesizing {len(SEGMENTS)} documentary narration beats into {work_dir}...")
        manifest = ck.generate_voiceover(
            SEGMENTS,
            work_dir=work_dir,
            voice="zh-CN-YunyangNeural",
            rate="-3%",
            opening_silence=0.75,
            default_pause=0.45,
        )
        print(f"[lln-audio] Narration done! Total duration = {manifest['total_duration']:.2f}s")

    soundtrack_path = work_dir / "soundtrack.m4a"
    print(f"[lln-audio] Mixing contemplative -> uplifting acoustic soundtrack -> {soundtrack_path}...")
    ck.mix_soundtrack(
        manifest,
        soundtrack_path,
        mood="contemplative",
        uplift_ratio=0.66,
    )
    print(f"[lln-audio] Soundtrack ready -> {soundtrack_path}")


if __name__ == "__main__":
    main()
