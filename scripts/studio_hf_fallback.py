#!/usr/bin/env python3
"""100% free Hugging Face ZeroGPU fallback for AI Studio when Kaggle is queued or fails.

Only publishes real AI-generated video (never fakes a still-image Ken Burns zoom).
If ZeroGPU quota is exhausted, exits non-zero and prints the 1-click free Google Colab link.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hf_ai_video  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLAB_URL = (
    "https://colab.research.google.com/github/daxeshpatel2434-max/"
    "moneyprinter-cloud/blob/main/colab/free_wan22_colab.ipynb"
)
PHOTO_MOTIONS = {
    "push_in": "the subject breathes and blinks naturally while the camera slowly pushes in",
    "walk": "the person walks forward toward the camera with natural steps, the camera moves back smoothly",
    "turn_smile": "the person turns their head toward the camera and smiles warmly, natural expressive movement",
    "wave": "the person raises one hand, waves at the camera and smiles",
    "breeze": "a strong breeze moves hair and clothes, leaves drift, the person blinks and shifts naturally",
    "orbit": "the camera circles smoothly around the subject, the subject moves naturally",
}
NEGATIVE = (
    "blurry, low quality, static, frozen frame, distorted face, deformed hands, "
    "extra fingers, watermark, text, subtitles, overexposed"
)
OUT_SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}


def _encode_final(src: Path, dst: Path, width: int, height: int) -> None:
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},unsharp=3:3:0.35:3:3:0.0,format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
            "-vf", vf, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(dst),
        ],
        check=True,
    )


def main() -> int:
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    part1 = out / "video_part1.mp4"
    if part1.is_file() and part1.stat().st_size > 10_000:
        print("::warning::Using Kaggle partial 5s Wan 2.2 14B backup (video_part1.mp4).", flush=True)
        shutil.copy2(part1, out / "video.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out / "video.mp4"), "-frames:v", "1", "-q:v", "3", str(out / "poster.jpg")],
            check=False,
        )
        (out / "engine_note.txt").write_text("Kaggle partial 5s backup (Part 1 finished before interruption).", encoding="utf-8")
        return 0

    aspect = os.environ.get("STUDIO_ASPECT", "9:16").strip() or "9:16"
    if aspect not in OUT_SIZES:
        aspect = "9:16"
    out_w, out_h = OUT_SIZES[aspect]
    gen_w, gen_h = hf_ai_video.resolve_dimensions(aspect)
    seed = int(os.environ.get("STUDIO_SEED", "42") or "42")
    photo_name = os.environ.get("STUDIO_PHOTO", "").strip()
    motion_key = os.environ.get("STUDIO_MOTION", "push_in").strip() or "push_in"
    user_prompt = os.environ.get("STUDIO_PROMPT", "").strip()
    prompt = PHOTO_MOTIONS.get(motion_key, user_prompt or PHOTO_MOTIONS["push_in"]) if photo_name else (
        user_prompt or "cinematic natural motion, photorealistic lighting"
    )
    duration = 5.0

    hf_token = hf_ai_video.read_hf_token()
    hf_ai_video.check_hf_token(hf_token)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            input_image: Path | None = None
            if photo_name:
                input_image = hf_ai_video.resolve_input_image(ROOT, photo_name)
                if input_image is None:
                    raise RuntimeError(f"Photo not found in assets/ugc/: {photo_name}")
            else:
                input_image = hf_ai_video.generate_keyframe_image(
                    prompt=prompt,
                    width=gen_w,
                    height=gen_h,
                    negative_prompt=NEGATIVE,
                    hf_token=hf_token,
                    seed=seed,
                    output_path=tmp_dir / "keyframe.png",
                )
            clip_src = hf_ai_video.generate_single_clip(
                prompt=prompt,
                width=gen_w,
                height=gen_h,
                duration=duration,
                negative_prompt=NEGATIVE,
                input_image=input_image,
                hf_token=hf_token,
                seed=seed,
            )
            _encode_final(clip_src, out / "video.mp4", out_w, out_h)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out / "video.mp4"), "-frames:v", "1", "-q:v", "3", str(out / "poster.jpg")],
                check=False,
            )
            (out / "engine_note.txt").write_text("Free Hugging Face ZeroGPU fallback (real AI clip).", encoding="utf-8")
            print("Free Hugging Face ZeroGPU fallback succeeded!", flush=True)
            return 0
    except Exception as exc:
        print(f"::error::Free HF ZeroGPU fallback failed: {exc}", flush=True)
        print(f"::warning::Kaggle queue/run failed and HF free quota is unavailable. Use 1-click free Google Colab instead: {COLAB_URL}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
