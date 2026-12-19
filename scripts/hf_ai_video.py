#!/usr/bin/env python3
"""Generate real moving AI video clips using free Hugging Face ZeroGPU Spaces.

Supports:
- Single clip (2-5s) OR multi-clip generation (1-5 clips) merged via FFmpeg
  into one smooth MP4 (e.g., 4 x 5s = 20s AI Reel!).
- Separate scenes using `---` on its own line (optional); otherwise generates
  multiple varied clips from the same prompt with different random seeds.
- Image-to-Video priority:
    1. zerogpu-aoti/wan2-2-fp8da-aoti-faster  (best face/UGC quality)
    2. multimodalart/wan2-1-fast
    3. Lightricks/ltx-video-distilled
- Text-to-Video priority:
    1. multimodalart/wan2-1-fast
    2. Lightricks/ltx-video-distilled

Reads optional HF_TOKEN from environment for higher ZeroGPU quota and fewer
rate limits (free Hugging Face account, no credit card required).
"""

from __future__ import annotations

import argparse
import inspect
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, jittery, distorted face, deformed hands, "
    "inconsistent motion, static picture, watermark, text, logo, subtitles"
)

ASPECT_DIMENSIONS = {
    "9:16": (576, 1024),
    "16:9": (1024, 576),
    "1:1": (768, 768),
}

LTX_DIMENSIONS = {
    "9:16": (512, 704),
    "16:9": (704, 512),
    "1:1": (512, 512),
}


def resolve_dimensions(aspect: str) -> tuple[int, int]:
    """Return (width, height) dimensions for Wan / general video Spaces."""
    return ASPECT_DIMENSIONS.get(aspect, ASPECT_DIMENSIONS["9:16"])


def resolve_ltx_dimensions(aspect: str) -> tuple[int, int]:
    """Return (width, height) dimensions optimized for LTX-Video distilled."""
    return LTX_DIMENSIONS.get(aspect, LTX_DIMENSIONS["9:16"])


def clamp_duration(value: Any, default: float = 5.0) -> float:
    """Keep duration per clip within safe free ZeroGPU limits (2-5 seconds)."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return default
    return max(2.0, min(5.0, seconds))


def clamp_num_clips(value: Any, default: int = 1) -> int:
    """Keep clip count within safe ZeroGPU quota limits (1-5 clips)."""
    try:
        count = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(5, count))


def split_scene_prompts(prompt: str, num_clips: int) -> list[str]:
    """Split a prompt on `---` into per-clip prompts, repeating if fewer than num_clips."""
    parts = [p.strip() for p in prompt.split("\n---\n") if p.strip()]
    if len(parts) == 1 and "---" in prompt:
        parts = [p.strip() for p in prompt.split("---") if p.strip()]
    if not parts:
        return [prompt.strip()] * num_clips
    return [parts[i % len(parts)] for i in range(num_clips)]


def extract_video_path(result: Any) -> str:
    """Extract the local MP4 file path returned by Gradio video endpoints."""
    if isinstance(result, str) and result.strip():
        return result.strip()
    if isinstance(result, dict):
        for key in ("video", "path", "name"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, dict):
                nested = extract_video_path(val)
                if nested:
                    return nested
    if isinstance(result, (list, tuple)):
        for item in result:
            try:
                found = extract_video_path(item)
            except ValueError:
                continue
            if found:
                return found
    raise ValueError(f"Could not extract video path from Gradio response: {result!r}")


def _make_client(space_id: str, hf_token: str | None):
    from gradio_client import Client

    kwargs: dict[str, Any] = {}
    if hf_token:
        params = inspect.signature(Client.__init__).parameters
        if "token" in params:
            kwargs["token"] = hf_token
        elif "hf_token" in params:
            kwargs["hf_token"] = hf_token
    return Client(space_id, **kwargs)


def run_wan22_i2v(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    if input_image is None:
        raise ValueError("Wan 2.2 Space requires an input image.")
    from gradio_client import handle_file

    client = _make_client("zerogpu-aoti/wan2-2-fp8da-aoti-faster", hf_token)
    print(f"Calling zerogpu-aoti/wan2-2-fp8da-aoti-faster /generate_video ({duration:.1f}s, steps=6, seed={seed})...")
    result = client.predict(
        input_image=handle_file(str(input_image)),
        prompt=prompt,
        steps=6,
        negative_prompt=negative_prompt,
        duration_seconds=duration,
        guidance_scale=1,
        guidance_scale_2=1,
        seed=seed,
        randomize_seed=False,
        api_name="/generate_video",
    )
    return extract_video_path(result)


def run_ltx_video(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    from gradio_client import handle_file

    if width < height:
        ltx_w, ltx_h = LTX_DIMENSIONS["9:16"]
    elif width > height:
        ltx_w, ltx_h = LTX_DIMENSIONS["16:9"]
    else:
        ltx_w, ltx_h = LTX_DIMENSIONS["1:1"]

    client = _make_client("Lightricks/ltx-video-distilled", hf_token)
    if input_image is not None:
        print(f"Calling Lightricks/ltx-video-distilled /image_to_video ({ltx_w}x{ltx_h}, {duration:.1f}s, seed={seed})...")
        result = client.predict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_filepath=handle_file(str(input_image)),
            input_video_filepath="",
            height_ui=ltx_h,
            width_ui=ltx_w,
            mode="image-to-video",
            duration_ui=duration,
            ui_frames_to_use=9,
            seed_ui=seed,
            randomize_seed=False,
            ui_guidance_scale=1,
            improve_texture_flag=True,
            api_name="/image_to_video",
        )
    else:
        print(f"Calling Lightricks/ltx-video-distilled /text_to_video ({ltx_w}x{ltx_h}, {duration:.1f}s, seed={seed})...")
        result = client.predict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_filepath="",
            input_video_filepath="",
            height_ui=ltx_h,
            width_ui=ltx_w,
            mode="text-to-video",
            duration_ui=duration,
            ui_frames_to_use=9,
            seed_ui=seed,
            randomize_seed=False,
            ui_guidance_scale=1,
            improve_texture_flag=True,
            api_name="/text_to_video",
        )
    return extract_video_path(result)


def run_wan_fallback(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> str:
    from gradio_client import handle_file

    client = _make_client("multimodalart/wan2-1-fast", hf_token)
    image_arg = handle_file(str(input_image)) if input_image is not None else None
    print(f"Calling multimodalart/wan2-1-fast /generate_video ({width}x{height}, {duration:.1f}s, steps=6, seed={seed})...")
    result = client.predict(
        input_image=image_arg,
        prompt=prompt,
        height=height,
        width=width,
        negative_prompt=negative_prompt,
        duration_seconds=duration,
        guidance_scale=1.0,
        steps=6,
        seed=seed,
        randomize_seed=False,
        api_name="/generate_video",
    )
    return extract_video_path(result)


def select_provider_chain(has_input_image: bool) -> list[tuple[str, Any]]:
    """Prefer Wan 2.2 for Image-to-Video (much higher face/UGC quality)."""
    if has_input_image:
        return [
            ("zerogpu-aoti/wan2-2-fp8da-aoti-faster", run_wan22_i2v),
            ("multimodalart/wan2-1-fast", run_wan_fallback),
            ("Lightricks/ltx-video-distilled", run_ltx_video),
        ]
    return [
        ("multimodalart/wan2-1-fast", run_wan_fallback),
        ("Lightricks/ltx-video-distilled", run_ltx_video),
    ]


def resolve_input_image(repo_root: Path, filename: str) -> Path | None:
    clean = Path(filename.strip()).name if filename and filename.strip() else ""
    if not clean:
        return None
    ugc_dir = (repo_root / "assets" / "ugc").resolve()
    candidate = (ugc_dir / clean).resolve()
    if candidate.parent != ugc_dir:
        raise ValueError(f"Unsafe image path rejected: {filename}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Input UGC image not found: {candidate}")
    return candidate


def merge_clips_ffmpeg(clip_paths: list[Path], output_file: Path, width: int, height: int) -> None:
    """Normalize and concatenate multiple MP4 clips cleanly using FFmpeg."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if len(clip_paths) == 1:
        shutil.copy2(clip_paths[0], output_file)
        return

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to merge multiple clips, but was not found on PATH.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        norm_paths: list[Path] = []
        for idx, clip in enumerate(clip_paths, start=1):
            norm = tmp / f"norm_{idx}.mp4"
            vf = (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},fps=24,format=yuv420p"
            )
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(clip),
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(norm),
            ]
            subprocess.run(cmd, check=True)
            norm_paths.append(norm)

        concat_file = tmp / "concat.txt"
        concat_file.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in norm_paths) + "\n",
            encoding="utf-8",
        )
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_file),
        ]
        subprocess.run(cmd, check=True)


def generate_single_clip(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
    seed: int,
) -> Path:
    errors: list[str] = []
    for label, runner in select_provider_chain(input_image is not None):
        try:
            video_src = runner(
                prompt=prompt,
                width=width,
                height=height,
                duration=duration,
                negative_prompt=negative_prompt,
                input_image=input_image,
                hf_token=hf_token,
                seed=seed,
            )
            if video_src and Path(video_src).is_file():
                return Path(video_src)
            errors.append(f"{label} returned missing file: {video_src!r}")
        except Exception as exc:
            msg = f"{label} failed: {exc}"
            print(f"Warning: {msg}", file=sys.stderr)
            errors.append(msg)

    raise RuntimeError(
        "All Hugging Face ZeroGPU video Spaces failed:\n" + "\n".join(f"  - {e}" for e in errors)
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 1-5 direct moving AI video clips via Hugging Face ZeroGPU and merge them."
    )
    parser.add_argument("--prompt", required=True, help="Exact scene prompt (use --- to separate scenes)")
    parser.add_argument("--aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--duration", default="5", help="Duration per clip in seconds (2-5)")
    parser.add_argument("--num-clips", default="1", help="Number of clips to generate and merge (1-5)")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--input-image", default="", help="Optional filename inside assets/ugc/")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-file", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prompt = args.prompt.strip()
    if not prompt:
        print("Error: --prompt cannot be empty.", file=sys.stderr)
        return 1

    width, height = resolve_dimensions(args.aspect)
    duration = clamp_duration(args.duration)
    num_clips = clamp_num_clips(args.num_clips)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    input_image = resolve_input_image(args.repo_root.resolve(), args.input_image)
    scene_prompts = split_scene_prompts(prompt, num_clips)

    print(f"Generating {num_clips} clip(s) x {duration:.1f}s ({width}x{height})...")
    with tempfile.TemporaryDirectory() as tmpdir:
        saved_clips: list[Path] = []
        base_seed = random.randint(1, 999999)
        for idx, scene_prompt in enumerate(scene_prompts, start=1):
            seed = base_seed + idx * 17
            print(f"\n--- Clip {idx}/{num_clips} (seed={seed}) ---")
            print(f"Prompt: {scene_prompt[:140]}")
            try:
                src = generate_single_clip(
                    prompt=scene_prompt,
                    width=width,
                    height=height,
                    duration=duration,
                    negative_prompt=args.negative_prompt,
                    input_image=input_image,
                    hf_token=hf_token,
                    seed=seed,
                )
            except Exception as exc:
                if saved_clips:
                    print(
                        f"Warning: Clip {idx} failed ({exc}); merging {len(saved_clips)} completed clip(s) instead.",
                        file=sys.stderr,
                    )
                    break
                print(f"Error: {exc}", file=sys.stderr)
                return 1

            local_clip = Path(tmpdir) / f"clip_{idx}.mp4"
            shutil.copy2(src, local_clip)
            saved_clips.append(local_clip)
            print(f"Saved clip {idx}: {local_clip.stat().st_size / (1024 * 1024):.2f} MB")

        merge_clips_ffmpeg(saved_clips, args.output_file, width, height)

    size_mb = args.output_file.stat().st_size / (1024 * 1024)
    print(f"\nMerged final AI video: {args.output_file} ({len(saved_clips)} clip(s), {size_mb:.2f} MB)")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"video_path={args.output_file.resolve()}\n")
            fh.write(f"video_size_mb={size_mb:.2f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
