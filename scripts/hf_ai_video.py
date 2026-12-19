#!/usr/bin/env python3
"""Generate real moving AI video clips using free Hugging Face ZeroGPU Spaces.

Primary Space:  Lightricks/ltx-video-distilled  (/text_to_video, /image_to_video)
Fallback Space: multimodalart/wan2-1-fast       (/generate_video)

Reads optional HF_TOKEN from environment for higher ZeroGPU quota and fewer
rate limits (free Hugging Face account, no credit card required).
"""

from __future__ import annotations

import argparse
import inspect
import os
import shutil
import sys
from pathlib import Path
from typing import Any

DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, "
    "low resolution, watermark, text, logo"
)

ASPECT_DIMENSIONS = {
    "9:16": (512, 704),
    "16:9": (704, 512),
    "1:1": (512, 512),
}


def resolve_dimensions(aspect: str) -> tuple[int, int]:
    """Return (width, height) dimensions supported by LTX-Video / Wan ZeroGPU Spaces."""
    return ASPECT_DIMENSIONS.get(aspect, ASPECT_DIMENSIONS["9:16"])


def clamp_duration(value: Any, default: float = 4.0) -> float:
    """Keep duration within safe free ZeroGPU limits (2-5 seconds)."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return default
    return max(2.0, min(5.0, seconds))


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


def run_ltx_video(
    *,
    prompt: str,
    width: int,
    height: int,
    duration: float,
    negative_prompt: str,
    input_image: Path | None,
    hf_token: str | None,
) -> str:
    from gradio_client import handle_file

    client = _make_client("Lightricks/ltx-video-distilled", hf_token)
    if input_image is not None:
        print(f"Calling Lightricks/ltx-video-distilled /image_to_video ({width}x{height}, {duration:.1f}s)...")
        result = client.predict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_filepath=handle_file(str(input_image)),
            input_video_filepath="",
            height_ui=height,
            width_ui=width,
            mode="image-to-video",
            duration_ui=duration,
            ui_frames_to_use=9,
            seed_ui=42,
            randomize_seed=True,
            ui_guidance_scale=1,
            improve_texture_flag=True,
            api_name="/image_to_video",
        )
    else:
        print(f"Calling Lightricks/ltx-video-distilled /text_to_video ({width}x{height}, {duration:.1f}s)...")
        result = client.predict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            input_image_filepath="",
            input_video_filepath="",
            height_ui=height,
            width_ui=width,
            mode="text-to-video",
            duration_ui=duration,
            ui_frames_to_use=9,
            seed_ui=42,
            randomize_seed=True,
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
) -> str:
    from gradio_client import handle_file

    client = _make_client("multimodalart/wan2-1-fast", hf_token)
    image_arg = handle_file(str(input_image)) if input_image is not None else None
    print(f"Calling multimodalart/wan2-1-fast /generate_video ({width}x{height}, {duration:.1f}s)...")
    result = client.predict(
        input_image=image_arg,
        prompt=prompt,
        height=height,
        width=width,
        negative_prompt=negative_prompt,
        duration_seconds=duration,
        guidance_scale=1.0,
        steps=4,
        seed=42,
        randomize_seed=True,
        api_name="/generate_video",
    )
    return extract_video_path(result)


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate direct moving AI video via Hugging Face ZeroGPU Spaces."
    )
    parser.add_argument("--prompt", required=True, help="Exact scene prompt")
    parser.add_argument("--aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--duration", default="4", help="Clip duration in seconds (2-5)")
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
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    input_image = resolve_input_image(args.repo_root.resolve(), args.input_image)

    errors: list[str] = []
    video_src: str | None = None

    for label, runner in (
        ("Lightricks/ltx-video-distilled", run_ltx_video),
        ("multimodalart/wan2-1-fast", run_wan_fallback),
    ):
        try:
            video_src = runner(
                prompt=prompt,
                width=width,
                height=height,
                duration=duration,
                negative_prompt=args.negative_prompt,
                input_image=input_image,
                hf_token=hf_token,
            )
            break
        except Exception as exc:
            msg = f"{label} failed: {exc}"
            print(f"Warning: {msg}", file=sys.stderr)
            errors.append(msg)

    if not video_src or not Path(video_src).is_file():
        print("Error: All Hugging Face ZeroGPU video Spaces failed:", file=sys.stderr)
        for line in errors:
            print(f"  - {line}", file=sys.stderr)
        return 1

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video_src, args.output_file)
    size_mb = args.output_file.stat().st_size / (1024 * 1024)
    print(f"Saved AI video to {args.output_file} ({size_mb:.2f} MB)")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"video_path={args.output_file.resolve()}\n")
            fh.write(f"video_size_mb={size_mb:.2f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
