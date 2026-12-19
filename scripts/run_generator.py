#!/usr/bin/env python3
"""Headless wrapper around MoneyPrinterTurbo's cli.py.

Invokes `uv run python cli.py` inside the cloned MoneyPrinterTurbo directory
with Edge TTS narration, subtitles enabled (using a Devanagari-capable font
for Hindi), and random built-in background music. Auto-detects the configured
stock video provider (`pexels`, `pixabay`, or `coverr`) from `config.toml`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path

LANGUAGE_DEFAULTS = {
    "en": {
        "cli_language": "en-US",
        "voice_name": "en-AU-NatashaNeural-Female",
        "font_name": "BeVietnamPro-Bold.ttf",
    },
    "hi": {
        "cli_language": "hi-IN",
        "voice_name": "hi-IN-MadhurNeural",
        "font_name": "NotoSansDevanagari-Regular.ttf",
    },
}

ALLOWED_VIDEO_SOURCES = ("pexels", "pixabay", "coverr")


def resolve_font(mpt_dir: Path, language: str) -> str:
    """Pick the best bundled subtitle font for the chosen language."""
    fonts_dir = mpt_dir / "resource" / "fonts"
    preferred = LANGUAGE_DEFAULTS.get(language, LANGUAGE_DEFAULTS["en"])["font_name"]
    if (fonts_dir / preferred).is_file():
        return preferred
    fallback = "NotoSansDevanagari-Regular.ttf" if language == "hi" else "STHeitiMedium.ttc"
    if (fonts_dir / fallback).is_file():
        return fallback
    return ""


def detect_video_source(mpt_dir: Path, explicit_source: str = "") -> str:
    """Read video_source from config.toml unless explicitly overridden."""
    source = explicit_source.strip().lower()
    if source:
        if source not in ALLOWED_VIDEO_SOURCES:
            raise ValueError(f"Unsupported video source: {source}")
        return source

    config_path = mpt_dir / "config.toml"
    if config_path.is_file():
        data = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
        configured = str(data.get("app", {}).get("video_source", "")).strip().lower()
        if configured in ALLOWED_VIDEO_SOURCES:
            return configured

    return "pexels"


def build_cli_command(
    *,
    mpt_dir: Path,
    task_id: str,
    video_topic: str,
    video_language: str,
    voice_name: str,
    video_aspect: str,
    video_source: str = "",
) -> list[str]:
    """Build the `uv run python cli.py ...` command list."""
    lang_cfg = LANGUAGE_DEFAULTS.get(video_language, LANGUAGE_DEFAULTS["en"])
    resolved_voice = voice_name.strip() or lang_cfg["voice_name"]
    cli_language = lang_cfg["cli_language"]
    font_name = resolve_font(mpt_dir, video_language)
    resolved_source = detect_video_source(mpt_dir, video_source)

    cmd = [
        "uv",
        "run",
        "--frozen",
        "python",
        "cli.py",
        "--task-id",
        task_id,
        "--video-subject",
        video_topic,
        "--video-language",
        cli_language,
        "--video-source",
        resolved_source,
        "--video-aspect",
        video_aspect,
        "--voice-name",
        resolved_voice,
        "--voice-volume",
        "1.0",
        "--voice-rate",
        "1.0",
        "--bgm-type",
        "random",
        "--bgm-volume",
        "0.2",
        "--subtitle-enabled",
        "--subtitle-position",
        "bottom",
        "--n-threads",
        str(os.cpu_count() or 2),
        "--stop-at",
        "video",
    ]
    if font_name:
        cmd.extend(["--font-name", font_name])
    return cmd


def find_final_video(mpt_dir: Path, task_id: str) -> Path:
    """Locate `final-1.mp4` inside `storage/tasks/<task_id>/`."""
    expected = mpt_dir / "storage" / "tasks" / task_id / "final-1.mp4"
    if expected.is_file():
        return expected

    candidates = sorted(
        (mpt_dir / "storage" / "tasks").glob("**/final-*.mp4"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No final-*.mp4 found under {mpt_dir / 'storage' / 'tasks'} (expected {expected})"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MoneyPrinterTurbo headlessly to generate a Reel/Short."
    )
    parser.add_argument("--mpt-dir", type=Path, required=True)
    parser.add_argument("--video-topic", required=True)
    parser.add_argument("--video-language", choices=["en", "hi"], default="en")
    parser.add_argument("--voice-name", default="")
    parser.add_argument("--video-aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--video-source", default="")
    parser.add_argument("--output-file", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved CLI command without running it.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpt_dir = args.mpt_dir.resolve()
    task_id = str(uuid.uuid4())

    topic = args.video_topic.strip()
    if not topic:
        print("Error: --video-topic cannot be empty.", file=sys.stderr)
        return 1

    cmd = build_cli_command(
        mpt_dir=mpt_dir,
        task_id=task_id,
        video_topic=topic,
        video_language=args.video_language,
        voice_name=args.voice_name,
        video_aspect=args.video_aspect,
        video_source=args.video_source,
    )

    print(f"Task ID: {task_id}")
    print("Command:", json.dumps(cmd, ensure_ascii=False))
    if args.dry_run:
        return 0

    if not (mpt_dir / "cli.py").is_file():
        print(f"Error: cli.py not found in {mpt_dir}", file=sys.stderr)
        return 1

    if not (mpt_dir / "config.toml").is_file():
        print(f"Error: config.toml not found in {mpt_dir}", file=sys.stderr)
        return 1

    result = subprocess.run(cmd, cwd=mpt_dir, check=False)
    if result.returncode != 0:
        print(
            f"Error: MoneyPrinterTurbo CLI exited with code {result.returncode}",
            file=sys.stderr,
        )
        return result.returncode

    final_video = find_final_video(mpt_dir, task_id)
    size_mb = final_video.stat().st_size / (1024 * 1024)
    print(f"Generated video: {final_video} ({size_mb:.2f} MB)")

    if args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(final_video, args.output_file)
        print(f"Copied final video to: {args.output_file}")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"task_id={task_id}\n")
            fh.write(f"video_path={final_video}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
