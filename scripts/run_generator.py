#!/usr/bin/env python3
"""Headless wrapper around MoneyPrinterTurbo's cli.py.

Supports:
- Pro Reels styling presets (`viral_pop`, `pill_box`, `clean_sentence`)
- CC/Subtitles toggle (`--subtitle-enabled` / `--no-subtitle-enabled`)
- Smooth transitions, fast-paced clip duration, match-materials-to-script
- Background music toggle + volume control
- Custom script & script style prompt
- Free UGC local clips from `assets/ugc/` (`--video-source local`)
- Optional fast `stop_at=script` preview mode
- JSON `extra_options` from the GitHub Pages Cloud Reels Studio
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from pathlib import Path
from typing import Any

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

ALLOWED_VIDEO_SOURCES = ("pexels", "pixabay", "coverr", "local")
ALLOWED_TRANSITIONS = (
    "none",
    "shuffle",
    "fade-in",
    "fade-out",
    "slide-in",
    "slide-out",
    "zoom-in",
    "zoom-out",
)
ALLOWED_POSITIONS = ("top", "center", "bottom", "two_thirds_bottom", "custom")
ALLOWED_STOP_AT = ("script", "terms", "audio", "subtitle", "materials", "video")
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

SUBTITLE_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "viral_pop": {
        "subtitle_display_mode": "word_by_word",
        "subtitle_animation": "pop_spring",
        "subtitle_position": "two_thirds_bottom",
        "font_size": 72,
        "text_fore_color": "#FFFFFF",
        "stroke_color": "#000000",
        "stroke_width": 2.5,
        "subtitle_background_enabled": False,
        "subtitle_background_color": "#000000",
        "rounded_subtitle_background": False,
    },
    "pill_box": {
        "subtitle_display_mode": "sentence",
        "subtitle_animation": "none",
        "subtitle_position": "two_thirds_bottom",
        "font_size": 58,
        "text_fore_color": "#FFFFFF",
        "stroke_color": "#000000",
        "stroke_width": 1.0,
        "subtitle_background_enabled": True,
        "subtitle_background_color": "#000000",
        "rounded_subtitle_background": True,
    },
    "clean_sentence": {
        "subtitle_display_mode": "sentence",
        "subtitle_animation": "none",
        "subtitle_position": "bottom",
        "font_size": 56,
        "text_fore_color": "#FFFFFF",
        "stroke_color": "#000000",
        "stroke_width": 1.8,
        "subtitle_background_enabled": False,
        "subtitle_background_color": "#000000",
        "rounded_subtitle_background": False,
    },
}


def parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def normalize_transition(value: str) -> str:
    """Normalize transition names like 'FadeIn' or 'fade-in' to CLI values."""
    text = (value or "").strip()
    if not text:
        return "fade-in"
    aliases = {
        "none": "none",
        "shuffle": "shuffle",
        "fadein": "fade-in",
        "fade-in": "fade-in",
        "fadeout": "fade-out",
        "fade-out": "fade-out",
        "slidein": "slide-in",
        "slide-in": "slide-in",
        "slideout": "slide-out",
        "slide-out": "slide-out",
        "zoomin": "zoom-in",
        "zoom-in": "zoom-in",
        "zoomout": "zoom-out",
        "zoom-out": "zoom-out",
    }
    key = text.lower()
    if key in aliases:
        return aliases[key]
    raise ValueError(
        f"Unsupported transition '{value}'. Allowed: {', '.join(ALLOWED_TRANSITIONS)}"
    )


def clamp_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def sanitize_hex_color(value: Any, default: str) -> str:
    text = str(value or "").strip()
    return text if HEX_COLOR_RE.match(text) else default


def parse_extra_options(raw_json: str) -> dict[str, Any]:
    text = (raw_json or "").strip()
    if not text:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("extra_options must be a JSON object.")
    return data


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


def resolve_voice_name(language: str, voice_name: str) -> str:
    """Use a voice matching the script language, falling back to its default."""
    default_voice = LANGUAGE_DEFAULTS.get(language, LANGUAGE_DEFAULTS["en"])["voice_name"]
    requested_voice = voice_name.strip()
    if not requested_voice or requested_voice.split("-", 1)[0].lower() != language.lower():
        return default_voice
    return requested_voice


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


def resolve_ugc_materials(repo_root: Path, requested_files: list[str] | None) -> list[str]:
    """Resolve safe UGC media files strictly inside `<repo_root>/assets/ugc/`."""
    ugc_dir = (repo_root / "assets" / "ugc").resolve()
    if not ugc_dir.is_dir():
        raise FileNotFoundError(
            "UGC mode enabled, but assets/ugc/ folder does not exist in the repository."
        )

    allowed_exts = {".mp4", ".mov", ".m4v", ".webm", ".jpg", ".jpeg", ".png", ".webp"}
    resolved: list[str] = []

    if requested_files:
        for name in requested_files:
            clean = Path(str(name).strip()).name
            if not clean:
                continue
            candidate = (ugc_dir / clean).resolve()
            if candidate.parent != ugc_dir:
                raise ValueError(f"Unsafe UGC path rejected: {name}")
            if candidate.is_file() and candidate.suffix.lower() in allowed_exts:
                resolved.append(str(candidate))
    else:
        for candidate in sorted(ugc_dir.iterdir()):
            if candidate.is_file() and candidate.suffix.lower() in allowed_exts:
                resolved.append(str(candidate.resolve()))

    if not resolved:
        raise FileNotFoundError(
            "No UGC video/image files found in assets/ugc/. Upload .mp4 clips there first."
        )
    return resolved


def build_cli_command(
    *,
    mpt_dir: Path,
    task_id: str,
    video_topic: str,
    video_language: str = "en",
    voice_name: str = "",
    video_aspect: str = "9:16",
    video_source: str = "",
    subtitle_enabled: bool = True,
    subtitle_style: str = "viral_pop",
    video_transition: str = "fade-in",
    voice_rate: float = 1.05,
    bgm_enabled: bool = True,
    extra_options: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> list[str]:
    """Build the `uv run --frozen python cli.py ...` command list."""
    opts = extra_options or {}
    lang_cfg = LANGUAGE_DEFAULTS.get(video_language, LANGUAGE_DEFAULTS["en"])
    resolved_voice = resolve_voice_name(video_language, voice_name)
    cli_language = lang_cfg["cli_language"]
    font_name = resolve_font(mpt_dir, video_language)

    stop_at = str(opts.get("stop_at", "video")).strip().lower()
    if stop_at not in ALLOWED_STOP_AT:
        stop_at = "video"

    # Never combine --stop-at subtitle with --no-subtitle-enabled (CLI rejects it).
    if stop_at == "subtitle":
        subtitle_enabled = True

    use_ugc = parse_bool(opts.get("use_ugc"), default=False)
    if use_ugc:
        root = (repo_root or Path.cwd()).resolve()
        requested = opts.get("ugc_files")
        ugc_list = requested if isinstance(requested, list) else None
        ugc_materials = resolve_ugc_materials(root, ugc_list)
        resolved_source = "local"
    else:
        ugc_materials = []
        resolved_source = detect_video_source(mpt_dir, video_source)

    custom_script = str(opts.get("video_script", "") or "").strip()
    script_prompt = str(opts.get("video_script_prompt", "") or "").strip()
    video_terms = str(opts.get("video_terms", "") or "").strip()
    image_motion = str(opts.get("image_motion", "zoom") or "zoom").strip().lower()
    if image_motion not in {"zoom", "static"}:
        image_motion = "zoom"
    concat_mode = str(opts.get("video_concat_mode", "sequential" if use_ugc else "random") or "").strip().lower()
    if concat_mode not in {"sequential", "random"}:
        concat_mode = "sequential" if use_ugc else "random"
    clip_duration = clamp_int(opts.get("video_clip_duration"), 3, 1, 10)
    resolved_voice_rate = clamp_float(opts.get("voice_rate", voice_rate), 1.05, 0.5, 2.0)
    bgm_volume = clamp_float(opts.get("bgm_volume"), 0.18, 0.0, 1.0)
    match_materials = parse_bool(opts.get("match_materials_to_script"), default=True)
    transition = normalize_transition(str(opts.get("video_transition", video_transition)))

    cmd = [
        "uv",
        "run",
        "--frozen",
        "python",
        "cli.py",
        "--task-id",
        task_id,
        "--video-language",
        cli_language,
        "--video-source",
        resolved_source,
        "--video-aspect",
        video_aspect,
        "--video-concat-mode",
        concat_mode,
        "--image-motion",
        image_motion,
        "--video-clip-duration",
        str(clip_duration),
        "--video-transition-mode",
        transition,
        "--voice-name",
        resolved_voice,
        "--voice-volume",
        "1.0",
        "--voice-rate",
        f"{resolved_voice_rate:.2f}",
        "--n-threads",
        str(os.cpu_count() or 2),
        "--stop-at",
        stop_at,
    ]

    if custom_script:
        cmd.extend(["--video-script", custom_script])
    else:
        cmd.extend(["--video-subject", video_topic])

    if script_prompt and not custom_script:
        cmd.extend(["--video-script-prompt", script_prompt])

    if video_terms and resolved_source != "local":
        cmd.extend(["--video-terms", video_terms])

    if ugc_materials:
        cmd.extend(["--video-materials", ",".join(ugc_materials)])
    elif match_materials and resolved_source != "local":
        cmd.append("--match-materials-to-script")

    if bgm_enabled:
        cmd.extend(["--bgm-type", "random", "--bgm-volume", f"{bgm_volume:.2f}"])
    else:
        cmd.extend(["--bgm-type", "none"])

    if subtitle_enabled:
        preset_name = str(opts.get("subtitle_style", subtitle_style) or "viral_pop").strip()
        preset = SUBTITLE_STYLE_PRESETS.get(preset_name, SUBTITLE_STYLE_PRESETS["viral_pop"])

        display_mode = str(opts.get("subtitle_display_mode", preset["subtitle_display_mode"]))
        if display_mode not in {"sentence", "word_by_word"}:
            display_mode = preset["subtitle_display_mode"]

        animation = str(opts.get("subtitle_animation", preset["subtitle_animation"]))
        if animation not in {"none", "pop_spring"}:
            animation = preset["subtitle_animation"]

        position = str(opts.get("subtitle_position", preset["subtitle_position"]))
        if position not in ALLOWED_POSITIONS:
            position = preset["subtitle_position"]

        font_size = clamp_int(opts.get("font_size"), preset["font_size"], 24, 140)
        text_color = sanitize_hex_color(opts.get("text_fore_color"), preset["text_fore_color"])
        stroke_color = sanitize_hex_color(opts.get("stroke_color"), preset["stroke_color"])
        stroke_width = clamp_float(opts.get("stroke_width"), preset["stroke_width"], 0.0, 8.0)
        bg_enabled = parse_bool(
            opts.get("subtitle_background_enabled"), preset["subtitle_background_enabled"]
        )
        bg_color = sanitize_hex_color(
            opts.get("subtitle_background_color"), preset["subtitle_background_color"]
        )
        rounded_bg = parse_bool(
            opts.get("rounded_subtitle_background"), preset["rounded_subtitle_background"]
        )

        cmd.extend(
            [
                "--subtitle-enabled",
                "--subtitle-display-mode",
                display_mode,
                "--subtitle-animation",
                animation,
                "--subtitle-position",
                position,
                "--font-size",
                str(font_size),
                "--text-fore-color",
                text_color,
                "--stroke-color",
                stroke_color,
                "--stroke-width",
                f"{stroke_width:.1f}",
            ]
        )
        if font_name:
            cmd.extend(["--font-name", font_name])
        if bg_enabled:
            cmd.extend(
                [
                    "--subtitle-background-enabled",
                    "--subtitle-background-color",
                    bg_color,
                ]
            )
            if rounded_bg:
                cmd.append("--rounded-subtitle-background")
        else:
            cmd.append("--no-subtitle-background-enabled")
    else:
        cmd.append("--no-subtitle-enabled")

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
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--video-topic", default="")
    parser.add_argument("--video-language", choices=["en", "hi"], default="en")
    parser.add_argument("--voice-name", default="")
    parser.add_argument("--video-aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--video-source", default="")
    parser.add_argument("--subtitle-enabled", default="true")
    parser.add_argument(
        "--subtitle-style",
        choices=list(SUBTITLE_STYLE_PRESETS.keys()),
        default="viral_pop",
    )
    parser.add_argument("--video-transition", default="fade-in")
    parser.add_argument("--voice-rate", default="1.05")
    parser.add_argument("--bgm-enabled", default="true")
    parser.add_argument("--extra-options", default="")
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
    repo_root = args.repo_root.resolve()
    task_id = str(uuid.uuid4())

    try:
        extra_opts = parse_extra_options(args.extra_options)
    except ValueError as exc:
        print(f"Error parsing --extra-options: {exc}", file=sys.stderr)
        return 1

    topic = args.video_topic.strip()
    custom_script = str(extra_opts.get("video_script", "") or "").strip()
    if not topic and not custom_script:
        print("Error: --video-topic or extra_options.video_script is required.", file=sys.stderr)
        return 1

    stop_at = str(extra_opts.get("stop_at", "video")).strip().lower()
    if stop_at not in ALLOWED_STOP_AT:
        stop_at = "video"

    resolved_voice = resolve_voice_name(args.video_language, args.voice_name)
    if args.voice_name.strip() and resolved_voice != args.voice_name.strip():
        print(
            f"Warning: voice '{args.voice_name}' does not match language "
            f"'{args.video_language}'; using '{resolved_voice}'.",
            file=sys.stderr,
        )

    cmd = build_cli_command(
        mpt_dir=mpt_dir,
        task_id=task_id,
        video_topic=topic,
        video_language=args.video_language,
        voice_name=resolved_voice,
        video_aspect=args.video_aspect,
        video_source=args.video_source,
        subtitle_enabled=parse_bool(args.subtitle_enabled, default=True),
        subtitle_style=args.subtitle_style,
        video_transition=args.video_transition,
        voice_rate=clamp_float(args.voice_rate, 1.05, 0.5, 2.0),
        bgm_enabled=parse_bool(args.bgm_enabled, default=True),
        extra_options=extra_opts,
        repo_root=repo_root,
    )

    print(f"Task ID: {task_id}")
    print("Stop At:", stop_at)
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

    github_output = os.environ.get("GITHUB_OUTPUT")
    if stop_at == "video":
        final_video = find_final_video(mpt_dir, task_id)
        size_mb = final_video.stat().st_size / (1024 * 1024)
        print(f"Generated video: {final_video} ({size_mb:.2f} MB)")

        if args.output_file is not None:
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final_video, args.output_file)
            print(f"Copied final video to: {args.output_file}")

        if github_output:
            with open(github_output, "a", encoding="utf-8") as fh:
                fh.write(f"task_id={task_id}\n")
                fh.write(f"stop_at={stop_at}\n")
                fh.write(f"video_path={final_video}\n")
                fh.write(f"video_size_mb={size_mb:.2f}\n")
    else:
        print(f"Completed stage '{stop_at}' for task {task_id}")
        if github_output:
            with open(github_output, "a", encoding="utf-8") as fh:
                fh.write(f"task_id={task_id}\n")
                fh.write(f"stop_at={stop_at}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
