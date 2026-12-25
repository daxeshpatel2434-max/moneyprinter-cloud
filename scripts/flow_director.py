#!/usr/bin/env python3
"""Google Flow / Vids-style Exact Scene, Word-for-Word Script & Strict Timing Engine.

Guarantees:
1. Word-for-word script fidelity: when ``script_locked`` is true (or explicit
   scenes are provided), narration text is NEVER rewritten or paraphrased.
2. Prompt-matched scene visuals: each scene has a concrete English visual prompt
   sent to AI Keyframe -> Wan 2.2 I2V (or Keyframe Motion / Direct T2V / Exact Stock / UGC).
3. Strict per-scene timing: Edge TTS audio + WordBoundary timestamps are measured
   with ffprobe and every video clip + subtitle cue is locked to exact scene
   boundaries with 0ms cumulative drift.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import hf_ai_video  # noqa: E402
import kaggle_video  # noqa: E402
import premium_video  # noqa: E402

OUTPUT_RESOLUTIONS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}

DEFAULT_VOICES = {
    "en": "en-AU-NatashaNeural-Female",
    "hi": "hi-IN-MadhurNeural",
}

GEMINI_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash")

XFADE_MAP = {
    "none": "",
    "cut": "",
    "fade": "fade",
    "fade-in": "fade",
    "dissolve": "dissolve",
    "slide-in": "slideleft",
    "slideleft": "slideleft",
    "slide-out": "slideright",
    "zoom-in": "smoothup",
    "zoomin": "smoothup",
    "zoom-out": "smoothdown",
    "shuffle": "dissolve",
}


SHOT_MOTION_PROMPTS = {
    "zoom_in": "smooth cinematic dolly-in camera movement",
    "zoom_out": "smooth cinematic dolly-out reveal shot",
    "pan_left": "smooth horizontal camera pan left",
    "pan_right": "smooth horizontal tracking shot panning right",
    "static": "locked-off tripod cinema shot with natural subject motion",
    "tracking": "smooth Steadicam tracking shot following the subject",
    "aerial": "sweeping cinematic aerial drone shot",
    "handheld": "natural handheld cinema camera movement, shallow depth of field",
}


@dataclass
class WordTiming:
    text: str
    start: float
    end: float


@dataclass
class SceneSpec:
    index: int
    narration: str = ""
    visual_prompt: str = ""
    stock_query: str = ""
    negative_prompt: str = hf_ai_video.DEFAULT_NEGATIVE_PROMPT
    duration_mode: str = "auto_voice"  # "auto_voice" | "strict"
    duration_sec: float = 4.0
    camera_motion: str = "zoom_in"  # zoom_in | zoom_out | pan_left | pan_right | static | tracking | aerial | handheld
    transition: str = "fade"  # cut | fade | dissolve | slideleft | zoomin
    visual_source: str = "ai_keyframe_i2v"  # ai_keyframe_i2v | ai_keyframe_motion | ai_direct_t2v | stock_exact | ugc_asset
    ugc_asset: str = ""
    continue_from_prev: bool = False
    seed: int = 0


@dataclass
class PreparedScene:
    spec: SceneSpec
    audio_path: Path
    audio_duration: float
    scene_duration: float
    word_timings: list[WordTiming] = field(default_factory=list)
    video_path: Path | None = None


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


def sanitize_hex(value: Any, default: str) -> str:
    text = str(value or "").strip()
    if re.match(r"^#[0-9a-fA-F]{6}$", text):
        return text.upper()
    return default


def hex_to_ass_bgr(hex_color: str, alpha_hex: str = "00") -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR format."""
    cleaned = sanitize_hex(hex_color, "#FFFFFF").lstrip("#")
    r, g, b = cleaned[0:2], cleaned[2:4], cleaned[4:6]
    return f"&H{alpha_hex}{b}{g}{r}"


def format_edge_rate(multiplier: float) -> str:
    pct = int(round((clamp_float(multiplier, 1.0, 0.5, 2.0) - 1.0) * 100))
    return f"+{pct}%" if pct >= 0 else f"{pct}%"


def resolve_voice(language: str, requested_voice: str) -> str:
    default = DEFAULT_VOICES.get(language, DEFAULT_VOICES["en"])
    voice = (requested_voice or "").strip()
    if not voice:
        return default
    # Strip trailing -Female/-Male suffixes used by MPT UI if passed directly
    if voice.endswith("-Female") or voice.endswith("-Male"):
        voice = voice.rsplit("-", 1)[0]
    if voice.split("-", 1)[0].lower() != language.lower():
        return default
    return voice


_LATIN_LETTERS_RE = re.compile(r"[A-Za-z]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def voice_for_text(voice: str, text: str) -> str:
    """Hindi neural voices garble Roman-script Hinglish; use the same-gender Indian-English voice.

    en-IN voices read "Kaise ho aap sab" naturally, while hi-IN voices expect Devanagari.
    """
    if not voice.lower().startswith("hi-"):
        return voice
    if _DEVANAGARI_RE.search(text or "") or not _LATIN_LETTERS_RE.search(text or ""):
        return voice
    male = "madhur" in voice.lower()
    return VOICES_BY_GENDER[("en", "male" if male else "female")]


VOICES_BY_GENDER = {
    ("en", "female"): "en-IN-NeerjaNeural",
    ("en", "male"): "en-IN-PrabhatNeural",
    ("hi", "female"): "hi-IN-SwaraNeural",
    ("hi", "male"): "hi-IN-MadhurNeural",
}
_FEMALE_RE = re.compile(r"\b(woman|women|girl|lady|female|she|her|mother|mom|wife|actress|bride|ladki|aurat|mahila)\b", re.I)
_MALE_RE = re.compile(r"\b(man|men|boy|guy|male|he|his|him|father|dad|husband|actor|groom|ladka|aadmi|purush)\b", re.I)


def infer_voice_gender(text: str) -> str:
    """Return 'female' / 'male' from character words in the prompt, or '' when unclear."""
    f = len(_FEMALE_RE.findall(text or ""))
    m = len(_MALE_RE.findall(text or ""))
    if f == m:
        return ""
    return "female" if f > m else "male"


def pick_voice(language: str, requested_voice: str, gender_pref: str, context_text: str) -> str:
    """Explicit voice wins; otherwise match the character gender (male/female) for the language."""
    if (requested_voice or "").strip():
        return resolve_voice(language, requested_voice)
    gender = str(gender_pref or "").strip().lower()
    if gender not in {"male", "female"}:
        gender = infer_voice_gender(context_text)
    voice = VOICES_BY_GENDER.get((language, gender)) if gender else None
    return voice or resolve_voice(language, "")


_SCENE_MARKER_RE = re.compile(r"\b(?:Scene|Panel|Shot)\s*(\d+)\s*\)?\s*[:\-\u2013]\s*", re.I)
_OVERLAY_RE = re.compile(r"[^.]*\btext overlay\b[^'\"]*['\"].*?['\"]\.?", re.I | re.S)
_MARKER_TAIL_RE = re.compile(
    r"[\s.,;]*(?:(?:top|middle|bottom|first|second|third|upper|lower|left|right|center|centre)\s+)?"
    r"(?:panel|scene|shot)?\s*\(?\s*$",
    re.I,
)


def split_collage_prompt(prompt: str) -> list[str]:
    """Split a 'Scene 1: ... Scene 2: ... Style: ...' collage prompt into separate scene prompts.

    The layout preamble ("3-panel storyboard, stacked vertically") is dropped, on-screen text
    overlays are removed, and a trailing 'Style:' block is appended to every scene so the look
    stays consistent. Returns [prompt] unchanged when fewer than two scene markers exist.
    """
    text = (prompt or "").strip().strip('"').strip()
    markers = list(_SCENE_MARKER_RE.finditer(text))
    if len(markers) < 2:
        return [prompt]
    segments: list[str] = []
    for i, m in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        segments.append(text[m.end():end])
    style = ""
    last_style = re.search(r"\bStyle\s*:\s*", segments[-1], re.I)
    if last_style:
        style = segments[-1][last_style.end():].strip().strip('"').strip()
        segments[-1] = segments[-1][:last_style.start()]
    cleaned: list[str] = []
    for seg in segments:
        seg = _OVERLAY_RE.sub("", seg)
        seg = _MARKER_TAIL_RE.sub("", seg).strip(" \t\r\n.,;")
        if seg:
            cleaned.append(f"{seg}. {style}" if style else seg)
    return cleaned if len(cleaned) >= 2 else [prompt]


def write_narration_with_gemini(
    scenes: list[SceneSpec], *, language: str, api_key: str
) -> list[SceneSpec]:
    """Fill ONLY empty narration lines (never touches locked text) with short spoken lines."""
    todo = [s for s in scenes if not s.narration.strip() and s.visual_prompt.strip()]
    if not todo or not api_key:
        return scenes
    lang_label = "Hindi (Devanagari script)" if language == "hi" else "English"
    payload = [
        {
            "index": s.index,
            "visual": s.visual_prompt[:400],
            "max_words": max(4, int(clamp_float(s.duration_sec, 5.0, 1.0, 30.0) * 2.3)),
        }
        for s in todo
    ]
    instruction = (
        f"Write one short, natural spoken line in {lang_label} for each scene, as the on-screen character or a narrator.\n"
        "Say only what fits the visual, no invented facts, no hashtags, no emojis, stay within max_words.\n"
        f"Scenes JSON: {json.dumps(payload, ensure_ascii=False)}\n"
        'Return JSON array: [{"index": 1, "narration": "..."}]'
    )
    try:
        result = _gemini_generate_json(instruction, api_key)
        by_idx = {int(i["index"]): i for i in result if isinstance(i, dict) and "index" in i}
        for s in todo:
            line = str((by_idx.get(s.index) or {}).get("narration", "") or "").strip()
            if line:
                s.narration = line
                s.duration_mode = "strict"
    except Exception as exc:
        print(f"Warning: Auto narration skipped ({exc}); scenes stay silent.", file=sys.stderr)
    return scenes


def apply_total_duration(scenes: list["SceneSpec"], total_sec: float) -> None:
    """Scale strict-duration scenes so the whole video lasts exactly total_sec (voiced scenes keep audio length)."""
    if total_sec <= 0 or not scenes:
        return
    locked = sum(s.duration_sec for s in scenes if s.duration_mode != "strict")
    flexible = [s for s in scenes if s.duration_mode == "strict"]
    if not flexible:
        return
    budget = max(1.0, total_sec - locked)
    each = budget / len(flexible)
    for s in flexible:
        s.duration_sec = round(each, 3)


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def distribute_action_beats(scenes: list["SceneSpec"]) -> None:
    """Spread ONE long action prompt over its linked clips.

    A 5s AI clip squeezes everything described in its prompt into 5 seconds, so a 10-15s
    prompt copied to every clip makes all the action happen in the first clip and the rest
    become a still. Consecutive linked scenes with an identical prompt each get their own
    share of the sentences (or a 'part i of n' cue when there are too few sentences).
    """
    i = 0
    while i < len(scenes):
        j = i + 1
        while (
            j < len(scenes)
            and scenes[j].continue_from_prev
            and scenes[j].visual_prompt.strip() == scenes[i].visual_prompt.strip()
        ):
            j += 1
        n = j - i
        prompt = scenes[i].visual_prompt.strip()
        if n >= 2 and prompt:
            sentences = [x.strip() for x in _SENTENCE_RE.split(prompt) if x.strip()]
            for k in range(n):
                if len(sentences) >= n:
                    lo = round(k * len(sentences) / n)
                    hi = round((k + 1) * len(sentences) / n)
                    part = " ".join(sentences[lo:hi])
                    ctx = sentences[0] if lo > 0 else ""
                    text = f"{part} (Same person, same outfit and place as before; this is part {k + 1} of {n}.)" if k else part
                    if ctx and k:
                        text = f"{text} Context: {ctx}"
                else:
                    text = f"{prompt} Only show part {k + 1} of {n} of this action: " + (
                        "the beginning." if k == 0 else "the end, completing the action." if k == n - 1 else "the middle, continuing the action."
                    )
                scenes[i + k].visual_prompt = text
        i = j


def split_text_to_scenes(text: str) -> list[str]:
    """Deterministically split a script/prompt into clean scenes without altering words."""
    raw = (text or "").strip()
    if not raw:
        return []
    if "---" in raw:
        parts = [p.strip() for p in re.split(r"\n?---+\n?", raw) if p.strip()]
        if parts:
            return parts
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) > 1:
        return lines
    # Split single paragraph on sentence boundaries while keeping exact words intact.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", raw) if s.strip()]
    return sentences if sentences else [raw]


# Fail fast: an overloaded Gemini model must not stall the whole render for minutes.
GEMINI_TIMEOUT_SEC = 20
GEMINI_MAX_ATTEMPTS = 3
_GEMINI_DISCOVERY_SKIP = ("image", "tts", "live", "audio", "embedding", "vision", "robotics", "computer", "learnlm")
_GEMINI_CACHE: dict[str, list[str]] = {}


def rank_gemini_models(names: list[str]) -> list[str]:
    """Order discovered Gemini model names: stable flash first, newest version first."""

    def key(name: str) -> tuple[int, int, float]:
        unstable = 1 if any(t in name for t in ("preview", "exp", "thinking")) else 0
        lite = 1 if "lite" in name else 0
        match = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        version = float(match.group(1)) if match else 0.0
        return (unstable, lite, -version)

    usable = [
        n for n in names
        if "flash" in n and not any(t in n for t in _GEMINI_DISCOVERY_SKIP)
    ]
    return sorted(dict.fromkeys(usable), key=key)


def gemini_model_candidates(api_key: str) -> list[str]:
    """Env override, then models this key can actually call (ListModels), then static fallbacks."""
    if api_key in _GEMINI_CACHE:
        return _GEMINI_CACHE[api_key]
    candidates: list[str] = []
    override = os.environ.get("GEMINI_MODEL", "").strip()
    if override:
        candidates.append(override)
    try:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models"
            f"?pageSize=200&key={urllib.parse.quote(api_key)}"
        )
        with urllib.request.urlopen(url, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        names = [
            str(m.get("name", "")).split("/", 1)[-1]
            for m in body.get("models", [])
            if "generateContent" in (m.get("supportedGenerationMethods") or [])
        ]
        candidates.extend(rank_gemini_models(names))
    except Exception as exc:
        print(f"Warning: Gemini ListModels failed ({exc}); using static model list.", file=sys.stderr)
    candidates.extend(GEMINI_MODELS)
    result = list(dict.fromkeys(candidates))
    _GEMINI_CACHE[api_key] = result
    return result


def _gemini_generate_json(prompt_text: str, api_key: str) -> Any:
    """Call Gemini REST API and parse JSON output cleanly."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    last_err: Exception | None = None
    for model in gemini_model_candidates(api_key)[:GEMINI_MAX_ATTEMPTS]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={urllib.parse.quote(api_key)}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": 0.25,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=GEMINI_TIMEOUT_SEC) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except Exception as exc:
            last_err = exc
            print(f"Warning: Gemini {model} failed ({exc}); trying fallback...", file=sys.stderr)
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def direct_visual_prompts_with_gemini(
    scenes: list[SceneSpec],
    *,
    api_key: str,
    topic_context: str = "",
) -> list[SceneSpec]:
    """Fill missing visual_prompt & stock_query fields while NEVER changing narration."""
    missing = [s for s in scenes if not s.visual_prompt.strip()]
    if not missing or not api_key:
        for s in scenes:
            if not s.visual_prompt.strip():
                s.visual_prompt = s.narration or topic_context or "cinematic scenic shot"
            if not s.stock_query.strip():
                s.stock_query = _fallback_stock_query(s.visual_prompt)
        return scenes

    numbered = [
        {"index": s.index, "narration": s.narration}
        for s in scenes
    ]
    instruction = (
        "You are a literal film director translating narration lines into exact, concrete visual scene prompts.\n"
        "CRITICAL RULES:\n"
        "1. Do NOT invent unrelated metaphors or random scenes. Visually depict EXACTLY what the narration describes.\n"
        "2. Output concrete physical subjects, actions, environments, lighting, and camera framing in English.\n"
        "3. Never include on-screen text, captions, logos, or watermarks in visual_prompt.\n"
        "4. stock_query must be 2 to 4 simple English search keywords matching the exact visual.\n"
        "5. camera_motion must be one of: zoom_in, zoom_out, pan_left, pan_right, static.\n"
        f"Overall context: {topic_context or 'None'}\n"
        f"Scenes JSON: {json.dumps(numbered, ensure_ascii=False)}\n"
        'Return JSON array: [{"index": 1, "visual_prompt": "...", "stock_query": "...", "camera_motion": "zoom_in"}]'
    )
    try:
        result = _gemini_generate_json(instruction, api_key)
        by_idx = {int(item["index"]): item for item in result if isinstance(item, dict) and "index" in item}
        for s in scenes:
            item = by_idx.get(s.index)
            if item:
                if not s.visual_prompt.strip():
                    s.visual_prompt = str(item.get("visual_prompt", "") or "").strip()
                if not s.stock_query.strip():
                    s.stock_query = str(item.get("stock_query", "") or "").strip()
                if s.camera_motion == "auto":
                    cam = str(item.get("camera_motion", "zoom_in")).strip().lower()
                    if cam in {"zoom_in", "zoom_out", "pan_left", "pan_right", "static"}:
                        s.camera_motion = cam
    except Exception as exc:
        print(f"Warning: Gemini visual director skipped ({exc}); using deterministic visual prompts.", file=sys.stderr)

    for s in scenes:
        if not s.visual_prompt.strip():
            s.visual_prompt = s.narration or topic_context or "cinematic scene"
        if not s.stock_query.strip():
            s.stock_query = _fallback_stock_query(s.visual_prompt)
    return scenes


def refine_action_prompts_with_gemini(
    scenes: list[SceneSpec],
    *,
    api_key: str,
) -> list[SceneSpec]:
    """Convert casual/Hindi/Hinglish visual prompts into literal English physical action for Wan 2.2 / FLUX.

    NEVER adds unrelated objects/scenes and NEVER modifies narration.
    """
    if not api_key or not scenes:
        return scenes
    payload = [
        {
            "index": s.index,
            "raw_prompt": s.visual_prompt,
            "has_reference_photo": bool(s.ugc_asset or s.continue_from_prev),
        }
        for s in scenes
        if s.visual_prompt.strip()
    ]
    if not payload:
        return scenes

    instruction = (
        "You convert user video prompts (which may be Hindi, Hinglish, or casual English) into exact, literal English prompts for an AI video model (Wan 2.2 / FLUX).\n"
        "STRICT RULES:\n"
        "1. Keep 100% of the exact subject, object, action, hand gesture, facial expression, and setting requested by the user.\n"
        "2. Do NOT add random extra objects, people, locations, or plot twists.\n"
        "3. If has_reference_photo is true, describe ONLY the exact physical motion, action, expression, and camera movement acting on the person/object already in the reference photo.\n"
        "4. No on-screen text, captions, logos, or watermarks.\n"
        f"Input: {json.dumps(payload, ensure_ascii=False)}\n"
        'Return JSON array: [{"index": 1, "action_prompt": "...", "stock_query": "..."}]'
    )
    try:
        result = _gemini_generate_json(instruction, api_key)
        by_idx = {int(item["index"]): item for item in result if isinstance(item, dict) and "index" in item}
        for s in scenes:
            item = by_idx.get(s.index)
            if item:
                refined = str(item.get("action_prompt", "") or "").strip()
                if refined:
                    s.visual_prompt = refined
                sq = str(item.get("stock_query", "") or "").strip()
                if sq and not s.stock_query.strip():
                    s.stock_query = sq
    except Exception as exc:
        print(f"Warning: Action prompt refinement skipped ({exc}); using original visual prompts.", file=sys.stderr)
    return scenes


def generate_storyboard_from_topic(
    *,
    topic: str,
    language: str,
    voiceover_enabled: bool,
    target_scenes: int,
    default_duration: float,
    default_visual_source: str,
    api_key: str,
) -> list[SceneSpec]:
    """Generate a structured scene-by-scene storyboard from a single topic/prompt."""
    if not api_key:
        parts = split_text_to_scenes(topic)
        return [
            SceneSpec(
                index=i,
                narration=p if voiceover_enabled else "",
                visual_prompt=p,
                stock_query=_fallback_stock_query(p),
                duration_mode="auto_voice" if voiceover_enabled else "strict",
                duration_sec=default_duration,
                visual_source=default_visual_source,
            )
            for i, p in enumerate(parts, start=1)
        ]

    lang_label = "Hindi (Devanagari script)" if language == "hi" else "English"
    narration_rule = (
        f"Write concise, natural spoken narration in {lang_label} matching the prompt strictly."
        if voiceover_enabled
        else "Leave narration as empty string \"\" because voiceover is disabled."
    )
    instruction = (
        "You are a precision video storyboard director like Google Flow / Google Vids.\n"
        f"Break the user's exact prompt into {target_scenes} sequential, tightly matched scenes.\n"
        "RULES:\n"
        "- Follow the user's prompt literally without adding unrelated characters, objects, or twists.\n"
        f"- {narration_rule}\n"
        "- visual_prompt MUST be in English, hyper-specific (subject, action, setting, lighting, framing), and match the narration 1:1.\n"
        "- stock_query MUST be 2-4 clean English search keywords for stock footage.\n"
        "- duration_sec between 3.0 and 7.0.\n"
        f"User Prompt: {topic}\n"
        'Return JSON array: [{"narration": "...", "visual_prompt": "...", "stock_query": "...", "camera_motion": "zoom_in", "duration_sec": 4.0}]'
    )
    try:
        items = _gemini_generate_json(instruction, api_key)
        if isinstance(items, list) and items:
            scenes: list[SceneSpec] = []
            for idx, item in enumerate(items, start=1):
                if not isinstance(item, dict):
                    continue
                narr = str(item.get("narration", "") or "").strip() if voiceover_enabled else ""
                vis = str(item.get("visual_prompt", "") or "").strip() or topic
                sq = str(item.get("stock_query", "") or "").strip() or _fallback_stock_query(vis)
                cam = str(item.get("camera_motion", "zoom_in") or "zoom_in").strip().lower()
                if cam not in {"zoom_in", "zoom_out", "pan_left", "pan_right", "static"}:
                    cam = "zoom_in"
                dur = clamp_float(item.get("duration_sec"), default_duration, 2.0, 15.0)
                scenes.append(
                    SceneSpec(
                        index=idx,
                        narration=narr,
                        visual_prompt=vis,
                        stock_query=sq,
                        duration_mode="auto_voice" if (voiceover_enabled and narr) else "strict",
                        duration_sec=dur,
                        camera_motion=cam,
                        visual_source=default_visual_source,
                    )
                )
            if scenes:
                return scenes
    except Exception as exc:
        print(f"Warning: Gemini storyboard generation failed ({exc}); splitting deterministically.", file=sys.stderr)

    parts = split_text_to_scenes(topic)
    return [
        SceneSpec(
            index=i,
            narration=p if voiceover_enabled else "",
            visual_prompt=p,
            stock_query=_fallback_stock_query(p),
            duration_mode="auto_voice" if voiceover_enabled else "strict",
            duration_sec=default_duration,
            visual_source=default_visual_source,
        )
        for i, p in enumerate(parts, start=1)
    ]


def _fallback_stock_query(text: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    stop = {"the", "a", "an", "in", "on", "at", "of", "and", "or", "to", "for", "with", "is", "are", "was", "were", "that", "this", "no", "text", "cinematic", "lighting", "sharp", "focus"}
    filtered = [w for w in words if w not in stop and len(w) > 2]
    return " ".join(filtered[:4]) or "cinematic landscape"


def resolve_storyboard(
    *,
    topic: str,
    language: str,
    extra_opts: dict[str, Any],
    gemini_api_key: str,
) -> list[SceneSpec]:
    """Build the ordered SceneSpec list from extra_options while preserving locked scripts."""
    voiceover_enabled = bool(extra_opts.get("voiceover_enabled", True))
    script_locked = bool(extra_opts.get("script_locked", True))
    default_visual_source = str(extra_opts.get("visual_source", "ai_keyframe_i2v") or "ai_keyframe_i2v").strip().lower()
    if default_visual_source not in {"ai_keyframe_i2v", "ai_keyframe_motion", "ai_direct_t2v", "stock_exact", "ugc_asset"}:
        default_visual_source = "ai_keyframe_i2v"
    default_dur = clamp_float(extra_opts.get("default_scene_duration"), 4.0, 1.5, 20.0)
    default_transition = str(extra_opts.get("video_transition", "fade") or "fade").strip().lower()
    style_anchor = str(extra_opts.get("style_anchor", "") or "").strip()
    default_ugc_asset = str(extra_opts.get("default_ugc_asset", "") or "").strip()
    base_seed = clamp_int(extra_opts.get("seed"), random.randint(1000, 999999), 1, 2147483647)

    raw_scenes = extra_opts.get("storyboard")
    scenes: list[SceneSpec] = []
    if isinstance(raw_scenes, list) and raw_scenes:
        for idx, item in enumerate(raw_scenes, start=1):
            if not isinstance(item, dict):
                continue
            narr = str(item.get("narration", "") or "").strip()
            if not voiceover_enabled:
                narr = ""
            vis = str(item.get("visual_prompt", "") or "").strip()
            sq = str(item.get("stock_query", "") or "").strip()
            dur_mode = str(item.get("duration_mode", "auto_voice") or "auto_voice").strip().lower()
            if dur_mode not in {"auto_voice", "strict"}:
                dur_mode = "auto_voice"
            if not narr:
                dur_mode = "strict"
            dur_sec = clamp_float(item.get("duration_sec"), default_dur, 1.0, 30.0)
            cam = str(item.get("camera_motion", "zoom_in") or "zoom_in").strip().lower()
            if cam not in {"auto", "zoom_in", "zoom_out", "pan_left", "pan_right", "static", "tracking", "aerial", "handheld"}:
                cam = "zoom_in"
            trans = str(item.get("transition", default_transition) or default_transition).strip().lower()
            vsrc = str(item.get("visual_source", default_visual_source) or default_visual_source).strip().lower()
            if vsrc not in {"ai_keyframe_i2v", "ai_keyframe_motion", "ai_direct_t2v", "stock_exact", "ugc_asset"}:
                vsrc = default_visual_source
            ugc_asset = str(item.get("ugc_asset", "") or default_ugc_asset).strip()
            if ugc_asset and vsrc == "ai_keyframe_i2v" and default_ugc_asset:
                vsrc = "ugc_asset"
            cont_prev = bool(item.get("continue_from_prev", False))
            seed = clamp_int(item.get("seed"), base_seed + idx * 31, 1, 2147483647)
            if not narr and not vis and not ugc_asset:
                continue
            scenes.append(
                SceneSpec(
                    index=len(scenes) + 1,
                    narration=narr,
                    visual_prompt=vis,
                    stock_query=sq,
                    negative_prompt=str(item.get("negative_prompt") or hf_ai_video.DEFAULT_NEGATIVE_PROMPT),
                    duration_mode=dur_mode,
                    duration_sec=dur_sec,
                    camera_motion=cam,
                    transition=trans,
                    visual_source=vsrc,
                    ugc_asset=ugc_asset,
                    continue_from_prev=cont_prev,
                    seed=seed,
                )
            )

    # An untouched studio row (no narration, no visual prompt) would render as a pure
    # zoom on the default photo; skip it when other scenes carry real content.
    if any(sc.narration or sc.visual_prompt for sc in scenes):
        kept = [sc for sc in scenes if sc.narration or sc.visual_prompt or sc.stock_query]
        if len(kept) != len(scenes):
            print(f"Skipping {len(scenes) - len(kept)} empty scene(s) (no narration and no visual prompt).")
            for n, sc in enumerate(kept, start=1):
                sc.index = n
            scenes = kept

    if not scenes:
        locked_script = str(extra_opts.get("video_script", "") or "").strip()
        if locked_script or (script_locked and topic.strip()):
            source_text = locked_script or topic.strip()
            parts = split_text_to_scenes(source_text)
            for idx, part in enumerate(parts, start=1):
                scenes.append(
                    SceneSpec(
                        index=idx,
                        narration=part if voiceover_enabled else "",
                        visual_prompt="" if voiceover_enabled else part,
                        duration_mode="auto_voice" if voiceover_enabled else "strict",
                        duration_sec=default_dur,
                        camera_motion="auto",
                        transition=default_transition,
                        visual_source=default_visual_source,
                        seed=base_seed + idx * 31,
                    )
                )
        else:
            target_scenes = clamp_int(extra_opts.get("target_scenes"), 4, 1, 12)
            scenes = generate_storyboard_from_topic(
                topic=topic.strip(),
                language=language,
                voiceover_enabled=voiceover_enabled,
                target_scenes=target_scenes,
                default_duration=default_dur,
                default_visual_source=default_visual_source,
                api_key=gemini_api_key,
            )

    # A single scene that is really a multi-panel collage becomes one scene per panel.
    expanded: list[SceneSpec] = []
    for sc in scenes:
        parts = split_collage_prompt(sc.visual_prompt) if not sc.narration.strip() else [sc.visual_prompt]
        if len(parts) < 2:
            expanded.append(sc)
            continue
        for part in parts:
            expanded.append(dataclasses.replace(sc, visual_prompt=part, stock_query=""))
    if len(expanded) != len(scenes):
        for i, sc in enumerate(expanded, start=1):
            sc.index = i
            sc.seed = base_seed + i * 31
        scenes = expanded

    # Enrich only missing visual_prompt/stock_query fields; NEVER alter narration!
    scenes = direct_visual_prompts_with_gemini(scenes, api_key=gemini_api_key, topic_context=topic.strip())
    if bool(extra_opts.get("refine_action_prompts", True)):
        scenes = refine_action_prompts_with_gemini(scenes, api_key=gemini_api_key)
    if voiceover_enabled and bool(extra_opts.get("auto_narration", True)):
        scenes = write_narration_with_gemini(scenes, language=language, api_key=gemini_api_key)
    for s in scenes:
        if default_ugc_asset and not s.ugc_asset:
            s.ugc_asset = default_ugc_asset
            if s.visual_source == "ai_keyframe_i2v":
                s.visual_source = "ugc_asset"
        if s.camera_motion == "auto":
            s.camera_motion = ("zoom_in", "pan_right", "zoom_out", "pan_left")[(s.index - 1) % 4]
        s.visual_prompt = compile_flow_visual_prompt(s.visual_prompt, style_anchor=style_anchor, camera_motion=s.camera_motion)
    return scenes


def compile_flow_visual_prompt(visual_prompt: str, *, style_anchor: str = "", camera_motion: str = "") -> str:
    """Apply consistent Flow character/style anchor and camera shot direction to a scene prompt."""
    parts: list[str] = []
    anchor = (style_anchor or "").strip()
    base = (visual_prompt or "").strip()
    if anchor and anchor.lower() not in base.lower():
        parts.append(anchor)
    if base:
        parts.append(base)
    shot_desc = SHOT_MOTION_PROMPTS.get((camera_motion or "").strip().lower(), "")
    if shot_desc and shot_desc.lower() not in base.lower():
        parts.append(shot_desc)
    return ", ".join(parts)


def extract_last_frame(video_path: Path, out_image: Path) -> Path | None:
    """Extract the final frame of a generated scene clip for Google Flow-style frame continuity."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file():
        return None
    out_image.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-sseof", "-0.12", "-i", str(video_path),
        "-frames:v", "1", "-q:v", "2", str(out_image),
    ]
    res = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and out_image.is_file() and out_image.stat().st_size > 0:
        return out_image
    return None


def probe_duration(media_path: Path) -> float:
    """Measure exact media duration in seconds using ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required to measure exact timing.")
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return max(0.05, float(out))


async def _synthesize_edge_tts(
    text: str,
    voice: str,
    rate_str: str,
    out_mp3: Path,
) -> list[WordTiming]:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    word_events: list[WordTiming] = []
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    with open(out_mp3, "wb") as audio_fh:
        async for chunk in comm.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_fh.write(chunk["data"])
            elif ctype == "WordBoundary":
                offset_s = float(chunk.get("offset", 0)) / 10_000_000.0
                dur_s = max(0.06, float(chunk.get("duration", 0)) / 10_000_000.0)
                wtxt = str(chunk.get("text", "") or "").strip()
                if wtxt:
                    word_events.append(WordTiming(text=wtxt, start=offset_s, end=offset_s + dur_s))
    return word_events


def distribute_word_timings(text: str, total_duration: float) -> list[WordTiming]:
    """Proportional word timing fallback preserving exact script words."""
    words = text.split()
    if not words:
        return []
    usable = max(0.2, total_duration - 0.08)
    weights = [max(2, len(re.sub(r"[^\w\u0900-\u097F]", "", w))) for w in words]
    total_w = sum(weights) or len(words)
    cursor = 0.04
    timings: list[WordTiming] = []
    for w, wt in zip(words, weights):
        span = usable * (wt / total_w)
        timings.append(WordTiming(text=w, start=cursor, end=cursor + max(0.06, span)))
        cursor += span
    return timings


def align_word_events_to_script(text: str, events: list[WordTiming], audio_dur: float) -> list[WordTiming]:
    """Ensure subtitle words match exact narration words cleanly."""
    if not events:
        return distribute_word_timings(text, audio_dur)
    # Clamp timestamps inside audio duration and keep strictly monotonic.
    cleaned: list[WordTiming] = []
    prev_end = 0.0
    for ev in events:
        start = max(prev_end, min(ev.start, max(0.0, audio_dur - 0.05)))
        end = max(start + 0.05, min(ev.end, audio_dur))
        cleaned.append(WordTiming(text=ev.text, start=start, end=end))
        prev_end = end
    return cleaned


def prepare_scene_audio_and_timing(
    scene: SceneSpec,
    *,
    voice: str,
    voice_rate: float,
    pause_after: float,
    strict_timing_fit: str,
    work_dir: Path,
) -> PreparedScene:
    """Synthesize exact word-for-word TTS audio and resolve strict scene duration."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for audio preparation.")

    wav_path = work_dir / f"scene_{scene.index}_audio.wav"
    if not scene.narration.strip():
        dur = clamp_float(scene.duration_sec, 4.0, 1.0, 30.0)
        subprocess.run(
            [
                ffmpeg, "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-t", f"{dur:.4f}", "-c:a", "pcm_s16le", str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return PreparedScene(
            spec=scene,
            audio_path=wav_path,
            audio_duration=0.0,
            scene_duration=dur,
            word_timings=[],
        )

    raw_mp3 = work_dir / f"scene_{scene.index}_raw.mp3"
    voice = voice_for_text(voice, scene.narration)
    events = asyncio.run(
        _synthesize_edge_tts(scene.narration, voice, format_edge_rate(voice_rate), raw_mp3)
    )
    audio_dur = probe_duration(raw_mp3)

    if scene.duration_mode == "strict":
        target_dur = clamp_float(scene.duration_sec, audio_dur + pause_after, 1.0, 30.0)
        if strict_timing_fit == "auto_speed" and audio_dur > target_dur - 0.05:
            needed_ratio = audio_dur / max(0.5, target_dur - 0.12)
            new_rate = clamp_float(voice_rate * needed_ratio, voice_rate, 0.75, 1.55)
            events = asyncio.run(
                _synthesize_edge_tts(scene.narration, voice, format_edge_rate(new_rate), raw_mp3)
            )
            audio_dur = probe_duration(raw_mp3)
            if audio_dur > target_dur:
                # Apply gentle lossless tempo fit if speech is still slightly longer.
                tempo = min(1.35, audio_dur / max(0.4, target_dur - 0.04))
                sped_mp3 = work_dir / f"scene_{scene.index}_sped.mp3"
                subprocess.run(
                    [ffmpeg, "-y", "-i", str(raw_mp3), "-filter:a", f"atempo={tempo:.4f}", str(sped_mp3)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                raw_mp3 = sped_mp3
                audio_dur = probe_duration(raw_mp3)
                events = [
                    WordTiming(text=w.text, start=w.start / tempo, end=w.end / tempo)
                    for w in events
                ]
        scene_dur = max(target_dur, audio_dur) if strict_timing_fit == "expand_if_longer" else target_dur
    else:
        scene_dur = max(1.0, audio_dur + max(0.0, pause_after))

    aligned_words = align_word_events_to_script(scene.narration, events, min(audio_dur, scene_dur))

    # Normalize to exact scene_dur 44.1kHz stereo WAV so concatenation has 0ms drift.
    subprocess.run(
        [
            ffmpeg, "-y", "-i", str(raw_mp3),
            "-af", f"apad,atrim=0:{scene_dur:.4f},asetpts=PTS-STARTPTS",
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            str(wav_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return PreparedScene(
        spec=scene,
        audio_path=wav_path,
        audio_duration=audio_dur,
        scene_duration=scene_dur,
        word_timings=aligned_words,
    )


def _http_get_json(url: str, headers: dict[str, str] | None = None) -> Any:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "FlowStudio/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path) -> Path:
    req = urllib.request.Request(url, headers={"User-Agent": "FlowStudio/1.0"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dest


def search_and_download_exact_stock(
    *,
    query: str,
    visual_prompt: str,
    aspect: str,
    dest_path: Path,
    pixabay_key: str = "",
    pexels_key: str = "",
) -> Path:
    """Fetch the highest-relevance stock video matching the exact scene query."""
    keywords = set(re.findall(r"[a-z0-9]+", f"{query} {visual_prompt}".lower()))
    candidates: list[tuple[int, str]] = []

    if pixabay_key:
        q = urllib.parse.quote_plus(query or "cinematic")
        url = f"https://pixabay.com/api/videos/?key={urllib.parse.quote(pixabay_key)}&q={q}&per_page=10&safesearch=true"
        data = _http_get_json(url)
        for hit in data.get("hits", []):
            tags = set(re.findall(r"[a-z0-9]+", str(hit.get("tags", "")).lower()))
            score = len(keywords & tags) * 10
            videos = hit.get("videos", {})
            best = videos.get("large") or videos.get("medium") or videos.get("small")
            if best and best.get("url"):
                w, h = int(best.get("width", 0)), int(best.get("height", 0))
                if aspect == "9:16" and h >= w:
                    score += 5
                elif aspect == "16:9" and w >= h:
                    score += 5
                candidates.append((score, best["url"]))

    if not candidates and pexels_key:
        orientation = "portrait" if aspect == "9:16" else ("landscape" if aspect == "16:9" else "square")
        q = urllib.parse.quote_plus(query or "cinematic")
        url = f"https://api.pexels.com/videos/search?query={q}&orientation={orientation}&per_page=10"
        data = _http_get_json(url, headers={"Authorization": pexels_key, "User-Agent": "FlowStudio/1.0"})
        for vid in data.get("videos", []):
            vurl_text = str(vid.get("url", "")).lower()
            score = sum(5 for kw in keywords if kw in vurl_text)
            files = sorted(vid.get("video_files", []), key=lambda f: int(f.get("width") or 0), reverse=True)
            hd = next((f for f in files if int(f.get("width") or 0) <= 1920 and f.get("link")), None)
            if hd:
                candidates.append((score, hd["link"]))

    if not candidates:
        raise RuntimeError(f"No matching stock clips found for query '{query}'.")

    candidates.sort(key=lambda item: item[0], reverse=True)
    return _download_file(candidates[0][1], dest_path)


def fit_clip_to_exact_duration(
    src_video: Path,
    dest_video: Path,
    *,
    target_duration: float,
    width: int,
    height: int,
    tail_pad_sec: float = 0.0,
    fps: int = 24,
    enhance: bool = False,
) -> Path:
    """Scale, crop, and time-fit a video clip to exact target_duration (+ optional tail_pad).

    enhance=True (AI clips): motion-interpolate 16fps AI output to smooth 24fps at native
    resolution, then Lanczos-upscale with light sharpening and a small contrast/colour lift.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required.")
    src_dur = probe_duration(src_video)
    total_out = target_duration + max(0.0, tail_pad_sec)

    def build(use_enhance: bool) -> list[str]:
        interp = (
            f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
            if use_enhance else ""
        )
        look = (
            ",unsharp=5:5:0.7:3:3:0.3,eq=contrast=1.05:saturation=1.08"
            if use_enhance else ""
        )
        scale = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height}"
        )
        # Gently slow down slightly if clip is within 1.5x of target_duration; otherwise loop seamlessly.
        if src_dur < target_duration and target_duration / src_dur <= 1.5:
            pts_factor = target_duration / src_dur
            vf = f"setpts={pts_factor:.4f}*PTS,{interp}{scale}{look},fps={fps},format=yuv420p"
            cmd = [ffmpeg, "-y", "-i", str(src_video)]
        else:
            vf = f"{interp}{scale}{look},fps={fps},format=yuv420p"
            cmd = [ffmpeg, "-y", "-stream_loop", "-1", "-i", str(src_video)]
        if tail_pad_sec > 0:
            vf += f",tpad=stop_mode=clone:stop_duration={tail_pad_sec + 0.5:.3f}"
        vf += f",trim=duration={total_out:.4f},setpts=PTS-STARTPTS"
        cmd.extend([
            "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-movflags", "+faststart", str(dest_video),
        ])
        return cmd

    if enhance:
        try:
            subprocess.run(build(True), check=True)
            return dest_video
        except subprocess.CalledProcessError:
            print("Warning: enhance filters failed; re-encoding without them.", file=sys.stderr)
    subprocess.run(build(False), check=True)
    return dest_video


def generate_chained_ai_clip(
    *,
    prompt: str,
    ai_w: int,
    ai_h: int,
    target_duration: float,
    negative_prompt: str,
    first_image: Path | None,
    hf_token: str | None,
    seed: int,
    ai_mode: str,
    camera_motion: str,
    work_dir: Path,
    output_path: Path,
    max_segments: int = 3,
    fallback_image: Path | None = None,
) -> Path:
    """Build a longer AI clip by continuing each ~3.5s segment from the previous last frame.

    Stops early (and keeps what exists) if a segment had to fall back to plain camera motion,
    because further segments would only burn more free quota.
    """
    if ai_mode == "keyframe_motion" or target_duration <= 5.2:
        hf_ai_video.generate_scene_clip(
            prompt=prompt, width=ai_w, height=ai_h,
            duration=min(5.0, max(2.0, target_duration)),
            negative_prompt=negative_prompt, input_image=first_image, hf_token=hf_token,
            seed=seed, ai_mode=ai_mode, camera_motion=camera_motion,
            work_dir=work_dir, output_path=output_path, fallback_image=fallback_image,
        )
        return output_path

    segments = max(1, min(max_segments, math.ceil(target_duration / 3.5)))
    clips: list[Path] = []
    image = first_image
    for i in range(segments):
        seg_out = work_dir / f"{output_path.stem}_seg{i + 1}.mp4"
        seg_prompt = prompt if i == 0 else f"{prompt}, continuing the same action smoothly from the previous shot"
        hf_ai_video.generate_scene_clip(
            prompt=seg_prompt, width=ai_w, height=ai_h,
            duration=min(5.0, max(2.0, target_duration - 3.5 * i)),
            negative_prompt=negative_prompt, input_image=image, hf_token=hf_token,
            seed=seed + i * 7, ai_mode="keyframe_i2v" if (image is not None or i > 0) else ai_mode,
            camera_motion=camera_motion, work_dir=work_dir, output_path=seg_out,
            fallback_image=fallback_image if i == 0 else None,
        )
        clips.append(seg_out)
        if hf_ai_video.LAST_CLIP_USED_FALLBACK or hf_ai_video.QUOTA_EXHAUSTED or i == segments - 1:
            break
        image = extract_last_frame(seg_out, work_dir / f"{output_path.stem}_seg{i + 1}_last.jpg")
        if image is None:
            break
    hf_ai_video.merge_clips_ffmpeg(clips, output_path, ai_w, ai_h)
    return output_path


def engine_wants_ai(spec: "SceneSpec", repo_root: Path) -> bool:
    """True for scenes an AI engine should render (not stock clips and not user-supplied videos)."""
    if spec.visual_source == "stock_exact":
        return False
    if spec.visual_source == "ugc_asset" and spec.ugc_asset:
        return Path(spec.ugc_asset).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    return True


def scene_start_image(spec: "SceneSpec", repo_root: Path, prev_last_frame: Path | None) -> Path | None:
    """Image a scene starts from: previous clip's last frame when linked, else the reference photo."""
    if spec.continue_from_prev and prev_last_frame is not None:
        return prev_last_frame
    if spec.visual_source == "ugc_asset" and spec.ugc_asset:
        return hf_ai_video.resolve_input_image(repo_root, spec.ugc_asset)
    return None


def run_kaggle_batch(prepared: list["PreparedScene"], *, repo_root: Path, aspect: str, work_dir: Path, model: str) -> dict[int, Path]:
    """Render every AI scene in one Kaggle GPU session. Returns {scene_index: clip}; {} on failure."""
    width, height = kaggle_video.RESOLUTIONS.get(aspect, kaggle_video.RESOLUTIONS["9:16"])
    jobs: list[dict] = []
    ai_count = sum(1 for ps in prepared if engine_wants_ai(ps.spec, repo_root))
    per_image_budget = max(35_000, min(110_000, 480_000 // max(1, ai_count)))
    for ps in prepared:
        spec = ps.spec
        if not engine_wants_ai(spec, repo_root):
            continue
        job: dict = {
            "index": spec.index,
            "prompt": spec.visual_prompt,
            "duration": round(min(8.0, max(2.0, ps.scene_duration)), 2),
            "seed": spec.seed,
            "continue_from_prev": bool(spec.continue_from_prev),
        }
        if spec.visual_source == "ugc_asset" and spec.ugc_asset and not spec.continue_from_prev:
            img = hf_ai_video.resolve_input_image(repo_root, spec.ugc_asset)
            if img is not None:
                job["image_b64"] = kaggle_video.encode_image_for_kaggle(
                    img, width=width, height=height, max_bytes=per_image_budget
                )
        jobs.append(job)
    try:
        clips = kaggle_video.run_kaggle_jobs(jobs, work_dir, model=model, aspect=aspect)
        print(f"Kaggle produced {len(clips)}/{len(jobs)} clip(s).")
        return clips
    except Exception as exc:
        print(f"::warning::Kaggle engine failed ({exc}); using the free Hugging Face chain instead.")
        return {}


def produce_scene_video(
    prepared: PreparedScene,
    *,
    aspect: str,
    width: int,
    height: int,
    hf_token: str | None,
    pixabay_key: str,
    pexels_key: str,
    repo_root: Path,
    tail_pad_sec: float,
    work_dir: Path,
    prev_last_frame: Path | None = None,
    engine: str = "hf",
    precomputed: Path | None = None,
) -> Path:
    """Generate or fetch the exact visual clip for one scene and fit it to exact duration."""
    spec = prepared.spec
    raw_clip = work_dir / f"scene_{spec.index}_raw.mp4"
    fitted_clip = work_dir / f"scene_{spec.index}_fitted.mp4"

    ai_w, ai_h = hf_ai_video.resolve_dimensions(aspect)
    source = spec.visual_source
    ken_burns_motion = spec.camera_motion if spec.camera_motion in {"zoom_in", "zoom_out", "pan_left", "pan_right", "static"} else "zoom_in"
    ai_clip = False

    # --- Kaggle / premium engines (fall back to the free Hugging Face chain below on any failure) ---
    if precomputed is not None and Path(precomputed).is_file():
        hf_ai_video.AI_CLIPS += 1
        return fit_clip_to_exact_duration(
            Path(precomputed), fitted_clip, target_duration=prepared.scene_duration,
            width=width, height=height, tail_pad_sec=tail_pad_sec, enhance=True,
        )
    if engine == "premium" and engine_wants_ai(spec, repo_root):
        try:
            image = scene_start_image(spec, repo_root, prev_last_frame)
            premium_video.generate_premium_scene(
                prompt=spec.visual_prompt,
                first_image=image,
                duration=prepared.scene_duration,
                aspect=aspect,
                negative_prompt=spec.negative_prompt,
                work_dir=work_dir,
                output_path=raw_clip,
                width=width,
                height=height,
                merge=hf_ai_video.merge_clips_ffmpeg,
            )
            hf_ai_video.AI_CLIPS += 1
            return fit_clip_to_exact_duration(
                raw_clip, fitted_clip, target_duration=prepared.scene_duration,
                width=width, height=height, tail_pad_sec=tail_pad_sec, enhance=False,
            )
        except Exception as exc:
            print(f"::warning::Premium engine failed for scene {spec.index} ({exc}); using the free Hugging Face chain.")

    if source == "ugc_asset" and spec.ugc_asset:
        asset_path = hf_ai_video.resolve_input_image(repo_root, spec.ugc_asset)
        if asset_path is None:
            raise FileNotFoundError(f"UGC asset not found: {spec.ugc_asset}")
        if asset_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            generate_chained_ai_clip(
                prompt=spec.visual_prompt,
                ai_w=ai_w,
                ai_h=ai_h,
                target_duration=prepared.scene_duration,
                negative_prompt=spec.negative_prompt,
                first_image=prev_last_frame if (spec.continue_from_prev and prev_last_frame is not None) else asset_path,
                hf_token=hf_token,
                seed=spec.seed,
                ai_mode="keyframe_i2v",
                camera_motion=spec.camera_motion,
                work_dir=work_dir,
                output_path=raw_clip,
                fallback_image=prev_last_frame,
            )
            ai_clip = True
        else:
            raw_clip = asset_path
    elif source == "stock_exact":
        try:
            search_and_download_exact_stock(
                query=spec.stock_query or _fallback_stock_query(spec.visual_prompt),
                visual_prompt=spec.visual_prompt,
                aspect=aspect,
                dest_path=raw_clip,
                pixabay_key=pixabay_key,
                pexels_key=pexels_key,
            )
        except Exception as exc:
            print(f"Warning: Stock search failed for scene {spec.index} ({exc}); falling back to AI keyframe motion.", file=sys.stderr)
            hf_ai_video.generate_scene_clip(
                prompt=spec.visual_prompt,
                width=ai_w,
                height=ai_h,
                duration=prepared.scene_duration,
                negative_prompt=spec.negative_prompt,
                input_image=None,
                hf_token=hf_token,
                seed=spec.seed,
                ai_mode="keyframe_motion",
                camera_motion=spec.camera_motion,
                work_dir=work_dir,
                output_path=raw_clip,
            )
    else:
        ai_mode_map = {
            "ai_keyframe_i2v": "keyframe_i2v",
            "ai_keyframe_motion": "keyframe_motion",
            "ai_direct_t2v": "direct_t2v",
        }
        seed_image = prev_last_frame if (spec.continue_from_prev and prev_last_frame is not None) else None
        generate_chained_ai_clip(
            prompt=spec.visual_prompt,
            ai_w=ai_w,
            ai_h=ai_h,
            target_duration=prepared.scene_duration,
            negative_prompt=spec.negative_prompt,
            first_image=seed_image,
            hf_token=hf_token,
            seed=spec.seed,
            ai_mode="keyframe_i2v" if seed_image is not None else ai_mode_map.get(source, "keyframe_i2v"),
            camera_motion=ken_burns_motion,
            work_dir=work_dir,
            output_path=raw_clip,
            fallback_image=prev_last_frame,
        )
        ai_clip = True

    return fit_clip_to_exact_duration(
        raw_clip,
        fitted_clip,
        target_duration=prepared.scene_duration,
        width=width,
        height=height,
        tail_pad_sec=tail_pad_sec,
        enhance=ai_clip and not hf_ai_video.LAST_CLIP_USED_FALLBACK,
    )


def _ass_time(seconds: float) -> str:
    s = max(0.0, seconds)
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = s % 60
    return f"{hrs}:{mins:02d}:{secs:05.2f}"


def _escape_ass(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def build_ass_subtitles(
    prepared_scenes: list[PreparedScene],
    *,
    width: int,
    height: int,
    language: str,
    style: str,
    position: str,
    font_size: int,
    text_color: str,
    accent_color: str,
    stroke_color: str,
    stroke_width: float,
    bg_enabled: bool,
    bg_color: str,
) -> str:
    """Build pixel-accurate ASS subtitles synced to exact per-scene word timings."""
    font_name = "Noto Sans Devanagari" if language == "hi" else "DejaVu Sans"
    scaled_size = int(round(font_size * (width / 1080.0)))
    scaled_size = max(28, min(130, scaled_size))

    align_map = {
        "top": (8, int(height * 0.12)),
        "center": (5, 20),
        "two_thirds_bottom": (2, int(height * 0.22)),
        "bottom": (2, int(height * 0.08)),
    }
    alignment, margin_v = align_map.get(position, align_map["two_thirds_bottom"])

    primary = hex_to_ass_bgr(text_color, "00")
    highlight = hex_to_ass_bgr(accent_color, "00")
    outline = hex_to_ass_bgr(stroke_color, "00")
    back = hex_to_ass_bgr(bg_color, "44") if (bg_enabled or style == "pill_box") else "&H80000000"
    border_style = 3 if (bg_enabled or style == "pill_box") else 1
    outline_w = max(0.0, stroke_width)

    header = "\n".join([
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{scaled_size},{primary},{highlight},{outline},{back},"
        f"-1,0,0,0,100,100,0,0,{border_style},{outline_w:.1f},1,{alignment},64,64,{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])

    events: list[str] = []
    timeline_offset = 0.0

    for ps in prepared_scenes:
        words = ps.word_timings
        if not words:
            timeline_offset += ps.scene_duration
            continue

        if style == "viral_pop":
            # 1-2 word punchy pop captions
            chunk_size = 2 if len(words) > 3 else 1
            for i in range(0, len(words), chunk_size):
                chunk = words[i : i + chunk_size]
                st = timeline_offset + chunk[0].start
                en = timeline_offset + chunk[-1].end
                txt = _escape_ass(" ".join(w.text for w in chunk))
                pop_tag = r"{\fscx86\fscy86\t(0,90,\fscx108\fscy108)\t(90,170,\fscx100\fscy100)}"
                events.append(f"Dialogue: 0,{_ass_time(st)},{_ass_time(en)},Default,,0,0,0,,{pop_tag}{txt}")
        elif style in {"karaoke_highlight", "flow_cinematic"}:
            # Group into 4-word balanced phrases, highlighting active word in real time
            group_size = 4
            for i in range(0, len(words), group_size):
                group = words[i : i + group_size]
                for active_idx, active_word in enumerate(group):
                    st = timeline_offset + active_word.start
                    en = timeline_offset + (
                        group[active_idx + 1].start if active_idx + 1 < len(group) else active_word.end
                    )
                    if en <= st:
                        en = st + 0.06
                    rendered_tokens: list[str] = []
                    for j, gw in enumerate(group):
                        safe_w = _escape_ass(gw.text)
                        if j == active_idx:
                            rendered_tokens.append(f"{{\\c{highlight}\\fscx106\\fscy106}}{safe_w}{{\\c{primary}\\fscx100\\fscy100}}")
                        else:
                            rendered_tokens.append(safe_w)
                    events.append(
                        f"Dialogue: 0,{_ass_time(st)},{_ass_time(en)},Default,,0,0,0,,{' '.join(rendered_tokens)}"
                    )
        else:
            # pill_box / clean_sentence: show phrase lines (~6 words each)
            group_size = 6
            for i in range(0, len(words), group_size):
                group = words[i : i + group_size]
                st = timeline_offset + group[0].start
                en = timeline_offset + group[-1].end
                txt = _escape_ass(" ".join(w.text for w in group))
                events.append(f"Dialogue: 0,{_ass_time(st)},{_ass_time(en)},Default,,0,0,0,,{txt}")

        timeline_offset += ps.scene_duration

    return header + "\n" + "\n".join(events) + "\n"


def resolve_bgm_file(repo_root: Path, requested_track: str = "") -> Path | None:
    """Find a user-supplied BGM audio file inside assets/bgm/ if available."""
    bgm_dir = (repo_root / "assets" / "bgm").resolve()
    if not bgm_dir.is_dir():
        return None
    allowed = {".mp3", ".wav", ".m4a", ".ogg"}
    if requested_track:
        clean = Path(requested_track.strip()).name
        cand = (bgm_dir / clean).resolve()
        if cand.parent == bgm_dir and cand.is_file() and cand.suffix.lower() in allowed:
            return cand
    tracks = sorted(p for p in bgm_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed)
    return tracks[0] if tracks else None


def mix_bgm_if_enabled(
    *,
    ffmpeg: str,
    voice_wav: Path,
    total_duration: float,
    bgm_enabled: bool,
    bgm_volume: float,
    repo_root: Path,
    requested_track: str,
    work_dir: Path,
) -> Path:
    """Mix subtle background music under narration without shifting timing."""
    if not bgm_enabled or bgm_volume <= 0.001:
        return voice_wav

    bgm_file = resolve_bgm_file(repo_root, requested_track)
    mixed_wav = work_dir / "mixed_audio.wav"
    vol = clamp_float(bgm_volume, 0.14, 0.01, 0.6)

    if bgm_file is not None:
        cmd = [
            ffmpeg, "-y",
            "-i", str(voice_wav),
            "-stream_loop", "-1", "-i", str(bgm_file),
            "-filter_complex",
            f"[1:a]atrim=0:{total_duration:.4f},volume={vol:.3f},afade=t=out:st={max(0.0, total_duration - 0.8):.3f}:d=0.8[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
            "-map", "[aout]", "-c:a", "pcm_s16le", str(mixed_wav),
        ]
    else:
        # Gentle warm ambient pad when no BGM file is stored in assets/bgm/
        pad_vol = vol * 0.25
        cmd = [
            ffmpeg, "-y",
            "-i", str(voice_wav),
            "-f", "lavfi", "-i", f"sine=f=130.81:d={total_duration:.4f}",
            "-f", "lavfi", "-i", f"sine=f=196.00:d={total_duration:.4f}",
            "-f", "lavfi", "-i", f"sine=f=261.63:d={total_duration:.4f}",
            "-filter_complex",
            f"[1:a][2:a][3:a]amix=inputs=3:normalize=0,lowpass=f=420,volume={pad_vol:.4f},"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={max(0.0, total_duration - 0.8):.3f}:d=0.8[bgm];"
            f"[0:a][bgm]amix=inputs=2:duration=first:normalize=0[aout]",
            "-map", "[aout]", "-c:a", "pcm_s16le", str(mixed_wav),
        ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return mixed_wav
    except Exception as exc:
        print(f"Warning: BGM mix skipped ({exc}); keeping clean narration.", file=sys.stderr)
        return voice_wav


def assemble_final_video(
    prepared_scenes: list[PreparedScene],
    *,
    output_file: Path,
    width: int,
    height: int,
    language: str,
    subtitle_enabled: bool,
    subtitle_style: str,
    subtitle_position: str,
    font_size: int,
    text_color: str,
    accent_color: str,
    stroke_color: str,
    stroke_width: float,
    bg_enabled: bool,
    bg_color: str,
    transition_dur: float,
    bgm_enabled: bool,
    bgm_volume: float,
    bgm_track: str,
    repo_root: Path,
    work_dir: Path,
) -> Path:
    """Concatenate exact-timed clips and narration with 0ms drift and optional ASS subtitles."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required.")

    # 1. Concatenate exact scene audio tracks sequentially
    audio_list = work_dir / "audio_concat.txt"
    audio_list.write_text(
        "\n".join(f"file '{ps.audio_path.as_posix()}'" for ps in prepared_scenes) + "\n",
        encoding="utf-8",
    )
    merged_audio = work_dir / "merged_audio.wav"
    subprocess.run(
        [
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(audio_list),
            "-c:a", "pcm_s16le", str(merged_audio),
        ],
        check=True,
    )
    total_dur = sum(ps.scene_duration for ps in prepared_scenes)
    final_audio = mix_bgm_if_enabled(
        ffmpeg=ffmpeg,
        voice_wav=merged_audio,
        total_duration=total_dur,
        bgm_enabled=bgm_enabled,
        bgm_volume=bgm_volume,
        repo_root=repo_root,
        requested_track=bgm_track,
        work_dir=work_dir,
    )

    # 2. Concatenate or xfade video tracks keeping cumulative offsets aligned to audio
    merged_video = work_dir / "merged_video.mp4"
    if len(prepared_scenes) == 1:
        shutil.copy2(prepared_scenes[0].video_path, merged_video)
    else:
        use_xfade = transition_dur > 0 and any(
            XFADE_MAP.get(ps.spec.transition, "") for ps in prepared_scenes[:-1]
        )
        if not use_xfade:
            video_list = work_dir / "video_concat.txt"
            video_list.write_text(
                "\n".join(f"file '{ps.video_path.as_posix()}'" for ps in prepared_scenes) + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(video_list),
                    "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                    str(merged_video),
                ],
                check=True,
            )
        else:
            cmd = [ffmpeg, "-y"]
            for ps in prepared_scenes:
                cmd.extend(["-i", str(ps.video_path)])
            filter_parts: list[str] = []
            prev_label = "[0:v]"
            cum_offset = 0.0
            for idx in range(len(prepared_scenes) - 1):
                cum_offset += prepared_scenes[idx].scene_duration
                xf_name = XFADE_MAP.get(prepared_scenes[idx].spec.transition, "fade") or "fade"
                out_label = f"[v{idx + 1}]" if idx + 1 < len(prepared_scenes) - 1 else "[vout]"
                filter_parts.append(
                    f"{prev_label}[{idx + 1}:v]xfade=transition={xf_name}:duration={transition_dur:.3f}:offset={cum_offset:.3f}{out_label}"
                )
                prev_label = out_label
            cmd.extend([
                "-filter_complex", ";".join(filter_parts),
                "-map", "[vout]",
                "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                str(merged_video),
            ])
            subprocess.run(cmd, check=True)

    # 3. Mux video + exact narration (+ BGM) + burn ASS subtitles if enabled
    output_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-i", str(merged_video), "-i", str(final_audio)]

    if subtitle_enabled:
        ass_text = build_ass_subtitles(
            prepared_scenes,
            width=width,
            height=height,
            language=language,
            style=subtitle_style,
            position=subtitle_position,
            font_size=font_size,
            text_color=text_color,
            accent_color=accent_color,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            bg_enabled=bg_enabled,
            bg_color=bg_color,
        )
        ass_path = work_dir / "captions.ass"
        ass_path.write_text(ass_text, encoding="utf-8")
        escaped_ass = ass_path.as_posix().replace(":", "\\:")
        cmd.extend(["-vf", f"ass='{escaped_ass}'"])

    cmd.extend([
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(output_file),
    ])
    subprocess.run(cmd, check=True)
    return output_file


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FlowStudio exact scene & strict timing renderer.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--video-topic", default="")
    parser.add_argument("--video-language", choices=["en", "hi"], default="en")
    parser.add_argument("--voice-name", default="")
    parser.add_argument("--video-aspect", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--subtitle-enabled", default="true")
    parser.add_argument("--subtitle-style", default="karaoke_highlight")
    parser.add_argument("--video-transition", default="fade")
    parser.add_argument("--voice-rate", default="1.05")
    parser.add_argument("--bgm-enabled", default="true")
    parser.add_argument("--extra-options", default="{}")
    parser.add_argument("--output-file", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    extra_opts = json.loads(args.extra_options or "{}")
    if not isinstance(extra_opts, dict):
        raise ValueError("extra_options must be a JSON object.")

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    hf_token = hf_ai_video.read_hf_token()
    hf_ai_video.check_hf_token(hf_token)
    pixabay_key = os.environ.get("PIXABAY_API_KEY", "").strip()
    pexels_key = os.environ.get("PEXELS_API_KEY", "").strip()

    width, height = OUTPUT_RESOLUTIONS.get(args.video_aspect, OUTPUT_RESOLUTIONS["9:16"])
    voice = resolve_voice(args.video_language, args.voice_name)
    voice_rate = clamp_float(extra_opts.get("voice_rate", args.voice_rate), 1.05, 0.6, 1.8)
    pause_after = clamp_float(extra_opts.get("pause_after_sec"), 0.15, 0.0, 1.5)
    strict_fit = str(extra_opts.get("strict_timing_fit", "auto_speed") or "auto_speed")
    transition_dur = clamp_float(extra_opts.get("transition_duration"), 0.30, 0.0, 0.8)

    scenes = resolve_storyboard(
        topic=args.video_topic,
        language=args.video_language,
        extra_opts=extra_opts,
        gemini_api_key=gemini_key,
    )
    if not scenes:
        print("Error: No scenes could be resolved from prompt or storyboard.", file=sys.stderr)
        return 1

    distribute_action_beats(scenes)
    total_target = clamp_float(extra_opts.get("total_duration_sec"), 0.0, 0.0, 120.0)
    if total_target > 0:
        apply_total_duration(scenes, total_target)
        print(f"Target total length: {total_target:.1f}s across {len(scenes)} scene(s).")

    voice = pick_voice(
        args.video_language,
        args.voice_name,
        str(extra_opts.get("voice_gender", "auto")),
        " ".join([args.video_topic] + [sc.visual_prompt for sc in scenes]),
    )
    print(f"Resolved {len(scenes)} scene(s) ({args.video_aspect} -> {width}x{height}, voice={voice})...")
    with tempfile.TemporaryDirectory() as tmpdir:
        work = Path(tmpdir)
        prepared: list[PreparedScene] = []
        for s in scenes:
            print(f"\n[Scene {s.index}/{len(scenes)}] mode={s.duration_mode} source={s.visual_source}")
            print(f"  Narration ({len(s.narration.split())} words): {s.narration[:120]}")
            print(f"  Visual prompt: {s.visual_prompt[:140]}")
            ps = prepare_scene_audio_and_timing(
                s,
                voice=voice,
                voice_rate=voice_rate,
                pause_after=pause_after,
                strict_timing_fit=strict_fit,
                work_dir=work,
            )
            print(f"  Exact timing: audio={ps.audio_duration:.2f}s -> scene={ps.scene_duration:.2f}s")
            prepared.append(ps)

        engine = str(extra_opts.get("video_engine", "hf") or "hf").strip().lower()
        if engine not in {"hf", "kaggle", "premium"}:
            engine = "hf"
        print(f"Video engine: {engine}")
        kaggle_clips: dict[int, Path] = {}
        if engine == "kaggle":
            kaggle_clips = run_kaggle_batch(
                prepared,
                repo_root=args.repo_root.resolve(),
                aspect=args.video_aspect,
                work_dir=work,
                model=str(extra_opts.get("kaggle_model", "ltx") or "ltx"),
            )

        prev_last_frame: Path | None = None
        for idx, ps in enumerate(prepared):
            is_last = idx == len(prepared) - 1
            has_xfade = not is_last and bool(XFADE_MAP.get(ps.spec.transition, ""))
            pad = transition_dur if (has_xfade and transition_dur > 0) else 0.0
            ps.video_path = produce_scene_video(
                ps,
                aspect=args.video_aspect,
                width=width,
                height=height,
                hf_token=hf_token,
                pixabay_key=pixabay_key,
                pexels_key=pexels_key,
                repo_root=args.repo_root.resolve(),
                tail_pad_sec=pad,
                work_dir=work,
                prev_last_frame=prev_last_frame,
                engine=engine,
                precomputed=kaggle_clips.get(ps.spec.index),
            )
            if not is_last:
                prev_last_frame = extract_last_frame(ps.video_path, work / f"scene_{ps.spec.index}_last.jpg")

        sub_enabled = str(args.subtitle_enabled).strip().lower() in {"1", "true", "yes", "on"}
        sub_style = str(extra_opts.get("subtitle_style", args.subtitle_style) or "karaoke_highlight")
        sub_pos = str(extra_opts.get("subtitle_position", "two_thirds_bottom") or "two_thirds_bottom")
        font_size = clamp_int(extra_opts.get("font_size"), 68, 28, 120)
        text_color = sanitize_hex(extra_opts.get("text_fore_color"), "#FFFFFF")
        accent_color = sanitize_hex(extra_opts.get("accent_color"), "#22D3EE")
        stroke_color = sanitize_hex(extra_opts.get("stroke_color"), "#000000")
        stroke_width = clamp_float(extra_opts.get("stroke_width"), 2.5, 0.0, 8.0)
        bg_enabled = bool(extra_opts.get("subtitle_background_enabled", False))
        bg_color = sanitize_hex(extra_opts.get("subtitle_background_color"), "#000000")
        bgm_enabled = str(extra_opts.get("bgm_enabled", args.bgm_enabled)).strip().lower() in {"1", "true", "yes", "on"}
        bgm_volume = clamp_float(extra_opts.get("bgm_volume"), 0.14, 0.0, 0.6)
        bgm_track = str(extra_opts.get("bgm_track", "") or "")

        assemble_final_video(
            prepared,
            output_file=args.output_file,
            width=width,
            height=height,
            language=args.video_language,
            subtitle_enabled=sub_enabled,
            subtitle_style=sub_style,
            subtitle_position=sub_pos,
            font_size=font_size,
            text_color=text_color,
            accent_color=accent_color,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            bg_enabled=bg_enabled,
            bg_color=bg_color,
            transition_dur=transition_dur,
            bgm_enabled=bgm_enabled,
            bgm_volume=bgm_volume,
            bgm_track=bgm_track,
            repo_root=args.repo_root.resolve(),
            work_dir=work,
        )

    total_dur = sum(ps.scene_duration for ps in prepared)
    if (
        hf_ai_video.AI_CLIPS == 0
        and hf_ai_video.STILL_CLIPS > 0
        and not bool(extra_opts.get("allow_still_fallback", False))
    ):
        wait = f" Free ZeroGPU quota resets in about {hf_ai_video.RETRY_HINT} (h:mm:ss)." if hf_ai_video.RETRY_HINT else ""
        print(
            "::error::No real AI motion was generated: every clip would be only a zoom on the photo."
            + wait
            + " Retry later, add HF PRO, or choose the Premium (Kling) engine. "
            "Set allow_still_fallback=true in options to publish such a video anyway.",
            file=sys.stderr,
        )
        return 1
    size_mb = args.output_file.stat().st_size / (1024 * 1024)
    print(f"\nRendered FlowStudio video: {args.output_file} ({len(prepared)} scenes, {total_dur:.2f}s, {size_mb:.2f} MB)")

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"video_path={args.output_file.resolve()}\n")
            fh.write(f"video_size_mb={size_mb:.2f}\n")
            fh.write(f"total_duration={total_dur:.2f}\n")
            fh.write(f"scene_count={len(prepared)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
