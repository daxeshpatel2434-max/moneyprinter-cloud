# FlowStudio Cloud (`moneyprinter-cloud`)

Generate **Google Flow & Google Vids-style** AI videos, Reels, YouTube Shorts, and widescreen cinema **100% free in the cloud** using **GitHub Actions** and **GitHub Pages** — zero local PC CPU/GPU usage.

## Key Features

- **Exact Prompt-Matched Scene Generation (`scripts/flow_director.py` & `scripts/hf_ai_video.py`)**
  - **Keyframe-First AI Cinema (Default)**: Generates prompt-accurate keyframes via `FLUX.1-schnell` / `SD 3.5 Turbo`, then animates each exact keyframe via `Wan 2.2 I2V` (with smooth 2.5D Ken Burns fallback if ZeroGPU video quota limits hit) — eliminating random or unrelated visuals.
  - **Exact Stock Footage Mode**: Searches Pixabay/Pexels per scene using scene-matched keywords and aspect ratio without random shuffling.
  - **UGC / Reference Animator**: Animate uploaded photos/clips from `assets/ugc/` per scene.
- **Strict Word-for-Word Script Fidelity**
  - With **Strict Word-for-Word Script** enabled, narration text is locked verbatim — Gemini is only used as a literal visual scene director and never alters a spoken word.
- **Strict Per-Scene Timing & Zero-Drift Sync**
  - Synthesizes each scene with Edge TTS, extracts exact `WordBoundary` timestamps, measures audio duration via `ffprobe`, and trims/pads/crossfades every video clip and `.ass` caption cue (`karaoke_highlight`, `flow_cinematic`, `viral_pop`, `pill_box`, `clean_sentence`) with `0ms` cumulative drift.
- **Google Flow / Vids Web Studio (`docs/index.html`)**
  - Interactive scene-by-scene storyboard cards, proportional timeline track, live browser storyboard playback preview, seed lock, and one-click GitHub Actions trigger + inline GitHub Releases video gallery.

## Project Structure

```text
.
├── .github/workflows/generate-video.yml   # Cloud runner workflow (FlowStudio + legacy modes)
├── assets/ugc/                            # Optional uploaded UGC photos/videos
├── docs/
│   ├── index.html                         # FlowStudio Cloud web studio (GitHub Pages)
│   └── .nojekyll
├── scripts/
│   ├── flow_director.py                   # Exact scene, word-for-word script & strict timing engine
│   ├── hf_ai_video.py                     # FLUX keyframe + Wan 2.2 I2V / LTX / Ken Burns helper
│   ├── generate_config.py                 # Legacy MoneyPrinterTurbo config generator
│   └── run_generator.py                   # Legacy MoneyPrinterTurbo headless wrapper
├── tests/
│   ├── test_flow_director.py
│   ├── test_generate_config.py
│   └── test_hf_ai_video.py
└── README.md
```

## GitHub Secrets (Settings → Secrets and variables → Actions)

- **`GEMINI_API_KEY`** *(recommended)* — Used only to generate literal visual prompts for scenes without overwriting your locked script.
- **`HF_TOKEN`** *(recommended)* — Hugging Face token for higher ZeroGPU quota on `FLUX.1-schnell` and `Wan 2.2`.
- **`PIXABAY_API_KEY` / `PEXELS_API_KEY`** *(optional)* — Needed only for `Exact Stock Footage` or legacy stock mode.

## Local Tests

```bash
python -m unittest discover -s tests -v
```
