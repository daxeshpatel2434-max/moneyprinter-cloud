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

## Free quality upgrades (no paid API)

- **Collage prompts auto-split**: a "Scene 1 / Scene 2 / Scene 3 ... Style:" prompt becomes one scene per panel; on-screen text overlays are removed and the `Style:` block is shared by all scenes.
- **Longer real AI motion**: scenes longer than ~4s are built from chained Wan 2.2 segments, each continuing from the previous last frame (max 3 per scene to save free quota).
- **Smoother, sharper output**: AI clips are motion-interpolated to 24fps and Lanczos-upscaled with light sharpening.
- **Gemini 404 fixed**: usable Gemini models are discovered via `ListModels` for your key (override with the `GEMINI_MODEL` env var).
- **Auto narration**: when voiceover is on and a scene has no text, Gemini writes a short line (never touches text you locked). Disable with `"auto_narration": false`.
- **Gender-matched voice**: leave voice blank and it picks a male/female Edge TTS voice from the prompt, or set `"voice_gender": "male" | "female"`.
- **Honest fallback**: if free HF quota runs out, the run shows a `::warning::` that the clip is only camera motion (Ken Burns), and `AnimateLCM-SVD` is tried first for real motion.

**Limits of free:** Hugging Face ZeroGPU clips are roughly 3.5s at 832x480 with a daily quota. Set `HF_TOKEN` for a larger quota. Kling/Veo-level realism, native speech and lip-sync need paid models.

## Video engines (pick in the studio: "Video Engine")

| Engine | Cost | Secrets (GitHub -> Settings -> Secrets -> Actions) | Notes |
|---|---|---|---|
| Hugging Face Wan 2.2 | free, daily GPU quota | `HF_TOKEN` (a real `hf_...` token) | ~5s clips, 480p |
| Kaggle GPU (LTX Video) | free, ~30 GPU h/week | `KAGGLE_USERNAME`, `KAGGLE_KEY` | experimental; needs a phone-verified Kaggle account; whole video renders in one GPU session; model can be set with `"kaggle_model": "wan5b"` |
| Premium Kling 2.5 Turbo (fal.ai) | paid per second | `FAL_KEY` | best quality, native 5s/10s clips; override models with `FAL_I2V_MODEL` / `FAL_T2V_MODEL` |

If Kaggle or the premium engine fails for any reason, the scene falls back to the free Hugging Face chain and the run log shows a `::warning::`.
Linked clips now continue from the previous clip's last frame (also when a reference photo is used) instead of restarting from the photo.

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
