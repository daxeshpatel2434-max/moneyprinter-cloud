# Cloud Reels Studio

Generate pro-quality Reels, YouTube Shorts, landscape videos, or square videos **100% free in the cloud** using [`harry0703/MoneyPrinterTurbo`](https://github.com/harry0703/MoneyPrinterTurbo), **GitHub Actions**, and a built-in **GitHub Pages Web Studio** — zero local PC CPU/GPU usage.

## Features

- **Cloud Web Studio (`docs/index.html`)** — One visual dashboard with live caption preview, all controls, direct one-click cloud trigger, and inline MP4 video preview gallery.
- **Pro Quality Captions** — Presets: `viral_pop` (word-by-word + `pop_spring` bounce), `pill_box` (dark rounded pill), `clean_sentence`, plus full color/size/position/outline control.
- **CC On / Off Toggle** — Disable subtitles cleanly (`--no-subtitle-enabled`) anytime.
- **UGC Local Clips Mode** — Drop your own `.mp4` / `.mov` / `.webm` clips into `assets/ugc/` to edit them with AI script, Edge TTS voiceover, captions, transitions, and music.
- **Free Stock Footage** — Auto-selects **Pixabay** (recommended), **Pexels**, or **Coverr**.
- **Direct MP4 Preview & Download** — Every rendered `final-1.mp4` is uploaded as a **GitHub Release** (streamable right inside the Studio!) and as a GitHub Actions Artifact.

## Project Structure

```text
.
├── .github/workflows/generate-video.yml   # Manual GitHub Actions workflow + Release publisher
├── assets/ugc/README.md                   # Drop real UGC .mp4 clips here
├── docs/
│   ├── index.html                         # GitHub Pages Cloud Reels Studio UI
│   └── .nojekyll
├── scripts/
│   ├── generate_config.py                 # Generates validated config.toml from secrets
│   └── run_generator.py                   # Pro headless wrapper for MoneyPrinterTurbo cli.py
├── tests/
│   └── test_generate_config.py            # Unit tests
└── README.md
```

## GitHub Secrets Required

Add these in **Settings → Secrets and variables → Actions**:

1. **`GEMINI_API_KEY`** — Free key from [Google AI Studio](https://aistudio.google.com/app/apikey) (uses `gemini-3.5-flash-lite`).
2. **One free stock-video key:**
   - **`PIXABAY_API_KEY`** *(recommended)* — [Pixabay API Docs](https://pixabay.com/api/docs/)
   - **`PEXELS_API_KEY`** — [Pexels API](https://www.pexels.com/api/)
   - **`COVERR_API_KEY`** — [Coverr Developers](https://coverr.co/developers?ctx=header_navigation)
3. **`HF_TOKEN`** *(optional, recommended for direct AI video)* — Hugging Face access token to reduce ZeroGPU quota limits. Add it under the same Actions secrets page; without it, generation may fail when anonymous ZeroGPU quota is exhausted.

## Enabling the Cloud Reels Studio (GitHub Pages)

1. Go to **Settings → Pages**.
2. Under **Build and deployment → Source**, choose **Deploy from a branch**.
3. Branch: **`main`**, Folder: **`/docs`**, then click **Save**.
4. Open `https://<your-username>.github.io/<repo-name>/`!

> [!TIP]
> To trigger renders directly from the Studio's **Generate on Cloud** button, create a [fine-grained Personal Access Token](https://github.com/settings/personal-access-tokens/new) scoped **only to this repo** with **`Actions: Read and write`**. The token is stored only in your browser's `localStorage`; your Gemini and Pixabay keys stay encrypted in GitHub Secrets.

## Local Tests

```bash
python -m unittest discover -s tests -v
```
