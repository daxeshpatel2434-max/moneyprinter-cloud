# Cloud Automated Reels/Shorts Generator

Generate vertical Reels, YouTube Shorts, landscape videos, or square videos **100% free in the cloud** using [`harry0703/MoneyPrinterTurbo`](https://github.com/harry0703/MoneyPrinterTurbo) on **GitHub Actions** Ubuntu runners — no local GPU, CPU, or FFmpeg install needed.

## What You Get

- **Script generation**: Google Gemini (`gemini-3.5-flash-lite`) via your free AI Studio API key
- **Stock footage**: Free HD clips via **Pixabay** (recommended if Pexels signups are paused), **Pexels**, or **Coverr**
- **Voiceover**: Free Microsoft Edge TTS (English, Hindi, and more)
- **Subtitles**: Auto-synced Edge subtitles with `BeVietnamPro-Bold.ttf` (English) and `NotoSansDevanagari-Regular.ttf` (Hindi)
- **Background music**: Built-in royalty-free tracks (`--bgm-type random`)
- **Output**: Downloadable `final-1.mp4` uploaded as a GitHub Actions Artifact (retained for 14 days)

## Project Structure

```text
.
├── .github/workflows/generate-video.yml   # Manual GitHub Actions workflow
├── scripts/
│   ├── generate_config.py                 # Generates validated config.toml from secrets
│   └── run_generator.py                   # Headless wrapper for MoneyPrinterTurbo cli.py
├── tests/
│   └── test_generate_config.py            # Local unit tests for config & CLI command builder
└── README.md
```

## Step 1: Get Two Free API Keys

1. **`GEMINI_API_KEY`** — Create a free key at [Google AI Studio](https://aistudio.google.com/app/apikey).
2. **One free stock-video key** (add whichever one you have):
   - **`PIXABAY_API_KEY`** *(recommended — instant free key)* — Sign in at [Pixabay API Docs](https://pixabay.com/api/docs/) and copy the key shown under **Parameters → `key`**.
   - **`PEXELS_API_KEY`** — From [Pexels API](https://www.pexels.com/api/) *(note: Pexels occasionally pauses new key issuance)*.
   - **`COVERR_API_KEY`** — From [Coverr Developers](https://coverr.co/developers?ctx=header_navigation).

> [!TIP]
> You can pass multiple keys separated by commas (e.g., `key1,key2`) in any stock-video secret — `generate_config.py` splits them into the matching key list for automatic rotation. If more than one provider secret is set, priority order is `pexels` → `pixabay` → `coverr`.

## Step 2: Add GitHub Secrets

Push this folder to a GitHub repository (public repos get unlimited free GitHub Actions minutes; private repos get 2,000 free minutes/month).

Then add your secrets:

1. Open your repository on GitHub.
2. Go to **Settings** → **Secrets and variables** → **Actions**.
3. Click **New repository secret** and add:
   - Name: `GEMINI_API_KEY` → Value: your Gemini API key
   - Name: `PIXABAY_API_KEY` *(or `PEXELS_API_KEY` / `COVERR_API_KEY`)* → Value: your stock video API key

Never commit `config.toml` or paste API keys into workflow files.

## Step 3: Click "Run workflow"

1. Open the **Actions** tab in your GitHub repository.
2. Select **Generate Reel/Short** from the left sidebar.
3. Click **Run workflow** and fill in the inputs:

| Input | Required | Options / Default | Notes |
| --- | --- | --- | --- |
| `video_topic` | Yes | *(string)* | Example: `5 mind-blowing space facts` |
| `video_language` | Yes | `en` (default), `hi` | Picks `en-US`/`hi-IN` script language and matching subtitle font |
| `voice_name` | No | `en-AU-NatashaNeural-Female` | For Hindi, enter `hi-IN-MadhurNeural` (or leave blank to auto-match the selected language) |
| `video_aspect` | Yes | `9:16` (default), `16:9`, `1:1` | `9:16` for Reels/Shorts/TikTok, `16:9` for YouTube, `1:1` for feeds |

4. Click the green **Run workflow** button.
5. Wait for the **Render Reel on Ubuntu Cloud Runner** job to finish.

## Step 4: Download Your Video

1. Click into the completed workflow run under **Actions**.
2. Scroll down to the **Artifacts** section.
3. Download **`reel-<run_number>`** — unzip it to get **`final-1.mp4`**.

## Popular Free Edge TTS Voices

| Language | Voice Name |
| --- | --- |
| English (AU, Female) | `en-AU-NatashaNeural-Female` |
| English (US, Male) | `en-US-AndrewMultilingualNeural-Male` |
| English (US, Female) | `en-US-AvaMultilingualNeural-Female` |
| Hindi (IN, Male) | `hi-IN-MadhurNeural` |
| Hindi (IN, Female) | `hi-IN-SwaraNeural` |

> [!NOTE]
> MoneyPrinterTurbo automatically strips trailing `-Female` / `-Male` labels when calling Edge TTS, so both `en-AU-NatashaNeural-Female` and `hi-IN-MadhurNeural` work cleanly.

## Local Validation

You can verify the config generator and CLI wrapper locally with Python 3.11+ without installing MoneyPrinterTurbo or spending any secrets:

```bash
python -m unittest discover -s tests -v
```
