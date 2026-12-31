# Free Google Colab AI Video Studio

100% free backup for when Kaggle's T4 x2 GPU queue is busy or timed out — **no paid APIs needed**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/daxeshpatel2434-max/moneyprinter-cloud/blob/main/colab/free_wan22_colab.ipynb)

## Features
- **Google Drive model caching** (`/MyDrive/moneyprinter_cloud/models`) — models download only once.
- **Two free profiles**:
  - `wan22_5b_fast` (recommended for Colab Free 1× T4 — lower RAM, faster).
  - `wan22_14b_quality` (same Wan 2.2 14B pipeline as Kaggle Studio, runs with `--lowvram`).
- **5s or 10s duration** + **early Part 1 backup** (`video_*_part1.mp4` saved to Drive immediately after Part 1 finishes).
- **Photo-to-Video & Text-to-Video** (`9:16`, `16:9`, `1:1`) + optional Real-ESRGAN 1080p upscale.
- Outputs are saved to `/MyDrive/moneyprinter_cloud/outputs` and optionally auto-downloaded to your browser.
