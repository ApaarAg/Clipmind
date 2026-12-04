# ClipMind — Multimodal Video & Audio Understanding Assistant

ClipMind is a multimodal pipeline for video ingestion, automatic speech recognition (Whisper), visual-language frame understanding (Qwen2-VL / Qwen2.5-VL), and evaluation. See [video-audio-assistant-roadmap.md](video-audio-assistant-roadmap.md) for the full 4-week architecture and fine-tuning/deployment plan.

## Repository Structure

```text
clipminds/
├── app/
│   ├── __init__.py
│   ├── api.py                # FastAPI backend (/health, /process, /upload, /videos, /search, /chat)
│   └── ui.py                 # Gradio interactive web UI
├── configs/
│   └── default.yaml          # Central model, ingestion, and evaluation settings
├── data/
│   ├── raw_videos/           # Downloaded source .mp4 videos
│   ├── audio/                # Extracted 16kHz mono .wav files
│   ├── frames/               # Sampled .jpg video frames + manifest.json
│   └── processed/            # Prepared JSONL training manifests
├── notebooks/
│   ├── 01_test_ingestion.py  # Sample ingestion script 1
│   ├── 02_test_ingestion.py  # Sample ingestion script 2
│   ├── 02_baseline_asr.py    # Baseline Whisper WER evaluation on LibriSpeech
│   └── 03_baseline_vlm.py    # Baseline Qwen2-VL frame description test
├── src/
│   ├── __init__.py
│   ├── ingest.py             # yt-dlp download + ffmpeg audio/frame extraction + manifest
│   ├── asr.py                # Whisper (baseline + HF/PEFT LoRA) loading & transcription
│   ├── vlm.py                # Qwen2-VL / Qwen2.5-VL loading & frame captioning
│   ├── eval.py               # WER normalization, evaluation, and latency helpers
│   ├── dataset.py            # JSONL manifest builders for ASR & VLM fine-tuning
│   ├── train_asr.py          # Whisper-small LoRA fine-tuning script
│   ├── train_vlm.py          # Qwen2-VL-2B 4-bit QLoRA fine-tuning script
│   ├── optimize.py           # INT8/4-bit quantization & benchmark report helpers
│   └── pipeline.py           # Multimodal alignment, chaptering, search & RAG Q&A
├── tests/
│   ├── test_core.py
│   └── test_pipeline_and_training.py
├── .dockerignore
├── .env.example              # Environment variable template
├── Dockerfile                # Containerized FastAPI server
├── requirements.txt          # Python dependencies
└── video-audio-assistant-roadmap.md
```

## Setup

1. Install Python dependencies in a virtual environment:
   ```bash
   python -m venv clipmind_env
   pip install -r requirements.txt
   ```
2. `ffmpeg` is handled automatically via `imageio-ffmpeg` (or a system `ffmpeg` on `PATH`).
3. Copy `.env.example` to `.env` and fill in `HF_TOKEN` / `WANDB_API_KEY` as needed.

## Quick Usage

Run scripts from the repository root:

```bash
python notebooks/01_test_ingestion.py
python notebooks/02_baseline_asr.py
python notebooks/03_baseline_vlm.py
```

Fine-tuning dry-runs, API, and UI:

```bash
python -m src.train_asr --dry-run --manifest data/processed/asr_train.jsonl
python -m src.train_vlm --dry-run --manifest data/processed/vlm_train.jsonl
uvicorn app.api:app --reload
python -m app.ui
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
```
