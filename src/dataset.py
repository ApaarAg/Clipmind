"""Dataset preparation and weak-labeling manifest builders for ClipMind."""

import json
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def clean_transcript_text(text: str) -> str:
    """Normalize whitespace and strip empty artifacts from transcript strings."""
    return " ".join(text.strip().split())


def build_asr_manifest(
    records: Iterable[dict],
    out_path: str | Path = DEFAULT_PROCESSED_DIR / "asr_train.jsonl",
) -> Path:
    """Write a cleaned JSONL manifest of {audio_path, text} records for Whisper LoRA."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with target.open("w", encoding="utf-8") as fh:
        for rec in records:
            audio_path = str(rec.get("audio_path", "")).strip()
            text = clean_transcript_text(str(rec.get("text", "")))
            if not audio_path or not text:
                continue
            fh.write(json.dumps({"audio_path": audio_path, "text": text}) + "\n")
            count += 1

    if count == 0:
        raise ValueError("No valid ASR records were provided to build_asr_manifest.")
    return target


def build_vlm_manifest(
    records: Iterable[dict],
    out_path: str | Path = DEFAULT_PROCESSED_DIR / "vlm_train.jsonl",
) -> Path:
    """Write a cleaned JSONL manifest of {image_path, prompt, response} for VLM QLoRA."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with target.open("w", encoding="utf-8") as fh:
        for rec in records:
            image_path = str(rec.get("image_path", "")).strip()
            prompt = clean_transcript_text(
                str(rec.get("prompt", "Describe what is happening in this image."))
            )
            response = clean_transcript_text(str(rec.get("response", "")))
            if not image_path or not response:
                continue
            fh.write(
                json.dumps(
                    {
                        "image_path": image_path,
                        "prompt": prompt,
                        "response": response,
                    }
                )
                + "\n"
            )
            count += 1

    if count == 0:
        raise ValueError("No valid VLM records were provided to build_vlm_manifest.")
    return target


def load_jsonl_manifest(path: str | Path) -> list[dict]:
    """Load records from a JSONL manifest file."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Manifest file not found: {src}")
    with src.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
