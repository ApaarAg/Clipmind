"""Multimodal orchestration: alignment, chaptering, timestamp search, and RAG Q&A (Week 4)."""

from collections import Counter
from functools import lru_cache
import math
import re
from pathlib import Path
import threading
from typing import Any, Callable

_MODEL_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _get_cached_asr(model_size: str = "small"):
    try:
        from src.asr import load_faster_whisper_model

        return load_faster_whisper_model(model_size)
    except ImportError:
        from src.asr import load_whisper_model

        return load_whisper_model(model_size)


@lru_cache(maxsize=2)
def _get_cached_vlm(model_name: str = "Qwen/Qwen2-VL-2B-Instruct"):
    from src.vlm import load_vlm

    return load_vlm(model_name)


def sample_frames(
    frames: list[dict[str, Any]],
    max_frames: int | None = 60,
) -> list[dict[str, Any]]:
    """Uniformly subsample frames when a video exceeds max_frames."""
    if max_frames is None or max_frames <= 0 or len(frames) <= max_frames:
        return frames
    if max_frames == 1:
        return [frames[0]]
    step = (len(frames) - 1) / (max_frames - 1)
    indices = sorted({round(i * step) for i in range(max_frames)})
    return [frames[i] for i in indices]


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def align_transcript_and_scenes(
    segments: list[dict[str, Any]],
    scenes: list[dict[str, Any]],
    window_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Align timestamped ASR segments and VLM frame descriptions into time-windowed chunks."""
    if window_sec <= 0:
        raise ValueError(f"window_sec must be positive, got {window_sec}")

    max_time = 0.0
    for seg in segments:
        max_time = max(max_time, float(seg.get("end", seg.get("start", 0.0))))
    for scene in scenes:
        max_time = max(max_time, float(scene.get("timestamp_sec", 0.0)))

    if not segments and not scenes:
        return []

    num_buckets = max(1, math.ceil((max_time + 1e-6) / window_sec))
    buckets: list[dict[str, Any]] = [
        {
            "start_sec": round(i * window_sec, 2),
            "end_sec": round((i + 1) * window_sec, 2),
            "transcript": [],
            "scenes": [],
        }
        for i in range(num_buckets)
    ]

    for seg in segments:
        start = float(seg.get("start", 0.0))
        idx = min(num_buckets - 1, max(0, int(start // window_sec)))
        text = str(seg.get("text", "")).strip()
        if text:
            buckets[idx]["transcript"].append(text)

    for scene in scenes:
        ts = float(scene.get("timestamp_sec", 0.0))
        idx = min(num_buckets - 1, max(0, int(ts // window_sec)))
        desc = str(scene.get("description", "")).strip()
        if desc:
            buckets[idx]["scenes"].append(
                {
                    "timestamp_sec": ts,
                    "frame_path": scene.get("frame_path", ""),
                    "description": desc,
                }
            )

    chunks = []
    for bucket in buckets:
        transcript_text = " ".join(bucket["transcript"]).strip()
        scene_texts = [s["description"] for s in bucket["scenes"]]
        if not transcript_text and not scene_texts:
            continue
        chunks.append(
            {
                "start_sec": bucket["start_sec"],
                "end_sec": bucket["end_sec"],
                "timestamp_label": f"{format_timestamp(bucket['start_sec'])} - {format_timestamp(bucket['end_sec'])}",
                "transcript": transcript_text,
                "scenes": bucket["scenes"],
                "combined_text": f"Transcript: {transcript_text}\nVisuals: {' '.join(scene_texts)}".strip(),
            }
        )
    return chunks


def generate_chapters(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate timestamped chapters and summaries from aligned multimodal chunks."""
    chapters = []
    for idx, chunk in enumerate(chunks, start=1):
        base_text = chunk.get("transcript") or (
            chunk["scenes"][0]["description"] if chunk.get("scenes") else "Scene"
        )
        words = base_text.split()
        title = " ".join(words[:8]) + ("..." if len(words) > 8 else "")
        chapters.append(
            {
                "chapter": idx,
                "start_sec": chunk["start_sec"],
                "end_sec": chunk["end_sec"],
                "timestamp": format_timestamp(chunk["start_sec"]),
                "title": title,
                "summary": chunk.get("combined_text", base_text),
            }
        )
    return chapters


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def search_chunks(
    chunks: list[dict[str, Any]],
    query: str,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve the top-k multimodal chunks matching a query using token overlap scoring."""
    if not query.strip() or not chunks:
        return []

    q_tokens = Counter(_tokenize(query))
    if not q_tokens:
        return []

    scored: list[tuple[float, dict[str, Any]]] = []
    for chunk in chunks:
        c_tokens = Counter(_tokenize(chunk.get("combined_text", "")))
        overlap = sum(min(q_tokens[t], c_tokens[t]) for t in q_tokens)
        if overlap > 0:
            norm = math.sqrt(sum(v * v for v in c_tokens.values())) or 1.0
            scored.append((overlap / norm, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {**chunk, "score": round(score, 4)}
        for score, chunk in scored[:top_k]
    ]


def answer_question(
    chunks: list[dict[str, Any]],
    question: str,
    top_k: int = 3,
    generator_fn: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Answer a question over processed video chunks using RAG retrieval."""
    matches = search_chunks(chunks, question, top_k=top_k)
    if not matches:
        return {
            "answer": "No relevant moments were found in the video for that question.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[{m['timestamp_label']}]\n{m['combined_text']}" for m in matches
    )
    if generator_fn is not None:
        answer = generator_fn(context, question)
    else:
        top = matches[0]
        answer = (
            f"Most relevant moment at {top['timestamp_label']}: "
            f"{top.get('transcript') or top['combined_text']}"
        )

    return {
        "answer": answer,
        "sources": [
            {
                "timestamp_label": m["timestamp_label"],
                "start_sec": m["start_sec"],
                "score": m["score"],
            }
            for m in matches
        ],
    }


def process_video(
    url_or_path: str | Path,
    asr_fn: Callable[[str], dict] | None = None,
    vlm_fn: Callable[[str], str] | None = None,
    fps: float = 1 / 3,
    window_sec: float = 30.0,
    max_frames: int | None = 60,
) -> dict[str, Any]:
    """Run the full multimodal pipeline (ingest -> ASR -> VLM -> align -> chapters)."""
    from src.ingest import ingest_video

    ingested = ingest_video(url_or_path, fps=fps)

    if asr_fn is None:
        import os
        import torch
        from src.asr import transcribe

        default_size = "small" if torch.cuda.is_available() else "base"
        model_size = os.getenv("CLIPMIND_ASR_MODEL", default_size)
        with _MODEL_LOCK:
            asr_model = _get_cached_asr(model_size)
        asr_result = transcribe(asr_model, ingested["audio_path"])
    else:
        asr_result = asr_fn(ingested["audio_path"])

    selected_frames = sample_frames(ingested["frames"], max_frames=max_frames)
    scenes: list[dict[str, Any]] = []
    if vlm_fn is None:
        from src.vlm import describe_frame

        with _MODEL_LOCK:
            vlm_model, vlm_processor = _get_cached_vlm("Qwen/Qwen2-VL-2B-Instruct")
        for frame in selected_frames:
            desc = describe_frame(vlm_model, vlm_processor, frame["frame_path"])
            scenes.append({**frame, "description": desc})
    else:
        for frame in selected_frames:
            desc = vlm_fn(frame["frame_path"])
            scenes.append({**frame, "description": desc})

    segments = asr_result.get("segments", [])
    chunks = align_transcript_and_scenes(segments, scenes, window_sec=window_sec)
    chapters = generate_chapters(chunks)

    return {
        "video_id": Path(ingested["video_path"]).stem,
        "video_path": ingested["video_path"],
        "audio_path": ingested["audio_path"],
        "transcript_text": asr_result.get("text", "").strip(),
        "segments": segments,
        "scenes": scenes,
        "chunks": chunks,
        "chapters": chapters,
    }
