"""Evaluation and latency benchmarking utilities for ClipMind."""

import re
import time
from typing import Any, Callable, Sequence


def _default_normalize(text: str) -> str:
    """Fallback text normalizer when whisper.normalizers is unavailable."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(cleaned.split())


def get_text_normalizer() -> Callable[[str], str]:
    """Return Whisper's EnglishTextNormalizer if available, else a basic normalizer."""
    try:
        from whisper.normalizers import EnglishTextNormalizer

        return EnglishTextNormalizer()
    except ImportError:
        return _default_normalize


def compute_wer(
    references: Sequence[str],
    predictions: Sequence[str],
    normalize: bool = True,
    normalizer: Callable[[str], str] | None = None,
) -> float:
    """Compute Word Error Rate (WER) between reference and predicted transcripts."""
    if not references:
        raise ValueError("references must not be empty")
    if len(references) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(predictions)} predictions"
        )

    from jiwer import wer

    if normalize:
        norm_fn = normalizer or get_text_normalizer()
        refs = [norm_fn(r) for r in references]
        preds = [norm_fn(p) for p in predictions]
    else:
        refs = list(references)
        preds = list(predictions)

    return float(wer(refs, preds))


def benchmark_latency(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 1,
    runs: int = 3,
    **kwargs: Any,
) -> dict[str, float]:
    """Measure average, min, and max execution latency (in seconds) for a callable."""
    if runs <= 0:
        raise ValueError(f"runs must be positive, got {runs}")
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")

    for _ in range(warmup):
        fn(*args, **kwargs)

    timings: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(*args, **kwargs)
        timings.append(time.perf_counter() - start)

    return {
        "avg_sec": sum(timings) / len(timings),
        "min_sec": min(timings),
        "max_sec": max(timings),
    }
