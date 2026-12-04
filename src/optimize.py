"""Quantization and inference benchmarking utilities (Week 3)."""

from typing import Any, Callable

from src.eval import benchmark_latency


def get_quantization_config(mode: str = "4bit"):
    """Build a BitsAndBytesConfig for 'int8' or '4bit' quantization."""
    import torch
    from transformers import BitsAndBytesConfig

    normalized = mode.lower().strip()
    if normalized == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if normalized == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    raise ValueError(f"Unsupported quantization mode '{mode}'. Expected 'int8' or '4bit'.")


def load_vlm_quantized(model_name: str = "Qwen/Qwen2-VL-2B-Instruct", mode: str = "4bit"):
    """Load a quantized Qwen VL model and its processor."""
    from transformers import AutoProcessor
    from src.vlm import _get_vlm_class

    bnb_config = get_quantization_config(mode)
    model_cls = _get_vlm_class(model_name)
    model = model_cls.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def measure_peak_vram_mb() -> float:
    """Return peak CUDA memory allocated in MB, or 0.0 when CUDA is unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except ImportError:
        pass
    return 0.0


def benchmark_variant(
    name: str,
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 1,
    runs: int = 3,
    accuracy_metric: float | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Benchmark a model variant's latency and peak VRAM footprint."""
    latency = benchmark_latency(fn, *args, warmup=warmup, runs=runs, **kwargs)
    return {
        "variant": name,
        "avg_sec": round(latency["avg_sec"], 4),
        "min_sec": round(latency["min_sec"], 4),
        "max_sec": round(latency["max_sec"], 4),
        "peak_vram_mb": measure_peak_vram_mb(),
        "accuracy_metric": accuracy_metric,
    }


def format_benchmark_report(results: list[dict[str, Any]]) -> str:
    """Render a Markdown comparison table from benchmark_variant outputs."""
    if not results:
        raise ValueError("results must not be empty")

    lines = [
        "| Variant | Avg Latency (s) | Min (s) | Max (s) | Peak VRAM (MB) | Accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        acc = f"{row['accuracy_metric']:.4f}" if row.get("accuracy_metric") is not None else "N/A"
        lines.append(
            f"| {row['variant']} | {row['avg_sec']:.4f} | {row['min_sec']:.4f} | "
            f"{row['max_sec']:.4f} | {row['peak_vram_mb']:.2f} | {acc} |"
        )
    return "\n".join(lines)
