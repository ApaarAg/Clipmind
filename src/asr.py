import os
from pathlib import Path
import shutil
from typing import Any
import wave

import torch
import whisper


def _ensure_ffmpeg_on_path() -> None:
    """Ensure an ffmpeg executable is discoverable on PATH for whisper.audio."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg

        ffmpeg_dir = str(Path(imageio_ffmpeg.get_ffmpeg_exe()).parent)
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


def _load_wav_as_float32(wav_path: Path):
    """Load a 16kHz mono 16-bit PCM WAV file into a normalized float32 numpy array."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != 16000 or wf.getsampwidth() != 2:
            raise ValueError("Not a 16kHz mono 16-bit WAV")
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def load_whisper_model(size: str = "small"):
    """Load a baseline (non-fine-tuned) Whisper model."""
    return whisper.load_model(size)


def load_faster_whisper_model(size: str = "small"):
    """Load a CTranslate2 faster-whisper batched pipeline for high-speed GPU/CPU ASR."""
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    compute_type = "float16" if has_cuda else "int8"
    base_model = WhisperModel(size, device=device, compute_type=compute_type)
    return BatchedInferencePipeline(model=base_model)


def load_hf_whisper_model(
    base_model_id: str = "openai/whisper-small",
    adapter_path: str | Path | None = None,
    load_in_8bit: bool = False,
):
    """Load a Hugging Face Whisper model with optional PEFT LoRA adapter or INT8 quantization."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(base_model_id)
    kwargs: dict[str, Any] = {}
    if load_in_8bit:
        kwargs["load_in_8bit"] = True
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = WhisperForConditionalGeneration.from_pretrained(base_model_id, **kwargs)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))

    if not load_in_8bit and torch.cuda.is_available():
        model = model.to("cuda")
    return model, processor


def transcribe(model, audio: str | Path | Any, fp16: bool | None = None) -> dict:
    """Return Whisper's raw output dict including segments with timestamps."""
    if isinstance(audio, (str, Path)):
        audio_path = Path(audio)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if audio_path.suffix.lower() == ".wav":
            try:
                audio_input: Any = _load_wav_as_float32(audio_path)
            except Exception:
                _ensure_ffmpeg_on_path()
                audio_input = str(audio_path)
        else:
            _ensure_ffmpeg_on_path()
            audio_input = str(audio_path)
    else:
        audio_input = audio

    if hasattr(model, "model") and type(model).__name__ in {
        "BatchedInferencePipeline",
        "WhisperModel",
    } or type(model).__name__ == "WhisperModel":
        segments_iter, _ = model.transcribe(
            audio_input,
            batch_size=16 if torch.cuda.is_available() else 4,
            vad_filter=True,
        )
        segments = [
            {"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip()}
            for seg in segments_iter
        ]
        full_text = " ".join(seg["text"] for seg in segments if seg["text"]).strip()
        return {"text": full_text, "segments": segments}

    use_fp16 = torch.cuda.is_available() if fp16 is None else fp16
    return model.transcribe(
        audio_input,
        fp16=use_fp16,
        condition_on_previous_text=False,
    )


def transcribe_hf(model, processor, audio_array: Any, sampling_rate: int = 16000) -> dict:
    """Transcribe a 16kHz audio array using a Hugging Face / PEFT Whisper model."""
    inputs = processor(audio_array, sampling_rate=sampling_rate, return_tensors="pt")
    input_features = inputs.input_features.to(model.device)
    with torch.inference_mode():
        predicted_ids = model.generate(input_features)
    text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return {"text": text.strip(), "segments": []}


# Backward-compatible alias for the previous misspelled function name.
trancribe = transcribe


