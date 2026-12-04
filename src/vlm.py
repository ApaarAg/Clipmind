from pathlib import Path

import torch
import transformers
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def _get_vlm_class(model_name: str):
    """Select the matching Qwen VL model class for Qwen2-VL or Qwen2.5-VL."""
    normalized = model_name.lower()
    if "qwen2.5-vl" in normalized or "qwen2_5_vl" in normalized:
        return transformers.Qwen2_5_VLForConditionalGeneration
    return Qwen2VLForConditionalGeneration


def load_vlm(model_name: str = "Qwen/Qwen2-VL-2B-Instruct"):
    """Load a Qwen VL model and its processor."""
    model_cls = _get_vlm_class(model_name)
    has_cuda = torch.cuda.is_available()
    if has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        dtype = torch.bfloat16
    else:
        dtype = torch.float16 if has_cuda else torch.float32
    load_kwargs = {"torch_dtype": dtype, "use_kernels": False}
    if has_cuda:
        load_kwargs["device_map"] = "auto"
    model = model_cls.from_pretrained(model_name, **load_kwargs)
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def describe_frame(
    model,
    processor,
    image_path: str | Path,
    prompt: str = "Describe what is happening in this image in one sentence.",
    max_new_tokens: int = 128,
) -> str:
    """Generate a text description for a single frame image."""
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Frame image not found: {img_path}")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(img_path)},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True)
    return output_text[0]

