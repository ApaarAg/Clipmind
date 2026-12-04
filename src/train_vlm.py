"""QLoRA 4-bit fine-tuning script for Qwen2-VL / Qwen2.5-VL (Week 2)."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.dataset import load_jsonl_manifest


@dataclass
class VlmQloraTrainConfig:
    base_model_id: str = "Qwen/Qwen2-VL-2B-Instruct"
    manifest_path: str = "data/processed/vlm_train.jsonl"
    output_dir: str = "outputs/qwen2-vl-2b-qlora"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    batch_size: int = 2
    num_epochs: int = 2
    push_to_hub: bool = False
    hub_model_id: str | None = None


def build_qlora_configs(cfg: VlmQloraTrainConfig):
    """Build 4-bit BitsAndBytesConfig and PEFT LoraConfig for VLM fine-tuning."""
    import torch
    from peft import LoraConfig, TaskType
    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM,
    )
    return bnb_config, lora_config


def train_vlm_qlora(cfg: VlmQloraTrainConfig, dry_run: bool = False) -> dict:
    """Fine-tune Qwen2-VL-2B with 4-bit QLoRA on a JSONL manifest."""
    records = load_jsonl_manifest(cfg.manifest_path)
    if dry_run:
        return {
            "status": "dry_run_ok",
            "num_records": len(records),
            "base_model_id": cfg.base_model_id,
            "output_dir": cfg.output_dir,
        }

    from peft import get_peft_model, prepare_model_for_kbit_training
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Trainer, TrainingArguments
    from src.vlm import _get_vlm_class

    bnb_config, lora_config = build_qlora_configs(cfg)
    model_cls = _get_vlm_class(cfg.base_model_id)
    model = model_cls.from_pretrained(
        cfg.base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    processor = AutoProcessor.from_pretrained(cfg.base_model_id)

    def vlm_collator(features):
        texts = []
        images = []
        for item in features:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": item["image_path"]},
                        {"type": "text", "text": item["prompt"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": item["response"]}],
                },
            ]
            texts.append(processor.apply_chat_template(messages, tokenize=False))
            img_inputs, _ = process_vision_info(messages)
            if img_inputs:
                images.extend(img_inputs)
        batch = processor(
            text=texts,
            images=images if images else None,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        batch["labels"] = labels
        return batch

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_epochs,
        save_strategy="epoch",
        logging_steps=10,
        remove_unused_columns=False,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_model_id,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=records,
        data_collator=vlm_collator,
    )
    trainer.train()
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    if cfg.push_to_hub and cfg.hub_model_id:
        model.push_to_hub(cfg.hub_model_id)

    return {"status": "trained", "num_records": len(records), "output_dir": str(out_dir)}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune VLM with QLoRA.")
    parser.add_argument("--manifest", default="data/processed/vlm_train.jsonl")
    parser.add_argument("--output-dir", default="outputs/qwen2-vl-2b-qlora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = VlmQloraTrainConfig(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )
    print(train_vlm_qlora(cfg, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
