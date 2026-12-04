"""LoRA fine-tuning script for Whisper ASR (Week 2)."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.dataset import load_jsonl_manifest


@dataclass
class WhisperLoraTrainConfig:
    base_model_id: str = "openai/whisper-small"
    manifest_path: str = "data/processed/asr_train.jsonl"
    output_dir: str = "outputs/whisper-small-lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    batch_size: int = 8
    num_epochs: int = 3
    push_to_hub: bool = False
    hub_model_id: str | None = None


def build_lora_config(cfg: WhisperLoraTrainConfig):
    """Create a PEFT LoraConfig targeting Whisper attention projections."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "v_proj"],
        task_type=TaskType.SEQ_2_SEQ_LM,
    )


def train_whisper_lora(cfg: WhisperLoraTrainConfig, dry_run: bool = False) -> dict:
    """Fine-tune Whisper-small with LoRA on a JSONL manifest."""
    records = load_jsonl_manifest(cfg.manifest_path)
    if dry_run:
        return {
            "status": "dry_run_ok",
            "num_records": len(records),
            "base_model_id": cfg.base_model_id,
            "output_dir": cfg.output_dir,
        }

    import torch
    from datasets import Audio, Dataset
    from peft import get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    processor = WhisperProcessor.from_pretrained(cfg.base_model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg.base_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model = get_peft_model(model, build_lora_config(cfg))

    dataset = Dataset.from_list(
        [{"audio": r["audio_path"], "text": r["text"]} for r in records]
    ).cast_column("audio", Audio(sampling_rate=16000))

    def prepare(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    dataset = dataset.map(prepare, remove_columns=dataset.column_names)

    def data_collator(features):
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_epochs,
        fp16=torch.cuda.is_available(),
        save_strategy="epoch",
        logging_steps=10,
        remove_unused_columns=False,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_model_id,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    trainer.train()
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    if cfg.push_to_hub and cfg.hub_model_id:
        model.push_to_hub(cfg.hub_model_id)

    return {"status": "trained", "num_records": len(records), "output_dir": str(out_dir)}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Whisper with LoRA.")
    parser.add_argument("--manifest", default="data/processed/asr_train.jsonl")
    parser.add_argument("--output-dir", default="outputs/whisper-small-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = WhisperLoraTrainConfig(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )
    print(train_whisper_lora(cfg, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
