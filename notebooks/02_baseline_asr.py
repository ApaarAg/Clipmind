from itertools import islice
from pathlib import Path
import sys

import numpy as np
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.asr import load_whisper_model, transcribe
from src.eval import compute_wer

MAX_SAMPLES = 20

ds = load_dataset(
    "openslr/librispeech_asr",
    "clean",
    split="test",
    streaming=True,
)

model = load_whisper_model("small")

predictions, references = [], []

for i, sample in enumerate(islice(ds, MAX_SAMPLES)):
    audio_array = np.asarray(sample["audio"]["array"], dtype=np.float32)
    reference_text = sample["text"]

    result = transcribe(model, audio_array)
    prediction_text = result["text"]

    predictions.append(prediction_text)
    references.append(reference_text)

    print(f"[{i}] REF:  {reference_text}")
    print(f"[{i}] PRED: {prediction_text}")

baseline_wer = compute_wer(references, predictions, normalize=True)
print(f"Baseline WER ({len(references)} samples): {baseline_wer:.3f}")





