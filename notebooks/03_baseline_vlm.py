from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vlm import describe_frame, load_vlm


def find_sample_frame() -> Path:
    frames_root = REPO_ROOT / "data" / "frames"
    if frames_root.exists():
        frames = sorted(frames_root.rglob("*.jpg"))
        if frames:
            return frames[0]
    raise FileNotFoundError(
        "No extracted .jpg frames found in data/frames. "
        "Run 01_test_ingestion.py first."
    )


print("CUDA available:", torch.cuda.is_available())

model, processor = load_vlm()
frame_path = find_sample_frame()
print("Using frame:", frame_path)
description = describe_frame(model, processor, frame_path)
print(description)

