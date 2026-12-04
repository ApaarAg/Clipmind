from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest import download_video, extract_audio, extract_frames

url = "https://www.youtube.com/watch?v=-moW9jvvMr4"
video_path = download_video(url)
audio_path = extract_audio(video_path)
frame_dir = extract_frames(video_path)

print("Downloaded:", video_path)
print("Audio saved:", audio_path)
print("Frames saved in:", frame_dir)
