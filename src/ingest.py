import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_VIDEOS_DIR = REPO_ROOT / "data" / "raw_videos"
DEFAULT_AUDIO_DIR = REPO_ROOT / "data" / "audio"
DEFAULT_FRAMES_DIR = REPO_ROOT / "data" / "frames"


def _get_ffmpeg_bin() -> str:
    """Resolve ffmpeg executable from PATH or imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise FileNotFoundError(
            "ffmpeg not found on PATH and imageio-ffmpeg is not installed."
        ) from exc


def download_video(
    url: str,
    out_dir: str | Path = DEFAULT_RAW_VIDEOS_DIR,
    skip_existing: bool = True,
    max_height: int = 480,
) -> str:
    """Download a video via yt-dlp. Returns the path to the downloaded mp4 file."""
    if not url or not url.strip():
        raise ValueError("url must be a non-empty string")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    output_template = str(out_path / "%(id)s.%(ext)s")
    fmt = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"best[height<={max_height}][ext=mp4]/best[height<={max_height}]/best"
    )
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-simulate",
        "--no-playlist",
        "--no-overwrites" if skip_existing else "--force-overwrites",
        "--ffmpeg-location",
        _get_ffmpeg_bin(),
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        output_template,
        "--print",
        "filename",
        "--print",
        "after_move:filepath",
        url,
    ]

    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("yt-dlp did not output a downloaded file path")
    raw_path = lines[-1]
    candidate = Path(raw_path)
    if not candidate.exists() and candidate.with_suffix(".mp4").exists():
        return str(candidate.with_suffix(".mp4"))
    return raw_path


def extract_audio(video_path: str | Path, out_dir: str | Path = DEFAULT_AUDIO_DIR) -> str:
    """Extract mono 16kHz WAV audio from a video file using ffmpeg."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    audio_path = out_path / f"{src.stem}.wav"
    cmd = [_get_ffmpeg_bin(), "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(audio_path)]
    subprocess.run(cmd, check=True)
    return str(audio_path)


def build_frame_manifest(frame_dir: str | Path, fps: float = 1 / 3) -> list[dict]:
    """Build timestamp metadata for extracted frame_XXXX.jpg files."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    frames_path = Path(frame_dir)
    if not frames_path.exists():
        raise FileNotFoundError(f"Frame directory not found: {frames_path}")

    frame_files = sorted(frames_path.glob("frame_*.jpg"))
    manifest = []
    for idx, frame_file in enumerate(frame_files):
        timestamp_sec = round(idx / fps, 3)
        manifest.append(
            {
                "frame_index": idx,
                "timestamp_sec": timestamp_sec,
                "frame_path": str(frame_file),
            }
        )

    manifest_path = frames_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path = DEFAULT_FRAMES_DIR,
    fps: float = 1 / 3,
    write_manifest: bool = True,
) -> str:
    """Extract JPEG frames from a video file at the given FPS using ffmpeg."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")

    frame_dir = Path(out_dir) / src.stem
    frame_dir.mkdir(parents=True, exist_ok=True)
    for stale in frame_dir.glob("frame_*.jpg"):
        stale.unlink()
    cmd = [
        _get_ffmpeg_bin(),
        "-y",
        "-i",
        str(src),
        "-vf",
        f"fps={fps}",
        str(frame_dir / "frame_%04d.jpg"),
    ]
    subprocess.run(cmd, check=True)
    if write_manifest:
        build_frame_manifest(frame_dir, fps=fps)
    return str(frame_dir)


def ingest_video(
    url_or_path: str | Path,
    fps: float = 1 / 3,
) -> dict:
    """Run full ingestion (download if URL, extract audio + frames + manifest)."""
    target = str(url_or_path)
    if target.startswith(("http://", "https://")):
        video_path = download_video(target)
    else:
        src = Path(target)
        if not src.exists():
            raise FileNotFoundError(f"Local video file not found: {src}")
        video_path = str(src)

    audio_path = extract_audio(video_path)
    frame_dir = extract_frames(video_path, fps=fps, write_manifest=False)
    manifest = build_frame_manifest(frame_dir, fps=fps)
    return {
        "video_path": video_path,
        "audio_path": audio_path,
        "frame_dir": frame_dir,
        "frames": manifest,
    }


