"""FastAPI backend for ClipMind (Week 4)."""

from collections import OrderedDict
import os
from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.ingest import DEFAULT_RAW_VIDEOS_DIR, REPO_ROOT
from src.pipeline import answer_question, process_video, search_chunks

app = FastAPI(title="ClipMind API", version="0.1.0")

_cors_origins_env = os.getenv("CLIPMIND_CORS_ORIGINS", "*")
_cors_origins = [o.strip() for o in _cors_origins_env.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_STORED_VIDEOS = 50
VIDEO_STORE: OrderedDict[str, dict] = OrderedDict()


def _resolve_process_target(url_or_path: str) -> str | Path:
    """Allow HTTP(S) URLs or files strictly inside DEFAULT_RAW_VIDEOS_DIR."""
    trimmed = url_or_path.strip()
    if trimmed.startswith(("http://", "https://")):
        return trimmed
    base_dir = DEFAULT_RAW_VIDEOS_DIR.resolve()
    candidate = Path(trimmed)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    elif len(candidate.parts) == 1:
        resolved = (base_dir / candidate).resolve()
    else:
        resolved = (REPO_ROOT / candidate).resolve()
    if base_dir not in resolved.parents:
        raise ValueError("Local paths must reside inside data/raw_videos.")
    return resolved


def _safe_upload_path(filename: str | None) -> Path:
    """Build a collision-free, sanitized destination path inside DEFAULT_RAW_VIDEOS_DIR."""
    raw_name = Path(filename or "").name
    if raw_name in ("", ".", ".."):
        raw_name = "upload.mp4"
    stem = Path(raw_name).stem or "upload"
    suffix = Path(raw_name).suffix or ".mp4"
    unique_name = f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"
    DEFAULT_RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_RAW_VIDEOS_DIR / unique_name


def _store_video(result: dict) -> dict:
    video_id = result["video_id"]
    if video_id in VIDEO_STORE:
        VIDEO_STORE.move_to_end(video_id)
    VIDEO_STORE[video_id] = result
    while len(VIDEO_STORE) > MAX_STORED_VIDEOS:
        VIDEO_STORE.popitem(last=False)
    return {
        "video_id": video_id,
        "transcript_text": result["transcript_text"],
        "chapters": result["chapters"],
        "num_scenes": len(result["scenes"]),
    }


class ProcessRequest(BaseModel):
    url_or_path: str = Field(..., min_length=1)
    fps: float = Field(default=1 / 3, gt=0)
    window_sec: float = Field(default=30.0, gt=0)
    max_frames: int = Field(default=60, ge=1, le=500)


class SearchRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


class ChatRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/videos")
def list_videos() -> dict[str, list[str]]:
    return {"video_ids": list(VIDEO_STORE.keys())}


@app.get("/videos/{video_id}")
def get_video(video_id: str) -> dict:
    video = VIDEO_STORE.get(video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Unknown video_id: {video_id}")
    return {
        "video_id": video["video_id"],
        "transcript_text": video["transcript_text"],
        "chapters": video["chapters"],
        "scenes": video["scenes"],
        "num_scenes": len(video["scenes"]),
    }


@app.post("/process")
def process_endpoint(req: ProcessRequest) -> dict:
    try:
        target = _resolve_process_target(req.url_or_path)
        result = process_video(
            target,
            fps=req.fps,
            window_sec=req.window_sec,
            max_frames=req.max_frames,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _store_video(result)


@app.post("/upload")
def upload_endpoint(
    file: UploadFile = File(...),
    fps: float = Query(default=1 / 3, gt=0),
    window_sec: float = Query(default=30.0, gt=0),
    max_frames: int = Query(default=60, ge=1, le=500),
) -> dict:
    dest = _safe_upload_path(file.filename)
    try:
        with dest.open("wb") as out_fh:
            shutil.copyfileobj(file.file, out_fh)
        result = process_video(
            dest,
            fps=fps,
            window_sec=window_sec,
            max_frames=max_frames,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        file.file.close()

    return _store_video(result)


@app.post("/search")
def search_endpoint(req: SearchRequest) -> dict:
    video = VIDEO_STORE.get(req.video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Unknown video_id: {req.video_id}")
    matches = search_chunks(video["chunks"], req.query, top_k=req.top_k)
    return {"video_id": req.video_id, "matches": matches}


@app.post("/chat")
def chat_endpoint(req: ChatRequest) -> dict:
    video = VIDEO_STORE.get(req.video_id)
    if video is None:
        raise HTTPException(status_code=404, detail=f"Unknown video_id: {req.video_id}")
    return answer_question(video["chunks"], req.question, top_k=req.top_k)
