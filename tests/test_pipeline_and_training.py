import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import dataset, ingest, optimize, pipeline, train_asr, train_vlm


class TestIngestManifestAndDataset(unittest.TestCase):
    def test_build_frame_manifest_writes_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame_dir = Path(tmp) / "vid"
            frame_dir.mkdir()
            (frame_dir / "frame_0001.jpg").write_bytes(b"a")
            (frame_dir / "frame_0002.jpg").write_bytes(b"b")
            manifest = ingest.build_frame_manifest(frame_dir, fps=0.5)
            self.assertEqual(len(manifest), 2)
            self.assertEqual(manifest[0]["timestamp_sec"], 0.0)
            self.assertEqual(manifest[1]["timestamp_sec"], 2.0)
            self.assertTrue((frame_dir / "manifest.json").exists())

    def test_dataset_manifests_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            asr_path = Path(tmp) / "asr.jsonl"
            vlm_path = Path(tmp) / "vlm.jsonl"
            dataset.build_asr_manifest(
                [
                    {"audio_path": "a.wav", "text": "  hello   world  "},
                    {"audio_path": "", "text": "skip"},
                ],
                out_path=asr_path,
            )
            dataset.build_vlm_manifest(
                [{"image_path": "f.jpg", "response": "A person speaks."}],
                out_path=vlm_path,
            )
            asr_rows = dataset.load_jsonl_manifest(asr_path)
            vlm_rows = dataset.load_jsonl_manifest(vlm_path)
            self.assertEqual(asr_rows, [{"audio_path": "a.wav", "text": "hello world"}])
            self.assertEqual(vlm_rows[0]["response"], "A person speaks.")


class TestTrainingAndOptimize(unittest.TestCase):
    def test_train_asr_and_vlm_dry_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            asr_manifest = Path(tmp) / "asr.jsonl"
            vlm_manifest = Path(tmp) / "vlm.jsonl"
            asr_manifest.write_text(
                json.dumps({"audio_path": "a.wav", "text": "hello"}) + "\n",
                encoding="utf-8",
            )
            vlm_manifest.write_text(
                json.dumps({"image_path": "f.jpg", "prompt": "p", "response": "r"}) + "\n",
                encoding="utf-8",
            )
            asr_res = train_asr.train_whisper_lora(
                train_asr.WhisperLoraTrainConfig(manifest_path=str(asr_manifest)),
                dry_run=True,
            )
            vlm_res = train_vlm.train_vlm_qlora(
                train_vlm.VlmQloraTrainConfig(manifest_path=str(vlm_manifest)),
                dry_run=True,
            )
            self.assertEqual(asr_res["status"], "dry_run_ok")
            self.assertEqual(vlm_res["status"], "dry_run_ok")

    def test_optimize_benchmark_and_report(self):
        with patch("src.optimize.measure_peak_vram_mb", return_value=512.0):
            row = optimize.benchmark_variant(
                "baseline-fp16",
                lambda x: x + 1,
                1,
                warmup=1,
                runs=2,
                accuracy_metric=0.1234,
            )
        table = optimize.format_benchmark_report([row])
        self.assertIn("baseline-fp16", table)
        self.assertIn("0.1234", table)


class TestMultimodalPipeline(unittest.TestCase):
    def test_align_chapters_search_and_qa(self):
        segments = [
            {"start": 2.0, "end": 8.0, "text": "Welcome to neural networks."},
            {"start": 35.0, "end": 42.0, "text": "Now we train LoRA adapters."},
        ]
        scenes = [
            {"timestamp_sec": 3.0, "frame_path": "f1.jpg", "description": "Slide about transformers."},
            {"timestamp_sec": 36.0, "frame_path": "f2.jpg", "description": "Code editor showing PEFT."},
        ]
        chunks = pipeline.align_transcript_and_scenes(segments, scenes, window_sec=30.0)
        self.assertEqual(len(chunks), 2)
        chapters = pipeline.generate_chapters(chunks)
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0]["timestamp"], "00:00")
        self.assertEqual(chapters[1]["timestamp"], "00:30")

        matches = pipeline.search_chunks(chunks, "LoRA adapters", top_k=1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["start_sec"], 30.0)

        qa = pipeline.answer_question(chunks, "How do we train LoRA adapters?")
        self.assertIn("sources", qa)
        self.assertTrue(qa["sources"])

    def test_process_video_end_to_end_with_mocked_models(self):
        fake_ingested = {
            "video_path": "data/raw_videos/demo.mp4",
            "audio_path": "data/audio/demo.wav",
            "frame_dir": "data/frames/demo",
            "frames": [
                {"frame_index": 0, "timestamp_sec": 0.0, "frame_path": "f0.jpg"},
            ],
        }
        with patch("src.ingest.ingest_video", return_value=fake_ingested):
            result = pipeline.process_video(
                "data/raw_videos/demo.mp4",
                asr_fn=lambda _: {
                    "text": "Hello ClipMind",
                    "segments": [{"start": 0.0, "end": 2.0, "text": "Hello ClipMind"}],
                },
                vlm_fn=lambda _: "Title card on screen.",
            )
        self.assertEqual(result["video_id"], "demo")
        self.assertEqual(result["transcript_text"], "Hello ClipMind")
        self.assertEqual(len(result["chapters"]), 1)
        self.assertEqual(len(result["scenes"]), 1)

    def test_sample_frames_uniform_subsampling(self):
        frames = [{"frame_index": i, "timestamp_sec": float(i), "frame_path": f"f{i}.jpg"} for i in range(100)]
        sampled = pipeline.sample_frames(frames, max_frames=10)
        self.assertEqual(len(sampled), 10)
        self.assertEqual(sampled[0]["frame_index"], 0)
        self.assertEqual(sampled[-1]["frame_index"], 99)

    def test_extract_frames_clears_stale_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "demo.mp4"
            video.write_bytes(b"fake")
            out_dir = tmp_path / "frames"
            stale_dir = out_dir / "demo"
            stale_dir.mkdir(parents=True)
            stale_file = stale_dir / "frame_0999.jpg"
            stale_file.write_bytes(b"old")
            with patch("src.ingest.subprocess.run"):
                ingest.extract_frames(video, out_dir=out_dir, fps=1.0, write_manifest=False)
            self.assertFalse(stale_file.exists())


class TestApiSecurityHelpers(unittest.TestCase):
    def _import_api(self):
        fake_fastapi = types.SimpleNamespace(
            FastAPI=MagicMock(return_value=MagicMock()),
            File=lambda *a, **kw: None,
            HTTPException=Exception,
            Query=lambda default=None, **kw: default,
            UploadFile=object,
        )
        fake_cors = types.SimpleNamespace(CORSMiddleware=object())
        fake_pydantic = types.SimpleNamespace(
            BaseModel=object,
            Field=lambda default=None, **kw: default,
        )
        with patch.dict(
            sys.modules,
            {
                "fastapi": fake_fastapi,
                "fastapi.middleware": types.SimpleNamespace(cors=fake_cors),
                "fastapi.middleware.cors": fake_cors,
                "pydantic": fake_pydantic,
            },
        ):
            sys.modules.pop("app.api", None)
            import app.api as api_mod

            return api_mod

    def test_resolve_process_target_blocks_traversal_and_allows_urls(self):
        api_mod = self._import_api()
        self.assertEqual(
            api_mod._resolve_process_target("https://www.youtube.com/watch?v=abc"),
            "https://www.youtube.com/watch?v=abc",
        )
        inside = api_mod._resolve_process_target("demo.mp4")
        self.assertEqual(inside.parent, ingest.DEFAULT_RAW_VIDEOS_DIR.resolve())
        with self.assertRaises(ValueError):
            api_mod._resolve_process_target("../../etc/passwd")

    def test_safe_upload_path_sanitizes_and_uniques(self):
        api_mod = self._import_api()
        p1 = api_mod._safe_upload_path("../../evil.mp4")
        p2 = api_mod._safe_upload_path("../../evil.mp4")
        self.assertEqual(p1.parent, ingest.DEFAULT_RAW_VIDEOS_DIR)
        self.assertNotEqual(p1.name, p2.name)
        self.assertTrue(p1.name.startswith("evil_"))


if __name__ == "__main__":
    unittest.main()
