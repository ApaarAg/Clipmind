import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import ingest


class TestIngest(unittest.TestCase):
    def test_default_dirs_anchored_to_repo_root(self):
        self.assertEqual(ingest.DEFAULT_RAW_VIDEOS_DIR, REPO_ROOT / "data" / "raw_videos")
        self.assertEqual(ingest.DEFAULT_AUDIO_DIR, REPO_ROOT / "data" / "audio")
        self.assertEqual(ingest.DEFAULT_FRAMES_DIR, REPO_ROOT / "data" / "frames")

    def test_download_video_rejects_empty_url(self):
        with self.assertRaises(ValueError):
            ingest.download_video("   ")

    @patch("src.ingest.subprocess.run")
    def test_download_video_uses_mp4_merge_and_returns_path(self, mock_run):
        mock_run.return_value = MagicMock(stdout="some warning\n/tmp/vid.mp4\n")
        with tempfile.TemporaryDirectory() as tmp:
            out = ingest.download_video("https://example.com/v", out_dir=tmp)
            self.assertEqual(out, "/tmp/vid.mp4")
            cmd = mock_run.call_args[0][0]
            self.assertIn("--merge-output-format", cmd)
            self.assertIn("mp4", cmd)

    def test_extract_audio_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            ingest.extract_audio("nonexistent_video_12345.mp4")

    @patch("src.ingest.subprocess.run")
    def test_extract_audio_runs_ffmpeg(self, mock_run):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video = tmp_path / "sample.mp4"
            video.write_bytes(b"fake")
            audio_dir = tmp_path / "audio"
            out = ingest.extract_audio(video, out_dir=audio_dir)
            self.assertEqual(Path(out), audio_dir / "sample.wav")
            mock_run.assert_called_once()

    def test_extract_frames_invalid_fps_raises(self):
        with self.assertRaises(ValueError):
            ingest.extract_frames("any.mp4", fps=0)

    def test_extract_frames_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            ingest.extract_frames("nonexistent_video_12345.mp4")


class TestAsrAndVlmWithMocks(unittest.TestCase):
    def _import_asr(self, cuda_available: bool):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
            inference_mode=contextlib.nullcontext,
            float16="float16",
            float32="float32",
        )
        fake_whisper = types.SimpleNamespace(load_model=MagicMock(return_value="MODEL"))
        with patch.dict(sys.modules, {"torch": fake_torch, "whisper": fake_whisper}):
            sys.modules.pop("src.asr", None)
            import src.asr as asr

            return asr, fake_whisper

    def test_asr_transcribe_auto_fp16_and_alias(self):
        asr, _ = self._import_asr(cuda_available=False)
        self.assertIs(asr.trancribe, asr.transcribe)
        fake_model = MagicMock()
        fake_model.transcribe.return_value = {"text": "hello"}
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            wav.write_bytes(b"wav")
            res = asr.transcribe(fake_model, wav)
            self.assertEqual(res["text"], "hello")
            fake_model.transcribe.assert_called_once_with(
                str(wav),
                fp16=False,
                condition_on_previous_text=False,
            )

    def test_asr_transcribe_missing_file_raises(self):
        asr, _ = self._import_asr(cuda_available=False)
        with self.assertRaises(FileNotFoundError):
            asr.transcribe(MagicMock(), "missing_audio_12345.wav")

    def _import_vlm(self, cuda_available: bool = False):
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: cuda_available),
            inference_mode=contextlib.nullcontext,
            float16="float16",
            float32="float32",
        )
        fake_qwen2 = MagicMock()
        fake_qwen25 = MagicMock()
        fake_processor_cls = MagicMock()
        fake_transformers = types.SimpleNamespace(
            AutoProcessor=fake_processor_cls,
            Qwen2VLForConditionalGeneration=fake_qwen2,
            Qwen2_5_VLForConditionalGeneration=fake_qwen25,
        )
        fake_qwen_utils = types.SimpleNamespace(
            process_vision_info=MagicMock(return_value=(["img"], None))
        )
        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "qwen_vl_utils": fake_qwen_utils,
            },
        ):
            sys.modules.pop("src.vlm", None)
            import src.vlm as vlm

            return vlm, fake_qwen2, fake_qwen25, fake_processor_cls

    def test_vlm_selects_matching_model_class(self):
        vlm, fake_qwen2, fake_qwen25, _ = self._import_vlm(cuda_available=False)
        self.assertIs(vlm._get_vlm_class("Qwen/Qwen2-VL-2B-Instruct"), fake_qwen2)
        self.assertIs(vlm._get_vlm_class("Qwen/Qwen2.5-VL-3B-Instruct"), fake_qwen25)

    def test_vlm_describe_frame_uses_content_and_max_new_tokens(self):
        vlm, _, _, _ = self._import_vlm(cuda_available=False)
        fake_model = MagicMock()
        fake_model.device = "cpu"
        fake_model.generate.return_value = [[1, 2, 3, 4]]

        fake_inputs = MagicMock()
        fake_inputs.input_ids = [[1, 2]]
        fake_inputs.to.return_value = fake_inputs
        fake_inputs.__getitem__ = lambda self, k: [[1, 2]]
        fake_inputs.keys.return_value = ["input_ids"]

        fake_processor = MagicMock()
        fake_processor.apply_chat_template.return_value = "prompt"
        fake_processor.return_value = fake_inputs
        fake_processor.batch_decode.return_value = ["A person speaking."]

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "frame.jpg"
            img.write_bytes(b"jpg")
            out = vlm.describe_frame(fake_model, fake_processor, img, max_new_tokens=64)
            self.assertEqual(out, "A person speaking.")
            messages = fake_processor.apply_chat_template.call_args[0][0]
            self.assertIn("content", messages[0])
            self.assertEqual(fake_model.generate.call_args.kwargs["max_new_tokens"], 64)


class TestEvalAndDataLinks(unittest.TestCase):
    def test_compute_wer_normalizes_and_validates(self):
        from src import eval as eval_mod

        fake_jiwer = types.SimpleNamespace(
            wer=lambda refs, preds: 0.0 if refs == preds else 1.0
        )
        with patch.dict(sys.modules, {"jiwer": fake_jiwer}):
            score = eval_mod.compute_wer(["Hello, World!"], ["hello world"], normalize=True)
            self.assertEqual(score, 0.0)

        with self.assertRaises(ValueError):
            eval_mod.compute_wer([], [])
        with self.assertRaises(ValueError):
            eval_mod.compute_wer(["a"], ["a", "b"])

    def test_benchmark_latency_returns_stats(self):
        from src import eval as eval_mod

        calls = []
        stats = eval_mod.benchmark_latency(lambda x: calls.append(x), 1, warmup=1, runs=2)
        self.assertEqual(len(calls), 3)
        self.assertEqual(set(stats.keys()), {"avg_sec", "min_sec", "max_sec"})
        self.assertLessEqual(stats["min_sec"], stats["avg_sec"])
        self.assertLessEqual(stats["avg_sec"], stats["max_sec"])

    def test_data_directories_and_configs_exist(self):
        self.assertFalse((REPO_ROOT / "notebooks" / "data").exists())
        self.assertTrue((REPO_ROOT / "data" / "frames").exists())
        self.assertTrue((REPO_ROOT / "configs" / "default.yaml").exists())
        self.assertTrue((REPO_ROOT / "requirements.txt").exists())
        self.assertTrue((REPO_ROOT / "README.md").exists())
        self.assertTrue((REPO_ROOT / ".env.example").exists())


if __name__ == "__main__":
    unittest.main()
