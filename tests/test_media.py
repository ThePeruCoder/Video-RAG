from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Barrier
import unittest
from unittest.mock import DEFAULT, patch
import wave

import yt_dlp
from streamlit.testing.v1 import AppTest

from core import video_pipeline as pipeline
from utils import audio_processor as audio, media, media_worker, video_processor


URL = "https://example.org/demo.mp4"


class SourcePolicyTests(unittest.TestCase):
    @patch.dict(os.environ, VIDEO_RAG_ALLOW_LOCAL_FILES="0")
    @patch.object(pipeline, "process_video_input")
    def test_streamlit_refuses_local_paths_before_opening(self, process):
        app = AppTest.from_file("../app.py", default_timeout=20).run()
        app.text_input[0].set_value("private.mp4")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("Local paths are disabled", app.error[0].value)
        process.assert_not_called()

    def test_check_sources_before_downloading(self):
        with patch.object(audio.subprocess, "run") as run:
            for source in ("file:///video.mp4", "http://localhost/a", "http://10.1.2.3/a.mp4",
                           "https://[::1]/a", "http://example.org:8000/a", "http://user@example.org/a"):
                with self.subTest(source=source), self.assertRaises(ValueError):
                    pipeline.run_pipeline(source, allow_local=False)
            run.assert_not_called()

    def test_check_resolved_socket_destinations_and_block_external_downloaders(self):
        for address in ("127.0.0.1", "169.254.1.1", "::ffff:192.168.1.1", "fd00::1", "224.0.0.1"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                media_worker.guard("socket.connect", (None, (address, 443)))
        media_worker.guard("socket.connect", (None, ("93.184.216.34", 443)))
        with self.assertRaises(PermissionError):
            media_worker.guard("subprocess.Popen", ())

    @patch.object(audio.requests, "get")
    def test_private_redirect_is_not_followed(self, get):
        response = get.return_value.__enter__.return_value
        response.is_redirect = True
        response.headers = {"Location": "http://127.0.0.1/demo.mp4"}
        with self.assertRaises(ValueError):
            audio.download_direct_media(URL)
        self.assertEqual(get.call_count, 1)
        self.assertFalse(get.call_args.kwargs["allow_redirects"])


class DownloadTests(unittest.TestCase):
    @patch.object(media, "MAX_BYTES", 5)
    @patch.object(audio.requests, "get")
    def test_size_limits_and_interrupted_stream_remove_partial_files(self, get):
        response = get.return_value.__enter__.return_value
        response.is_redirect = False

        def interrupted():
            yield b"abc"
            raise ConnectionError()

        with tempfile.TemporaryDirectory() as folder:
            for length, chunks in [(6, []), (0, [b"123", b"456"]), (2, interrupted())]:
                response.headers = {"Content-Type": "video/mp4", "Content-Length": str(length)}
                response.iter_content.return_value = chunks
                with self.assertRaises((ValueError, ConnectionError)):
                    audio.download_direct_media(URL, directory=folder)
                self.assertEqual(list(Path(folder).iterdir()), [])

    @patch.object(audio.subprocess, "run", side_effect=subprocess.TimeoutExpired("worker", 300))
    def test_worker_timeout_cleans_job(self, run):
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            pipeline.run_pipeline(URL, allow_local=False)
        _, directory, mode = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(mode, "direct")
        self.assertFalse(Path(directory).exists())
        self.assertEqual(run.call_args.kwargs["timeout"], media.PROCESS_TIMEOUT)

    @patch.object(yt_dlp.YoutubeDL, "extract_info")
    @patch.object(yt_dlp.YoutubeDL, "dl")
    def test_platform_tracks_are_bounded_and_isolated(self, download, extract):
        def save(name, track):
            Path(name).write_bytes(b"data")
            return True, True

        download.side_effect = save
        extract.return_value = {"title": "same", "requested_formats": [
            {"url": URL, "ext": "mp4"}, {"url": URL, "ext": "m4a"}]}
        with media.media_job() as first, media.media_job() as second:
            for folder in (first, second):
                names = media_worker.platform_files(URL, Path(folder), False)
                self.assertEqual(names, ["track0.mp4", "track1.m4a"])
            self.assertTrue((Path(first) / names[0]).exists())
            extract.return_value = {"url": URL, "duration": media.MAX_SECONDS + 1}
            with self.assertRaises(ValueError):
                media_worker.platform_files(URL, Path(first), False)
            self.assertEqual(download.call_count, 4)


class MediaJobTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.source = Path(root) / "sample.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=4:d=2",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=2",
            "-c:v", "mpeg4", "-c:a", "aac", self.source,
        ], check=True, timeout=15)
        self.services = self.enterContext(patch.multiple(pipeline, **dict.fromkeys([
            "transcribe_all", "generate_title", "summarize", "extract_action_items",
            "extract_key_decisions", "extract_questions", "describe_frames",
            "index_video", "load_rag_chain",
        ], DEFAULT)))
        self.services["transcribe_all"].return_value = dict(text="Hello", segments=[])
        self.services["describe_frames"].return_value = [dict(timestamp=0, description="Black")]

    def test_concurrent_jobs_keep_distinct_files(self):
        barrier = Barrier(2, timeout=15)

        def process():
            with media.media_job() as folder:
                wav = audio.convert_to_wav(str(self.source))
                frame = video_processor.extract_frames(str(self.source))[0]["path"]
                barrier.wait()
                for path in (wav, frame):
                    self.assertTrue(Path(path).is_relative_to(folder))
                    self.assertGreater(Path(path).stat().st_size, 0)
                return folder

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(process) for _ in range(2)]
            first, second = [job.result() for job in jobs]
        self.assertNotEqual(first, second)
        self.assertFalse(Path(first).exists())
        self.assertFalse(Path(second).exists())

    def test_chunk_offsets_and_original_survives(self):
        with media.media_job() as first:
            original = self.source.read_bytes()
            wav = audio.convert_to_wav(str(self.source))
            chunks = audio.chunk_audio(wav, chunk_minutes=1/60)
            self.assertEqual([c["start_seconds"] for c in chunks[:2]], [0, 1])
            with wave.open(chunks[0]["path"]) as part:
                self.assertEqual((part.getnchannels(), part.getframerate(), part.getsampwidth()), (1, 16000, 2))
        self.assertFalse(Path(first).exists())
        result = pipeline.run_pipeline(str(self.source))
        pipeline.release_playback(result)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(list(self.source.parent.iterdir()), [self.source])

    def download(self, _url):
        path = Path(media.work_dir.get()) / "download.mp4"
        path.write_bytes(self.source.read_bytes())
        self.job = path.parent
        return str(path)

    def test_only_playback_survives_success_then_release(self):
        with patch.object(audio, "download_direct_media", self.download):
            result = pipeline.run_pipeline(URL, allow_local=False)
        self.addCleanup(pipeline.release_playback, result)
        player = Path(result["video_path"])
        self.assertFalse(self.job.exists())
        self.assertEqual(player.read_bytes(), self.source.read_bytes())
        self.assertEqual(list(player.parent.iterdir()), [player])
        pipeline.release_playback(result)
        self.assertFalse(player.parent.exists())

    def test_failure_and_interruption_cleanup(self):
        with patch.object(audio, "download_direct_media", self.download):
            for stage, error in [("transcribe_all", KeyboardInterrupt), ("index_video", RuntimeError)]:
                self.services[stage].side_effect = error
                with self.assertRaises(error):
                    pipeline.run_pipeline(URL)
                self.assertFalse(self.job.exists())
                self.services[stage].side_effect = None

    def test_probe_limits_and_decode_timeout(self):
        with patch.object(media, "MAX_BYTES", 1), self.assertRaises(ValueError):
            media.duration(self.source)
        with patch.object(media, "MAX_SECONDS", 1), self.assertRaises(ValueError):
            media.duration(self.source)
        with patch.object(media.subprocess, "run") as run:
            for value in ("N/A", "nan", "inf", "-1", "0"):
                run.return_value.stdout = value
                run.return_value.returncode = 0
                with self.assertRaises(ValueError):
                    media.duration(self.source)
            self.assertEqual(run.call_args.kwargs["timeout"], 30)
            run.side_effect = subprocess.TimeoutExpired("ffmpeg", 300)
            with media.media_job() as folder, patch.object(media, "duration", return_value=2):
                with self.assertRaises(subprocess.TimeoutExpired):
                    audio.convert_to_wav(str(self.source))
                self.assertEqual(list(Path(folder).iterdir()), [])
                self.assertEqual(run.call_args.kwargs["timeout"], media.PROCESS_TIMEOUT)
