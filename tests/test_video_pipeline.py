import json
import os
from unittest.mock import patch

from core import video_pipeline as pipeline
from core.neon_vector_store import create_chunks
from core.youtube_analyzer import analyze_youtube
from tests.video_fixtures import DATA, SHORT, TEST_URL, MockVideoCase
from utils import audio_processor
from utils.youtube import youtube_url


class VideoTests(MockVideoCase):
    def test_urls(self):
        for url in [SHORT, TEST_URL + "&list=abc", "youtube.com/shorts/x2jRs7Qqai8",
                    "https://www.youtube-nocookie.com/embed/x2jRs7Qqai8",
                    "https://m.youtube.com/live/x2jRs7Qqai8"]:
            self.assertEqual(youtube_url(url), TEST_URL)
        for url in ["a.mp4", "https://youtube.com.example.org/file.mp4"]:
            self.assertIsNone(youtube_url(url))
        with self.assertRaises(ValueError):
            pipeline.run_pipeline("https://youtube.com/playlist?list=abc")
        self.services["process_video_input"].assert_not_called()

    def test_default_youtube_model(self):
        os.environ.pop("GEMINI_VIDEO_MODEL", None)
        analyze_youtube(TEST_URL)
        self.assertIn("gemini-3.6-flash:generateContent", str(self.send.call_args.args[0].url))

    def test_youtube(self):
        result = pipeline.run_pipeline(SHORT)
        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        self.assertIn("test-model", str(request.url))
        body = json.loads(request.content)
        self.assertEqual(body["contents"][0]["parts"][0]["fileData"]["file_uri"], TEST_URL)
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
        for key in ("process_video_input", "transcribe_all", "extract_frames", "describe_frames"):
            self.services[key].assert_not_called()
        self.assertEqual(result["video_path"], TEST_URL)
        self.assertEqual(result["transcript"], "Hello. Next.")
        segments = result["transcript_segments"]
        doc = create_chunks(result["transcript"], segments)[0]
        self.assertEqual((doc.metadata["start_seconds"], doc.metadata["end_seconds"]), (0, 65))
        self.services["load_rag_chain"].assert_called_once_with(TEST_URL)
        self.services["index_video"].assert_called_once_with(TEST_URL, "Hello. Next.", segments, DATA["visual_descriptions"])

    def test_silent(self):
        self.reply(dict(DATA, segments=[]))
        result = pipeline.run_pipeline(SHORT)
        self.assertFalse(result["transcript"])
        self.services["load_rag_chain"].assert_called_once_with(TEST_URL)
        self.services["generate_title"].assert_called_once_with("Blue slide.")

    def test_errors_before_indexing(self):
        for data in [{}, dict(DATA, segments=[{"start": 5, "end": 1, "text": "bad"}]),
                     dict(DATA, visual_descriptions=[{"timestamp": -1, "description": "bad"}])]:
            self.reply(data)
            with self.assertRaises(RuntimeError):
                pipeline.run_pipeline(SHORT)
        self.reply(DATA, "MAX_TOKENS")
        with self.assertRaisesRegex(RuntimeError, "output limit"):
            pipeline.run_pipeline(SHORT)
        self.services["index_video"].assert_not_called()
        with patch.dict(os.environ, GEMINI_API_KEY=""):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                analyze_youtube(TEST_URL)

    def test_mp4(self):
        source = "https://example.org/demo.mp4?signature=123"
        with patch.object(audio_processor, "download_direct_media", return_value="demo.mp4") as download, \
             patch.object(audio_processor, "convert_to_wav", return_value="audio.wav"), \
             patch.object(audio_processor, "chunk_audio", return_value=["chunk"]):
            self.services["process_video_input"].side_effect = audio_processor.process_video_input
            self.services["transcribe_all"].return_value = {"text": "Hello", "segments": []}
            pipeline.run_pipeline(source)
            download.assert_called_once_with(source)
        self.services["transcribe_all"].assert_called_once_with(["chunk"])
        self.services["extract_frames"].assert_called_once_with("demo.mp4")
        self.services["describe_frames"].assert_called_once()
        self.send.assert_not_called()
