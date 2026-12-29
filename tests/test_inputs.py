import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.video_fixtures import MockVideoCase
from utils import audio_processor


class InputTests(MockVideoCase):
    def test_document(self):
        from utils.document_chunker import chunk_document
        from utils.document_processor import process_document

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "notes.txt"
            path.write_text("The project is complete.")
            chunks = chunk_document(process_document(str(path)), path.name)
        self.assertEqual(chunks["children"][0]["content"], "The project is complete.")
        self.send.assert_not_called()

    def test_direct_download(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(
            audio_processor, "DOWNLOAD_DIR", folder
        ), patch.object(audio_processor.requests, "get") as get:
            response = get.return_value.__enter__.return_value
            response.headers = {"Content-Type": "application/octet-stream"}
            response.iter_content.return_value = [b"demo"]
            paths = [audio_processor.download_direct_media("https://example.org/test.mp4?x") for _ in range(2)]
            self.assertNotEqual(*paths)
            self.assertEqual(Path(paths[0]).read_bytes(), b"demo")


class MediaPreparationTests(unittest.TestCase):
    @patch.object(audio_processor, "chunk_audio", return_value=[{"path": "chunk.wav"}])
    @patch.object(audio_processor, "convert_to_wav", return_value="audio.wav")
    @patch.object(audio_processor, "_download_media", return_value="download.mp4")
    def test_download_modes_and_return_shapes(self, download, convert, chunk):
        url = "https://example.org/watch"
        self.assertEqual(audio_processor.process_input(f" {url} "), chunk.return_value)
        download.assert_called_once_with(url, audio_only=True)
        self.assertEqual(audio_processor.process_video_input(url), {
            "video_path": "download.mp4", "chunks": chunk.return_value
        })
        download.assert_called_with(url, audio_only=False)
        convert.assert_called_with("download.mp4")
        chunk.assert_called_with("audio.wav")

    @patch.object(audio_processor, "chunk_audio", return_value=[])
    @patch.object(audio_processor, "convert_to_wav", return_value="audio.wav")
    def test_local_validation_and_empty_audio(self, convert, chunk):
        for process, label in ((audio_processor.process_input, "Audio"),
                               (audio_processor.process_video_input, "Video")):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    process(" ")
                with self.assertRaises(FileNotFoundError):
                    process(__file__ + ".missing")
                with self.assertRaisesRegex(RuntimeError, f"{label} processing failed: No audio chunks"):
                    process(f" {__file__} ")
                convert.assert_called_with(__file__)
