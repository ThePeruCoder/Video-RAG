import tempfile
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
