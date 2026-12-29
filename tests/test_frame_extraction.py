import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import video_processor


class FrameExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for binary in ("ffmpeg", "ffprobe"):
            if not shutil.which(binary):
                raise RuntimeError(f"{binary} must be installed and on PATH")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        frames_patch = patch.object(
            video_processor, "FRAME_DIR", str(self.root / "frames")
        )
        frames_patch.start()
        self.addCleanup(frames_patch.stop)

    def create_video(self, duration):
        """Create a small, silent video fixture; no external media is needed."""
        path = self.root / f"fixture_{duration}s.mp4"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi",
                "-i", f"color=c=blue:s=96x64:r=1:d={duration}",
                "-an", "-c:v", "mpeg4", "-y", str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return path

    def check_files(self, frames):
        self.assertTrue(frames)
        for frame in frames:
            path = Path(frame["path"])
            self.assertTrue(path.is_file(), f"Missing frame: {path}")
            self.assertGreater(path.stat().st_size, 0)

    def test_short_video_still_has_one_frame(self):
        video = self.create_video(2)
        frames = video_processor.extract_frames(str(video))
        self.check_files(frames)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["timestamp"], 0)

    def test_longer_video_preserves_30_second_interval(self):
        video = self.create_video(65)
        frames = video_processor.extract_frames(str(video))
        self.check_files(frames)
        self.assertEqual([f["timestamp"] for f in frames], [0, 30, 60])

    def test_max_frames_is_respected(self):
        video = self.create_video(65)
        frames = video_processor.extract_frames(
            str(video), interval=1, max_frames=3
        )
        self.check_files(frames)
        self.assertLessEqual(len(frames), 3)
