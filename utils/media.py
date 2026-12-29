"""Job-local media storage and bounds shared by audio and frame extraction."""

import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar

MAX_BYTES = 256 * 1024 * 1024
MAX_SECONDS = 2 * 60 * 60
PROCESS_TIMEOUT = 300
# Prevent downloaded files from acting as playlists or opening network inputs.
INPUT_OPTIONS = [
    "-protocol_whitelist", "file",
    "-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,mpeg,avi,flv,ogg,wav,mp3,aac,flac,asf",
]
work_dir = ContextVar("media_work_dir", default=None)


@contextmanager
def media_job():
    # Streamlit sessions run concurrently. Never change the process working directory.
    with tempfile.TemporaryDirectory(prefix="video-rag-") as folder:
        token = work_dir.set(folder)
        try:
            yield folder
        finally:
            work_dir.reset(token)


def duration(path):
    if os.path.getsize(path) > MAX_BYTES:
        raise ValueError("Media exceeds the 256 MiB size limit.")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", *INPUT_OPTIONS, "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", os.path.abspath(path)],
        capture_output=True, text=True, timeout=30,
    )
    try:
        seconds = float(probe.stdout.strip())
    except ValueError:
        seconds = 0
    if probe.returncode or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Could not determine media duration.")
    if seconds > MAX_SECONDS:
        raise ValueError("Media exceeds the two-hour duration limit.")
    return seconds
