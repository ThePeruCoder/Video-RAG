import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urljoin, urlparse
import wave

import requests

from utils import media
from utils.media_worker import check_url
from utils.youtube import youtube_url

DOWNLOAD_DIR = "downloads"


def _download(url, mode):
    check_url(url)
    folder = Path(tempfile.mkdtemp(dir=media.work_dir.get()))
    try:
        subprocess.run(
            [sys.executable, "-m", "utils.media_worker"],
            cwd=Path(__file__).resolve().parents[1],
            input=json.dumps([url, str(folder), mode]), text=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=media.PROCESS_TIMEOUT, check=True,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Media download timed out.") from None
    except subprocess.CalledProcessError:
        raise RuntimeError("Media download failed. Check the public URL and media limits.") from None

    files = [folder / name for name in json.loads((folder / "files.json").read_text())]
    if sum(f.stat().st_size for f in files) > media.MAX_BYTES:
        raise ValueError("Media exceeds the 256 MiB size limit.")
    if len(files) == 1:
        return str(files[0])

    # Merge separate platform video and audio tracks from local files only.
    output = folder / "merged.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", *media.INPUT_OPTIONS, "-i", files[0],
         *media.INPUT_OPTIONS, "-i", files[1], "-map", "0:v:0", "-map", "1:a:0",
         "-c", "copy", output],
        check=True, timeout=media.PROCESS_TIMEOUT, stderr=subprocess.DEVNULL,
    )
    return str(output)


def download_direct_media(url: str, *, directory=None) -> str:
    if directory is None and media.work_dir.get() is not None:
        return _download(url, "direct")
    extensions = {
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/quicktime": ".mov",
        "audio/mpeg": ".mp3",
        "audio/wav": ".wav",
        "audio/mp4": ".m4a",
    }

    directory = directory or DOWNLOAD_DIR
    os.makedirs(directory, exist_ok=True)
    for _ in range(6):
        check_url(url)
        with requests.get(
            url, stream=True, timeout=30, allow_redirects=False,
            headers={"Accept-Encoding": "identity"},
        ) as response:
            response.raise_for_status()
            if response.is_redirect is True:
                url = urljoin(url, response.headers["Location"])
                continue
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("Compressed media transfers are unsupported.")
            if int(response.headers.get("Content-Length", 0)) > media.MAX_BYTES:
                raise ValueError("Media exceeds the 256 MiB size limit.")
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            extension = extensions.get(content_type)
            if content_type in {"", "application/octet-stream"}:
                extension = os.path.splitext(urlparse(url).path)[1].lower()
            if extension not in extensions.values():
                raise ValueError(f"Unsupported media type: {content_type}")

            with tempfile.NamedTemporaryFile(dir=directory, suffix=extension, delete=False) as file:
                try:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if file.tell() + len(chunk) > media.MAX_BYTES:
                            raise ValueError("Media exceeds the 256 MiB size limit.")
                        file.write(chunk)
                    return file.name
                except BaseException:
                    file.close()
                    os.unlink(file.name)
                    raise
    raise ValueError("Too many media redirects.")


def convert_to_wav(input_path: str) -> str:
    media.duration(input_path)
    with tempfile.NamedTemporaryFile(dir=media.work_dir.get(), suffix=".wav", delete=False) as wav:
        output_path = wav.name
    try:
        # Stream to disk and decode one extra second to detect misleading durations.
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", *media.INPUT_OPTIONS,
             "-i", os.path.abspath(input_path), "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", "-t", str(media.MAX_SECONDS + 1), output_path],
            check=True, timeout=media.PROCESS_TIMEOUT, stderr=subprocess.DEVNULL,
        )
        with wave.open(output_path) as audio:
            if audio.getnframes() > media.MAX_SECONDS * 16000:
                raise ValueError("Decoded audio exceeds the duration limit.")
        return output_path
    except BaseException:
        os.unlink(output_path)
        raise


def chunk_audio(wav_path: str, chunk_minutes: int = 8) -> list[dict]:
    chunks = []
    with wave.open(wav_path) as audio:
        rate = audio.getframerate()
        frames = int(chunk_minutes * 60 * rate)
        for start in range(0, audio.getnframes(), frames):
            path = f"{wav_path}_chunk_{len(chunks)}.wav"
            with wave.open(path, "wb") as chunk:
                chunk.setparams(audio.getparams())
                chunk.writeframes(audio.readframes(frames))
            chunks.append({
                "path": path,
                "start_seconds": start / rate,
                "duration_seconds": min(frames, audio.getnframes() - start) / rate,
            })
    return chunks


def _download_media(source: str, *, audio_only: bool) -> str:
    if youtube_url(source):
        raise ValueError("Use the Gemini video pipeline for YouTube URLs.")
    if urlparse(source).path.lower().endswith((".mp4", ".webm", ".mov", ".mp3", ".wav", ".m4a")):
        return download_direct_media(source)
    # Retain support for other hosted video platforms.
    return _download(source, "audio" if audio_only else "video")


def process_input(source: str) -> list[dict]:

    source = source.strip()

    if not source:
        raise ValueError("Please provide a video URL or local media file.")

    if source.startswith(("http://", "https://")):
        print("Detected video URL. Downloading audio...")
        source_audio_path = _download_media(source, audio_only=True)

    else:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Input file not found: {source}")

        print("Detected local media file.")
        source_audio_path = source

    try:
        print("Converting audio to 16 kHz mono WAV...")
        wav_path = convert_to_wav(source_audio_path)

        print("Chunking audio...")
        chunks = chunk_audio(wav_path)

        if not chunks:
            raise RuntimeError("No audio chunks were generated.")

        print(f"Audio ready — {len(chunks)} chunk(s) created.")

        return chunks

    except Exception as e:
        raise RuntimeError(f"Audio processing failed: {e}") from None


def process_video_input(source: str) -> dict:

    source = source.strip()

    if not source:
        raise ValueError("Please provide a video URL or local media file.")

    if source.startswith(("http://", "https://")):
        print("Downloading video...")
        video_path = _download_media(source, audio_only=False)

    else:
        if not os.path.isfile(source):
            raise FileNotFoundError(f"Input file not found: {source}")

        print("Using local video file...")
        video_path = source

    try:
        print("Extracting audio...")
        wav_path = convert_to_wav(video_path)

        print("Chunking audio...")
        chunks = chunk_audio(wav_path)

        if not chunks:
            raise RuntimeError("No audio chunks were generated.")

        print(f"Audio ready — {len(chunks)} chunk(s) created.")

        return {
            "video_path": video_path,
            "chunks": chunks
        }

    except Exception as e:
        raise RuntimeError(f"Video processing failed: {e}") from None
