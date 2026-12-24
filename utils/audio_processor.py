import os
import deno
import requests
import yt_dlp
from pydub import AudioSegment
from urllib.parse import urlparse
from yt_dlp.utils import DownloadError

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_yt_audio(url: str) -> str:

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid video URL. Enter a valid HTTP or HTTPS URL.")

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(title)s.%(ext)s"
    )

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav"
            }
        ],
        "quiet": True,
        "no_warnings": True,
        "js_runtimes": {"deno": {"path": str(deno.find_deno_bin())}},
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded_path = ydl.prepare_filename(info)

    except DownloadError as e:
        error = str(e).lower()

        if "login" in error or "authentication" in error:
            raise RuntimeError(
                "This video requires authentication. "
                "Try a publicly accessible video."
            ) from None

        if "unsupported url" in error:
            raise RuntimeError(
                "This platform or URL is not supported by yt-dlp."
            ) from None

        raise RuntimeError(
            f"Video download failed: {str(e).splitlines()[0]}"
        ) from None

    wav_path = os.path.splitext(downloaded_path)[0] + ".wav"

    if not os.path.exists(wav_path):
        raise FileNotFoundError("Downloaded audio file was not found.")

    return wav_path



def download_yt_video(url: str) -> str:

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid video URL.")

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(title)s_video.%(ext)s"
    )

    ydl_opts = {
        "format": "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": output_path,
        "merge_output_format": "mp4",
        "quiet": False,
        "no_warnings": False,
        "verbose" : True,
        "js_runtimes": {"deno": {"path": str(deno.find_deno_bin())}},
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            downloaded_path = ydl.prepare_filename(info)

    except DownloadError as e:
        raise RuntimeError(
            f"Video download failed: {str(e).splitlines()[0]}"
        ) from None

    if not os.path.isfile(downloaded_path):
        mp4_path = os.path.splitext(downloaded_path)[0] + ".mp4"

        if os.path.isfile(mp4_path):
            downloaded_path = mp4_path
        else:
            raise FileNotFoundError("Downloaded video file was not found.")

    return downloaded_path



def download_direct_media(url: str) -> str:
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()

    extensions = {
        "video/mp4": ".mp4",
        "video/webm": ".webm",
        "video/quicktime": ".mov",
        "audio/mpeg": ".mp3",
        "audio/wav": ".wav",
        "audio/mp4": ".m4a",
    }

    extension = next(
        (ext for mime, ext in extensions.items() if mime in content_type),
        None
    )

    if not extension:
        raise ValueError(f"Unsupported media type: {content_type}")

    output_path = os.path.join(
        DOWNLOAD_DIR,
        f"direct_media{extension}"
    )

    with open(output_path, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)

    return output_path

def convert_to_wav(input_path: str) -> str:

    output_path = (
        os.path.splitext(input_path)[0] + "_16k_mono.wav"
    )

    audio = AudioSegment.from_file(input_path)

    audio = (
        audio
        .set_channels(1)
        .set_frame_rate(16000)
        .set_sample_width(2)
    )

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 8) -> list[dict]:

    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []

    for index, start_ms in enumerate(range(0, len(audio), chunk_ms)):

        chunk = audio[start_ms:start_ms + chunk_ms]

        chunk_path = f"{wav_path}_chunk_{index}.wav"

        chunk.export(chunk_path, format="wav")

        chunks.append({
            "path": chunk_path,
            "start_seconds": start_ms / 1000.0,
            "duration_seconds": len(chunk) / 1000.0
        })

    return chunks



def process_input(source: str) -> list[dict]:

    source = source.strip()

    if not source:
        raise ValueError("Please provide a video URL or local media file.")

    if source.startswith(("http://", "https://")):
        print("Detected video URL. Downloading audio...")
        source_audio_path = download_yt_audio(source)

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
        video_path = download_yt_video(source)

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
