import os
import yt_dlp
from pydub import AudioSegment


DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_yt_audio(url: str) -> str:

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
        "quiet": True
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = ydl.prepare_filename(info)

    wav_path = os.path.splitext(downloaded_path)[0] + ".wav"

    if not os.path.exists(wav_path):
        raise FileNotFoundError(wav_path)

    return wav_path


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

    if source.startswith(("http://", "https://")):

        print("Detected video URL. Downloading audio...")

        source_audio_path = download_yt_audio(source)

    else:

        if not os.path.isfile(source):
            raise FileNotFoundError(f"Input file not found: {source}")

        print("Detected local media file.")

        source_audio_path = source

    print("Converting audio to 16 kHz mono WAV...")

    wav_path = convert_to_wav(source_audio_path)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready — {len(chunks)} chunk(s) created.")

    return chunks
