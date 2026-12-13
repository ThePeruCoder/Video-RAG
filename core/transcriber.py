"""Cloud-based English transcription using Groq Whisper."""

import os
from typing import Any

from groq import Groq

DEFAULT_GROQ_STT_MODEL = "whisper-large-v3-turbo"
MAX_AUDIO_BYTES = 24_000_000

_client = None
_client_api_key = None


def get_stt_model() -> str:
    return os.getenv("GROQ_STT_MODEL", DEFAULT_GROQ_STT_MODEL)


def get_groq_client():
    global _client, _client_api_key

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    if _client is None or _client_api_key != api_key:
        _client = Groq(api_key=api_key)
        _client_api_key = api_key

    return _client


def get_field(value: Any, name: str, default=None):
    if isinstance(value, dict):
        return value.get(name, default)

    return getattr(value, name, default)


def transcribe_chunk(
    chunk_path: str,
    start_seconds: float = 0.0
) -> dict:

    file_size = os.path.getsize(chunk_path)

    if file_size > MAX_AUDIO_BYTES:
        raise ValueError(
            f"Audio chunk exceeds the safe upload limit: "
            f"{file_size / (1024 * 1024):.1f} MB"
        )

    client = get_groq_client()

    with open(chunk_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            file=(
                os.path.basename(chunk_path),
                audio_file,
                "audio/wav"
            ),
            model=get_stt_model(),
            language="en",
            response_format="verbose_json",
            timestamp_granularities=["segment"],
            temperature=0.0
        )

    raw_segments = get_field(response, "segments", []) or []

    segments = []

    for segment in raw_segments:
        text = (get_field(segment, "text", "") or "").strip()

        if not text:
            continue

        start = get_field(segment, "start")
        end = get_field(segment, "end")

        segments.append({
            "start": (
                round(start_seconds + float(start), 3)
                if start is not None else None
            ),
            "end": (
                round(start_seconds + float(end), 3)
                if end is not None else None
            ),
            "text": text
        })

    text = (get_field(response, "text", "") or "").strip()

    if not text and segments:
        text = " ".join(segment["text"] for segment in segments)

    return {
        "text": text,
        "segments": segments
    }


def transcribe_all(chunks: list[dict]) -> dict:

    if not chunks:
        raise ValueError("No audio chunks provided.")

    print(
        f"Using Groq API ({get_stt_model()}) "
        "for English transcription."
    )

    full_text_parts = []
    all_segments = []

    for index, chunk in enumerate(chunks, start=1):

        print(f"Transcribing chunk {index}/{len(chunks)} with Groq...")

        result = transcribe_chunk(
            chunk["path"],
            start_seconds=chunk["start_seconds"]
        )

        if result["text"]:
            full_text_parts.append(result["text"])

        all_segments.extend(result["segments"])

    print("Transcription complete.")

    return {
        "text": " ".join(full_text_parts).strip(),
        "segments": all_segments
    }
