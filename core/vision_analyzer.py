
import os
import mimetypes

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()

MODEL = "gemini-3.5-flash-lite"


def describe_frame(image_path: str, timestamp: float) -> dict:

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Frame not found: {image_path}")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    mime_type, _ = mimetypes.guess_type(image_path)

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Unsupported image format.")

    with open(image_path, "rb") as image:
        image_bytes = image.read()

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type=mime_type
            ),
            (
                f"Describe this video frame at {timestamp:.2f} seconds. "
                "Include important details useful for answering "
                "questions about the video."
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a visual analysis component for a video RAG system. "
                "Describe only details clearly visible in the image. "
                "Do not invent objects, people, text, settings, or actions. "
                "If something is ambiguous, explicitly say so. "
                "Focus on diagrams, charts, slides, tables, scientific concepts, "
                "relationships between components, and readable on-screen text. "
                "Keep descriptions factual, concise, and useful for answering "
                "questions about the video. "
                "Limit your response to 120-180 words. "
                "Do not transcribe lengthy paragraphs."
            ),
            temperature=0.2,
            max_output_tokens=400
        )
    )

    description = (response.text or "").strip()
    if not description:
        raise RuntimeError("Gemini returned an empty description.")

    return {
        "timestamp": timestamp,
        "description": description
    }


def describe_frames(frames: list[dict]) -> list[dict]:

    descriptions = []

    for frame in frames:
        timestamp = frame["timestamp"]

        try:
            result = describe_frame(
                image_path=frame["path"],
                timestamp=timestamp
            )

            descriptions.append(result)

        except (FileNotFoundError, ValueError):
            raise

        except Exception as e:
            print(
                f"Warning: Failed to analyze frame at "
                f"{timestamp:.2f}s: {e}"
            )
            continue

    print(
        f"Visual analysis complete: "
        f"{len(descriptions)}/{len(frames)} frames analyzed."
    )

    if frames and not descriptions:
        raise RuntimeError(f"Visual analysis failed for all {len(frames)} frames.")

    return descriptions
