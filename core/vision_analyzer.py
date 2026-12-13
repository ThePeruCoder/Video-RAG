
import os
import base64
import mimetypes

from dotenv import load_dotenv
from groq import Groq


load_dotenv()

MODEL = "qwen/qwen3.8-27b"


def describe_frame(image_path: str, timestamp: float) -> dict:

    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Frame not found: {image_path}")

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    mime_type, _ = mimetypes.guess_type(image_path)

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Unsupported image format.")

    with open(image_path, "rb") as image:
        encoded_image = base64.b64encode(image.read()).decode("utf-8")

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a visual analysis component for a video RAG system. "
                    "Describe only details clearly visible in the image. "
                    "Do not invent objects, people, facial features, text, settings, "
                    "or actions. If something is ambiguous, explicitly say so. "
                    "Focus on the main visual elements, scientific concepts, "
                    "diagrams, charts, slides, and readable on-screen text. "
                    "Keep the description factual, concise, and useful for answering "
                    "questions about the video. "
                    "Limit your response to 120-180 words. "
                    "Prioritize visual elements, relationships between components, "
                    "important diagram labels, and readable text. "
                    "Do not transcribe lengthy paragraphs."
                )
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Describe this video frame at "
                            f"{timestamp:.2f} seconds. "
                            "Include important details useful for answering "
                            "questions about the video."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{encoded_image}"
                        }
                    }
                ]
            }
        ],
        temperature=0.2,
        max_completion_tokens=700,
    )

    return {
        "timestamp": timestamp,
        "description": response.choices[0].message.content.strip()
    }


def describe_frames(frames: list[dict]) -> list[dict]:

    descriptions = []

    for frame in frames:
        result = describe_frame(
            image_path=frame["path"],
            timestamp=frame["timestamp"]
        )

        descriptions.append(result)

    return descriptions
