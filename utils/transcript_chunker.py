"""Build timestamped transcript chunks, falling back to plain text."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(
    transcript: str,
    segments: list[dict] | None = None
) -> list[Document]:

    docs = []

    if segments:
        chunk_size = 500
        current_segments = []
        current_length = 0

        for segment in segments:
            text = segment.get("text", "").strip()

            if not text:
                continue

            if current_segments and current_length + len(text) > chunk_size:
                docs.append(
                    Document(
                        page_content=" ".join(
                            s["text"] for s in current_segments
                        ),
                        metadata={
                            "chunk_index": len(docs),
                            "start_seconds": current_segments[0]["start"],
                            "end_seconds": current_segments[-1]["end"],
                            "source_type": "transcript"
                        }
                    )
                )

                # Carry the last segment into the next chunk for context.
                overlap_segment = current_segments[-1]
                current_segments = [overlap_segment]
                current_length = len(overlap_segment["text"])

            current_segments.append(segment)
            current_length += len(text)

        if current_segments:
            docs.append(
                Document(
                    page_content=" ".join(
                        s["text"] for s in current_segments
                    ),
                    metadata={
                        "chunk_index": len(docs),
                        "start_seconds": current_segments[0]["start"],
                        "end_seconds": current_segments[-1]["end"],
                        "source_type": "transcript"
                    }
                )
            )

    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_text(transcript)

        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "chunk_index": i,
                    "source_type": "transcript"
                }
            )
            for i, chunk in enumerate(chunks)
        ]

    if not docs:
        raise ValueError("No transcript chunks available.")

    return docs
