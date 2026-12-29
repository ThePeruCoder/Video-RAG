"""Prepare embeddings and replace source chunks transactionally."""

from langchain_core.documents import Document
from pgvector import Vector

from core.database import get_connection
from core.embeddings import VoyageEmbeddings
from utils.transcript_chunker import create_chunks


def _replace_video_chunks(video_id, docs, source_types):
    texts = [doc.page_content for doc in docs]
    vectors = VoyageEmbeddings().embed_documents(texts) if texts else []
    if len(vectors) != len(docs):
        raise RuntimeError("Embedding count does not match video chunk count.")

    # Lock only during the write so simultaneous analyses cannot append two sets.
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(734914, hashtext(%s))", (video_id,))
        cur.execute(
            "DELETE FROM video_chunks WHERE video_id = %s AND source_type = ANY(%s)",
            (video_id, source_types),
        )
        for doc, vector in zip(docs, vectors):
            metadata = doc.metadata
            cur.execute(
                """
                INSERT INTO video_chunks (
                    video_id, chunk_index, content, embedding,
                    start_seconds, end_seconds, source_type
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    video_id, metadata["chunk_index"], doc.page_content, Vector(vector),
                    metadata.get("start_seconds"), metadata.get("end_seconds"),
                    metadata["source_type"],
                ),
            )
    return len(docs)


def index_transcript(video_id: str, transcript: str, segments=None):
    return _replace_video_chunks(
        video_id, create_chunks(transcript, segments), ["transcript"]
    )


def _visual_chunks(descriptions):
    docs = []
    seen = set()
    for item in descriptions:
        text = item.get("description", "").strip()
        if not text:
            continue
        timestamp = item["timestamp"]
        key = (timestamp, text)
        if key in seen:
            continue
        seen.add(key)
        docs.append(Document(
            page_content=text,
            metadata={
                "chunk_index": len(docs),
                "start_seconds": timestamp,
                "end_seconds": timestamp,
                "source_type": "visual",
            },
        ))
    return docs


def index_visual_descriptions(video_id: str, descriptions: list[dict]) -> int:
    return _replace_video_chunks(video_id, _visual_chunks(descriptions), ["visual"])


def index_video(video_id: str, transcript: str, segments: list[dict], visuals: list[dict]) -> int:
    """Replace both sources atomically, including videos with only one source."""
    speech = create_chunks(transcript, segments) if transcript.strip() or segments else []
    frames = _visual_chunks(visuals)
    if not speech and not frames:
        raise ValueError("No video chunks available.")
    _replace_video_chunks(video_id, speech + frames, ["transcript", "visual"])
    return len(frames)


def index_document(
    document_id: str,
    document_name: str,
    chunks: dict
) -> int:

    if not chunks:
        return 0

    parents = chunks.get("parents", [])
    children = [
        child for child in chunks.get("children", [])
        if child.get("content", "").strip()
    ]

    if not children:
        return 0

    if not parents:
        raise ValueError("Parent chunks are required.")

    parent_indices = {
        parent["parent_index"]
        for parent in parents
    }

    for child in children:
        if child.get("parent_index") not in parent_indices:
            raise ValueError(
                f"Missing parent for child chunk: "
                f"{child.get('parent_index')}"
            )

    embeddings = VoyageEmbeddings()

    vectors = embeddings.embed_documents(
        [child["content"] for child in children]
    )

    if len(vectors) != len(children):
        raise RuntimeError("Embedding count does not match child count.")

    with get_connection() as conn:
        with conn.cursor() as cur:

            # Remove old child and parent records.
            cur.execute(
                """
                DELETE FROM document_chunks
                WHERE document_id = %s
                """,
                (document_id,)
            )

            cur.execute(
                """
                DELETE FROM document_parent_chunks
                WHERE document_id = %s
                """,
                (document_id,)
            )

            # Insert parents and capture their database IDs.
            parent_ids = {}

            for parent in parents:
                cur.execute(
                    """
                    INSERT INTO document_parent_chunks (
                        document_id,
                        document_name,
                        parent_index,
                        content,
                        page_number,
                        section,
                        heading_level
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        document_id,
                        document_name,
                        parent["parent_index"],
                        parent["content"],
                        parent["page"],
                        parent.get("section"),
                        parent.get("heading_level")
                    )
                )

                parent_ids[parent["parent_index"]] = cur.fetchone()[0]

            # Insert children with their corresponding parent IDs.
            for index, (child, vector) in enumerate(zip(children, vectors)):
                cur.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id,
                        document_name,
                        chunk_index,
                        content,
                        embedding,
                        page_number,
                        section,
                        heading_level,
                        parent_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        document_id,
                        document_name,
                        index,
                        child["content"],
                        vector,
                        child["page"],
                        child.get("section"),
                        child.get("heading_level"),
                        parent_ids[child["parent_index"]]
                    )
                )

    print(
        f"Indexed {len(parents)} parent chunks and "
        f"{len(children)} child chunks in Neon."
    )

    return len(children)
