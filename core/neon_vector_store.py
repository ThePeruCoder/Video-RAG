import os
import psycopg
from pgvector.psycopg import register_vector
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector import Vector
from core.embeddings import VoyageEmbeddings


def get_connection():
    from dotenv import load_dotenv
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL missing from .env")

    conn = psycopg.connect(database_url)
    register_vector(conn)

    return conn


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

                current_segments = []
                current_length = 0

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


def index_transcript(
    video_id: str,
    transcript: str,
    segments: list[dict] | None = None
):
    docs = create_chunks(transcript, segments)

    embeddings = VoyageEmbeddings()

    vectors = embeddings.embed_documents(
        [doc.page_content for doc in docs]
    )

    with get_connection() as conn:
        with conn.cursor() as cur:

            # Replace existing chunks for this video.
            cur.execute(
                    """
                    DELETE FROM video_chunks
                    WHERE video_id = %s
                    AND source_type = 'transcript'
                    """,
                    (video_id,)
                )

            for doc, vector in zip(docs, vectors):
                metadata = doc.metadata

                cur.execute(
                    """
                    INSERT INTO video_chunks (
                        video_id,
                        chunk_index,
                        content,
                        embedding,
                        start_seconds,
                        end_seconds,
                        source_type
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        video_id,
                        metadata["chunk_index"],
                        doc.page_content,
                        vector,
                        metadata.get("start_seconds"),
                        metadata.get("end_seconds"),
                        metadata.get("source_type", "transcript")
                    )
                )

    print(f"Indexed {len(docs)} chunks in Neon.")
    return len(docs)


def search_similar_chunks(
    question: str,
    video_id: str,
    k: int = 4
) -> list[Document]:

    embeddings = VoyageEmbeddings()
    query_vector = Vector(embeddings.embed_query(question))

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    content,
                    chunk_index,
                    start_seconds,
                    end_seconds,
                    source_type,
                    embedding <=> %s AS distance
                FROM video_chunks
                WHERE video_id = %s
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vector, video_id, query_vector, k)
            )

            rows = cur.fetchall()

    return [
        Document(
            page_content=row[0],
            metadata={
                "chunk_index": row[1],
                "start_seconds": row[2],
                "end_seconds": row[3],
                "source_type": row[4],
                "distance": float(row[5])
            }
        )
        for row in rows
    ]


def index_visual_descriptions(
    video_id: str,
    descriptions: list[dict]
) -> int:

    if not descriptions:
        return 0

    docs = [
        Document(
            page_content=item["description"],
            metadata={
                "chunk_index": index,
                "start_seconds": item["timestamp"],
                "end_seconds": item["timestamp"],
                "source_type": "visual"
            }
        )
        for index, item in enumerate(descriptions)
        if item.get("description", "").strip()
    ]

    if not docs:
        return 0

    embeddings = VoyageEmbeddings()

    vectors = embeddings.embed_documents(
        [doc.page_content for doc in docs]
    )

    with get_connection() as conn:
        with conn.cursor() as cur:

            for doc, vector in zip(docs, vectors):
                metadata = doc.metadata

                cur.execute(
                    """
                    INSERT INTO video_chunks (
                        video_id,
                        chunk_index,
                        content,
                        embedding,
                        start_seconds,
                        end_seconds,
                        source_type
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        video_id,
                        metadata["chunk_index"],
                        doc.page_content,
                        vector,
                        metadata["start_seconds"],
                        metadata["end_seconds"],
                        metadata["source_type"]
                    )
                )

    print(f"Indexed {len(docs)} visual descriptions in Neon.")
    return len(docs)

def index_document(
    document_id: str,
    document_name: str,
    chunks: list[dict]
) -> int:

    if not chunks:
        return 0

    docs = [
        Document(
            page_content=chunk["content"],
            metadata={
                "chunk_index": index,
                "document_name": document_name,
                "page_number": chunk["page"],
                "source_type": "document"
            }
        )
        for index, chunk in enumerate(chunks)
        if chunk.get("content", "").strip()
    ]

    if not docs:
        return 0

    embeddings = VoyageEmbeddings()

    vectors = embeddings.embed_documents(
        [doc.page_content for doc in docs]
    )

    with get_connection() as conn:
        with conn.cursor() as cur:

            # Replace existing chunks for this document.
            cur.execute(
                """
                DELETE FROM document_chunks
                WHERE document_id = %s
                """,
                (document_id,)
            )

            for doc, vector in zip(docs, vectors):
                metadata = doc.metadata

                cur.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id,
                        document_name,
                        chunk_index,
                        content,
                        embedding,
                        page_number
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        document_id,
                        document_name,
                        metadata["chunk_index"],
                        doc.page_content,
                        vector,
                        metadata["page_number"]
                    )
                )

    print(f"Indexed {len(docs)} document chunks in Neon.")
    return len(docs)


def search_similar_document_chunks(
    question: str,
    document_id: str,
    k: int = 4
) -> list[Document]:

    embeddings = VoyageEmbeddings()
    query_vector = Vector(embeddings.embed_query(question))

    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    content,
                    chunk_index,
                    document_name,
                    page_number,
                    embedding <=> %s AS distance
                FROM document_chunks
                WHERE document_id = %s
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vector, document_id, query_vector, k)
            )

            rows = cur.fetchall()

    return [
        Document(
            page_content=row[0],
            metadata={
                "chunk_index": row[1],
                "document_name": row[2],
                "page_number": row[3],
                "source_type": "document",
                "distance": float(row[4])
            }
        )
        for row in rows
    ]
