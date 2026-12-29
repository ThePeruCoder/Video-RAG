"""Standalone vector-only and keyword-only retrieval entry points."""

import json
from pathlib import Path

from langchain_core.documents import Document
from pgvector import Vector

from core.database import get_connection
from core.embeddings import VoyageEmbeddings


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

    results = [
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

    # Save retrieval baseline
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    log_entry = {
        "question": question,
        "document_id": document_id,
        "top_k": k,
        "retrieved_chunks": [
            {
                "chunk_index": doc.metadata["chunk_index"],
                "page_number": doc.metadata["page_number"],
                "distance": doc.metadata["distance"],
                "content": doc.page_content
            }
            for doc in results
        ]
    }

    with open(
        log_dir / "retrieval_baseline.jsonl",
        "a",
        encoding="utf-8"
    ) as file:
        file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(f"\nRetrieval baseline: {question}")
    for doc in results:
        print(
            f"Chunk {doc.metadata['chunk_index']} | "
            f"Page {doc.metadata['page_number']} | "
            f"Distance {doc.metadata['distance']:.4f}"
        )

    return results


def search_keyword_document_chunks(
    question: str,
    document_id: str,
    k: int = 4
) -> list[Document]:

    if not question.strip() or not document_id:
        return []

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    content,
                    chunk_index,
                    document_name,
                    page_number,
                    ts_rank_cd(
                        content_tsv,
                        websearch_to_tsquery('english', %s)
                    ) AS rank
                FROM document_chunks
                WHERE document_id = %s
                AND content_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT %s
                """,
                (question, document_id, question, k)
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
                "keyword_rank": float(row[4])
            }
        )
        for row in rows
    ]
