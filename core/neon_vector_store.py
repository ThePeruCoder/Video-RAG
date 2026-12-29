"""Hybrid search orchestration and public vector-store entry points."""

from langchain_core.documents import Document
from pgvector import Vector

from core.database import get_connection
from core.embeddings import VoyageEmbeddings
from core.indexing import index_document, index_transcript, index_video, index_visual_descriptions
from core.retrieval.baselines import (
    search_keyword_document_chunks,
    search_similar_chunks,
    search_similar_document_chunks,
)
from core.retrieval.queries import document_candidates, fetch_parents, video_candidates
from core.retrieval.ranking import fuse_candidates, get_reranker, rerank_documents
from utils.transcript_chunker import create_chunks

__all__ = [
    "create_chunks", "get_connection", "get_reranker", "index_document",
    "index_transcript", "index_video", "index_visual_descriptions", "rerank_documents",
    "search_hybrid_document_chunks", "search_hybrid_video_chunks",
    "search_keyword_document_chunks", "search_similar_chunks", "search_similar_document_chunks",
]


def search_hybrid_video_chunks(
    question: str,
    video_id: str,
    k: int = 4,
    candidate_k: int = 10,
    rrf_constant: int = 60,
    query_vector: Vector | None = None
) -> list[Document]:

    if not question.strip() or not video_id:
        return []

    if k <= 0 or candidate_k <= 0 or rrf_constant <= 0:
        raise ValueError(
            "k, candidate_k and rrf_constant must be positive."
        )

    if query_vector is None:
        embeddings = VoyageEmbeddings()
        query_vector = Vector(embeddings.embed_query(question))

    with get_connection() as conn, conn.cursor() as cur:
        vectors, keywords = video_candidates(cur, question, video_id, query_vector, candidate_k)

    candidates = fuse_candidates(vectors, keywords, rrf_constant)
    results = rerank_documents(question, candidates, k=k)
    print(
        f"Video hybrid retrieval: {len(vectors)} vector + {len(keywords)} keyword candidates; "
        f"{len(results)} reranked results."
    )
    return results


def search_hybrid_document_chunks(
    question: str,
    document_id: str,
    k: int = 4,
    candidate_k: int = 10,
    rrf_constant: int = 60,
    query_vector: Vector | None = None,
    section: str | None = None,
    heading_level: int | None = None
) -> list[Document]:

    if not question.strip() or not document_id:
        return []

    if k <= 0 or candidate_k <= 0 or rrf_constant <= 0:
        raise ValueError("k, candidate_k and rrf_constant must be positive.")

    if heading_level is not None and heading_level <= 0:
        raise ValueError("heading_level must be positive.")

    if query_vector is None:
        embeddings = VoyageEmbeddings()
        query_vector = Vector(embeddings.embed_query(question))

    with get_connection() as conn, conn.cursor() as cur:
        vectors, keywords = document_candidates(
            cur, question, document_id, query_vector, candidate_k, section, heading_level
        )

    candidates = fuse_candidates(vectors, keywords, rrf_constant)
    # Rerank children before applying the final limit to distinct parents.
    children = rerank_documents(question, candidates, k=candidate_k)
    return _expand_parents(document_id, children, k)


def _expand_parents(document_id: str, children: list[Document], k: int) -> list[Document]:
    grouped = {}
    for child in children:
        parent_id = child.metadata.get("parent_id")
        if parent_id is None:
            continue
        grouped.setdefault(parent_id, []).append(child.metadata)
        if len(grouped) >= k:
            break

    if not grouped:
        return []

    with get_connection() as conn, conn.cursor() as cur:
        parents = fetch_parents(cur, document_id, list(grouped))

    results = []
    for parent_id, matches in grouped.items():
        if parent_id not in parents:
            continue
        _, content, index, name, page, section, level = parents[parent_id]
        best = matches[0]
        results.append(Document(
            page_content=content,
            metadata={
                "parent_id": parent_id,
                "parent_index": index,
                "document_name": name,
                "page_number": page,
                "section": section,
                "heading_level": level,
                "source_type": "document",
                "child_chunk_indices": [match["chunk_index"] for match in matches],
                "rerank_score": best.get("rerank_score"),
                "rrf_score": best.get("rrf_score"),
                "vector_distance": best.get("vector_distance"),
                "keyword_rank": best.get("keyword_rank"),
            },
        ))
    return results
