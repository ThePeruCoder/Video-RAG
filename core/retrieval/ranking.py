"""Source-independent reciprocal rank fusion and FlashRank reranking."""

from dataclasses import dataclass
from functools import lru_cache

from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document


@dataclass(frozen=True)
class Candidate:
    chunk_id: int
    content: str
    metadata: dict
    score: float


def fuse_candidates(
    vector_matches: list[Candidate],
    keyword_matches: list[Candidate],
    rrf_constant: int,
) -> list[Document]:
    # Database IDs distinguish speech and visual chunks with the same chunk index.
    # Stable sorting keeps vector insertion order ahead of keyword-only ties.
    fused = {}
    for field, matches in (("vector_distance", vector_matches), ("keyword_rank", keyword_matches)):
        for rank, match in enumerate(matches, start=1):
            if match.chunk_id not in fused:
                fused[match.chunk_id] = Document(
                    page_content=match.content,
                    metadata={
                        **match.metadata,
                        "vector_distance": None,
                        "keyword_rank": None,
                        "rrf_score": 0.0,
                    },
                )
            metadata = fused[match.chunk_id].metadata
            metadata[field] = match.score
            metadata["rrf_score"] += 1 / (rrf_constant + rank)

    return sorted(fused.values(), key=lambda doc: doc.metadata["rrf_score"], reverse=True)


@lru_cache(maxsize=1)
def get_reranker():
    return Ranker(model_name="ms-marco-MiniLM-L-12-v2")


def rerank_documents(
    question: str,
    documents: list[Document],
    k: int = 4
) -> list[Document]:

    if not documents:
        return []

    ranker = get_reranker()

    passages = [
        {
            "id": index,
            "text": doc.page_content,
            "meta": doc.metadata
        }
        for index, doc in enumerate(documents)
    ]

    request = RerankRequest(
        query=question,
        passages=passages
    )

    results = ranker.rerank(request)

    return [
        Document(
            page_content=result["text"],
            metadata={
                **result["meta"],
                "rerank_score": result["score"]
            }
        )
        for result in results[:k]
    ]
