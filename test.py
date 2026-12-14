
from collections import defaultdict

from langchain_core.documents import Document
from pgvector import Vector

from core.embeddings import VoyageEmbeddings
from core.neon_vector_store import (
    get_connection,
    search_hybrid_document_chunks,
)


DOCUMENT_ID = (
    "bdfaa68d8984f0dc02beaca527b76f207d99b666"
    "d31d1da728ee0728182df697"
)

K = 4
CANDIDATE_K = 10

BENCHMARK = [
    {
        "question": "What is attention?",
        "relevant": {8, 12},
    },
    {
        "question": "Which optimizer did they use?",
        "relevant": {29, 30},
    },
    {
        "question": "What GPU did they use to train the model?",
        "relevant": {6, 33},
    },
    {
        "question": "How does the attention mechanism work?",
        "relevant": {12, 13, 14, 16},
    },
]


def hybrid_search(question, query_vector):
    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    id, content, chunk_index, document_name,
                    page_number, section, heading_level, parent_id,
                    embedding <=> %s AS distance
                FROM document_chunks
                WHERE document_id = %s
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vector, DOCUMENT_ID, query_vector, CANDIDATE_K),
            )
            vector_rows = cur.fetchall()

            cur.execute(
                """
                SELECT
                    id, content, chunk_index, document_name,
                    page_number, section, heading_level, parent_id,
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
                (question, DOCUMENT_ID, question, CANDIDATE_K),
            )
            keyword_rows = cur.fetchall()

    fused = {}

    for rank, row in enumerate(vector_rows, start=1):
        fused[row[0]] = {
            "content": row[1],
            "chunk_index": row[2],
            "document_name": row[3],
            "page_number": row[4],
            "section": row[5],
            "heading_level": row[6],
            "parent_id": row[7],
            "vector_distance": float(row[8]),
            "keyword_rank": None,
            "rrf_score": 1 / (60 + rank),
        }

    for rank, row in enumerate(keyword_rows, start=1):
        chunk_id = row[0]

        if chunk_id not in fused:
            fused[chunk_id] = {
                "content": row[1],
                "chunk_index": row[2],
                "document_name": row[3],
                "page_number": row[4],
                "section": row[5],
                "heading_level": row[6],
                "parent_id": row[7],
                "vector_distance": None,
                "keyword_rank": float(row[8]),
                "rrf_score": 0.0,
            }
        else:
            fused[chunk_id]["keyword_rank"] = float(row[8])

        fused[chunk_id]["rrf_score"] += 1 / (60 + rank)

    ranked = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return [
        Document(
            page_content=item["content"],
            metadata={
                "chunk_index": item["chunk_index"],
                "parent_id": item["parent_id"],
                "rrf_score": item["rrf_score"],
            },
        )
        for item in ranked
    ]


def expand_to_parents(child_docs):
    parent_child_map = {}

    for child in child_docs[:CANDIDATE_K]:
        parent_id = child.metadata.get("parent_id")

        if parent_id is None:
            continue

        if parent_id not in parent_child_map:
            parent_child_map[parent_id] = set()

        parent_child_map[parent_id].add(
            child.metadata["chunk_index"]
        )

        if len(parent_child_map) >= K:
            break

    if not parent_child_map:
        return []

    parent_ids = list(parent_child_map)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id
                FROM document_parent_chunks
                WHERE document_id = %s
                AND id = ANY(%s)
                """,
                (DOCUMENT_ID, parent_ids),
            )
            existing_ids = {row[0] for row in cur.fetchall()}

    return [
        parent_child_map[parent_id]
        for parent_id in parent_ids
        if parent_id in existing_ids
    ]


def evaluate(contexts, relevant):
    covered = set()
    reciprocal_rank = 0.0

    for rank, chunk_indices in enumerate(contexts, start=1):
        matching = chunk_indices & relevant
        covered.update(matching)

        if matching and reciprocal_rank == 0:
            reciprocal_rank = 1 / rank

    recall = len(covered & relevant) / len(relevant)

    return recall, reciprocal_rank


def main():
    embeddings = VoyageEmbeddings()
    questions = [item["question"] for item in BENCHMARK]

    print("Embedding questions in one API request...")

    response = embeddings.client.embed(
        questions,
        model=embeddings.model,
        input_type="query",
    )

    query_vectors = [
        Vector(vector)
        for vector in response.embeddings
    ]

    results = {
        "Hybrid + Parent Retrieval": [],
        "Hybrid + FlashRank + Parent Retrieval": [],
    }

    for index, item in enumerate(BENCHMARK):
        question = item["question"]
        relevant = item["relevant"]
        query_vector = query_vectors[index]

        print("\n" + "=" * 65)
        print(f"Question: {question}")
        print(f"Relevant chunks: {sorted(relevant)}")

        # Experiment A: RRF -> Parent retrieval
        hybrid_children = hybrid_search(question, query_vector)
        hybrid_parents = expand_to_parents(hybrid_children)

        # Experiment B: RRF -> FlashRank -> Parent retrieval
        full_parents = search_hybrid_document_chunks(
            question=question,
            document_id=DOCUMENT_ID,
            k=K,
            candidate_k=CANDIDATE_K,
            query_vector=query_vector,
        )

        full_contexts = []

        for doc in full_parents:
            parent_id = doc.metadata["parent_id"]

            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT chunk_index
                        FROM document_chunks
                        WHERE document_id = %s
                        AND parent_id = %s
                        """,
                        (DOCUMENT_ID, parent_id),
                    )
                    children = {row[0] for row in cur.fetchall()}

            full_contexts.append(children)

        stages = {
            "Hybrid + Parent Retrieval": hybrid_parents,
            "Hybrid + FlashRank + Parent Retrieval": full_contexts,
        }

        for name, contexts in stages.items():
            recall, mrr = evaluate(contexts, relevant)

            results[name].append({
                "recall": recall,
                "mrr": mrr,
            })

            print(f"\n{name}")
            print(f"  Parent contexts: {contexts}")
            print(f"  Recall@4: {recall:.3f} | MRR: {mrr:.3f}")

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    print(f"{'Technique':<43}{'Recall@4':>12}{'MRR':>10}")
    print("-" * 65)

    for name, scores in results.items():
        avg_recall = sum(x["recall"] for x in scores) / len(scores)
        avg_mrr = sum(x["mrr"] for x in scores) / len(scores)

        print(f"{name:<43}{avg_recall:>12.3f}{avg_mrr:>10.3f}")


if __name__ == "__main__":
    main()
