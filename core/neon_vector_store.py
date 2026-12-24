import os
import json
from pathlib import Path
from functools import lru_cache
from flashrank import Ranker, RerankRequest
import psycopg
from pgvector.psycopg import register_vector
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector import Vector
from core.embeddings import VoyageEmbeddings


_initialized_databases = set()


def _ensure_schema(conn, database_url):
    if database_url in _initialized_databases:
        return

    # Serialize first use across workers. Existing installations need no DDL rights.
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(734913, 1)")
        ready = conn.execute("""
            SELECT to_regtype('vector') IS NOT NULL
               AND to_regclass('video_chunks') IS NOT NULL
               AND to_regclass('document_parent_chunks') IS NOT NULL
               AND to_regclass('document_chunks') IS NOT NULL
        """).fetchone()[0]
        if not ready:
            try:
                conn.execute(Path(__file__).with_name("schema.sql").read_text())
            except psycopg.errors.InsufficientPrivilege as error:
                raise RuntimeError(
                    "Database setup needs permission to enable pgvector and create "
                    "tables. Use the Neon database owner for initial setup."
                ) from error

    _initialized_databases.add(database_url)


def get_connection():
    from dotenv import load_dotenv
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL missing from .env")

    conn = psycopg.connect(database_url)
    try:
        _ensure_schema(conn, database_url)
        register_vector(conn)
    except Exception:
        conn.close()
        raise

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

    # 1. Vector and keyword retrieval.
    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT
                    id,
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
                (
                    query_vector,
                    video_id,
                    query_vector,
                    candidate_k
                )
            )

            vector_rows = cur.fetchall()

            cur.execute(
                """
                SELECT
                    id,
                    content,
                    chunk_index,
                    start_seconds,
                    end_seconds,
                    source_type,
                    ts_rank_cd(
                        content_tsv,
                        websearch_to_tsquery('english', %s)
                    ) AS rank
                FROM video_chunks
                WHERE video_id = %s
                AND content_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT %s
                """,
                (
                    question,
                    video_id,
                    question,
                    candidate_k
                )
            )

            keyword_rows = cur.fetchall()

    # 2. Reciprocal Rank Fusion.
    fused = {}

    for rank, row in enumerate(vector_rows, start=1):
        chunk_id = row[0]

        fused[chunk_id] = {
            "content": row[1],
            "chunk_index": row[2],
            "start_seconds": row[3],
            "end_seconds": row[4],
            "source_type": row[5],
            "vector_distance": float(row[6]),
            "keyword_rank": None,
            "rrf_score": 1 / (rrf_constant + rank)
        }

    for rank, row in enumerate(keyword_rows, start=1):
        chunk_id = row[0]

        if chunk_id not in fused:
            fused[chunk_id] = {
                "content": row[1],
                "chunk_index": row[2],
                "start_seconds": row[3],
                "end_seconds": row[4],
                "source_type": row[5],
                "vector_distance": None,
                "keyword_rank": float(row[6]),
                "rrf_score": 0.0
            }
        else:
            fused[chunk_id]["keyword_rank"] = float(row[6])

        fused[chunk_id]["rrf_score"] += (
            1 / (rrf_constant + rank)
        )

    ranked_chunks = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    candidate_docs = [
        Document(
            page_content=item["content"],
            metadata={
                "chunk_index": item["chunk_index"],
                "start_seconds": item["start_seconds"],
                "end_seconds": item["end_seconds"],
                "source_type": item["source_type"],
                "vector_distance": item["vector_distance"],
                "keyword_rank": item["keyword_rank"],
                "rrf_score": item["rrf_score"]
            }
        )
        for item in ranked_chunks
    ]

    # 3. Rerank fused candidates.
    results = rerank_documents(
        question,
        candidate_docs,
        k=k
    )

    print(
        f"Video hybrid retrieval: "
        f"{len(vector_rows)} vector + "
        f"{len(keyword_rows)} keyword candidates; "
        f"{len(results)} reranked results."
    )

    return results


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

    filters = []
    filter_params = []

    if section is not None:
        filters.append("AND section = %s")
        filter_params.append(section)

    if heading_level is not None:
        filters.append("AND heading_level = %s")
        filter_params.append(heading_level)

    filter_sql = " ".join(filters)

    # 1. Retrieve child chunks using vector and keyword search.
    with get_connection() as conn:
        with conn.cursor() as cur:

            cur.execute(
                f"""
                SELECT
                    id,
                    content,
                    chunk_index,
                    document_name,
                    page_number,
                    section,
                    heading_level,
                    parent_id,
                    embedding <=> %s AS distance
                FROM document_chunks
                WHERE document_id = %s
                {filter_sql}
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (
                    query_vector,
                    document_id,
                    *filter_params,
                    query_vector,
                    candidate_k
                )
            )

            vector_rows = cur.fetchall()

            cur.execute(
                f"""
                SELECT
                    id,
                    content,
                    chunk_index,
                    document_name,
                    page_number,
                    section,
                    heading_level,
                    parent_id,
                    ts_rank_cd(
                        content_tsv,
                        websearch_to_tsquery('english', %s)
                    ) AS rank
                FROM document_chunks
                WHERE document_id = %s
                {filter_sql}
                AND content_tsv @@ websearch_to_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT %s
                """,
                (
                    question,
                    document_id,
                    *filter_params,
                    question,
                    candidate_k
                )
            )

            keyword_rows = cur.fetchall()

    # 2. Reciprocal Rank Fusion.
    fused = {}

    for rank, row in enumerate(vector_rows, start=1):
        chunk_id = row[0]

        fused[chunk_id] = {
            "content": row[1],
            "chunk_index": row[2],
            "document_name": row[3],
            "page_number": row[4],
            "section": row[5],
            "heading_level": row[6],
            "parent_id": row[7],
            "vector_distance": float(row[8]),
            "keyword_rank": None,
            "rrf_score": 1 / (rrf_constant + rank)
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
                "rrf_score": 0.0
            }
        else:
            fused[chunk_id]["keyword_rank"] = float(row[8])

        fused[chunk_id]["rrf_score"] += (
            1 / (rrf_constant + rank)
        )

    ranked_chunks = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    candidate_docs = [
        Document(
            page_content=item["content"],
            metadata={
                "chunk_index": item["chunk_index"],
                "document_name": item["document_name"],
                "page_number": item["page_number"],
                "section": item["section"],
                "heading_level": item["heading_level"],
                "parent_id": item["parent_id"],
                "source_type": "document",
                "vector_distance": item["vector_distance"],
                "keyword_rank": item["keyword_rank"],
                "rrf_score": item["rrf_score"]
            }
        )
        for item in ranked_chunks
    ]

    # 3. Rerank child candidates.
    reranked_children = rerank_documents(
        question,
        candidate_docs,
        k=candidate_k
    )

    # 4. Collect unique parent IDs in reranked order.
    parent_child_map = {}

    for child in reranked_children:
        parent_id = child.metadata.get("parent_id")

        if parent_id is None:
            continue

        if parent_id not in parent_child_map:
            parent_child_map[parent_id] = {
                "child_chunk_indices": [],
                "best_child_metadata": child.metadata
            }

        parent_child_map[parent_id]["child_chunk_indices"].append(
            child.metadata["chunk_index"]
        )

        if len(parent_child_map) >= k:
            break

    if not parent_child_map:
        return []

    parent_ids = list(parent_child_map.keys())

    # 5. Fetch parent content from Neon.
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    content,
                    parent_index,
                    document_name,
                    page_number,
                    section,
                    heading_level
                FROM document_parent_chunks
                WHERE document_id = %s
                AND id = ANY(%s)
                """,
                (document_id, parent_ids)
            )

            parent_rows = cur.fetchall()

    parents_by_id = {
        row[0]: row
        for row in parent_rows
    }

    # 6. Return parent content with child retrieval metadata.
    results = []

    for parent_id in parent_ids:
        row = parents_by_id.get(parent_id)

        if row is None:
            continue

        child_info = parent_child_map[parent_id]
        child_metadata = child_info["best_child_metadata"]

        results.append(
            Document(
                page_content=row[1],
                metadata={
                    "parent_id": parent_id,
                    "parent_index": row[2],
                    "document_name": row[3],
                    "page_number": row[4],
                    "section": row[5],
                    "heading_level": row[6],
                    "source_type": "document",
                    "child_chunk_indices": child_info[
                        "child_chunk_indices"
                    ],
                    "rerank_score": child_metadata.get(
                        "rerank_score"
                    ),
                    "rrf_score": child_metadata.get("rrf_score"),
                    "vector_distance": child_metadata.get(
                        "vector_distance"
                    ),
                    "keyword_rank": child_metadata.get("keyword_rank")
                }
            )
        )

    return results
