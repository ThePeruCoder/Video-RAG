"""Source-specific SQL and conversion of Neon rows to ranking candidates."""

from core.retrieval.ranking import Candidate


def _video_candidate(row) -> Candidate:
    chunk_id, content, index, start, end, source, score = row
    return Candidate(chunk_id, content, {
        "chunk_index": index,
        "start_seconds": start,
        "end_seconds": end,
        "source_type": source,
    }, float(score))


def _document_candidate(row) -> Candidate:
    chunk_id, content, index, name, page, section, level, parent_id, score = row
    return Candidate(chunk_id, content, {
        "chunk_index": index,
        "document_name": name,
        "page_number": page,
        "section": section,
        "heading_level": level,
        "parent_id": parent_id,
        "source_type": "document",
    }, float(score))


def video_candidates(cur, question, video_id, query_vector, candidate_k):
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
    return ([_video_candidate(row) for row in vector_rows],
            [_video_candidate(row) for row in keyword_rows])


def document_candidates(cur, question, document_id, query_vector, candidate_k, section, heading_level):
    filters = []
    filter_params = []

    if section is not None:
        filters.append("AND section = %s")
        filter_params.append(section)

    if heading_level is not None:
        filters.append("AND heading_level = %s")
        filter_params.append(heading_level)

    filter_sql = " ".join(filters)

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
    return ([_document_candidate(row) for row in vector_rows],
            [_document_candidate(row) for row in keyword_rows])


def fetch_parents(cur, document_id, parent_ids):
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
    return {row[0]: row for row in parent_rows}
