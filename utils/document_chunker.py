def chunk_document(
    pages: list[dict],
    document_name: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = page["content"].strip()

        if not text:
            continue

        for start in range(0, len(text), step):
            content = text[start:start + chunk_size]

            chunks.append({
                "content": content,
                "document_name": document_name,
                "page": page["page"]
            })

            if start + chunk_size >= len(text):
                break

    return chunks
