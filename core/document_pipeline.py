"""Process a document upload independently of the Streamlit workspace."""

import hashlib
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from core import neon_vector_store, rag
from utils.document_chunker import chunk_document
from utils.document_processor import process_document


def run_document_pipeline(document_name: str, content: bytes, update_step=None) -> dict:
    @contextmanager
    def stage(key):
        if update_step:
            update_step(key, "active")
        yield
        if update_step:
            update_step(key, "done")

    document_id = hashlib.sha256(content).hexdigest()
    with stage("extract"):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ("upload" + Path(document_name).suffix.lower())
            path.write_bytes(content)
            pages = process_document(str(path))

    with stage("chunk"):
        chunks = chunk_document(pages, document_name)
        if not chunks["children"]:
            raise ValueError("No content could be extracted from this document.")

    with stage("index"):
        indexed_count = neon_vector_store.index_document(document_id, document_name, chunks)

    with stage("rag"):
        chain = rag.create_document_rag_chain(document_id)

    return {
        "document_name": document_name,
        "document_id": document_id,
        "page_count": len(pages),
        "chunk_count": indexed_count,
        "rag_chain": chain,
    }
