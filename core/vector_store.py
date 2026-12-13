import os 
from langchain_chroma import Chroma 
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )



def build_vector_store(
    transcript: str,
    segments: list[dict] | None = None
) -> Chroma:
    print("Building vector store")

    docs = []

    if segments:
        # Group consecutive timestamped segments into chunks.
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

        # Add the final group.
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
        # Backward-compatible fallback for plain transcript strings.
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
        raise ValueError("No transcript chunks available for indexing.")

    embeddings = get_embeddings()

    # Replace the previous video's collection.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR
    )

    vector_store.delete_collection()

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR
    )

    print(f"Indexed {len(docs)} transcript chunks.")

    return vector_store





def load_vector_store() ->Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function= embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store

def get_retriever(vector_store : Chroma, k :int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )


