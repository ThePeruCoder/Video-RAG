
from dotenv import load_dotenv
load_dotenv()  # Must run before importing core modules.

import sys
import tempfile
import re


# ============================================================
# EXTRACTOR RETRY TEST
# Run: uv run test.py extractor
# ============================================================

def test_extractor_retry():
    from unittest.mock import Mock, patch
    from groq import RateLimitError
    from core.extractor import invoke_with_retry

    response = Mock()
    response.status_code = 429
    response.request = Mock()

    rate_limit_error = RateLimitError(
        "Rate limit",
        response=response,
        body=None
    )

    chain = Mock()
    chain.invoke.side_effect = [
        rate_limit_error,
        "Success"
    ]

    with patch("core.extractor.time.sleep") as mock_sleep:
        result = invoke_with_retry(chain, "test transcript")

    assert result == "Success"
    assert chain.invoke.call_count == 2
    mock_sleep.assert_called_once_with(2)

    print("PASS: Extractor retry logic works.")


if len(sys.argv) > 1 and sys.argv[1] == "extractor":
    test_extractor_retry()
    print("\nALL EXTRACTOR TESTS PASSED!")
    sys.exit(0)


# ============================================================
# VECTOR STORE TESTS
# Run: uv run test.py vector-store
# ============================================================

if len(sys.argv) > 1 and sys.argv[1] == "vector-store":

    import core.vector_store as vs
    from core.rag import format_docs, format_timestamp
    from langchain_core.documents import Document

    with tempfile.TemporaryDirectory() as temp_dir:

        vs.CHROMA_DIR = temp_dir
        vs.COLLECTION_NAME = "video_rag_test"

        # TEST 1: Index video A

        transcript_a = (
            "VIDEO_A_MARKER. This is the first test video. "
            "It discusses artificial intelligence, data provenance, "
            "training datasets, and model transparency. " * 30
        )

        print("\nTEST 1: Indexing video A")

        store_a = vs.build_vector_store(transcript_a)
        docs_a = store_a.get(include=["documents"])

        assert len(docs_a["documents"]) > 0
        assert any(
            "VIDEO_A_MARKER" in doc
            for doc in docs_a["documents"]
        )

        print("PASS: Video A indexed.")

        # TEST 2: Replace video A with video B

        transcript_b = (
            "VIDEO_B_MARKER. This is the second test video. "
            "It discusses multimodal retrieval, video understanding, "
            "visual embeddings, and scene detection. " * 30
        )

        print("\nTEST 2: Replacing video A with video B")

        store_b = vs.build_vector_store(transcript_b)
        docs_b = store_b.get(include=["documents"])
        stored_documents = docs_b["documents"]

        assert len(stored_documents) > 0
        assert any(
            "VIDEO_B_MARKER" in doc
            for doc in stored_documents
        )
        assert not any(
            "VIDEO_A_MARKER" in doc
            for doc in stored_documents
        )

        print("PASS: Video B indexed.")
        print("PASS: Old video A chunks removed.")
        print(f"PASS: {len(stored_documents)} chunks currently stored.")

        # TEST 3: Index timestamped segments

        segments = [
            {
                "start": 0.0,
                "end": 12.5,
                "text": "VIDEO_TIMESTAMP_MARKER First segment."
            },
            {
                "start": 12.5,
                "end": 25.0,
                "text": "Second segment discussing video retrieval."
            }
        ]

        timestamp_transcript = " ".join(
            segment["text"] for segment in segments
        )

        print("\nTEST 3: Indexing timestamped segments")

        timestamp_store = vs.build_vector_store(
            timestamp_transcript,
            segments
        )

        stored = timestamp_store.get(
            include=["documents", "metadatas"]
        )

        metadata = stored["metadatas"]

        assert len(metadata) > 0
        assert all(
            "start_seconds" in item
            for item in metadata
        )
        assert all(
            "end_seconds" in item
            for item in metadata
        )

        print("PASS: Timestamp metadata stored.")

        # TEST 4: Verify timestamp values

        print("\nTEST 4: Verifying timestamp values")

        assert metadata[0]["start_seconds"] == 0.0
        assert metadata[0]["end_seconds"] == 25.0

        print("PASS: Timestamp values are correct.")

        # TEST 5: Verify RAG timestamp formatting

        print("\nTEST 5: Verifying RAG timestamp formatting")

        test_docs = [
            Document(
                page_content="Video discusses multimodal retrieval.",
                metadata={
                    "chunk_index": 0,
                    "start_seconds": 0.0,
                    "end_seconds": 25.0,
                    "source_type": "transcript"
                }
            ),
            Document(
                page_content="Video discusses scene detection.",
                metadata={
                    "chunk_index": 1,
                    "start_seconds": 25.0,
                    "end_seconds": 50.0,
                    "source_type": "transcript"
                }
            )
        ]

        assert format_timestamp(0) == "00:00"
        assert format_timestamp(65) == "01:05"
        assert format_timestamp(3661) == "61:01"

        print("PASS: Timestamp conversion verified.")

        formatted_context = format_docs(test_docs)

        assert "[Timestamp: 00:00 - 00:25]" in formatted_context
        assert "[Timestamp: 00:25 - 00:50]" in formatted_context
        assert "multimodal retrieval" in formatted_context
        assert "scene detection" in formatted_context

        print("PASS: Timestamp ranges included in RAG context.")
        print("PASS: Transcript content included in RAG context.")

        # Verify documents without timestamps don't crash.

        docs_without_timestamps = [
            Document(
                page_content="Legacy transcript chunk.",
                metadata={"chunk_index": 0}
            )
        ]

        legacy_context = format_docs(docs_without_timestamps)

        assert "[Timestamp unavailable]" in legacy_context

        print("PASS: Missing timestamp metadata handled safely.")

    print("\nALL VECTOR STORE TESTS PASSED!")
    sys.exit(0)


# ============================================================
# LIVE END-TO-END PIPELINE TEST
# Run: uv run test.py pipeline
# ============================================================

if len(sys.argv) > 1 and sys.argv[1] == "pipeline":

    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all
    from core.summarizer import summarize, generate_title
    from core.extractor import (
        extract_action_items,
        extract_key_decisions,
        extract_questions
    )
    from core.rag import build_rag_chain, ask_question

    source = "https://www.youtube.com/watch?v=yZS9o1nhwBw"

    chunks = process_input(source)

    transcription = transcribe_all(chunks)
    transcript = transcription["text"]
    segments = transcription["segments"]

    print(f"\nTimestamped segments: {len(segments)}")

    print("\n" + "=" * 60)
    print("TRANSCRIPT")
    print("=" * 60)
    print(transcript[:500])

    title = generate_title(transcript)
    summary = summarize(transcript)

    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)

    rag_chain = build_rag_chain(transcript, segments)

    print(f"\nTITLE: {title}")
    print(f"\nSUMMARY:\n{summary}")
    print(f"\nACTION ITEMS:\n{action_items}")
    print(f"\nKEY DECISIONS:\n{decisions}")
    print(f"\nOPEN QUESTIONS:\n{questions}")

    # RAG TEST

    print("\nRAG TEST")

    answer = ask_question(
        rag_chain,
        "What are the main topics discussed in this video?"
    )

    # Validate timestamp citation format.

    timestamps = re.findall(r"\[\d{2,}:\d{2}\]", answer)

    assert timestamps, (
        "No valid [MM:SS] timestamp citations found."
    )

    assert "【" not in answer and "】" not in answer, (
        "Unicode timestamp brackets found in answer."
    )

    print(f"PASS: Timestamp citations verified: {timestamps}")

    print("\nALL PIPELINE TESTS PASSED!")
    sys.exit(0)


# ============================================================
# DEFAULT HELP
# ============================================================

print("Choose a test:")
print("  uv run test.py extractor")
print("  uv run test.py vector-store")
print("  uv run test.py pipeline")
