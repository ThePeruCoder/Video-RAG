
from langchain_core.documents import Document
from core.neon_vector_store import create_chunks


def make_segment(text, start, end):
    return {"text": text, "start": start, "end": end}


def test_segment_overlap():
    segments = [
        make_segment("A" * 300, 0, 10),
        make_segment("B" * 300, 10, 20),
        make_segment("C" * 300, 20, 30),
    ]

    docs = create_chunks(" ".join(s["text"] for s in segments), segments)

    assert len(docs) == 3
    assert docs[0].page_content == "A" * 300
    assert docs[1].page_content == "A" * 300 + " " + "B" * 300
    assert docs[2].page_content == "B" * 300 + " " + "C" * 300

    print("PASS: Adjacent chunks share the previous segment")


def test_timestamps():
    segments = [
        make_segment("A" * 300, 5, 10),
        make_segment("B" * 300, 10, 20),
        make_segment("C" * 300, 20, 30),
    ]

    docs = create_chunks(" ".join(s["text"] for s in segments), segments)

    assert docs[0].metadata["start_seconds"] == 5
    assert docs[0].metadata["end_seconds"] == 10
    assert docs[1].metadata["start_seconds"] == 5
    assert docs[1].metadata["end_seconds"] == 20
    assert docs[2].metadata["start_seconds"] == 10
    assert docs[2].metadata["end_seconds"] == 30

    print("PASS: Overlap preserves timestamp metadata")


def test_chunk_indices():
    segments = [
        make_segment("A" * 300, 0, 10),
        make_segment("B" * 300, 10, 20),
        make_segment("C" * 300, 20, 30),
    ]

    docs = create_chunks(" ".join(s["text"] for s in segments), segments)

    assert [doc.metadata["chunk_index"] for doc in docs] == [0, 1, 2]

    print("PASS: Chunk indices remain sequential")


def test_empty_segments_fallback():
    docs = create_chunks("A" * 1200, [])

    assert len(docs) > 1
    assert all(isinstance(doc, Document) for doc in docs)

    print("PASS: Text-only fallback still works")


def test_empty_transcript():
    try:
        create_chunks("", [])
        assert False, "Expected ValueError"
    except ValueError:
        pass

    print("PASS: Empty transcript rejected")


def test_single_segment():
    segments = [make_segment("A" * 100, 0, 10)]

    docs = create_chunks("A" * 100, segments)

    assert len(docs) == 1
    assert docs[0].page_content == "A" * 100

    print("PASS: Single segment creates one chunk")


if __name__ == "__main__":
    tests = [
        test_segment_overlap,
        test_timestamps,
        test_chunk_indices,
        test_empty_segments_fallback,
        test_empty_transcript,
        test_single_segment,
    ]

    for test in tests:
        test()

    print("\nALL TESTS PASSED!")
