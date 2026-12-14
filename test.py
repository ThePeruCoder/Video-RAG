
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import core.rag as rag


def test_document_formatting():
    docs = [
        Document(
            page_content="Transformers use self-attention.",
            metadata={
                "document_name": "transformers.pdf",
                "page_number": 3
            }
        ),
        Document(
            page_content="Attention computes relationships between tokens.",
            metadata={
                "document_name": "transformers.pdf",
                "page_number": 4
            }
        )
    ]

    result = rag.format_document_docs(docs)

    assert "[Document: transformers.pdf, Page/Slide: 3]" in result
    assert "[Document: transformers.pdf, Page/Slide: 4]" in result
    assert "Transformers use self-attention." in result
    assert "Attention computes relationships between tokens." in result

    print("PASS: Document formatting and citations")


def test_empty_document_formatting():
    result = rag.format_document_docs([])

    assert result == ""

    print("PASS: Empty document formatting")


def test_document_prompt():
    prompt = rag.get_document_prompt()

    messages = prompt.format_messages(
        context="[Document: notes.pdf, Page/Slide: 2]\nTest content",
        question="What is this about?"
    )

    system_message = messages[0].content

    assert "Document Knowledge Assistant" in system_message
    assert "ONLY the retrieved document context" in system_message
    assert "[Document: filename, Page/Slide: N]" in system_message
    assert "notes.pdf" in system_message
    assert "What is this about?" in messages[1].content

    print("PASS: Document-specific prompt")


def test_document_rag_chain():
    retrieved_docs = [
        Document(
            page_content="Transformers use self-attention.",
            metadata={
                "document_name": "transformers.pdf",
                "page_number": 5,
                "source_type": "document"
            }
        )
    ]

    retrieval_calls = []

    def mock_retriever(question, document_id, k):
        retrieval_calls.append((question, document_id, k))
        return retrieved_docs

    def mock_llm(prompt_value):
        messages = prompt_value.to_messages()
        system_message = messages[0].content

        assert "Document Knowledge Assistant" in system_message
        assert "Transformers use self-attention." in system_message
        assert "[Document: transformers.pdf, Page/Slide: 5]" in system_message

        return "Transformers use self-attention. [Document: transformers.pdf, Page/Slide: 5]"

    with (
        patch.object(rag, "search_similar_document_chunks", side_effect=mock_retriever),
        patch.object(rag, "search_similar_chunks", side_effect=AssertionError(
            "Document chain must not call video retrieval."
        )),
        patch.object(rag, "get_llm", return_value=RunnableLambda(mock_llm))
    ):
        chain = rag.create_document_rag_chain("document-123")
        answer = chain.invoke("What do transformers use?")

    assert answer.startswith("Transformers use self-attention.")
    assert retrieval_calls == [
        ("What do transformers use?", "document-123", 4)
    ]

    print("PASS: Document RAG chain and isolated retrieval")


def test_missing_document_id():
    try:
        rag.create_document_rag_chain("")
    except ValueError as error:
        assert "document_id is required" in str(error)
    else:
        raise AssertionError("Expected ValueError for missing document_id")

    print("PASS: Missing document ID handling")


if __name__ == "__main__":
    tests = [
        test_document_formatting,
        test_empty_document_formatting,
        test_document_prompt,
        test_document_rag_chain,
        test_missing_document_id
    ]

    for test in tests:
        test()

    print("\nALL TESTS PASSED!")
