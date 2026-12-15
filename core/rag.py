import os
import re
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.neon_vector_store import (
    index_transcript,
    search_similar_chunks,
    search_hybrid_document_chunks,
    search_hybrid_video_chunks,
)


def get_llm():
    load_dotenv()

    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3
    )


def rewrite_document_query(question: str) -> str:
    if not question.strip():
        return question

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a search query optimizer for document retrieval.

Rewrite the user's question into a standalone search query.

Rules:
- Preserve the original intent.
- Resolve references like "it", "they", and "that".
- Include important technical terms.
- Do not answer the question.
- Return only the rewritten query.
- Keep it concise."""
        ),
        ("human", "{question}")
    ])

    chain = prompt | get_llm() | StrOutputParser()

    try:
        rewritten = chain.invoke({"question": question}).strip()
        return rewritten if rewritten else question
    except Exception as error:
        print(f"Query rewriting failed: {error}")
        return question



def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"



def format_docs(docs):
    print("\n========== RETRIEVED CHUNKS ==========")

    formatted_chunks = []

    for i, doc in enumerate(docs, 1):
        metadata = doc.metadata

        source_type = metadata.get("source_type", "transcript")
        source_label = (
            "Visual description"
            if source_type == "visual"
            else "Video transcript"
        )

        print(f"\n--- Chunk {i} ({source_label}) ---")
        print(f"Metadata: {metadata}")
        print(doc.page_content)

        start = metadata.get("start_seconds")
        end = metadata.get("end_seconds")

        if start is not None:
            timestamp = f"[Timestamp: {format_timestamp(start)}"

            if end is not None and end != start:
                timestamp += f" - {format_timestamp(end)}"

            timestamp += "]"
        else:
            timestamp = "[Timestamp unavailable]"

        formatted_chunks.append(
            f"[Source: {source_label}]\n"
            f"{timestamp}\n"
            f"{doc.page_content}"
        )

    print("======================================\n")

    return "\n\n".join(formatted_chunks)


def get_prompt():
    return ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert Multimodal Video Knowledge Assistant.

Answer the user's question using ONLY the retrieved context.

The context may contain:
1. Video transcript: spoken words and dialogue.
2. Visual descriptions: visible objects, diagrams, charts,
   slides, tables, demonstrations, and on-screen text.

Use both sources when relevant.

If the answer is not supported by the retrieved context, say:
"I could not find this information in the video."

Always be concise, accurate, and precise.
Do not invent information or make unsupported assumptions.

Cite every factual claim using the timestamp of its
supporting context.

Use square brackets exactly like this: [MM:SS].
Never use Unicode brackets such as 【】.
Use only timestamps present in the retrieved context.
Never invent or calculate timestamps.

Context from video:
{context}"""
        ),
        ("human", "{question}"),
    ])



def create_rag_chain(video_id: str):
    llm = get_llm()
    prompt = get_prompt()

    retriever = RunnableLambda(
        lambda question: search_hybrid_video_chunks(
            question,
            video_id,
            k=4,
            candidate_k=10
        )
    )

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def build_rag_chain(
    transcript: str,
    segments: list[dict] | None = None,
    video_id: str = None
):
    if not video_id:
        raise ValueError("video_id is required to build the RAG chain.")

    print("\nIndexing transcript into Neon...")

    count = index_transcript(
        video_id,
        transcript,
        segments
    )

    print(f"Neon indexing complete: {count} chunks.")

    return create_rag_chain(video_id)


def load_rag_chain(video_id: str):
    if not video_id:
        raise ValueError("video_id is required to load the RAG chain.")

    return create_rag_chain(video_id)


def ask_question(rag_chain, question: str) -> str:
    print(f"Question: {question}")

    answer = rag_chain.invoke(question)

    # Normalize Unicode citation brackets to square brackets
    answer = re.sub(
        r"【(\d{2,}:\d{2})】",
        r"[\1]",
        answer
    )

    print(f"Answer: {answer}")

    return answer

def format_document_docs(docs):
    formatted_chunks = []

    for doc in docs:
        metadata = doc.metadata
        document_name = metadata.get("document_name", "Unknown document")
        page = metadata.get("page_number", "Unknown")

        formatted_chunks.append(
            f"[Document: {document_name}, Page/Slide: {page}]\n"
            f"{doc.page_content}"
        )

    return "\n\n".join(formatted_chunks)


def get_document_prompt():
    return ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert Document Knowledge Assistant.
Answer the user's question using ONLY the retrieved document context.
If the answer is not supported by the retrieved context, say:
"I could not find this information in the document."
Be concise, accurate, and precise.
Do not invent information or make unsupported assumptions.
Cite every factual claim using its supporting document
name and page/slide number.
Use this exact format:
[Document: filename, Page/Slide: N]

Document context:
{context}"""
        ),
        ("human", "{question}"),
    ])




def create_document_rag_chain(
    document_id: str,
    section: str | None = None,
    heading_level: int | None = None
):
    if not document_id:
        raise ValueError("document_id is required.")

    llm = get_llm()
    prompt = get_document_prompt()

    def retrieve(question: str):
        rewritten_question = rewrite_document_query(question)

        print(f"Original query: {question}")
        print(f"Rewritten query: {rewritten_question}")

        return search_hybrid_document_chunks(
            rewritten_question,
            document_id,
            k=4,
            section=section,
            heading_level=heading_level
        )

    retriever = RunnableLambda(retrieve)

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_document_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
