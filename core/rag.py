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
)


def get_llm():
    load_dotenv()

    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.3
    )


def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def format_docs(docs):
    print("\n========== RETRIEVED CHUNKS ==========")

    formatted_chunks = []

    for i, doc in enumerate(docs, 1):
        metadata = doc.metadata

        print(f"\n--- Chunk {i} ---")
        print(f"Metadata: {metadata}")
        print(doc.page_content)

        start = metadata.get("start_seconds")
        end = metadata.get("end_seconds")

        if start is not None and end is not None:
            timestamp = (
                f"[Timestamp: {format_timestamp(start)} - "
                f"{format_timestamp(end)}]"
            )
        else:
            timestamp = "[Timestamp unavailable]"

        formatted_chunks.append(
            f"{timestamp}\n{doc.page_content}"
        )

    print("======================================\n")

    return "\n\n".join(formatted_chunks)


def get_prompt():
    return ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert Video Knowledge Assistant.

Answer the user's question based ONLY on the retrieved video
transcript context provided below.

The transcript may contain educational content, tutorials,
lectures, interviews, demonstrations, or discussions.

If the answer is not found in the context, say:
"I could not find this information in the video transcript."

Always be concise, accurate, and precise.
Do not invent information.

Cite every factual claim using the start timestamp
of its supporting chunk.

Use square brackets exactly like this: [MM:SS].
Never use Unicode brackets such as 【】.
Use only timestamps present in the retrieved context.
Never invent or calculate timestamps.

Context from video transcript:
{context}"""
        ),
        ("human", "{question}"),
    ])


def create_rag_chain(video_id: str):
    llm = get_llm()
    prompt = get_prompt()

    retriever = RunnableLambda(
        lambda question: search_similar_chunks(
            question,
            video_id,
            k=4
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
