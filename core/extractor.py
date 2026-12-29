from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import re
import time
from groq import RateLimitError

def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )


def build_chain(system_prompt: str):
    llm = get_llm()

    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{text}"),
        ])
        | llm
        | StrOutputParser()
    )

    return chain

def invoke_with_retry(chain, transcript: str) -> str:
    for attempt in range(3):
        try:
            return chain.invoke(transcript)

        except RateLimitError:
            if attempt == 2:
                raise

            wait_time = 2 ** (attempt + 1)
            print(f"Rate limit reached. Retrying in {wait_time}s...")
            time.sleep(wait_time)


# Each byte-level BPE token consumes at least one byte. This conservative
# upper bound leaves room for the system prompt and response without a tokenizer download.
_TRANSCRIPT_BUDGET = 32_000


def _extract(chain, transcript: str, empty_result: str) -> str:
    if len(transcript.encode()) <= _TRANSCRIPT_BUDGET:
        return invoke_with_retry(chain, transcript)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_TRANSCRIPT_BUDGET,
        length_function=lambda text: len(text.encode()),
        chunk_overlap=0,
        keep_separator="end",
        strip_whitespace=False,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    # Merge locally so a large list of results never becomes another oversized prompt.
    items = {}
    for chunk in splitter.split_text(transcript):
        response = invoke_with_retry(chain, chunk)
        for item in re.split(r"(?m)^[ \t]*\d+[.)][ \t]+", response):
            item = item.strip()
            if item and item != empty_result:
                items[item] = None

    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1)) or empty_result


def extract_action_items(transcript:str)->str:
    chain = build_chain(
         """You are an expert video content analyst. From the video transcript,
extract any explicit tasks, recommendations, or actions suggested.
Do not interpret general explanations or suggestions as assigned tasks.
For each provide:
- Task description
- Owner (if mentioned, otherwise 'Not specified')
- Deadline (if mentioned, otherwise 'Not specified')

Format as a numbered list. If none found, say 'No action items found.'"""
    )

    return _extract(chain, transcript, "No action items found.")


def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        """You are an expert video content analyst. Extract the important
decisions, conclusions, or recommendations explicitly stated in the video.
Format as a numbered list.
If none found, say 'No key points found.'"""
    )
    return _extract(chain, transcript, "No key points found.")


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        """From the video transcript, extract unanswered questions,
unresolved topics, or issues explicitly identified for further investigation.
Format as a numbered list.
If none found, say 'No open questions found.'"""
    )
    return _extract(chain, transcript, "No open questions found.")
