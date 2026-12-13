from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os 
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

    return invoke_with_retry(chain,transcript)


def extract_key_decisions(transcript: str) -> str:
    chain = build_chain(
        """You are an expert video content analyst. Extract the important
decisions, conclusions, or recommendations explicitly stated in the video.
Format as a numbered list.
If none found, say 'No key points found.'"""
    )
    return invoke_with_retry(chain,transcript)


def extract_questions(transcript: str) -> str:
    chain = build_chain(
        """From the video transcript, extract unanswered questions,
unresolved topics, or issues explicitly identified for further investigation.
Format as a numbered list.
If none found, say 'No open questions found.'"""
    )
    return invoke_with_retry(chain,transcript)