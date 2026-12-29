from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.chat_model import create_chat_model, text_chain


def get_llm():
    return create_chat_model(temperature=0.3)


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 3000,
        chunk_overlap = 200
    )

    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    llm = get_llm()
    map_chain = text_chain(llm, "Summarize this portion of the video transcript concisely.")
    chunks = split_transcript(transcript)
    combined = "\n\n".join(map_chain.invoke(chunk) for chunk in chunks)

    combined_chain = text_chain(
        llm,
        """You are an expert video content summarizer. Combine these partial
summaries into one coherent, informative summary using bullet points.""",
    )
    return combined_chain.invoke(combined)


def generate_title(transcript: str) -> str:
    title_chain = text_chain(
        get_llm(),
        """Based on the video transcript, generate a short, descriptive video title
(max 8 words). Only return the title, nothing else.""",
    )
    return title_chain.invoke(transcript[:2000])
