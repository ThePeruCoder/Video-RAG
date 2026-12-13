import os
import voyageai
from langchain_core.embeddings import Embeddings
from dotenv import load_dotenv


class VoyageEmbeddings(Embeddings):

    def __init__(self, model: str = "voyage-4"):
        load_dotenv()

        api_key = os.getenv("VOYAGE_API_KEY")

        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY missing from .env")

        self.client = voyageai.Client(api_key=api_key)
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        result = self.client.embed(
            texts,
            model=self.model,
            input_type="document"
        )

        return result.embeddings

    def embed_query(self, text: str) -> list[float]:
        result = self.client.embed(
            [text],
            model=self.model,
            input_type="query"
        )

        return result.embeddings[0]
