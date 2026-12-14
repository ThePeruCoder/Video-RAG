
import os
import time

import voyageai
from langchain_core.embeddings import Embeddings
from dotenv import load_dotenv


class VoyageEmbeddings(Embeddings):

    def __init__(
        self,
        model: str = "voyage-4",
        batch_size: int = 16
    ):
        load_dotenv()

        api_key = os.getenv("VOYAGE_API_KEY")

        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY missing from .env")

        self.client = voyageai.Client(api_key=api_key)
        self.model = model
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings = []
        batches = [
            texts[i:i + self.batch_size]
            for i in range(0, len(texts), self.batch_size)
        ]

        for index, batch in enumerate(batches):

            for attempt in range(3):
                try:
                    result = self.client.embed(
                        batch,
                        model=self.model,
                        input_type="document"
                    )

                    all_embeddings.extend(result.embeddings)
                    break

                except Exception as error:
                    message = str(error).lower()

                    is_rate_limit = (
                        "429" in message
                        or "rate limit" in message
                        or "resource_exhausted" in message
                    )

                    if not is_rate_limit or attempt == 2:
                        raise

                    wait_time = 30 * (2 ** attempt)

                    print(
                        f"Voyage rate limit reached. "
                        f"Retrying in {wait_time}s..."
                    )

                    time.sleep(wait_time)

            print(
                f"Embedded batch {index + 1}/{len(batches)}"
            )

            if index < len(batches) - 1:
                time.sleep(21)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        result = self.client.embed(
            [text],
            model=self.model,
            input_type="query"
        )

        return result.embeddings[0]
