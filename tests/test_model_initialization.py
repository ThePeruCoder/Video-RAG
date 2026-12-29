import os
import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from core import extractor, rag, summarizer


class ChatModelTests(unittest.TestCase):
    @patch.dict(os.environ, GROQ_API_KEY="mock-key")
    def test_model_configuration(self):
        for module, temperature in ((extractor, 0.2), (summarizer, 0.3), (rag, 0.3)):
            with self.subTest(module=module):
                model = module.get_llm()
                self.assertEqual(model.model_name, "openai/gpt-oss-120b")
                self.assertEqual(model.temperature, temperature)
                self.assertEqual(model.groq_api_key.get_secret_value(), "mock-key")

    def test_single_text_prompts_and_summary_reduction(self):
        calls = []

        def respond(prompt):
            system, human = prompt.to_messages()
            calls.append((system.content, human.content))
            return f"response {len(calls)}"

        model = RunnableLambda(respond)
        with patch.object(extractor, "get_llm", return_value=model):
            self.assertEqual(extractor.build_chain("Extract").invoke("{text}"), "response 1")
            self.assertEqual(calls[0], ("Extract", "{text}"))
        with patch.object(summarizer, "get_llm", return_value=model):
            self.assertEqual(summarizer.generate_title("x" * 2100), "response 2")
            self.assertEqual(calls[1][1], "x" * 2000)
            with patch.object(summarizer, "split_transcript", return_value=["first", "last"]):
                self.assertEqual(summarizer.summarize("source"), "response 5")
            self.assertEqual([text for _, text in calls[2:]], [
                "first", "last", "response 3\n\nresponse 4"
            ])
