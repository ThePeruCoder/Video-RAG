import json
import os
import unittest
from unittest.mock import DEFAULT, patch

import httpx2 as httpx

from core import video_pipeline as pipeline

TEST_URL = "https://www.youtube.com/watch?v=x2jRs7Qqai8"
SHORT = "https://youtu.be/x2jRs7Qqai8?t=90"
DATA = {
    "segments": [
        {"start": 62, "end": 65, "text": "Next."},
        {"start": 0, "end": 2.5, "text": " Hello. "},
    ],
    "visual_descriptions": [{"timestamp": 20, "description": "Blue slide."}],
}


class MockVideoCase(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, GEMINI_API_KEY="mock", GEMINI_VIDEO_MODEL="test-model"))
        self.send = self.enterContext(patch.object(httpx.Client, "send"))
        self.reply(DATA)
        self.services = self.enterContext(patch.multiple(
            pipeline, **dict.fromkeys([
                "generate_title", "summarize", "extract_action_items",
                "extract_key_decisions", "extract_questions",
                "load_rag_chain", "index_video", "process_video_input",
                "transcribe_all", "extract_frames", "describe_frames",
            ], DEFAULT)
        ))
        for mock in self.services.values():
            mock.return_value = "fixture"
        self.services["index_video"].return_value = 1

    def reply(self, data, reason="STOP"):
        self.send.return_value = httpx.Response(200, json={"candidates": [{
            "content": {"role": "model", "parts": [{"text": json.dumps(data)}]},
            "finishReason": reason,
        }]})
