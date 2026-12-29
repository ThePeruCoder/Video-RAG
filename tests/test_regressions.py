import unittest
from unittest.mock import DEFAULT, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from core import rag, video_pipeline, vision_analyzer
from utils.document_chunker import _build_chunks, chunk_document


class ChunkTests(unittest.TestCase):
    def test_overlap_always_leaves_room_for_new_text(self):
        class BoundedUnits(list):
            # Fail fast if the same chunk is rebuilt forever.
            reads = 0

            def __getitem__(self, index):
                self.reads += 1
                if self.reads > 100:
                    raise AssertionError("Chunker failed to advance")
                return super().__getitem__(index)

        for size, overlap in [(1000, 200), (3000, 300)]:
            with self.subTest(size=size):
                texts = ["Intro.", "x" * size]
                units = BoundedUnits(dict(text=t, section=None, heading_level=None) for t in texts)
                chunks = _build_chunks(units, size, overlap)
                self.assertEqual([c["content"] for c in chunks], texts)

    def test_long_child_units_preserve_text_and_metadata(self):
        for length in (999, 1000, 1001, 2999, 3000, 3001):
            with self.subTest(length=length):
                text = "a" * length
                page = dict(page=7, content=text, section="Details", heading_level=2)
                chunks = chunk_document([page], "notes.txt")
                children = chunks["children"]
                self.assertEqual("".join(c["content"] for c in children), text)
                for child in children:
                    self.assertLessEqual(len(child["content"]), 1000)
                    parent = chunks["parents"][child["parent_index"]]
                    self.assertIn(child["content"], parent["content"])
                    self.assertEqual((child["page"], child["section"], child["heading_level"]),
                                     (7, "Details", 2))

    def test_normal_overlap_is_preserved(self):
        page = dict(page=1, content="First. Mid. Last.")
        chunks = chunk_document([page], "notes.txt", chunk_size=11, overlap=4)
        self.assertEqual([c["content"] for c in chunks["children"]], ["First. Mid.", "Mid. Last."])


class VisualTests(unittest.TestCase):
    frames = [dict(path="a.jpg", timestamp=0), dict(path="b.jpg", timestamp=30)]

    @patch.object(vision_analyzer, "describe_frame", side_effect=RuntimeError("provider down"))
    def test_total_failure_stops_before_replacement(self, describe):
        with patch.multiple(video_pipeline, **dict.fromkeys([
            "generate_title", "summarize", "extract_action_items", "extract_key_decisions",
            "extract_questions", "index_video", "load_rag_chain", "process_video_input",
            "transcribe_all", "extract_frames",
        ], DEFAULT)) as services:
            services["process_video_input"].return_value = dict(video_path="demo.mp4", chunks=[])
            services["transcribe_all"].return_value = dict(text="Speech", segments=[])
            services["extract_frames"].return_value = self.frames
            with self.assertRaisesRegex(RuntimeError, "all .*frames"):
                video_pipeline.run_pipeline("demo.mp4")
            services["index_video"].assert_not_called()
            services["load_rag_chain"].assert_not_called()

    @patch.dict("os.environ", GEMINI_API_KEY="mock")
    @patch.object(vision_analyzer.genai, "Client")
    def test_blank_provider_output_is_a_failure(self, client):
        client.return_value.models.generate_content.return_value.text = "   "
        with self.assertRaisesRegex(RuntimeError, "all .*frames"):
            vision_analyzer.describe_frames([dict(path="assets/banner.png", timestamp=0)])

    def test_partial_success_and_empty_input(self):
        good = dict(timestamp=30, description="Diagram")
        with patch.object(vision_analyzer, "describe_frame", side_effect=[RuntimeError(), good]):
            self.assertEqual(vision_analyzer.describe_frames(self.frames), [good])
            self.assertEqual(vision_analyzer.describe_frames([]), [])


class CitationTests(unittest.TestCase):
    def test_video_citations_are_scoped_to_each_retrieval(self):
        speech = Document(page_content="Speech", metadata=dict(start_seconds=62.5, end_seconds=70))
        frame = Document(page_content="Frame", metadata=dict(start_seconds=90, end_seconds=90, source_type="visual"))
        answer = "Text 【01:02】 [01:02 – 01:10] [01:30] [01:99] [01:02 - 01:30] [03:00]"
        with patch.object(rag, "get_llm", return_value=RunnableLambda(lambda _: answer)), \
             patch.object(rag, "search_hybrid_video_chunks", side_effect=[[speech, frame], []]) as search:
            chain = rag.create_rag_chain("video")
            result = rag.ask_question(chain, "first")
            search.assert_called_once_with("first", "video", k=4, candidate_k=10)
            for valid in ("Text", "[01:02]", "[01:02 – 01:10]", "[01:30]"):
                self.assertIn(valid, result)
            for invalid in ("[01:99]", "[01:02 - 01:30]", "[03:00]"):
                self.assertNotIn(invalid, result)
            self.assertNotIn("[01:02]", rag.ask_question(chain, "second"))
            self.assertEqual(search.call_count, 2)

    def test_document_filename_and_page_must_match_same_passage(self):
        docs = [Document(page_content="Fact", metadata=dict(document_name="notes.pdf", page_number=7))]
        good = "[Document: notes.pdf, Page/Slide: 7]"
        answer = f"Fact {good} [Document: other.pdf, Page/Slide: 7] [Document: notes.pdf, Page/Slide: 2] [Document: notes.pdf, Page/Slide: missing]"
        with patch.object(rag, "get_llm", return_value=RunnableLambda(lambda _: answer)), \
             patch.object(rag, "rewrite_document_query", return_value="rewritten"), \
             patch.object(rag, "search_hybrid_document_chunks", return_value=docs) as search:
            result = rag.create_document_rag_chain("doc", "Intro", 1).invoke("original")
            search.assert_called_once_with("rewritten", "doc", k=4, section="Intro", heading_level=1)
            self.assertIn("Fact " + good, result)
            self.assertEqual(result.count("[Document:"), 1)
