import hashlib
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from core import document_pipeline as pipeline


class DocumentPipelineTests(unittest.TestCase):
    def setUp(self):
        self.index = self.enterContext(patch.object(pipeline.neon_vector_store, "index_document"))
        self.chain = self.enterContext(patch.object(pipeline.rag, "create_document_rag_chain"))
        self.parse = self.enterContext(patch.object(
            pipeline, "process_document", wraps=pipeline.process_document
        ))
        self.progress = Mock()

    def test_content_identity_result_and_stage_order(self):
        content = b"# Plan\nShip Friday."
        document_id = hashlib.sha256(content).hexdigest()
        self.index.return_value = 1
        result = pipeline.run_document_pipeline("Plan.MD", content, self.progress)
        self.assertEqual(result, {
            "document_name": "Plan.MD",
            "document_id": document_id,
            "page_count": 1,
            "chunk_count": 1,
            "rag_chain": self.chain.return_value,
        })
        self.assertEqual(self.index.call_args.args[:2], (document_id, "Plan.MD"))
        self.assertEqual(self.index.call_args.args[2]["children"][0]["section"], "Plan")
        self.chain.assert_called_once_with(document_id)
        self.assertEqual(self.progress.call_args_list, [
            call(stage, state)
            for stage in ("extract", "chunk", "index", "rag")
            for state in ("active", "done")
        ])
        self.assertFalse(Path(self.parse.call_args.args[0]).exists())

    def test_parse_failure_cleans_upload_and_leaves_failed_stage_active(self):
        with self.assertRaisesRegex(ValueError, "No extractable text"):
            pipeline.run_document_pipeline("empty.txt", b"", self.progress)
        self.assertFalse(Path(self.parse.call_args.args[0]).exists())
        self.progress.assert_called_once_with("extract", "active")
        self.index.assert_not_called()
        self.chain.assert_not_called()

    def test_index_failure_stops_before_chain_creation(self):
        self.index.side_effect = RuntimeError("index unavailable")
        with self.assertRaisesRegex(RuntimeError, "index unavailable"):
            pipeline.run_document_pipeline("notes.txt", b"Notes", self.progress)
        self.assertEqual(self.progress.call_args, call("index", "active"))
        self.chain.assert_not_called()
