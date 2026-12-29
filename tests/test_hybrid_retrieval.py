"""Offline characterization of both public hybrid searches."""
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from pgvector import Vector

from core import neon_vector_store as store


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        self.connect = self.enterContext(patch.object(store, "get_connection"))
        conn = self.connect.return_value.__enter__.return_value
        self.cursor = conn.cursor.return_value.__enter__.return_value
        self.vector = Vector([0.1, 0.2])
        self.embed = self.enterContext(patch.object(store, "VoyageEmbeddings"))
        self.rerank = self.enterContext(patch.object(store, "rerank_documents"))

    def test_video_fusion_preserves_vector_first_ties_and_source_metadata(self):
        speech = (8, "speech", 0, 1.25, 5.5, "transcript")
        visual = (4, "frame", 0, 7, 7, "visual")
        other = (3, "other", 2, None, None, "transcript")
        self.cursor.fetchall.side_effect = [
            [speech + (0.12,), visual + (0.23,)],
            [other + (0.7,), visual + (0.6,)],
        ]
        self.rerank.side_effect = lambda q, docs, k: docs[::-1][:k]
        results = store.search_hybrid_video_chunks("Q", "v", k=2, query_vector=self.vector)
        expected = [
            Document(page_content="frame", metadata=dict(
                chunk_index=0, start_seconds=7, end_seconds=7, source_type="visual",
                vector_distance=0.23, keyword_rank=0.6, rrf_score=2 / 62)),
            Document(page_content="speech", metadata=dict(
                chunk_index=0, start_seconds=1.25, end_seconds=5.5, source_type="transcript",
                vector_distance=0.12, keyword_rank=None, rrf_score=1 / 61)),
            Document(page_content="other", metadata=dict(
                chunk_index=2, start_seconds=None, end_seconds=None, source_type="transcript",
                vector_distance=None, keyword_rank=0.7, rrf_score=1 / 61)),
        ]
        self.rerank.assert_called_once_with("Q", expected, k=2)
        self.assertEqual(results, expected[::-1][:2])
        self.embed.assert_not_called()
        self.assertEqual([c.args[1] for c in self.cursor.execute.call_args_list], [
            (self.vector, "v", self.vector, 10), ("Q", "v", "Q", 10)])

    def test_document_filters_fusion_and_best_child_per_parent(self):
        def row(index, parent, score):
            return (10 + index, f"child{index}", index, "notes", 3, "Intro", 2, parent, score)

        self.cursor.fetchall.side_effect = [
            [row(0, 40, 0.1), row(1, 40, 0.2)],
            [row(1, 40, 0.9), row(2, 30, 0.8)],
            [(30, "second", 8, "notes", 3, "Intro", 2),
             (40, "first", 7, "notes", 3, "Intro", 2)],
        ]

        def rerank(question, docs, k):
            return [Document(page_content=d.page_content,
                             metadata={**d.metadata, "rerank_score": score})
                    for d, score in zip(docs[:k], [0.93, 0.82, 0.71])]

        self.rerank.side_effect = rerank
        results = store.search_hybrid_document_chunks(
            "Q", "doc", k=2, candidate_k=3, rrf_constant=5, query_vector=self.vector,
            section="Intro", heading_level=2)
        common = dict(document_name="notes", page_number=3, section="Intro",
                      heading_level=2, source_type="document")
        self.rerank.assert_called_once_with("Q", [
            Document(page_content=f"child{i}", metadata=dict(
                common, chunk_index=i, parent_id=parent, vector_distance=distance,
                keyword_rank=keyword, rrf_score=rrf))
            for i, parent, distance, keyword, rrf in [
                (1, 40, 0.2, 0.9, 1 / 7 + 1 / 6),
                (0, 40, 0.1, None, 1 / 6),
                (2, 30, None, 0.8, 1 / 7)]
        ], k=3)
        self.assertEqual(results, [
            Document(page_content="first", metadata=dict(
                common, parent_id=40, parent_index=7, child_chunk_indices=[1, 0],
                vector_distance=0.2, keyword_rank=0.9, rrf_score=1 / 7 + 1 / 6, rerank_score=0.93)),
            Document(page_content="second", metadata=dict(
                common, parent_id=30, parent_index=8, child_chunk_indices=[2],
                vector_distance=None, keyword_rank=0.8, rrf_score=1 / 7, rerank_score=0.71)),
        ])
        vector, keyword, parents = self.cursor.execute.call_args_list
        for call in (vector, keyword):
            self.assertIn("AND section = %s AND heading_level = %s", call.args[0])
        self.assertEqual(vector.args[1], (self.vector, "doc", "Intro", 2, self.vector, 3))
        self.assertEqual(keyword.args[1], ("Q", "doc", "Intro", 2, "Q", 3))
        self.assertEqual(parents.args[1], ("doc", [40, 30]))

    def test_empty_candidates_do_not_fetch_parents(self):
        self.cursor.fetchall.side_effect = [[], []]
        self.embed.return_value.embed_query.return_value = [1., 2.]
        self.rerank.return_value = []
        self.assertEqual(store.search_hybrid_document_chunks("Q", "doc"), [])
        self.embed.return_value.embed_query.assert_called_once_with("Q")
        self.rerank.assert_called_once_with("Q", [], k=10)
        self.assertEqual(self.cursor.execute.call_count, 2)

    def test_invalid_parameters_do_no_work(self):
        for search in (store.search_hybrid_video_chunks, store.search_hybrid_document_chunks):
            self.assertEqual(search(" ", "id"), [])
            self.assertEqual(search("Q", ""), [])
            for option in ("k", "candidate_k", "rrf_constant"):
                with self.assertRaises(ValueError):
                    search("Q", "id", **{option: 0})
        with self.assertRaises(ValueError):
            store.search_hybrid_document_chunks("Q", "id", heading_level=0)
        self.connect.assert_not_called()
        self.embed.assert_not_called()


class RerankTests(unittest.TestCase):
    @patch("core.retrieval.ranking.get_reranker")
    def test_reranker_order_score_and_truncation(self, get_ranker):
        docs = [Document(page_content=text, metadata={"chunk_index": i})
                for i, text in enumerate(["a", "b"])]
        ranker = get_ranker.return_value
        ranker.rerank.side_effect = lambda request: [
            dict(passage, score=0.875) for passage in reversed(request.passages)]
        self.assertEqual(store.rerank_documents("Q", docs, k=1), [
            Document(page_content="b", metadata={"chunk_index": 1, "rerank_score": 0.875})])
        request = ranker.rerank.call_args.args[0]
        self.assertEqual(request.query, "Q")
        self.assertEqual(request.passages, [
            {"id": 0, "text": "a", "meta": {"chunk_index": 0}},
            {"id": 1, "text": "b", "meta": {"chunk_index": 1}},
        ])
