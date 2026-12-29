import os
import unittest
from unittest.mock import patch

from core import database, indexing
from core import neon_vector_store as store
from tests.video_fixtures import DATA, TEST_URL


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(database, "_initialized_databases", set()))
        self.enterContext(patch.dict(os.environ, DATABASE_URL="offline"))
        self.conn = self.enterContext(patch.object(database.psycopg, "connect")).return_value
        self.register = self.enterContext(patch.object(database, "register_vector"))
        self.conn.execute.return_value.fetchone.return_value = (True,)
        self.cur = self.conn.__enter__.return_value.cursor.return_value.__enter__.return_value
        self.embed = self.enterContext(patch.object(indexing, "VoyageEmbeddings")).return_value.embed_documents
        self.embed.side_effect = lambda texts: [[1., 0.] for _ in texts]

    def test_setup_once_before_registration(self):
        self.conn.execute.return_value.fetchone.return_value = (False,)
        def verify_setup(conn):
            sql = conn.execute.call_args.args[0]
            self.assertIn("CREATE EXTENSION IF NOT EXISTS vector", sql)
            for name in ["video_chunks", "document_chunks", "document_parent_chunks"]:
                self.assertIn("CREATE TABLE IF NOT EXISTS " + name, sql)
        self.register.side_effect = verify_setup
        store.get_connection()
        store.get_connection()
        self.assertEqual(self.conn.execute.call_count, 3)
        self.assertEqual(self.register.call_count, 2)

    def test_existing_schema_skips_ddl(self):
        store.get_connection()
        self.assertFalse(any("CREATE " in c.args[0] for c in self.conn.execute.call_args_list))

    def test_failed_setup_retries(self):
        self.conn.execute.side_effect = [None, self.conn, database.psycopg.errors.InsufficientPrivilege()]
        self.conn.fetchone.return_value = (False,)
        with self.assertRaisesRegex(RuntimeError, "permission"):
            store.get_connection()
        self.conn.close.assert_called_once()
        self.register.assert_not_called()
        self.conn.execute.side_effect = None
        store.get_connection()
        self.register.assert_called_once()

    def test_repeat_and_distinct_visuals(self):
        frames = DATA["visual_descriptions"] * 2 + [{"timestamp": 30, "description": "Blue slide."}]
        for _ in range(2):
            self.cur.reset_mock()
            self.assertEqual(store.index_video(TEST_URL, "Hi", [], frames), 2)
            lock, delete, speech, first, second = self.cur.execute.call_args_list
            self.assertIn("pg_advisory_xact_lock", lock.args[0])
            self.assertIn("DELETE FROM video_chunks WHERE video_id", delete.args[0])
            self.assertEqual(delete.args[1], (TEST_URL, ["transcript", "visual"]))
            self.assertEqual(speech.args[1][-1], "transcript")
            self.assertEqual([first.args[1][4], second.args[1][4]], [20, 30])

    def test_visual_only_refresh_and_empty_visuals(self):
        store.index_video(TEST_URL, "", [], DATA["visual_descriptions"])
        self.assertEqual(self.cur.execute.call_args.args[1][-1], "visual")
        self.cur.reset_mock()
        self.assertEqual(store.index_video(TEST_URL, "Hi", [], []), 0)
        self.assertEqual(self.cur.execute.call_args_list[1].args[1], (TEST_URL, ["transcript", "visual"]))
        self.assertEqual(self.cur.execute.call_args.args[1][-1], "transcript")

    def test_invalid_embeddings_keep_old_rows(self):
        self.embed.side_effect = None
        self.embed.return_value = []
        with self.assertRaises(RuntimeError):
            store.index_video(TEST_URL, "Hi", [], [])
        with self.assertRaises(ValueError):
            store.index_video(TEST_URL, "", [], [])
        self.cur.execute.assert_not_called()
