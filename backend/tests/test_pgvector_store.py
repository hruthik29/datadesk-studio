import unittest
from unittest.mock import MagicMock, patch
from services.pgvector_store import PGVectorStore


class TestPGVectorStore(unittest.TestCase):
    @patch("services.pgvector_store.get_postgres_connection")
    def test_pgvector_store_initialization(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        mock_embedding_service = MagicMock()
        mock_embedding_service.embed_query.return_value = [0.1] * 384
        mock_embedding_service.embed_documents.return_value = [[0.1] * 384]

        store = PGVectorStore(mock_embedding_service, table_name="test_embeddings", embedding_dim=384)
        
        # Verify extension and table creation were called
        mock_cursor.execute.assert_any_call("CREATE EXTENSION IF NOT EXISTS vector;")
        self.assertEqual(store.table_name, "test_embeddings")

    @patch("services.pgvector_store.get_postgres_connection")
    def test_similarity_search_formatting(self, mock_get_conn):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_get_conn.return_value = mock_conn

        # Mock count query returning 5 rows
        mock_cursor.fetchone.return_value = (5,)
        # Mock search query returning 1 row: (id, text, metadata, vector_score)
        mock_cursor.fetchall.return_value = [
            ("chunk_1", "Sample medical record text", '{"source_id": "doc1.csv"}', 0.88)
        ]

        mock_embedding_service = MagicMock()
        mock_embedding_service.embed_query.return_value = [0.1] * 384

        store = PGVectorStore(mock_embedding_service, table_name="test_embeddings", embedding_dim=384)
        results = store.similarity_search("medical record", limit=3, threshold=0.7)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], "chunk_1")
        self.assertAlmostEqual(results[0]["vector_score"], 0.88)
        self.assertEqual(results[0]["metadata"]["source_id"], "doc1.csv")


if __name__ == "__main__":
    unittest.main()
