import json
import logging
import os
import psycopg
from services.database_playground import postgres_connection_uri, get_postgres_connection

logger = logging.getLogger(__name__)


class PGVectorStore:
    """
    PostgreSQL vector store powered by pgvector (vector extension and HNSW indexing).
    Provides a drop-in compatible interface with ChromaDB VectorStore.
    """

    def __init__(self, embedding_service, table_name="document_embeddings", embedding_dim=384, fallback_store=None):
        self.embedding_service = embedding_service
        self.table_name = table_name
        self.embedding_dim = embedding_dim
        self.fallback_store = fallback_store
        self._initialized = False
        self._postgres_available = None
        self._ensure_table_and_extension()

    def is_available(self):
        if self._postgres_available is not None:
            return self._postgres_available
        return self._ensure_table_and_extension()

    def _get_connection(self):
        return get_postgres_connection()

    def _ensure_table_and_extension(self):
        if self._postgres_available is False and self.fallback_store is not None:
            return False
        if self._initialized:
            return True
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    # Enable vector extension
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                    # Create document embeddings table
                    cur.execute(f"""
                        CREATE TABLE IF NOT EXISTS {self.table_name} (
                            id VARCHAR(255) PRIMARY KEY,
                            source_id VARCHAR(255) NOT NULL,
                            chunk_index INT,
                            text TEXT NOT NULL,
                            metadata JSONB,
                            embedding vector({self.embedding_dim}),
                            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                        );
                    """)
                    # Create HNSW index for fast approximate nearest neighbor search
                    try:
                        cur.execute(f"""
                            CREATE INDEX IF NOT EXISTS {self.table_name}_hnsw_idx 
                            ON {self.table_name} USING hnsw (embedding vector_cosine_ops);
                        """)
                    except Exception as idx_err:
                        logger.warning("Could not create HNSW index on pgvector table: %s", idx_err)
                    
                    cur.execute(f"""
                        CREATE INDEX IF NOT EXISTS {self.table_name}_source_idx 
                        ON {self.table_name} (source_id);
                    """)
                conn.commit()
            self._initialized = True
            self._postgres_available = True
            logger.info("pgvector table '%s' is ready in PostgreSQL.", self.table_name)
            return True
        except Exception as err:
            self._postgres_available = False
            logger.warning("PostgreSQL pgvector unavailable (%s); will use fallback vector store if provided.", err)
            return False

    def replace_source(self, source_id, chunks):
        if not self._ensure_table_and_extension():
            if self.fallback_store:
                logger.info("Delegating replace_source for '%s' to fallback ChromaDB store.", source_id)
                return self.fallback_store.replace_source(source_id, chunks)
            raise RuntimeError("PostgreSQL is unavailable and no fallback vector store is configured.")

        if not chunks:
            return 0

        documents = [chunk.text for chunk in chunks]
        embeddings = self.embedding_service.embed_documents(documents)

        inserted = 0
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"DELETE FROM {self.table_name} WHERE source_id = %s;", (source_id,))
                    for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                        emb_str = f"[{','.join(str(float(x)) for x in emb)}]"
                        meta_json = json.dumps(self._clean_metadata(chunk.metadata))
                        cur.execute(
                            f"""
                            INSERT INTO {self.table_name} (id, source_id, chunk_index, text, metadata, embedding)
                            VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector)
                            ON CONFLICT (id) DO UPDATE SET
                                text = EXCLUDED.text,
                                metadata = EXCLUDED.metadata,
                                embedding = EXCLUDED.embedding;
                            """,
                            (chunk.id, source_id, idx, chunk.text, meta_json, emb_str),
                        )
                        inserted += 1
                conn.commit()
        except Exception as err:
            self._postgres_available = False
            self._initialized = False
            logger.warning("Failed to insert embeddings into pgvector (%s). Attempting fallback store.", err)
            if self.fallback_store:
                return self.fallback_store.replace_source(source_id, chunks)
            raise
        return inserted

    def delete_source(self, source_id):
        if not self._ensure_table_and_extension():
            if self.fallback_store:
                return self.fallback_store.delete_source(source_id)
            return
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"DELETE FROM {self.table_name} WHERE source_id = %s;", (source_id,))
                conn.commit()
        except Exception as err:
            logger.warning("Failed to delete source from pgvector: %s", err)
            if self.fallback_store:
                self.fallback_store.delete_source(source_id)

    def similarity_search(self, query, limit=20, metadata_filter=None, threshold=None):
        if not self._ensure_table_and_extension():
            return self.fallback_store.similarity_search(query, limit=limit, metadata_filter=metadata_filter, threshold=threshold) if self.fallback_store is not None else []
        where, parameters = self._filter_sql(metadata_filter)
        query_emb = self.embedding_service.embed_query(query)
        emb_str = f"[{','.join(str(float(x)) for x in query_emb)}]"
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT id, text, metadata, (1.0 - (embedding <=> %s::vector)) AS vector_score "
                                f"FROM {self.table_name} WHERE {where} ORDER BY embedding <=> %s::vector LIMIT %s;",
                                [emb_str, *parameters, emb_str, limit])
                    results = []
                    for chunk_id, text, metadata, score in cur.fetchall():
                        score = max(0.0, min(1.0, float(score or 0)))
                        if threshold is None or score >= threshold:
                            results.append({"id": chunk_id, "text": text,
                                            "metadata": metadata if isinstance(metadata, dict) else json.loads(metadata or '{}'),
                                            "vector_score": score})
                    return results
        except Exception as error:
            self._postgres_available = False
            logger.warning("PostgreSQL search failed; switching to fallback: %s", error)
            return self.fallback_store.similarity_search(query, limit=limit, metadata_filter=metadata_filter, threshold=threshold) if self.fallback_store is not None else []

    def count(self):
        if not self._ensure_table_and_extension():
            if self.fallback_store:
                return self.fallback_store.count()
            return 0
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
                    row = cur.fetchone()
                    pg_count = int(row[0]) if row else 0
                    if pg_count == 0 and self.fallback_store:
                        return self.fallback_store.count()
                    return pg_count
        except Exception:
            if self.fallback_store:
                return self.fallback_store.count()
            return 0

    def count_by_filter(self, metadata_filter=None):
        if not self._ensure_table_and_extension():
            return self.fallback_store.count_by_filter(metadata_filter) if self.fallback_store is not None else 0
        where, parameters = self._filter_sql(metadata_filter)
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT COUNT(*) FROM {self.table_name} WHERE {where};", parameters)
                    row = cur.fetchone()
                    return int(row[0]) if row else 0
        except Exception:
            self._postgres_available = False
            return self.fallback_store.count_by_filter(metadata_filter) if self.fallback_store is not None else 0

    @staticmethod
    def _filter_sql(metadata_filter):
        if not metadata_filter:
            return "TRUE", []
        clauses, values = [], []
        for key, value in metadata_filter.items():
            if key in {"$and", "$or"}:
                nested = [PGVectorStore._filter_sql(item) for item in value]
                clauses.append("(" + (" AND " if key == "$and" else " OR ").join(item[0] for item in nested) + ")")
                values.extend(parameter for item in nested for parameter in item[1])
            elif isinstance(value, (str, int, float, bool)):
                clauses.append("metadata ->> %s = %s")
                values.extend([key, str(value).lower() if isinstance(value, bool) else str(value)])
            else:
                raise ValueError("Unsupported vector metadata filter")
        return " AND ".join(clauses), values

    def all_chunks(self, limit=200):
        if not self._ensure_table_and_extension():
            if self.fallback_store:
                return self.fallback_store.all_chunks(limit=limit)
            return []
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"SELECT id, text, metadata FROM {self.table_name} ORDER BY created_at DESC LIMIT %s;", (limit,))
                    rows = cur.fetchall()
                    if not rows and self.fallback_store:
                        return self.fallback_store.all_chunks(limit=limit)
                    return [
                        {
                            "id": r[0],
                            "text": r[1],
                            "metadata": r[2] if isinstance(r[2], dict) else (json.loads(r[2]) if r[2] else {}),
                        }
                        for r in rows
                    ]
        except Exception:
            if self.fallback_store:
                return self.fallback_store.all_chunks(limit=limit)
            return []

    def purge(self):
        self._ensure_table_and_extension()
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(f"TRUNCATE TABLE {self.table_name};")
                conn.commit()
            return True
        except Exception as err:
            logger.warning("Failed to purge pgvector table: %s", err)
            return False

    @staticmethod
    def _clean_metadata(metadata):
        if not metadata:
            return {}
        return {
            key: value
            for key, value in metadata.items()
            if value is not None and isinstance(value, (str, int, float, bool))
        }
