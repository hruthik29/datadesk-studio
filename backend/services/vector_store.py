import sys
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import chromadb  # Safe to import now!

# --- ChromaDB Windows / Missing POSIX Resource Patch ---
try:
    import resource
    if not hasattr(resource, 'getrlimit'):
        # Dummy replacement returning (soft_limit, hard_limit)
        resource.getrlimit = lambda res: (8192, 8192)
        resource.RLIMIT_NOFILE = 7
except ImportError:
    # If resource module doesn't exist at all
    class DummyResource:
        RLIMIT_NOFILE = 7
        @staticmethod
        def getrlimit(res):
            return (8192, 8192)
    sys.modules['resource'] = DummyResource()
# ------------------------------------------------------

class VectorStore:
    def __init__(self, persist_path, embedding_service, collection_name="datadesk_knowledge"):
        self.persist_path = str(persist_path)
        self.embedding_service = embedding_service
        self.collection_name = collection_name
        # Instantiate the client ONCE at init time to keep a single PersistentClient instance only.
        self._client = chromadb.PersistentClient(path=self.persist_path)
        self._collection = None

    def _get_collection(self):
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def replace_source(self, source_id, chunks):
        collection = self._get_collection()
        try:
            collection.delete(where={"source_id": source_id})
        except Exception:
            pass
        if not chunks:
            return 0
        for start in range(0, len(chunks), 128):
            batch = chunks[start:start + 128]
            documents = [chunk.text for chunk in batch]
            collection.upsert(
                ids=[chunk.id for chunk in batch],
                documents=documents,
                metadatas=[self._clean_metadata(chunk.metadata) for chunk in batch],
                embeddings=self.embedding_service.embed_documents(documents),
            )
        return len(chunks)

    def delete_source(self, source_id):
        self._get_collection().delete(where={"source_id": source_id})

    def similarity_search(self, query, limit=20, metadata_filter=None):
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        payload = collection.query(
            query_embeddings=[self.embedding_service.embed_query(query)],
            n_results=min(limit, collection.count()),
            where=self._where_filter(metadata_filter),
            include=["documents", "metadatas", "distances"],
        )
        results = []
        ids = (payload.get("ids") or [[]])[0]
        documents = (payload.get("documents") or [[]])[0]
        metadatas = (payload.get("metadatas") or [[]])[0]
        distances = (payload.get("distances") or [[]])[0]
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            results.append({
                "id": chunk_id,
                "text": text,
                "metadata": metadata or {},
                "vector_score": max(0.0, 1.0 - float(distance)),
            })
        return results

    def count(self):
        return self._get_collection().count()

    def count_by_filter(self, metadata_filter=None):
        collection = self._get_collection()
        if not metadata_filter:
            return collection.count()
        payload = collection.get(where=self._where_filter(metadata_filter))
        return len(payload.get("ids", []))

    def all_chunks(self):
        collection = self._get_collection()
        if collection.count() == 0:
            return []
        payload = collection.get(include=["documents", "metadatas"])
        return [
            {
                "id": chunk_id,
                "text": text,
                "metadata": metadata or {},
            }
            for chunk_id, text, metadata in zip(
                payload.get("ids", []),
                payload.get("documents", []),
                payload.get("metadatas", []),
            )
        ]

    @staticmethod
    def _clean_metadata(metadata):
        return {
            key: value
            for key, value in metadata.items()
            if value is not None and isinstance(value, (str, int, float, bool))
        }

    @staticmethod
    def _where_filter(metadata_filter):
        if not metadata_filter:
            return None
        if len(metadata_filter) == 1:
            return metadata_filter
        return {"$and": [{key: value} for key, value in metadata_filter.items()]}
