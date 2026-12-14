import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import logging
logger = logging.getLogger(__name__)
import traceback
"""
Indexing service for RAG.

This service indexes files into a vector store and a keyword search index.

The service is stateful and can be restored from disk.

The service is event-driven and can be called from multiple processes.

The service is thread-safe and can be called from multiple threads.
"""

class IndexingService:
    def __init__(
        self,
        loader,
        chunker,
        vector_store,
        keyword_search,
        cache,
        state_path,
    ):
        self.loader = loader
        self.chunker = chunker
        self.vector_store = vector_store
        self.keyword_search = keyword_search
        self.cache = cache
        self.state_path = Path(state_path)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-index")
        self._lock = threading.Lock()
        
        # Internal status cache
        self._status_cache = {}
        
        with self._lock:
            self._state = self._load_state()
            self._recalculate_status_locked()

        self._restore_keyword_index()

    def _recalculate_status_locked(self):
        """
        Event-driven status builder.
        MUST be called while holding self._lock whenever self._state is mutated.
        """
        sources = list(self._state.get("sources", {}).values())
        summary = {"queued": 0, "indexing": 0, "completed": 0, "failed": 0}

        for item in sources:
            st = item.get("status")
            if st in summary:
                summary[st] += 1

        self._status_cache = {
            "index_version": self._state.get("index_version", 0),
            "sources": sorted(sources, key=lambda item: item.get("filename", "")),
            "summary": summary,
        }

    def status(self):
        """
        Fast O(1) read path. Extremely cheap under polling!
        """
        with self._lock:
            return self._status_cache

    def queue(self, path, metadata=None, force=False):
        path = Path(path)
        source_id = self.source_id(path)
        with self._lock:
            self._state.setdefault("sources", {})[source_id] = {
                **self._state.get("sources", {}).get(source_id, {}),
                "source_id": source_id,
                "filename": path.name,
                "path": str(path),
                "status": "queued",
                "error": None,
            }
            self._recalculate_status_locked()
            self._save_state()

        self._executor.submit(self.index_path, path, metadata, force)
        return source_id


    def _validate_chunks(self, source_id, chunks):
        if not chunks:
            raise ValueError("Chunk list is empty")

        ids = []
        for i, chunk in enumerate(chunks):
            if not getattr(chunk, "id", None):
                raise ValueError(
                    f"Chunk {i} has no ID"
                )

            if not getattr(chunk, "text", None):
                raise ValueError(
                    f"Chunk {i} has empty text"
                )

            if not isinstance(chunk.metadata, dict):
                raise ValueError(
                    f"Chunk {i} metadata is not a dictionary"
                )

            ids.append(chunk.id)

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate chunk IDs detected"
            )
    def index_path(self, path, metadata=None, force=False):
        """
        Indexes a single file.
        The purpose of this method is to index a file by loading its content, chunking it, updating the vector store and keyword index, and updating the indexing state. It also handles cases where the file is already indexed or if an error occurs during the indexing process.

        Args:   
            path (str): The path to the file to be indexed. This should be a valid path to a file on the local filesystem.
            metadata (dict, optional): A dictionary of metadata to be associated with the file. Defaults to None.
            force (bool, optional): If True, the file will be re-indexed even if it is already indexed. Defaults to False.

        Returns:
            dict: A dictionary containing the indexing state of the file."""
        path = Path(path)
        source_id = self.source_id(path)

        try:
            checksum = self.checksum(path)

            # -------------------------------------------------
            # Check whether this file is already indexed
            # -------------------------------------------------
            with self._lock:
                existing = dict(
                    self._state
                    .get("sources", {})
                    .get(source_id, {})
                )

            if (
                not force
                and existing.get("checksum") == checksum
                and existing.get("status") == "completed"
            ):
                logger.info(
                    "Skipping already-indexed file: %s",
                    path,
                )
                return existing

            # -------------------------------------------------
            # Mark indexing
            # -------------------------------------------------
            self._update(
                source_id,
                filename=path.name,
                path=str(path),
                status="indexing",
                error=None,
                error_type=None,
                traceback=None,
            )

            logger.info(
                "Starting indexing: %s",
                path,
            )

            # -------------------------------------------------
            # Load
            # -------------------------------------------------
            logger.info(
                "Loading document: %s",
                path,
            )

            sections = self.loader.load(path, metadata)

            logger.info(
                "Loaded %d sections from %s",
                len(sections),
                path.name,
            )

            # -------------------------------------------------
            # Chunk
            # -------------------------------------------------
            chunks = self.chunker.chunk_sections(
                sections,
                source_id,
            )

            logger.info(
                "Created %d chunks for %s",
                len(chunks),
                path.name,
            )

            if not chunks:
                raise ValueError(
                    f"No chunks were produced for {path.name}"
                )

            # -------------------------------------------------
            # Validate chunks BEFORE touching Chroma
            # -------------------------------------------------
            self._validate_chunks(
                source_id,
                chunks,
            )

            # -------------------------------------------------
            # Vector index
            # -------------------------------------------------
            logger.info(
                "Updating vector store for %s",
                path.name,
            )

            chunk_count = self.vector_store.replace_source(
                source_id,
                chunks,
            )

            if chunk_count != len(chunks):
                raise RuntimeError(f"Vector store saved {chunk_count} of {len(chunks)} chunks; indexing is incomplete.")

            logger.info(
                "Vector store updated: %d chunks",
                chunk_count,
            )

            # -------------------------------------------------
            # Keyword index
            # -------------------------------------------------
            logger.info(
                "Updating keyword index for %s",
                path.name,
            )

            self.keyword_search.replace_source(
                source_id,
                chunks,
            )

            logger.info(
                "Keyword index updated for %s",
                path.name,
            )

            # -------------------------------------------------
            # Persist indexing state
            # -------------------------------------------------
            result = {
                "source_id": source_id,
                "filename": path.name,
                "path": str(path),
                "checksum": checksum,
                "status": "completed",
                "chunk_count": chunk_count,
                "error": None,
                "error_type": None,
                "traceback": None,
            }

            with self._lock:
                self._state.setdefault(
                    "sources", {}
                )[source_id] = result

                self._state["index_version"] = (
                    int(self._state.get("index_version", 0))
                    + 1
                )

                self._recalculate_status_locked()
                self._save_state()

            # -------------------------------------------------
            # Cache invalidation should NOT turn a successful
            # indexing operation into a failed indexing operation.
            # -------------------------------------------------
            try:
                self.cache.invalidate_index()
            except Exception:
                logger.exception(
                    "Cache invalidation failed after successful indexing: %s",
                    path,
                )

            logger.info(
                "Successfully indexed: %s (%d chunks)",
                path,
                chunk_count,
            )
            return result

        except Exception as exc:
            error_message = (
                f"{type(exc).__name__}: {exc}"
            )
            error_traceback = traceback.format_exc()
            logger.exception(
                "Indexing failed for %s",
                path,
            )
            try:
                self._update(
                    source_id,
                    filename=path.name,
                    path=str(path),
                    status="failed",
                    error=error_message,
                    error_type=type(exc).__name__,
                    traceback=error_traceback,
                )
            except Exception:
                logger.exception(
                    "Could not save failed indexing state for %s",
                    path,
                )

            with self._lock:
                return dict(
                    self._state
                    .get("sources", {})
                    .get(
                        source_id,
                        {
                            "source_id": source_id,
                            "filename": path.name,
                            "path": str(path),
                            "status": "failed",
                            "error": error_message,
                        },
                    )
                )
    def retry_incomplete(self):
        queued = []
        with self._lock:
            incomplete_sources = [
                dict(item)
                for item in self._state.get("sources", {}).values()
                if item.get("status") in {"queued", "indexing", "failed"}
            ]
        for source in incomplete_sources:
            path = Path(source.get("path", ""))
            if path.exists():
                queued.append(self.queue(path, force=True))
        return queued

    def retry_failed(self):
        return self.retry_incomplete()

    def _update(self, source_id, **changes):
        with self._lock:
            self._state.setdefault("sources", {}).setdefault(source_id, {"source_id": source_id})
            self._state["sources"][source_id].update(changes)
            self._recalculate_status_locked()
            self._save_state()

    def _load_state(self):
        try:
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            payload.setdefault("sources", {})
            return payload
        except (OSError, json.JSONDecodeError):
            return {"index_version": 0, "sources": {}}

    def _save_state(self):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        temporary.replace(self.state_path)

    def _restore_keyword_index(self):
        try:
            self.keyword_search.restore(self.vector_store.all_chunks())
        except Exception:
            pass

    @staticmethod
    def source_id(path):
        return hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()

    @staticmethod
    def checksum(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()