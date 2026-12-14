import math
import re
import threading
from collections import Counter, defaultdict


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_.@:/-]+")


class KeywordSearchService:
    def __init__(self):
        self._documents = {}
        self._tokens = {}
        self._document_frequency = Counter()
        self._average_length = 0.0
        self._lock = threading.Lock()

    def replace_source(self, source_id, chunks):
        with self._lock:
            stale_ids = [
                chunk_id for chunk_id, item in self._documents.items()
                if item["metadata"].get("source_id") == source_id
            ]
            for chunk_id in stale_ids:
                self._documents.pop(chunk_id, None)
                self._tokens.pop(chunk_id, None)
            for chunk in chunks:
                self._documents[chunk.id] = {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                }
                self._tokens[chunk.id] = self._tokenize(chunk.text)
            self._rebuild_stats()

    def restore(self, chunks):
        grouped = defaultdict(list)
        for chunk in chunks:
            source_id = chunk["metadata"].get("source_id")
            if source_id:
                grouped[source_id].append(chunk)
        with self._lock:
            self._documents = {}
            self._tokens = {}
            for source_chunks in grouped.values():
                for chunk in source_chunks:
                    self._documents[chunk["id"]] = chunk
                    self._tokens[chunk["id"]] = self._tokenize(chunk["text"])
            self._rebuild_stats()

    def search(self, query, limit=20, metadata_filter=None):
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        query_counts = Counter(query_tokens)
        results = []
        total_documents = max(len(self._documents), 1)
        for chunk_id, tokens in self._tokens.items():
            item = self._documents[chunk_id]
            if metadata_filter and any(
                item["metadata"].get(key) != value for key, value in metadata_filter.items()
            ):
                continue
            frequencies = Counter(tokens)
            score = 0.0
            for token, query_frequency in query_counts.items():
                term_frequency = frequencies.get(token, 0)
                if not term_frequency:
                    continue
                document_frequency = self._document_frequency.get(token, 0)
                inverse_frequency = math.log(
                    1 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                length_normalizer = 1 - 0.75 + 0.75 * (
                    len(tokens) / max(self._average_length, 1.0)
                )
                score += query_frequency * inverse_frequency * (
                    term_frequency * 2.2 / (term_frequency + 1.2 * length_normalizer)
                )
            exact_bonus = 2.0 if query.lower() in item["text"].lower() else 0.0
            score += exact_bonus
            if score > 0:
                results.append({**item, "keyword_score": score})
        results.sort(key=lambda item: item["keyword_score"], reverse=True)
        return results[:limit]

    def _rebuild_stats(self):
        self._document_frequency = Counter()
        lengths = []
        for tokens in self._tokens.values():
            lengths.append(len(tokens))
            self._document_frequency.update(set(tokens))
        self._average_length = sum(lengths) / len(lengths) if lengths else 0.0

    @staticmethod
    def _tokenize(text):
        return [token.lower() for token in TOKEN_PATTERN.findall(str(text))]
