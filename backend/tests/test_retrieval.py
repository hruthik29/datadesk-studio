from dataclasses import dataclass

from services.keyword_search_service import KeywordSearchService
from services.retrieval_service import RetrievalService


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


class FakeVectorStore:
    def similarity_search(self, query, limit, metadata_filter=None):
        return [{
            "id": "semantic",
            "text": "Diabetes patient outcomes improved.",
            "metadata": {"filename": "health.md"},
            "vector_score": 0.8,
        }]


class FakeReranker:
    def rerank(self, query, results, limit):
        return results[:limit]


def test_keyword_search_supports_exact_identifiers():
    service = KeywordSearchService()
    service.replace_source("one", [
        Chunk("1", "Patient encounter_id 12345 was readmitted.", {"source_id": "one"}),
        Chunk("2", "General healthcare notes.", {"source_id": "one"}),
    ])

    results = service.search("12345")

    assert results[0]["id"] == "1"


def test_hybrid_retrieval_combines_vector_and_keyword_results():
    keyword = KeywordSearchService()
    keyword.replace_source("one", [
        Chunk("keyword", "Exact diagnosis code 250.00", {"source_id": "one"}),
    ])
    retrieval = RetrievalService(
        FakeVectorStore(),
        keyword,
        FakeReranker(),
        relevance_threshold=0.1,
    )

    results = retrieval.retrieve("diagnosis code 250.00")

    assert {item["id"] for item in results} == {"semantic", "keyword"}


def test_active_file_is_applied_as_a_strict_metadata_filter():
    class CapturingVectorStore(FakeVectorStore):
        def similarity_search(self, query, limit, metadata_filter=None):
            self.metadata_filter = metadata_filter
            return []

    vector = CapturingVectorStore()
    keyword = KeywordSearchService()
    keyword.replace_source("active", [
        Chunk("active", "Age groups in the dataset", {
            "source_id": "active",
            "filename": "active.csv",
        }),
    ])
    keyword.replace_source("other", [
        Chunk("other", "Age groups in the dataset", {
            "source_id": "other",
            "filename": "other.csv",
        }),
    ])
    retrieval = RetrievalService(vector, keyword, FakeReranker(), relevance_threshold=0.1)

    results = retrieval.retrieve("age groups", active_file="active.csv")

    assert vector.metadata_filter == {"filename": "active.csv"}
    assert [item["id"] for item in results] == ["active"]


def test_metadata_layers_are_retrieved_with_active_dataset():
    class FilteringVectorStore:
        def similarity_search(self, query, limit, metadata_filter=None):
            if metadata_filter == {"stage": "metadata_layer", "dataset_filename": "active.csv"}:
                return [{
                    "id": "metadata",
                    "text": "This metadata explains the active dataset.",
                    "metadata": {
                        "filename": "active_metadata.txt",
                        "stage": "metadata_layer",
                        "dataset_filename": "active.csv",
                    },
                    "vector_score": 0.2,
                }]
            if metadata_filter == {"filename": "active.csv"}:
                return [{
                    "id": "active",
                    "text": "A sampled row from the active dataset.",
                    "metadata": {"filename": "active.csv"},
                    "vector_score": 0.2,
                }]
            return []

    retrieval = RetrievalService(
        FilteringVectorStore(),
        KeywordSearchService(),
        FakeReranker(),
        relevance_threshold=0.1,
    )

    results = retrieval.retrieve("what is this dataset", active_file="active.csv")

    assert [item["id"] for item in results] == ["metadata", "active"]
    assert results[0]["metadata"]["stage"] == "metadata_layer"
