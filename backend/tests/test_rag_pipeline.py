from services.cache_service import CacheService
from services.conversation_memory import ConversationMemory
from services.prompt_templates import NOT_FOUND_RESPONSE
from services.query_router import QueryRouter
from services.rag_pipeline import RAGPipeline


class FakeRetrieval:
    def __init__(self, results=None):
        self.results = results or []

    def retrieve(self, *args, **kwargs):
        return self.results


class FakeLLM:
    def generate(self, prompt):
        assert "[S1]" in prompt or "[M1]" in prompt
        return "Grounded answer [S1]", "fake"


class FakeSqlAgent:
    def query(self, question, active_file):
        return None


def build_pipeline(results):
    return RAGPipeline(
        FakeRetrieval(results),
        FakeLLM(),
        QueryRouter(),
        ConversationMemory(),
        CacheService(),
        FakeSqlAgent(),
    )


def test_pipeline_returns_sources_and_grounded_answer():
    result = build_pipeline([{
        "id": "chunk",
        "text": "The patient was readmitted.",
        "metadata": {"filename": "patients.csv", "row_start": 2, "row_end": 2},
        "vector_score": 0.8,
    }]).query("Explain the patient outcome")

    assert result["answer"] == "Grounded answer [S1]"
    assert result["sources"][0]["filename"] == "patients.csv"


def test_pipeline_marks_metadata_layer_sources_with_m_citations():
    result = build_pipeline([{
        "id": "metadata",
        "text": "This dataset contains diabetes patient encounters.",
        "metadata": {
            "filename": "patients_metadata.txt",
            "stage": "metadata_layer",
            "dataset_filename": "patients.csv",
        },
        "vector_score": 0.9,
    }]).query("Explain this dataset")

    assert result["sources"][0]["citation"] == "M1"
    assert result["sources"][0]["stage"] == "metadata_layer"


def test_pipeline_uses_exact_not_found_response():
    result = build_pipeline([]).query("Unknown fact")

    assert result["answer"] == NOT_FOUND_RESPONSE
    assert result["sources"] == []
