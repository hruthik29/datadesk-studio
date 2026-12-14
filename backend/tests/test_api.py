from io import BytesIO
from pathlib import Path

import app


def test_health_and_static_protection():
    client = app.app.test_client()

    assert client.get("/api/health").status_code == 200
    assert client.get("/datadesk.db").status_code == 404


def test_query_requires_question():
    client = app.app.test_client()

    response = client.post("/query", json={})

    assert response.status_code == 400


def test_structured_query_works_without_llm():
    client = app.app.test_client()

    response = client.post(
        "/query",
        json={"question": "How many rows exist?", "active_file": "heart.csv"},
    )

    assert response.status_code == 200
    assert response.get_json()["route"] == "analytics"
    assert "918" in response.get_json()["answer"]


def test_dataset_overview_works_without_vector_search():
    client = app.app.test_client()

    response = client.post(
        "/query",
        json={"question": "How many rows are in the dataset?", "active_file": "heart.csv"},
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["route"] == "analytics"
    assert "918" in payload["answer"]
    assert payload["analytics"]["sql"]


def test_metadata_layer_upload_accepts_text_and_updates_registry(tmp_path, monkeypatch):
    client = app.app.test_client()
    object.__setattr__(app.settings, "metadata_layer_dir", tmp_path / "metadata_layers")
    monkeypatch.setattr(app, "METADATA_LAYER_REGISTRY", tmp_path / "metadata_layers.json")
    monkeypatch.setattr(app, "queue_rag_index", lambda path, metadata=None, force=False: "source-123")

    response = client.post(
        "/metadata-layer",
        data={
            "active_file": "heart.csv",
            "file": (BytesIO(b"Heart dataset metadata"), "heart_metadata.txt"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 202
    payload = response.get_json()
    assert payload["dataset_filename"] == "heart.csv"
    assert payload["source_id"] == "source-123"
    registry = app.load_metadata_layer_registry()
    assert registry["layers"][0]["metadata_filename"] == payload["metadata_filename"]


def test_metadata_layer_upload_rejects_unsupported_file(tmp_path):
    client = app.app.test_client()

    response = client.post(
        "/metadata-layer",
        data={
            "active_file": "heart.csv",
            "file": (BytesIO(b"bad"), "metadata.pdf"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 400


def test_ai_health_reports_active_and_total_chunks(monkeypatch):
    class FakeLLM:
        def health(self):
            return {"available": True, "models": ["test-model"]}

    class FakeVectorStore:
        def count(self):
            return 99

        def count_by_filter(self, metadata_filter):
            return 7

    class FakeIndexing:
        def status(self):
            return {
                "sources": [
                    {"filename": "active.csv", "status": "completed", "chunk_count": 7},
                    {"filename": "other.csv", "status": "completed", "chunk_count": 92},
                ]
            }

    monkeypatch.setattr(app, "get_rag_runtime", lambda: {
        "llm": FakeLLM(),
        "vector_store": FakeVectorStore(),
        "indexing": FakeIndexing(),
    })

    response = app.app.test_client().get("/api/ai-health?active_file=active.csv")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["vector_store"]["active_chunk_count"] == 7
    assert payload["vector_store"]["chunk_count"] == 7
    assert payload["vector_store"]["total_chunk_count"] == 99


def test_ai_health_uses_chroma_active_chunks_when_index_state_is_stale(monkeypatch):
    class FakeLLM:
        def health(self):
            return {"available": True, "models": ["test-model"]}

    class FakeVectorStore:
        def count(self):
            return 99

        def count_by_filter(self, metadata_filter):
            assert metadata_filter == {"filename": "active.csv"}
            return 11

    class FakeIndexing:
        def status(self):
            return {"sources": [{"filename": "active.csv", "status": "queued", "chunk_count": 0}]}

    monkeypatch.setattr(app, "get_rag_runtime", lambda: {
        "llm": FakeLLM(),
        "vector_store": FakeVectorStore(),
        "indexing": FakeIndexing(),
    })

    payload = app.app.test_client().get("/api/ai-health?active_file=active.csv").get_json()

    assert payload["vector_store"]["active_chunk_count"] == 11
    assert payload["vector_store"]["active_index_status"] == "queued"


def test_dataset_profile_endpoint_returns_csv_rows(tmp_path, monkeypatch):
    dataset = tmp_path / "tiny.csv"
    dataset.write_text("name,score\nAda,10\nGrace,20\n", encoding="utf-8")
    monkeypatch.setattr(app, "resolve_file_path", lambda filename: dataset)

    response = app.app.test_client().get("/api/dataset-profile?filename=tiny.csv")

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["headers"] == ["name", "score"]
    assert payload["row_count"] == 2
    assert payload["rows"][0]["name"] == "Ada"


def test_uci_metadata_layer_sample_exists():
    text = Path("sample_metadata_layer_diabetes_uci.md").read_text(encoding="utf-8")

    assert "Diabetes 130-US Hospitals" in text
    assert "101,766" in text
    assert "readmitted" in text
    assert "patient_nbr" in text
