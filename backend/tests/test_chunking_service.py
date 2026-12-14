from services.chunking_service import ChunkingService
from services.document_loader import DocumentSection


def test_chunk_ids_are_deterministic():
    service = ChunkingService(chunk_size=200, chunk_overlap=30)
    sections = [DocumentSection(text="word " * 120, metadata={"filename": "notes.txt"})]

    first = service.chunk_sections(sections, "source-1")
    second = service.chunk_sections(sections, "source-1")

    assert len(first) > 1
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert all(chunk.metadata["source_id"] == "source-1" for chunk in first)
