from services.document_loader import DocumentLoader


def test_csv_loader_preserves_row_metadata(tmp_path):
    path = tmp_path / "people.csv"
    path.write_text("id,name\n1,Alice\n2,Bob\n", encoding="utf-8")

    sections = DocumentLoader().load(path, {"stage": "raw"})

    assert len(sections) == 1
    assert "Row 1 | id: 1 | name: Alice" in sections[0].text
    assert sections[0].metadata["row_start"] == 1
    assert sections[0].metadata["row_end"] == 2
    assert sections[0].metadata["stage"] == "raw"


def test_text_loader(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Diabetes\nPatient outcome notes.", encoding="utf-8")

    sections = DocumentLoader().load(path)

    assert sections[0].metadata["document_type"] == "md"
    assert "Patient outcome" in sections[0].text
