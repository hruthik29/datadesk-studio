import csv
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class DocumentSection:
    text: str
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    def __init__(self, max_tabular_rows=5000):
        self.max_tabular_rows = max(1, int(max_tabular_rows))

    def load(self, path, base_metadata=None):
        path = Path(path)
        metadata = {
            "filename": path.name,
            "source_path": str(path),
            "document_type": path.suffix.lower().lstrip("."),
            "upload_timestamp": datetime.now(timezone.utc).isoformat(),
            **(base_metadata or {}),
        }
        loaders = {
            ".csv": self._load_csv,
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md": self._load_text,
            ".xlsx": self._load_xlsx,
            ".json": self._load_json,
        }
        loader = loaders.get(path.suffix.lower())
        if not loader:
            raise ValueError(f"Unsupported document type: {path.suffix or 'unknown'}")
        return loader(path, metadata)

    def _load_text(self, path, metadata):
        text = path.read_text(encoding="utf-8", errors="replace")
        return [DocumentSection(text=text, metadata=metadata)]

    def _load_pdf(self, path, metadata):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support requires the pypdf package.") from exc

        sections = []
        for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append(DocumentSection(
                    text=text,
                    metadata={**metadata, "page_number": page_number},
                ))
        return sections

    def _load_csv(self, path, metadata):
        with path.open("r", encoding="utf-8", errors="replace", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            total_rows = sum(1 for _ in reader)

        sections = []
        # Always include a rich schema / file overview section first
        col_preview = ", ".join(headers[:15]) + ("..." if len(headers) > 15 else "")
        schema_text = (
            f"Dataset summary for {path.name}.\n"
            f"- File Name: {path.name}\n"
            f"- Document Type: CSV tabular dataset\n"
            f"- Total Rows: {total_rows:,} records\n"
            f"- Total Columns ({len(headers)} fields): {', '.join(headers)}\n"
            f"- Key Columns Preview: {col_preview}\n"
            f"- Description: This file contains structured tabular data with {len(headers)} fields and {total_rows:,} total rows."
        )
        sections.append(DocumentSection(
            text=schema_text,
            metadata={
                **metadata,
                "columns": ", ".join(headers),
                "total_rows": total_rows,
                "section_type": "schema",
            },
        ))

        with path.open("r", encoding="utf-8", errors="replace", newline="") as file:
            reader = csv.DictReader(file)
            if total_rows <= self.max_tabular_rows:
                batch = []
                start_row = 1
                for row_number, row in enumerate(reader, start=1):
                    batch.append(self._serialize_row(row, headers, row_number))
                    if len(batch) >= 40:
                        sections.append(DocumentSection(
                            text="\n".join(batch),
                            metadata={
                                **metadata,
                                "columns": ", ".join(headers),
                                "row_start": start_row,
                                "row_end": row_number,
                                "total_rows": total_rows,
                            },
                        ))
                        batch = []
                        start_row = row_number + 1
                if batch:
                    sections.append(DocumentSection(
                        text="\n".join(batch),
                        metadata={
                            **metadata,
                            "columns": ", ".join(headers),
                            "row_start": start_row,
                            "row_end": start_row + len(batch) - 1,
                            "total_rows": total_rows,
                        },
                    ))
                return sections

            stride = max(1, math.ceil(total_rows / self.max_tabular_rows))
            sample_count = math.ceil(total_rows / stride)
            for row_number, row in enumerate(reader, start=1):
                if (row_number - 1) % stride != 0:
                    continue
                sections.append(DocumentSection(
                    text=self._serialize_row(row, headers, row_number),
                    metadata={
                        **metadata,
                        "columns": ", ".join(headers),
                        "row_start": row_number,
                        "row_end": row_number,
                        "total_rows": total_rows,
                        "sampled_rows": sample_count,
                        "sampling_stride": stride,
                        "section_type": "row_sample",
                    },
                ))
        return sections

    def _load_xlsx(self, path, metadata):
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Excel support requires the openpyxl package.") from exc

        workbook = load_workbook(path, read_only=True, data_only=True)
        sections = []
        try:
            for worksheet in workbook.worksheets:
                rows = worksheet.iter_rows(values_only=True)
                headers = [str(value or f"Column {index + 1}") for index, value in enumerate(next(rows, ()))]
                
                # Prepend sheet overview
                sections.append(DocumentSection(
                    text=(
                        f"Excel Spreadsheet {path.name}, Sheet: '{worksheet.title}'.\n"
                        f"- Total Columns ({len(headers)}): {', '.join(headers)}"
                    ),
                    metadata={
                        **metadata,
                        "sheet_name": worksheet.title,
                        "columns": ", ".join(headers),
                        "section_type": "schema",
                    },
                ))

                batch = []
                start_row = 2
                for sheet_row, values in enumerate(rows, start=2):
                    row = {
                        headers[index]: values[index] if index < len(values) else ""
                        for index in range(len(headers))
                    }
                    batch.append(self._serialize_row(row, headers, sheet_row))
                    if len(batch) >= 40:
                        sections.append(DocumentSection(
                            text="\n".join(batch),
                            metadata={
                                **metadata,
                                "sheet_name": worksheet.title,
                                "columns": ", ".join(headers),
                                "row_start": start_row,
                                "row_end": sheet_row,
                            },
                        ))
                        batch = []
                        start_row = sheet_row + 1
                if batch:
                    sections.append(DocumentSection(
                        text="\n".join(batch),
                        metadata={
                            **metadata,
                            "sheet_name": worksheet.title,
                            "columns": ", ".join(headers),
                            "row_start": start_row,
                            "row_end": start_row + len(batch) - 1,
                        },
                    ))
        finally:
            workbook.close()
        return sections

    def _load_json(self, path, metadata):
        raw_text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            return []

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            # Attempt to parse as line-delimited JSON (JSONL)
            data = []
            for line in raw_text.splitlines():
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            if not data:
                return [DocumentSection(text=raw_text, metadata=metadata)]

        sections = []
        if isinstance(data, list):
            total_items = len(data)
            # Add overview section for list
            first_item = data[0] if data and isinstance(data[0], dict) else {}
            item_keys = list(first_item.keys()) if isinstance(first_item, dict) else []
            sections.append(DocumentSection(
                text=(
                    f"JSON Dataset {path.name} Overview:\n"
                    f"- Total records: {total_items:,} items\n"
                    f"- Record fields: {', '.join(item_keys) if item_keys else 'N/A'}\n"
                    f"- Sample first record: {json.dumps(first_item, indent=2, ensure_ascii=False)}"
                ),
                metadata={
                    **metadata,
                    "total_items": total_items,
                    "section_type": "schema",
                    "columns": ", ".join(item_keys),
                },
            ))

            batch = []
            start_idx = 1
            for idx, item in enumerate(data, start=1):
                if isinstance(item, dict):
                    formatted = f"Item {idx} | " + " | ".join(f"{k}: {v}" for k, v in item.items())
                else:
                    formatted = f"Item {idx}: {json.dumps(item, ensure_ascii=False)}"
                batch.append(formatted)
                if len(batch) >= 40:
                    sections.append(DocumentSection(
                        text="\n".join(batch),
                        metadata={
                            **metadata,
                            "item_start": start_idx,
                            "item_end": idx,
                            "total_items": total_items,
                        },
                    ))
                    batch = []
                    start_idx = idx + 1
            if batch:
                sections.append(DocumentSection(
                    text="\n".join(batch),
                    metadata={
                        **metadata,
                        "item_start": start_idx,
                        "item_end": start_idx + len(batch) - 1,
                        "total_items": total_items,
                    },
                ))
        elif isinstance(data, dict):
            # Single JSON object (e.g. doctor note, nested medical document, or config)
            formatted_json = json.dumps(data, indent=2, ensure_ascii=False)
            sections.append(DocumentSection(
                text=(
                    f"JSON Document {path.name} Summary:\n"
                    f"- File Name: {path.name}\n"
                    f"- Top-level fields: {', '.join(data.keys())}\n\n"
                    f"Full Document Content:\n{formatted_json}"
                ),
                metadata={
                    **metadata,
                    "keys": ", ".join(data.keys()),
                    "section_type": "schema",
                },
            ))
            # Also break down top-level sub-dictionaries into dedicated sections
            for key, val in data.items():
                if isinstance(val, dict):
                    sections.append(DocumentSection(
                        text=f"Document {path.name} -> Section [{key}]:\n" + json.dumps(val, indent=2, ensure_ascii=False),
                        metadata={**metadata, "section_key": str(key)},
                    ))
        else:
            sections.append(DocumentSection(
                text=str(data),
                metadata=metadata,
            ))

        return sections

    @staticmethod
    def _serialize_row(row, headers, row_number):
        values = [f"{header}: {row.get(header, '')}" for header in headers]
        return f"Row {row_number} | " + " | ".join(values)
