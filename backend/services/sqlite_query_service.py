import csv
import re
import sqlite3
from pathlib import Path


class SQLiteQueryService:
    def __init__(self, database_path, resolve_file_path):
        self.database_path = Path(database_path)
        self.resolve_file_path = resolve_file_path

    def query(self, question, active_file):
        file_path = self.resolve_file_path(active_file) if active_file else None
        if not file_path or file_path.suffix.lower() != ".csv":
            return None
        lowered = question.lower()
        with file_path.open("r", encoding="utf-8", errors="replace", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            if self._matches(lowered, ["how many rows", "row count", "number of rows", "how many records"]):
                count = sum(1 for _ in reader)
                return {
                    "answer": f"The active dataset `{file_path.name}` contains **{count:,} rows**.",
                    "source": self._source(file_path, "CSV row count"),
                }
            if self._matches(lowered, [
                "what is this dataset",
                "what is the dataset",
                "what is my dataset",
                "describe dataset",
                "describe the dataset",
                "describe this dataset",
                "dataset summary",
                "dataset overview",
                "dataset profile",
                "dataset schema",
                "what columns are",
                "what fields are",
                "what headers are",
            ]):
                count = sum(1 for _ in reader)
                visible_headers = headers[:12]
                schema = ", ".join(f"`{header}`" for header in visible_headers)
                if len(headers) > len(visible_headers):
                    schema += f", and {len(headers) - len(visible_headers)} more"
                return {
                    "answer": (
                        f"The active dataset is `{file_path.name}`, a CSV containing "
                        f"**{count:,} rows** and **{len(headers)} columns**. "
                        f"Its columns are: {schema}."
                    ),
                    "source": self._source(file_path, "CSV dataset overview"),
                }

        aggregate = re.search(r"(average|mean|min(?:imum)?|max(?:imum)?)\s+(?:of\s+)?([a-zA-Z0-9_ -]+)", lowered)
        if aggregate:
            operation, requested_column = aggregate.groups()
            column = self._find_column(headers, requested_column)
            if column:
                values = []
                with file_path.open("r", encoding="utf-8", errors="replace", newline="") as file:
                    for row in csv.DictReader(file):
                        try:
                            values.append(float(str(row.get(column, "")).replace(",", "").replace("%", "")))
                        except ValueError:
                            continue
                if values:
                    if operation in {"average", "mean"}:
                        result = sum(values) / len(values)
                        label = "average"
                    elif operation.startswith("min"):
                        result = min(values)
                        label = "minimum"
                    else:
                        result = max(values)
                        label = "maximum"
                    return {
                        "answer": (
                            f"The {label} `{column}` value in `{file_path.name}` is "
                            f"**{result:,.2f}**, calculated from {len(values):,} numeric rows."
                        ),
                        "source": self._source(file_path, f"CSV {label} aggregation"),
                    }
        return None

    @staticmethod
    def _matches(text, phrases):
        return any(phrase in text for phrase in phrases)

    @staticmethod
    def _find_column(headers, requested):
        normalized_requested = re.sub(r"[^a-z0-9]", "", requested.lower())
        candidates = []
        for header in headers:
            normalized = re.sub(r"[^a-z0-9]", "", header.lower())
            if normalized and (normalized in normalized_requested or normalized_requested in normalized):
                candidates.append((len(normalized), header))
        return max(candidates, default=(0, None))[1]

    @staticmethod
    def _source(path, operation):
        return {
            "citation": "S1",
            "filename": path.name,
            "document_type": "csv",
            "location": operation,
            "relevance_score": 1.0,
            "download_url": None,
        }
