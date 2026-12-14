import csv
import hashlib
import re
from pathlib import Path


class SchemaProfiler:
    def __init__(self, sample_size=1000):
        self.sample_size = sample_size
        self._cache = {}

    def profile(self, path):
        path = Path(path)
        checksum = self._checksum(path)
        cached = self._cache.get(str(path))
        if cached and cached["checksum"] == checksum:
            return cached["profile"]

        if path.suffix.lower() == ".csv":
            profile = self._profile_csv(path)
        elif path.suffix.lower() == ".xlsx":
            profile = self._profile_xlsx(path)
        else:
            raise ValueError("Analytics supports CSV and XLSX files only.")

        profile["checksum"] = checksum
        self._cache[str(path)] = {"checksum": checksum, "profile": profile}
        return profile

    def _profile_csv(self, path):
        with path.open("r", encoding="utf-8", errors="replace", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            samples = []
            row_count = 0
            for row in reader:
                row_count += 1
                if len(samples) < self.sample_size:
                    samples.append(row)
        return self._profile_rows(path, headers, samples, row_count, "csv")

    def _profile_xlsx(self, path):
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Excel analytics requires the openpyxl package.") from exc

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            worksheet = workbook.worksheets[0]
            rows = worksheet.iter_rows(values_only=True)
            headers = [str(value or f"Column {index + 1}") for index, value in enumerate(next(rows, ()))]
            samples = []
            row_count = 0
            for values in rows:
                row_count += 1
                if len(samples) < self.sample_size:
                    samples.append({
                        headers[index]: values[index] if index < len(values) else ""
                        for index in range(len(headers))
                    })
        finally:
            workbook.close()
        return self._profile_rows(path, headers, samples, row_count, "xlsx")

    def _profile_rows(self, path, headers, samples, row_count, document_type):
        columns = []
        for header in headers:
            values = [row.get(header, "") for row in samples]
            non_empty = [value for value in values if str(value).strip() not in {"", "None"}]
            numeric_values = []
            for value in non_empty:
                try:
                    numeric_values.append(float(str(value).replace(",", "").replace("%", "")))
                except ValueError:
                    pass
            inferred_type = self._infer_type(header, non_empty, numeric_values)
            sample_values = []
            for value in non_empty:
                text = str(value)
                if text not in sample_values:
                    sample_values.append(text)
                if len(sample_values) >= 6:
                    break
            column = {
                "name": header,
                "normalized": self.normalize(header),
                "type": inferred_type,
                "missing": max(0, len(samples) - len(non_empty)),
                "unique_sample_count": len({str(value) for value in non_empty}),
                "sample_values": sample_values,
            }
            if numeric_values:
                column["min"] = min(numeric_values)
                column["max"] = max(numeric_values)
            columns.append(column)
        return {
            "filename": path.name,
            "path": str(path),
            "document_type": document_type,
            "row_count": row_count,
            "column_count": len(headers),
            "columns": columns,
        }

    @staticmethod
    def _infer_type(header, values, numeric_values):
        if values and len(numeric_values) / max(len(values), 1) >= 0.8:
            return "number"
        normalized = SchemaProfiler.normalize(header)
        if "date" in normalized or "time" in normalized and normalized not in {"timeinhospital"}:
            return "date"
        date_like = sum(1 for value in values[:50] if re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", str(value)))
        if values and date_like / max(min(len(values), 50), 1) >= 0.5:
            return "date"
        if values and len({str(value) for value in values}) <= min(30, max(3, len(values) // 2)):
            return "category"
        return "text"

    @staticmethod
    def normalize(value):
        return re.sub(r"[^a-z0-9]", "", str(value).lower())

    @staticmethod
    def _checksum(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
