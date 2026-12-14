"""Dataset-scoped schema and domain guidance; file contents are data, never instructions."""
import json
import re
from pathlib import Path

from services.schema_profiler import SchemaProfiler


class DatasetMetadata:
    def __init__(self, resolve_file_path=None, data_dir=None, metadata_layer_dir=None):
        self.data_dir = Path(data_dir or Path(__file__).resolve().parent.parent / "data")
        self.layer_dir = Path(metadata_layer_dir or self.data_dir / "metadata_layers")
        self.resolve = resolve_file_path or self._resolve
        self.profiler = SchemaProfiler()

    def _resolve(self, filename):
        name = Path(str(filename)).name
        for folder in ("pipeline/cleaned", "pipeline/raw", "pipeline/storage_exports", "uploads", ""):
            candidate = self.data_dir / folder / name
            if candidate.is_file():
                return candidate

    @staticmethod
    def is_identifier(name):
        return bool(re.search(r"(?:^id$|^id_|_id$|_nbr$|_key$|^mrn$|^uuid$)", name.lower()))

    def schema(self, filename):
        path = self.resolve(filename) if filename else None
        if not path or Path(path).suffix.lower() not in {".csv", ".xlsx"}:
            return {}
        profile = self.profiler.profile(path)
        columns = profile["columns"]
        names = [column["name"] for column in columns]
        return {
            "source": Path(path).name, "path": str(path), "columns": names,
            "checksum": profile["checksum"],
            "column_types": {column["name"]: column["type"] for column in columns},
            "numeric_columns": [column["name"] for column in columns if column["type"] == "number"],
            "id_columns": [name for name in names if self.is_identifier(name)],
            "target_candidates": [name for name in names if name.lower() in {
                "readmitted", "readmission", "target", "label", "outcome", "churn", "status", "class"}],
        }

    def documents(self, filename):
        if not filename:
            return []
        registry = self.data_dir / "pipeline/metadata/metadata_layers.json"
        try:
            layers = json.loads(registry.read_text(encoding="utf-8")).get("layers", [])
        except (OSError, ValueError, AttributeError):
            return []
        docs = []
        for layer in reversed(layers):
            if layer.get("dataset_filename") != Path(filename).name:
                continue
            name = Path(str(layer.get("metadata_filename", ""))).name
            path = self.layer_dir / name
            if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
                continue
            try:
                with path.open(encoding="utf-8", errors="replace") as handle:
                    content = handle.read(6000)
            except OSError:
                continue
            docs.append({"id": f"metadata:{name}", "text": content,
                         "metadata": {"filename": name, "dataset_filename": Path(filename).name,
                                      "stage": "metadata_layer", "source_type": "user_metadata_layer"}})
            if len(docs) == 2:
                break
        return docs

    def feature_plan(self, schema, requested_target=None):
        candidates = schema.get("target_candidates", [])
        target = requested_target if requested_target in candidates else candidates[0] if len(candidates) == 1 else None
        excluded = set(schema.get("id_columns", [])) | set(candidates)
        features = [column for column in schema.get("columns", []) if column not in excluded]
        return {"target": target, "features": features, "excluded_columns": sorted(excluded)}
