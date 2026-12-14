"""
Schema & Metadata Extraction Service for DataDesk.
Extracts runtime schemas from PostgreSQL catalogs (information_schema) or CSV/Parquet files,
and registers domain Markdown metadata layers.
"""

import os
from services.dataset_metadata import DatasetMetadata
import csv
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("datadesk.schema_metadata")


class SchemaMetadataService:
    def __init__(self, data_dir: Optional[Path] = None, metadata_layer_dir: Optional[Path] = None):
        self.data_dir = data_dir or Path(__file__).resolve().parent.parent / "data"
        self.metadata_layer_dir = metadata_layer_dir or self.data_dir / "metadata_layers"
        self._schema_cache = {}

    def extract_schema(self, table_or_file: str, pg_conn=None) -> Dict[str, Any]:
        """
        Extracts structural schema, data types, cardinality, and target candidate indicators.
        Prefers PostgreSQL information_schema if a connection is provided, else falls back to local file inspection.
        """
        if not pg_conn:
            service = DatasetMetadata(data_dir=self.data_dir, metadata_layer_dir=self.metadata_layer_dir)
            schema = service.schema(table_or_file)
            from services.metadata_catalog import MetadataCatalog
            try:
                entry = MetadataCatalog(self.data_dir).get(table_or_file)
            except ValueError:
                entry = {"metadata":{},"stale":False}
            definitions = {} if entry["stale"] else entry["metadata"]
            schema["semantic_metadata"] = definitions
            schema["id_columns"] = sorted(set(schema.get("id_columns",[])) | {
                column for column,definition in definitions.get("columns",{}).items() if definition.get("role")=="identifier"})
            targets = [column for column,definition in definitions.get("columns",{}).items() if definition.get("role")=="target"]
            if targets: schema["target_candidates"] = targets
            schema["metadata_docs"] = [
                {"filename": item["metadata"]["filename"], "content": item["text"]}
                for item in service.documents(table_or_file)
            ]
            if definitions:
                schema["metadata_docs"].insert(0,{"filename":table_or_file+" metadata","content":__import__('json').dumps(definitions)})
            return schema
        cache_key = f"pg:{table_or_file}" if pg_conn else f"file:{table_or_file}"
        if cache_key in self._schema_cache:
            return self._schema_cache[cache_key]

        # 1. Try PostgreSQL information_schema
        if pg_conn:
            try:
                schema = self._extract_from_postgres(table_or_file, pg_conn)
                if schema:
                    self._schema_cache[cache_key] = schema
                    return schema
            except Exception as e:
                logger.warning("Postgres schema extraction for '%s' failed (%s), falling back to file inspection", table_or_file, e)

        # 2. File-based fallback (CSV / XLSX)
        file_path = self._resolve_file(table_or_file)
        if file_path and file_path.exists():
            schema = self._extract_from_csv(file_path)
            self._schema_cache[cache_key] = schema
            return schema

        # Default empty schema
        return {
            "source": table_or_file,
            "columns": [],
            "column_types": {},
            "target_candidates": [],
            "id_columns": [],
            "text_columns": [],
            "numeric_columns": [],
            "categorical_columns": [],
            "metadata_docs": self.get_domain_metadata_docs()
        }

    def _extract_from_postgres(self, table_name: str, conn) -> Optional[Dict[str, Any]]:
        clean_name = table_name.lower().replace(".csv", "").replace(".parquet", "")
        with conn.cursor() as cur:
            cur.execute("""
                SELECT column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_name = %s
                ORDER BY ordinal_position;
            """, (clean_name,))
            rows = cur.fetchall()
            if not rows:
                return None

            columns = []
            column_types = {}
            numeric_cols = []
            text_cols = []
            categorical_cols = []
            id_cols = []
            target_candidates = []

            for col_name, data_type, nullable in rows:
                col_name_str = str(col_name)
                dtype = str(data_type).lower()
                columns.append(col_name_str)
                column_types[col_name_str] = dtype

                if any(k in dtype for k in ["int", "double", "float", "numeric", "real"]):
                    numeric_cols.append(col_name_str)
                elif "vector" in dtype:
                    text_cols.append(col_name_str)
                elif any(k in dtype for k in ["char", "text"]):
                    text_cols.append(col_name_str)

                # Classify special columns
                lower_col = col_name_str.lower()
                if DatasetMetadata.is_identifier(lower_col):
                    id_cols.append(col_name_str)
                if any(k in lower_col for k in ["readmit", "target", "label", "outcome", "churn", "status"]):
                    target_candidates.append(col_name_str)

            return {
                "source": clean_name,
                "engine": "postgresql",
                "columns": columns,
                "column_types": column_types,
                "numeric_columns": numeric_cols,
                "text_columns": text_cols,
                "categorical_columns": categorical_cols,
                "id_columns": id_cols,
                "target_candidates": target_candidates,
                "has_target": len(target_candidates) > 0,
                "metadata_docs": self.get_domain_metadata_docs()
            }

    def _extract_from_csv(self, file_path: Path) -> Dict[str, Any]:
        columns = []
        column_types = {}
        samples = []
        with file_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            columns = reader.fieldnames or []
            for idx, row in enumerate(reader):
                if idx < 500:
                    samples.append(row)
                else:
                    break

        numeric_cols = []
        text_cols = []
        categorical_cols = []
        id_cols = []
        target_candidates = []

        for col in columns:
            lower_col = col.lower()
            vals = [row.get(col, "") for row in samples if row.get(col) is not None and row.get(col) != ""]
            is_num = True
            if not vals:
                is_num = False
            else:
                for v in vals[:50]:
                    try:
                        float(v)
                    except ValueError:
                        is_num = False
                        break

            if is_num:
                numeric_cols.append(col)
                column_types[col] = "DOUBLE PRECISION"
            else:
                uniq_count = len(set(vals))
                if uniq_count < 25:
                    categorical_cols.append(col)
                    column_types[col] = "VARCHAR(100)"
                else:
                    text_cols.append(col)
                    column_types[col] = "TEXT"

            if DatasetMetadata.is_identifier(lower_col):
                id_cols.append(col)
            if any(k in lower_col for k in ["readmit", "target", "label", "outcome", "churn", "status"]):
                target_candidates.append(col)

        return {
            "source": file_path.name,
            "engine": "csv_duckdb",
            "columns": columns,
            "column_types": column_types,
            "numeric_columns": numeric_cols,
            "text_columns": text_cols,
            "categorical_columns": categorical_cols,
            "id_columns": id_cols,
            "target_candidates": target_candidates,
            "has_target": len(target_candidates) > 0,
            "metadata_docs": self.get_domain_metadata_docs()
        }

    def get_domain_metadata_docs(self) -> List[Dict[str, str]]:
        """Reads user-uploaded Markdown metadata layers."""
        docs = []
        candidates = [
            self.metadata_layer_dir,
            self.data_dir / "metadata_layers",
            self.data_dir.parent / "sample_metadata_layer_diabetes_uci.md"
        ]
        
        for cand in candidates:
            if isinstance(cand, Path) and cand.is_file():
                docs.append({"filename": cand.name, "content": cand.read_text(encoding="utf-8", errors="replace")[:1000]})
            elif isinstance(cand, Path) and cand.is_dir():
                for md_file in cand.glob("*.md"):
                    docs.append({"filename": md_file.name, "content": md_file.read_text(encoding="utf-8", errors="replace")[:1000]})
        return docs

    def _resolve_file(self, target: str) -> Optional[Path]:
        p = Path(target)
        if p.is_file():
            return p
        search_dirs = [self.data_dir, self.data_dir / "uploads", self.data_dir / "pipeline" / "cleaned", self.data_dir.parent]
        for sdir in search_dirs:
            cand = sdir / target
            if cand.is_file():
                return cand
            cand_csv = sdir / f"{target}.csv"
            if cand_csv.is_file():
                return cand_csv
        return None
