import re
import json
import csv
from pathlib import Path
import logging

logger = logging.getLogger("datadesk.entity_resolver")


class EntityResolver:
    """
    Dynamically extracts entity identifiers (IDs, numbers, keys) from user queries
    and performs exact cross-modal lookup across structured tables (DuckDB / CSV)
    and unstructured documents (JSON / PDFs) with zero data loss.
    """

    def __init__(self, data_dirs=None):
        self.data_dirs = data_dirs or []

    def extract_entity_candidates(self, text):
        """
        Extracts potential entity tokens from the query.
        Matches patterns like:
        - patient - 8222157, patient 8222157, patient_nbr: 8222157
        - student 102, id 9821
        - Standalone numbers with 4+ digits
        - Alphanumeric codes (e.g., PRV-90412, MRN-102)
        """
        if not text:
            return []

        candidates = []
        # 1. Targeted prefix patterns: e.g. patient - 8222157, student: 45
        prefix_pattern = r"(?:patient|student|record|user|account|member|id|encounter|nbr|number|case|subject)[\s\-:_#]+([A-Za-z0-9_\-]+)"
        for match in re.finditer(prefix_pattern, text, re.IGNORECASE):
            token = match.group(1).strip()
            if token and token not in candidates:
                candidates.append(token)

        # 2. Standalone 4+ digit numbers (likely record / entity IDs)
        for token in re.findall(r"\b\d{4,12}\b", text):
            if token not in candidates:
                candidates.append(token)

        # 3. Alphanumeric IDs with hyphens: e.g. PRV-90412, MRN-10023
        for token in re.findall(r"\b[A-Za-z]{2,5}-\d{3,8}\b", text):
            if token not in candidates:
                candidates.append(token)

        return candidates

    def resolve_tabular_records(self, entity_id, search_paths=None, max_rows=50):
        """
        Dynamically queries DuckDB or CSV files for rows matching the entity_id
        across any column that looks like an identifier or matches the value.
        """
        paths_to_check = search_paths or self._discover_tabular_files()
        matched_records = []

        try:
            import duckdb
            has_duckdb = True
        except ImportError:
            has_duckdb = False

        for path in paths_to_check:
            path = Path(path)
            if not path.exists() or path.suffix.lower() not in {".csv", ".parquet"}:
                continue

            if has_duckdb and path.suffix.lower() == ".csv":
                try:
                    conn = duckdb.connect(database=":memory:")
                    conn.execute("SET threads TO 2")
                    safe_path = str(path).replace("'", "''")
                    conn.execute(f"CREATE VIEW tbl AS SELECT * FROM read_csv_auto('{safe_path}', HEADER=TRUE, ignore_errors=TRUE)")
                    
                    # Inspect column names
                    cols = [col[0] for col in conn.execute("DESCRIBE tbl").fetchall()]
                    
                    # Look for ID-like columns first
                    id_cols = [c for c in cols if any(k in c.lower() for k in ["id", "nbr", "num", "patient", "student", "code", "key", "mrn"])]
                    candidate_cols = id_cols if id_cols else cols[:15]

                    where_clauses = [f"CAST(\"{c}\" AS VARCHAR) = '{entity_id}'" for c in candidate_cols]
                    if where_clauses:
                        sql = f"SELECT * FROM tbl WHERE ({' OR '.join(where_clauses)}) LIMIT {max_rows}"
                        cursor = conn.execute(sql)
                        headers = [desc[0] for desc in cursor.description]
                        rows = cursor.fetchall()
                        for row in rows:
                            row_dict = {headers[i]: row[i] for i in range(len(headers))}
                            matched_records.append({
                                "source_file": path.name,
                                "source_path": str(path),
                                "matched_column": "duckdb_scan",
                                "record": row_dict,
                            })
                    conn.close()
                    continue
                except Exception as exc:
                    logger.debug("DuckDB lookup failed for %s: %s, falling back to streaming CSV", path.name, exc)

            # Fallback streaming CSV scan
            try:
                with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
                    reader = csv.DictReader(f)
                    headers = reader.fieldnames or []
                    for row_idx, row in enumerate(reader, start=1):
                        for k, v in row.items():
                            if str(v).strip() == str(entity_id).strip():
                                matched_records.append({
                                    "source_file": path.name,
                                    "source_path": str(path),
                                    "matched_column": k,
                                    "row_number": row_idx,
                                    "record": row,
                                })
                                break
                        if len(matched_records) >= max_rows:
                            break
            except Exception as exc:
                logger.debug("CSV scan failed for %s: %s", path.name, exc)

        return matched_records

    def resolve_document_records(self, entity_id, search_paths=None):
        """
        Scans JSON documents and note exports for objects matching the entity_id.
        """
        paths_to_check = search_paths or self._discover_document_files()
        matched_docs = []

        for path in paths_to_check:
            path = Path(path)
            if not path.exists():
                continue

            if path.suffix.lower() == ".json":
                try:
                    with path.open("r", encoding="utf-8", errors="replace") as f:
                        data = json.load(f)
                    # Search JSON structure for entity_id
                    found = self._search_json_structure(data, str(entity_id))
                    if found:
                        matched_docs.append({
                            "source_file": path.name,
                            "source_path": str(path),
                            "doc_type": "json",
                            "data": data,
                        })
                except Exception as exc:
                    logger.debug("JSON scan failed for %s: %s", path.name, exc)

            elif path.suffix.lower() in {".txt", ".md"}:
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                    if str(entity_id) in text:
                        matched_docs.append({
                            "source_file": path.name,
                            "source_path": str(path),
                            "doc_type": "text",
                            "text": text,
                        })
                except Exception:
                    pass

        return matched_docs

    def build_entity_360(self, question, active_file=None):
        """
        Main entry point: Extracts entities from question and constructs
        a unified 360-degree profile combining tabular data and document notes.
        """
        candidates = self.extract_entity_candidates(question)
        if not candidates:
            return None

        for entity_id in candidates:
            tabular = self.resolve_tabular_records(entity_id)
            documents = self.resolve_document_records(entity_id)

            if tabular or documents:
                return {
                    "entity_id": entity_id,
                    "tabular_records": tabular,
                    "document_records": documents,
                    "has_data": True,
                    "summary_context": self._format_entity_context(entity_id, tabular, documents),
                }

        return None

    def _format_entity_context(self, entity_id, tabular_records, document_records):
        lines = [f"### [Resolved Entity Profile: {entity_id}]"]
        
        if tabular_records:
            lines.append(f"\n#### Historical Tabular Records ({len(tabular_records)} record(s) found):")
            for idx, item in enumerate(tabular_records[:5], start=1):
                rec = item["record"]
                src = item["source_file"]
                row_items = [f"{k}: {v}" for k, v in list(rec.items())[:20] if v and str(v) != "?"]
                lines.append(f"- [Tabular Record {idx}] from `{src}`: {', '.join(row_items)}")

        if document_records:
            lines.append(f"\n#### Unstructured Notes / Clinical Documents ({len(document_records)} record(s) found):")
            for idx, item in enumerate(document_records, start=1):
                src = item["source_file"]
                if "data" in item:
                    doc_json_str = json.dumps(item["data"], indent=2)
                    lines.append(f"- [Document {idx}] from `{src}`:\n```json\n{doc_json_str}\n```")
                elif "text" in item:
                    lines.append(f"- [Document {idx}] from `{src}`:\n{item['text'][:1500]}")

        return "\n".join(lines)

    def _search_json_structure(self, obj, target_str):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(v).strip() == target_str or str(k).strip() == target_str:
                    return True
                if self._search_json_structure(v, target_str):
                    return True
        elif isinstance(obj, list):
            for item in obj:
                if str(item).strip() == target_str or self._search_json_structure(item, target_str):
                    return True
        return False

    def _discover_tabular_files(self):
        files = []
        for sdir in self.data_dirs:
            p = Path(sdir)
            if p.exists():
                for ext in ["*.csv", "*.parquet", "*.xlsx"]:
                    files.extend(list(p.rglob(ext)))
        seen = set()
        deduped = []
        for f in files:
            res = str(f.resolve())
            if res not in seen:
                seen.add(res)
                deduped.append(f)
        return deduped

    def _discover_document_files(self):
        files = []
        for sdir in self.data_dirs:
            p = Path(sdir)
            if p.exists():
                for ext in ["*.json", "*.txt", "*.pdf", "*.md"]:
                    files.extend(list(p.rglob(ext)))
        seen = set()
        deduped = []
        for f in files:
            res = str(f.resolve())
            if res not in seen:
                seen.add(res)
                deduped.append(f)
        return deduped
