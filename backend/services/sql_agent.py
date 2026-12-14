from pathlib import Path
from services.dataset_metadata import DatasetMetadata


class SQLAgent:
    def __init__(
        self,
        resolve_file_path,
        schema_profiler,
        query_planner,
        sql_validator,
        max_rows=200,
        enable_visualizations=True,
    ):
        self.resolve_file_path = resolve_file_path
        self.profiler = schema_profiler
        self.planner = query_planner
        self.validator = sql_validator
        self.max_rows = max_rows
        self.enable_visualizations = enable_visualizations

    def overview(self, question, active_file):
        path = self.resolve_file_path(active_file) if active_file else None
        if active_file and not path:
            return {"answer": "The selected file is no longer available. Please upload it again or select another file.",
                    "sources": [], "route": "dataset_overview", "cached": False}
        if not path or Path(path).suffix.lower() not in {".csv", ".xlsx"}:
            return None
        try:
            profile = self.profiler.profile(path)
        except (OSError, ValueError) as exc:
            return {"answer": f"I could not read the active file `{Path(path).name}`: {exc}",
                    "sources": [], "route": "dataset_overview"}
        columns = profile["columns"]
        names = {column["name"].lower() for column in columns}
        description = ""
        if {"encounter_id", "patient_nbr", "time_in_hospital"}.issubset(names):
            description = (
                "These are hospital encounter records: each row describes an encounter associated with a patient. "
                "The fields cover admission and discharge details, hospital stay, care utilization, and recorded outcomes. "
                "A patient can have multiple encounters, so the row count is not a count of unique patients.\n\n"
            )
            if "readmitted" in names:
                description += "The `readmitted` field records the readmission outcome for each encounter.\n\n"
        schema = ", ".join(f"`{column['name']}` ({column['type']})" for column in columns[:20])
        if len(columns) > 20:
            schema += f", and {len(columns) - 20} more columns"
        return {
            "question": question,
            "answer": (
                f"The active file `{Path(path).name}` contains **{profile['row_count']:,} rows** "
                f"and **{profile['column_count']} columns**.\n\n"
                f"{description}Its recorded fields are: {schema}.\n\n"
                "This overview comes directly from the file headers and sampled values. "
                "It is available while AI indexing runs; document-based explanations may need indexing to finish."
            ),
            "route": "dataset_overview",
            "sources": [self._source(Path(path), "Active file profile")],
            "cached": False,
        }

    def query(self, question, active_file):
        path = self.resolve_file_path(active_file) if active_file else None
        if not path or Path(path).suffix.lower() not in {".csv", ".xlsx"}:
            return None
        profile = self.profiler.profile(path)
        profile = {**profile, "domain_metadata": [item["text"] for item in DatasetMetadata(self.resolve_file_path).documents(active_file)]}
        plan = self.planner.plan(question, profile)
        if plan.get("clarification"):
            return self._clarification(question, path, plan)

        try:
            validated_sql = self.validator.validate(
                plan["sql"],
                [column["name"] for column in profile.get("columns", [])],
            )
            columns, rows = self._execute(path, validated_sql, profile)
        except Exception as exc:
            return {
                "question": question,
                "answer": "I could not safely execute an analytical query for this request.",
                "route": "analytics",
                "sources": [self._source(path, "Analytics query")],
                "analytics": {
                    "sql": plan.get("sql"),
                    "explanation": "The generated SQL was rejected or failed during safe execution.",
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                    "confidence": min(float(plan.get("confidence", 0.0)), 0.4),
                    "engine": "duckdb",
                    "error": str(exc),
                    "visualization": {"type": "table"},
                },
                "cached": False,
            }

        analytics = {
            "intent": plan.get("intent"),
            "sql": validated_sql,
            "explanation": self._explanation(plan, profile),
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": len(rows) >= self.max_rows and " limit " not in plan["sql"].lower(),
            "confidence": round(float(plan.get("confidence", 0.0)), 4),
            "engine": "duckdb",
            "dataset_summary": {
                "row_count": profile.get("row_count"),
                "column_count": profile.get("column_count"),
                "columns": [column["name"] for column in profile.get("columns", [])],
            },
            "visualization": self._visualization(plan, columns, rows),
        }
        return {
            "question": question,
            "answer": self._answer(path, analytics),
            "route": "analytics",
            "sources": [self._source(path, "Analytics query")],
            "analytics": analytics,
            "cached": False,
        }

    def _execute(self, path, sql, profile):
        try:
            import duckdb
        except ImportError as exc:
            raise RuntimeError("Analytics requires the duckdb package.") from exc

        conn = duckdb.connect(database=":memory:")
        try:
            conn.execute("SET threads TO 2")
            if Path(path).suffix.lower() == ".csv":
                conn.execute(
                    f"CREATE VIEW active_data AS SELECT * FROM read_csv_auto({sql_string(path)}, HEADER=TRUE)"
                )
            else:
                self._load_xlsx(conn, path, profile)
            cursor = conn.execute(sql)
            columns = [item[0] for item in cursor.description]
            rows = [
                [self._json_value(value) for value in row]
                for row in cursor.fetchall()
            ]
            return columns, rows
        finally:
            conn.close()

    def _load_xlsx(self, conn, path, profile):
        from openpyxl import load_workbook

        columns = [column["name"] for column in profile.get("columns", [])]
        definitions = ", ".join(q(column) + " VARCHAR" for column in columns)
        conn.execute(f"CREATE TABLE active_data ({definitions})")
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            worksheet = workbook.worksheets[0]
            rows = worksheet.iter_rows(values_only=True)
            next(rows, None)
            placeholders = ", ".join(["?"] * len(columns))
            insert_sql = f"INSERT INTO active_data VALUES ({placeholders})"
            for values in rows:
                row = ["" if value is None else str(value) for value in list(values)[:len(columns)]]
                row.extend([""] * (len(columns) - len(row)))
                conn.execute(insert_sql, row)
        finally:
            workbook.close()

    def _answer(self, path, analytics):
        if analytics.get("intent") == "dataset_overview":
            summary = analytics.get("dataset_summary") or {}
            visible = ", ".join(f"`{column}`" for column in (summary.get("columns") or [])[:12])
            remaining = max(0, int(summary.get("column_count") or 0) - 12)
            if remaining:
                visible = f"{visible}, and {remaining} more"
            return (
                f"The active dataset is `{Path(path).name}`, containing "
                f"**{summary.get('row_count')} rows** and **{summary.get('column_count')} columns**. "
                f"Its columns are: {visible}."
            )
        if not analytics["rows"]:
            return f"The analytical query ran against `{Path(path).name}` but returned no rows."
        if len(analytics["rows"]) == 1 and len(analytics["columns"]) == 1:
            return (
                f"The result is **{analytics['rows'][0][0]}** for `{analytics['columns'][0]}` "
                f"from `{Path(path).name}`."
            )
        return (
            f"The analytical query returned **{len(analytics['rows'])} row(s)** "
            f"from `{Path(path).name}`. See Analytics Details for SQL and results."
        )

    def _explanation(self, plan, profile):
        return (
            f"{plan.get('explanation', 'Runs a read-only analytical query.')} "
            f"Dataset: `{profile.get('filename')}` with {profile.get('row_count')} rows and "
            f"{profile.get('column_count')} columns."
        )

    def _visualization(self, plan, columns, rows):
        if not self.enable_visualizations or not rows:
            return {"type": "table"}
        configured = plan.get("visualization") or {}
        chart_type = configured.get("type")
        if chart_type in {"bar", "line", "pie"} and len(columns) >= 2:
            return {
                "type": chart_type,
                "x": configured.get("x") or columns[0],
                "y": configured.get("y") or columns[1],
                "title": configured.get("title") or "Analytics Result",
            }
        if len(columns) == 2 and len(rows) <= 20:
            return {"type": "bar", "x": columns[0], "y": columns[1], "title": "Analytics Result"}
        return {"type": "table"}

    def _clarification(self, question, path, plan):
        return {
            "question": question,
            "answer": plan["clarification"],
            "route": "analytics",
            "needs_clarification": True,
            "sources": [self._source(path, "Analytics clarification")],
            "analytics": {
                "sql": None,
                "explanation": plan["explanation"],
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "confidence": round(float(plan.get("confidence", 0.0)), 4),
                "engine": "duckdb",
                "visualization": {"type": "table"},
            },
            "cached": False,
        }

    @staticmethod
    def _source(path, operation):
        return {
            "citation": "D1",
            "filename": Path(path).name,
            "document_type": Path(path).suffix.lower().lstrip("."),
            "location": operation,
            "relevance_score": 1.0,
            "download_url": None,
        }

    @staticmethod
    def _json_value(value):
        if value is None:
            return None
        if hasattr(value, "isoformat"):
            return value.isoformat()
        return value


def q(identifier):
    return '"' + str(identifier).replace('"', '""') + '"'


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"
