class SQLValidationError(ValueError):
    pass


class SQLValidator:
    BLOCKED_KEYWORDS = {
        "insert", "update", "delete", "drop", "alter", "create", "truncate",
        "merge", "copy", "attach", "detach", "install", "load", "export",
        "pragma", "begin", "commit", "rollback", "replace", "vacuum",
    }
    BLOCKED_FUNCTIONS = {"read_csv", "read_csv_auto", "read_parquet", "read_json", "sqlite_scan"}

    def __init__(self, max_rows=200):
        self.max_rows = max_rows

    def validate(self, sql, allowed_columns):
        if not sql or not str(sql).strip():
            raise SQLValidationError("SQL is required.")
        sql = str(sql).strip().rstrip(";")
        if ";" in sql or "--" in sql or "/*" in sql or "*/" in sql:
            raise SQLValidationError("Only one SQL statement without comments is allowed.")
        lowered = sql.lower()
        for keyword in self.BLOCKED_KEYWORDS:
            if keyword in lowered.split() or f"{keyword}(" in lowered:
                raise SQLValidationError(f"`{keyword.upper()}` is not allowed.")
        try:
            import sqlglot
            from sqlglot import exp
        except ImportError as exc:
            raise RuntimeError("SQL validation requires the sqlglot package.") from exc

        expressions = sqlglot.parse(sql, read="duckdb")
        if len(expressions) != 1:
            raise SQLValidationError("Only one SQL statement is allowed.")
        expression = expressions[0]
        if not isinstance(expression, (exp.Select, exp.With)):
            raise SQLValidationError("Only SELECT queries are allowed.")
        for node in expression.walk():
            if isinstance(node, exp.Table) and node.name != "active_data":
                raise SQLValidationError("Queries may only read from the active_data table.")
            if isinstance(node, exp.Anonymous) and node.name.lower() in self.BLOCKED_FUNCTIONS:
                raise SQLValidationError(f"Function `{node.name}` is not allowed.")
        allowed = set(allowed_columns)
        for column in expression.find_all(exp.Column):
            if column.name not in allowed and column.name != "*":
                raise SQLValidationError(f"Unknown column `{column.name}`.")
        if expression.find(exp.Limit):
            return sql
        if self._is_scalar_aggregate(expression):
            return sql
        return f"{sql} LIMIT {self.max_rows}"

    @staticmethod
    def _is_scalar_aggregate(expression):
        try:
            from sqlglot import exp
        except ImportError:
            return False
        has_aggregate = any(isinstance(node, exp.AggFunc) for node in expression.walk())
        has_group = expression.find(exp.Group) is not None
        return has_aggregate and not has_group
