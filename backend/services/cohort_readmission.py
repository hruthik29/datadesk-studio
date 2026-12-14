"""Observed cohort readmission statistics; these are not individual forecasts."""
from pathlib import Path
import re

from services.sql_validator import SQLValidator


def analyze_cohort(profile, selection_sql, question=""):
    import duckdb
    import sqlglot
    from sqlglot import exp

    columns = profile.get("columns", [])
    target = next((name for name in columns if name.lower() == "readmitted"), None)
    if not target:
        raise ValueError("The active dataset has no verified readmitted column.")
    SQLValidator().validate(selection_sql, columns)
    selection = sqlglot.parse_one(selection_sql, read="duckdb")
    if (not isinstance(selection, exp.Select) or selection.find(exp.Join)
            or any(selection.args.get(key) for key in ("limit", "offset", "group", "having", "qualify", "with", "with_", "distinct"))
            or any(isinstance(node, (exp.AggFunc, exp.Subquery, exp.Union)) for node in selection.walk())):
        raise ValueError("Cohort selection must be a single ungrouped SELECT with optional WHERE filters and no row limit.")
    tables = list(selection.find_all(exp.Table))
    if len(tables) != 1 or tables[0].name != "active_data":
        raise ValueError("Cohort selection must read only active_data.")
    predicate = selection.args.get("where")
    where_sql = predicate.sql(dialect="duckdb") if predicate else ""
    quote = lambda name: '"' + name.replace('"', '""') + '"'
    value = f"UPPER(TRIM(CAST({quote(target)} AS VARCHAR)))"
    thirty_day = bool(re.search(r"(?:\b30[ -]?days?\b|<\s*30)", question.lower()))
    recognized = "('<30', '>30', 'NO')" if thirty_day else "('<30', '>30', 'NO', 'YES', 'Y', 'N', '1', '0', 'TRUE', 'FALSE')"
    positive = "('<30')" if thirty_day else "('<30', '>30', 'YES', 'Y', '1', 'TRUE')"
    metrics = (f"COUNT(*) AS total, COUNT(*) FILTER (WHERE {value} IN {recognized}) AS known, "
               f"COUNT(*) FILTER (WHERE {value} IN {positive}) AS readmitted")
    query = (f"WITH cohort AS (SELECT * FROM active_data {where_sql}), "
             f"cohort_metrics AS (SELECT {metrics} FROM cohort), "
             f"baseline AS (SELECT {metrics} FROM active_data) "
             "SELECT c.total, c.known, c.readmitted, b.total, b.known, b.readmitted "
             "FROM cohort_metrics c CROSS JOIN baseline b")
    path = Path(profile.get("path", ""))
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise ValueError("A readable active CSV is required for cohort analysis.")
    connection = duckdb.connect(":memory:")
    try:
        connection.execute("SET threads TO 2")
        escaped = str(path).replace("'", "''")
        connection.execute(f"CREATE VIEW active_data AS SELECT * FROM read_csv_auto('{escaped}', HEADER=TRUE)")
        total, known, events, baseline_total, baseline_known, baseline_events = connection.execute(query).fetchone()
    finally:
        connection.close()
    rate = events / known if known else None
    baseline_rate = baseline_events / baseline_known if baseline_known else None
    tier = ("Unavailable" if rate is None or baseline_rate is None else
            "Higher observed rate" if rate > baseline_rate else
            "Lower observed rate" if rate < baseline_rate else "Same observed rate")
    metric = "30-day readmission" if thirty_day else "any recorded readmission"
    if not total:
        summary = "No encounters match the requested cohort filters. No rate or tier can be calculated."
    elif not known:
        summary = f"The cohort contains {total:,} encounters, but none has a recognized outcome for {metric}. No rate or tier can be calculated."
    else:
        summary = (f"Observed {metric} rate: **{events:,}/{known:,} ({rate:.1%})** among "
                   f"**{total:,} matching encounters**. {total - known:,} unknown outcomes were excluded from the denominator. "
                   f"The active-file baseline is {baseline_events:,}/{baseline_known:,} ({baseline_rate:.1%}). "
                   f"Comparison tier: **{tier}**. These are historical encounter rates, not a validated prediction for an individual patient.")
    return {"analysis_type": "observed_cohort", "prediction": "Observed cohort readmission analysis",
            "clinical_synthesis": summary, "risk_tier": tier, "observed_rate": rate,
            "cohort_size": total, "known_outcomes": known, "readmitted_count": events,
            "unknown_outcomes": total - known, "baseline_rate": baseline_rate,
            "baseline_size": baseline_total, "metric": metric, "sql": query,
            "cohort_selection": selection_sql, "sources": [{"filename": path.name}]}
