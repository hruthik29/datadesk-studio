import os
import pytest
from services.database_playground import (
    infer_column_types,
    init_warehouse_engine,
    populate_warehouse_engine,
    get_duckdb_connection,
)


def test_infer_column_types_default(tmp_path):
    fpath = tmp_path / "test_data.csv"
    fpath.write_text("patient_id,encounter_id,diagnosis,cost\n1,101,Diabetes,150.50\n2,102,Hypertension,200.00\n", encoding="utf-8")

    headers, types, pk_headers = infer_column_types(fpath)
    assert headers == ["patient_id", "encounter_id", "diagnosis", "cost"]
    assert pk_headers == ["patient_id"]
    assert types["patient_id"] == "INT"
    assert types["cost"] == "DECIMAL(10,2)"


def test_infer_column_types_composite_list(tmp_path):
    fpath = tmp_path / "star_fact_table.csv"
    fpath.write_text("patient_id,encounter_id,service_id,amount\n10,20,30,500\n", encoding="utf-8")

    headers, types, pk_headers = infer_column_types(fpath, primary_key=["patient_id", "encounter_id"])
    assert pk_headers == ["patient_id", "encounter_id"]
    assert types["patient_id"] == "INT"
    assert types["encounter_id"] == "INT"


def test_infer_column_types_composite_comma_str(tmp_path):
    fpath = tmp_path / "star_fact_table.csv"
    fpath.write_text("patient_id,date_key,provider_id,amount\n10,20260924,30,500\n", encoding="utf-8")

    headers, types, pk_headers = infer_column_types(fpath, primary_key="patient_id, date_key, provider_id")
    assert pk_headers == ["patient_id", "date_key", "provider_id"]


def test_duckdb_composite_primary_key_table_creation(tmp_path, monkeypatch):
    duckdb_file = tmp_path / "test_dw.duckdb"
    monkeypatch.setenv("DUCKDB_PATH", str(duckdb_file))

    csv_path = tmp_path / "fact_admissions.csv"
    csv_path.write_text(
        "patient_id,encounter_id,department,total_cost\n"
        "101,1,Cardiology,1200.50\n"
        "101,2,Cardiology,850.00\n"
        "102,1,Neurology,2100.00\n",
        encoding="utf-8",
    )

    msg = init_warehouse_engine("fact_admissions", csv_path, primary_key=["patient_id", "encounter_id"])
    assert "fact_admissions" in msg
    assert "PRIMARY KEY (patient_id, encounter_id)" in msg
    assert "Designated Composite Primary Key" in msg

    # Populate and verify DuckDB contents
    pop_msg = populate_warehouse_engine("fact_admissions", csv_path, primary_key=["patient_id", "encounter_id"])
    assert "Imported **3 rows**" in pop_msg
    assert "patient_id" in pop_msg

    # Query directly from DuckDB to ensure schema and data integrity
    conn = get_duckdb_connection()
    count = conn.execute("SELECT COUNT(*) FROM fact_admissions").fetchone()[0]
    assert count == 3
    conn.close()
