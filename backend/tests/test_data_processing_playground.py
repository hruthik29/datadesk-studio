import pytest
import pandas as pd
from services.data_processing_playground import (
    clean_missing_values,
    load_dataset_for_lab,
    standardize_text_values,
    apply_preprocessor_pipeline,
    transform_schema_for_modeling,
    run_full_wrangling_pipeline,
)


def test_student_workbench_methods_are_individually_editable(tmp_path):
    path = tmp_path / "students.csv"
    path.write_text(
        "name,gender,gpa,major,email\n"
        "Alice,f,3.5,computer science,ALICE@EXAMPLE.COM\n"
        "Bob,M,,mathematics,bob@example.com\n",
        encoding="utf-8",
    )

    dataset = load_dataset_for_lab(path)
    clean_missing_values(dataset)
    standardize_text_values(dataset)

    assert dataset["current_rows"][0][1] == "Female"
    assert dataset["current_rows"][1][1] == "Male"
    assert dataset["current_rows"][1][2] == "3.50"
    assert dataset["current_rows"][0][4] == "alice@example.com"


def test_student_workbench_full_pipeline_exports_cleaned_file(tmp_path):
    path = tmp_path / "students.csv"
    path.write_text("name,gender,gpa,major\nAlice,f,,computer science\n", encoding="utf-8")

    result = run_full_wrangling_pipeline(path, tmp_path)

    assert result["path"].exists()
    assert result["missing_after"] == 0
    assert "clean_missing_values" in result["workflow_steps"]
    assert "standardize_text_values" in result["workflow_steps"]
    assert "apply_preprocessor_pipeline" in result["workflow_steps"]


def test_preprocessor_pipeline_integration(tmp_path):
    path = tmp_path / "dataset_sample.csv"
    path.write_text(
        "age,income,department,tenure,performance_rating\n"
        "25,50000,Engineering,2,High\n"
        "38,85000,Marketing,5,High\n"
        "?,72000,Engineering,4,Medium\n"
        "45,?,Sales,8,Low\n",
        encoding="utf-8",
    )

    dataset = load_dataset_for_lab(path)
    clean_missing_values(dataset)
    standardize_text_values(dataset)
    apply_preprocessor_pipeline(dataset)

    assert "preprocessor" in dataset
    assert dataset["preprocessor"] is not None
    assert "preprocessed_headers" in dataset
    assert len(dataset["preprocessed_headers"]) > 0
    assert "preprocessed_rows" in dataset
    assert len(dataset["preprocessed_rows"]) == 4


def test_generalized_wrangling_no_hardcoding(tmp_path):
    path = tmp_path / "general_data.csv"
    path.write_text(
        "customer_id,city,spend,category,target\n"
        "101,new york,120.50,Retail,1\n"
        "102,boston,,Food,0\n"
        "103,NEW YORK,89.00,Retail,1\n",
        encoding="utf-8",
    )

    result = run_full_wrangling_pipeline(path, tmp_path)

    assert result["path"].exists()
    assert result["missing_after"] == 0
    assert len(result["rows"]) == 3
    # City should be standardized to Title Case
    headers = result["headers"]
    city_idx = headers.index("city")
    assert result["rows"][0][city_idx] == "New York"
    assert result["rows"][2][city_idx] == "New York"


def test_clean_missing_values_drops_high_missing_column(tmp_path):
    path = tmp_path / "diabetes_sample.csv"
    # Column 'weight' is 90% missing (9 out of 10 rows are '?')
    path.write_text(
        "patient_id,age,weight,readmitted\n"
        "1,70,?,0\n"
        "2,50,?,0\n"
        "3,60,?,1\n"
        "4,80,[75-100),0\n"
        "5,65,?,0\n"
        "6,72,?,0\n"
        "7,55,?,1\n"
        "8,48,?,0\n"
        "9,82,?,0\n"
        "10,61,?,1\n",
        encoding="utf-8",
    )

    dataset = load_dataset_for_lab(path)
    clean_missing_values(dataset, missing_threshold=0.80)

    # All 10 patient rows must be preserved
    assert len(dataset["current_rows"]) == 10
    # 'weight' column must be dropped
    assert "weight" not in dataset["headers"]
    assert dataset["headers"] == ["patient_id", "age", "readmitted"]
    # Check imputation notes
    assert any("dropped column due to high missing rate" in note for note in dataset["imputation_notes"])

