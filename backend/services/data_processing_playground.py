"""
Data Processing Playground Service
Connects directly to the preprocessor pipeline in util/preprocessing.py
Generalized implementation with no domain-specific hard-coded column logic.
"""

import csv
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import issparse

from util.preprocessing import (
    build_preprocessor,
    get_column_groups_by_type,
)

MISSING_VALUES = {"", "na", "n/a", "null", "none", "?", "nan", "<na>"}


def is_missing(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return True
    val_str = str(value).strip().lower()
    return val_str in MISSING_VALUES


def count_missing_cells(rows):
    return sum(1 for row in rows for val in row if is_missing(val))


def parse_number(value):
    if value is None or is_missing(value):
        return None
    try:
        cleaned = str(value).replace("$", "").replace("%", "").replace(",", "").strip()
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def safe_filename(value):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned or "cleaned_dataset.csv"


def normalize_row(row, expected_length):
    normalized = list(row[:expected_length])
    normalized.extend([""] * max(0, expected_length - len(normalized)))
    return normalized


def load_dataset_for_lab(path):
    """
    Load a dataset (CSV, TSV, or tabular text) into a structured dictionary
    containing headers, rows, and workflow tracking metadata.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Read as DataFrame for robust type parsing
    try:
        df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip", dtype=str)
    except Exception:
        df = pd.read_csv(path, encoding="latin1", on_bad_lines="skip", dtype=str)

    headers = [str(c).strip() for c in df.columns.tolist()]
    rows = [[str(val) if pd.notna(val) else "" for val in row] for row in df.values.tolist()]

    return {
        "source_path": path,
        "headers": headers,
        "rows": rows,
        "current_rows": [list(r) for r in rows],
        "df": df,
        "imputation_notes": [],
        "corrections": [],
        "schema_notes": [],
        "workflow_steps": [],
    }


def explore_dataset_metadata(dataset):
    """Extract general dataset-level dimensions and missingness count."""
    rows = dataset["current_rows"]
    headers = dataset["headers"]
    return {
        "row_count": len(rows),
        "column_count": len(headers),
        "columns": headers,
        "missing_cell_count": count_missing_cells(rows),
    }


def profile_columns(dataset):
    """
    Dynamically profile columns for missing counts, data types, and unique values
    without domain-specific hardcoded assumptions.
    """
    headers = dataset["headers"]
    rows = dataset["current_rows"]
    total_rows = len(rows)
    profiles = {}

    for index, header in enumerate(headers):
        values = [row[index] for row in rows if index < len(row)]
        present = [v for v in values if not is_missing(v)]
        numeric_values = []
        for v in present:
            parsed = parse_number(v)
            if parsed is not None:
                numeric_values.append(parsed)

        is_numeric = len(numeric_values) == len(present) if present else False
        missing_count = len(values) - len(present)

        profiles[header] = {
            "missing_count": missing_count,
            "present_values": present,
            "is_numeric": is_numeric,
            "numeric_values": numeric_values,
            "unique_count": len(set(present)),
            "total_count": total_rows,
        }

    dataset["column_profiles"] = profiles
    return profiles


def detect_missing_values(dataset):
    """Return dictionary of column headers and their missing cell counts."""
    profiles = dataset.get("column_profiles") or profile_columns(dataset)
    return {
        header: profile["missing_count"]
        for header, profile in profiles.items()
        if profile["missing_count"] > 0
    }


def clean_missing_values(dataset, missing_threshold=0.80):
    """
    Generalized missing value handling:
    - Drops columns with missing rate >= missing_threshold (default 80%) to avoid fabricating data
    - Numeric features (< threshold): imputed with column mean
    - Categorical/Text features (< threshold): imputed with column mode (or 'Unknown')
    """
    headers = list(dataset["headers"])
    rows = dataset["current_rows"]
    total_rows = len(rows) if rows else 1
    profiles = dataset.get("column_profiles") or profile_columns(dataset)
    notes = dataset.get("imputation_notes", [])

    cols_to_drop = []
    cols_to_keep = []
    impute_values = {}

    for header in headers:
        profile = profiles.get(header)
        if not profile:
            cols_to_keep.append(header)
            continue
        missing_count = profile["missing_count"]
        missing_ratio = missing_count / max(1, total_rows)

        if missing_ratio >= missing_threshold and missing_count > 0:
            cols_to_drop.append(header)
            notes.append(
                f"Column '{header}': dropped column due to high missing rate "
                f"({missing_count}/{total_rows} or {missing_ratio * 100:.1f}% missing, threshold: {missing_threshold * 100:.0f}%)"
            )
        else:
            cols_to_keep.append(header)
            if missing_count > 0:
                present = profile["present_values"]
                if not present:
                    impute_values[header] = "Unknown"
                elif profile["is_numeric"]:
                    mean_val = sum(profile["numeric_values"]) / len(profile["numeric_values"])
                    impute_values[header] = f"{mean_val:.2f}"
                else:
                    # Mode
                    vals, counts = np.unique(present, return_counts=True)
                    mode_val = vals[np.argmax(counts)]
                    impute_values[header] = str(mode_val)

                notes.append(
                    f"Column '{header}': imputed {missing_count} missing value(s) with '{impute_values[header]}'"
                )

    keep_indices = [headers.index(h) for h in cols_to_keep]
    cleaned_rows = []
    for row in rows:
        cleaned_row = []
        for idx in keep_indices:
            header = headers[idx]
            value = row[idx] if idx < len(row) else ""
            cleaned_row.append(impute_values.get(header, "") if is_missing(value) else value)
        cleaned_rows.append(cleaned_row)

    dataset["headers"] = cols_to_keep
    dataset["current_rows"] = cleaned_rows
    dataset["imputation_notes"] = notes
    if "clean_missing_values" not in dataset.get("workflow_steps", []):
        dataset.setdefault("workflow_steps", []).append("clean_missing_values")

    # Refresh column profiles for the updated schema
    profile_columns(dataset)
    return dataset


def standardize_text_values(dataset):
    """
    Generalized text standardization across all text/categorical columns:
    - Trims leading and trailing whitespace
    - Standardizes common abbreviations and multi-word casings
    - Collapses internal duplicate spaces
    """
    headers = dataset["headers"]
    rows = dataset["current_rows"]
    corrections = dataset.get("corrections", [])

    profiles = dataset.get("column_profiles") or profile_columns(dataset)
    text_indices = [idx for idx, h in enumerate(headers) if not profiles.get(h, {}).get("is_numeric", False)]

    standardized_rows = []
    for row_num, row in enumerate(rows, start=1):
        new_row = list(row)
        for idx in text_indices:
            if idx < len(new_row):
                orig = str(new_row[idx] or "")
                if is_missing(orig):
                    continue
                cleaned = " ".join(orig.strip().split())
                
                # Standardize common gender/sex columns if present
                h_lower = headers[idx].lower()
                if any(term in h_lower for term in ["gender", "sex"]):
                    if cleaned.lower() in {"m", "male"}:
                        cleaned = "Male"
                    elif cleaned.lower() in {"f", "female"}:
                        cleaned = "Female"
                # Standardize email columns if present
                elif any(term in h_lower for term in ["email", "mail"]):
                    cleaned = cleaned.lower()
                # General category normalization (Title Case for all-lower or all-upper category words)
                elif len(cleaned) > 1 and not cleaned.isdigit() and (cleaned.islower() or cleaned.isupper()):
                    cleaned = " ".join(word.capitalize() for word in cleaned.split() if word)

                if cleaned != orig:
                    new_row[idx] = cleaned
                    if len(corrections) < 50:
                        corrections.append(f"Row {row_num}: standardized '{headers[idx]}' from '{orig}' to '{cleaned}'")
        standardized_rows.append(new_row)

    dataset["current_rows"] = standardized_rows
    dataset["corrections"] = corrections
    if "standardize_text_values" not in dataset.get("workflow_steps", []):
        dataset.setdefault("workflow_steps", []).append("standardize_text_values")
    return dataset


def apply_preprocessor_pipeline(dataset, scale_numeric=True, min_frequency=5):
    """
    Connects directly to build_preprocessor() in util/preprocessing.py.
    Constructs a dynamic ColumnTransformer pipeline with imputers, scalers,
    and one-hot encoders without hardcoded column lists.
    """
    headers = dataset["headers"]
    rows = dataset["current_rows"]
    if not rows:
        return dataset

    df = pd.DataFrame(rows, columns=headers)

    # Convert numeric columns where possible
    for col in df.columns:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        non_null_count = df[col].replace(list(MISSING_VALUES), np.nan).dropna().count()
        if non_null_count > 0 and (numeric_series.notnull().sum() / max(1, non_null_count)) >= 0.75:
            df[col] = numeric_series

    # Identify numeric and categorical columns
    numeric_cols, categorical_cols = get_column_groups_by_type(df)

    # Automatically identify count vs continuous numeric features
    count_features = []
    continuous_features = []
    for col in numeric_cols:
        non_null = df[col].dropna()
        if len(non_null) > 0 and (non_null >= 0).all() and (non_null % 1 == 0).all() and non_null.nunique() < 50:
            count_features.append(col)
        else:
            continuous_features.append(col)

    # Build scikit-learn ColumnTransformer preprocessor from util/preprocessing
    min_freq = min_frequency if len(df) >= 50 else 1
    preprocessor = build_preprocessor(
        X_train=df,
        not_measured_columns=[],
        missingness_indicator_columns=[],
        count_features=count_features,
        continuous_features=continuous_features,
        categorical_id_features=[],
        missing_label="__MISSING__",
        min_frequency=min_freq,
        scale_numeric=scale_numeric,
    )

    try:
        # Fit and transform
        transformed = preprocessor.fit_transform(df)
        if issparse(transformed):
            transformed_arr = transformed.toarray()
        else:
            transformed_arr = np.asarray(transformed)

        # Extract transformed column names
        try:
            out_feature_names = list(preprocessor.get_feature_names_out())
            # Clean transformer prefix for cleaner representation
            clean_feature_names = [
                re.sub(r"^(numeric__|categorical__|count__|continuous__|not_measured__|remainder__)", "", name)
                for name in out_feature_names
            ]
        except Exception:
            clean_feature_names = [f"feature_{i}" for i in range(transformed_arr.shape[1])]

        transformed_rows = [
            [f"{val:.4f}" if isinstance(val, (float, np.floating)) else str(val) for val in row]
            for row in transformed_arr
        ]

        dataset["preprocessed_df"] = pd.DataFrame(transformed_arr, columns=clean_feature_names)
        dataset["preprocessed_headers"] = clean_feature_names
        dataset["preprocessed_rows"] = transformed_rows
        dataset["preprocessor"] = preprocessor

        schema_notes = dataset.get("schema_notes", [])
        schema_notes.append(
            f"Fitted ColumnTransformer: {len(numeric_cols)} numeric feature(s) scaled, "
            f"{len(categorical_cols)} categorical feature(s) encoded into {transformed_arr.shape[1]} model dimensions."
        )
        dataset["schema_notes"] = schema_notes
    except Exception as exc:
        dataset.setdefault("schema_notes", []).append(f"Preprocessor pipeline note: {str(exc)}")

    if "apply_preprocessor_pipeline" not in dataset.get("workflow_steps", []):
        dataset.setdefault("workflow_steps", []).append("apply_preprocessor_pipeline")

    return dataset


def transform_schema_for_modeling(dataset):
    """
    Transforms schema for modeling by adding category index mapping dynamically
    for all candidate categorical columns without hardcoded slice limits.
    """
    headers = list(dataset["headers"])
    rows = [list(r) for r in dataset["current_rows"]]
    notes = dataset.get("schema_notes", [])

    profiles = dataset.get("column_profiles") or profile_columns(dataset)
    cat_headers = [h for h, p in profiles.items() if not p["is_numeric"] and p["unique_count"] > 1]

    for cat_col in cat_headers:
        idx = headers.index(cat_col)
        unique_vals = sorted({row[idx].strip() for row in rows if row[idx].strip() and not is_missing(row[idx])})
        # Apply category indexing to all discrete categories with reasonable cardinality
        if 1 < len(unique_vals) <= 100:
            mapping = {val: i for i, val in enumerate(unique_vals)}
            new_col_name = f"{cat_col}_index"
            headers.append(new_col_name)
            for row in rows:
                val = row[idx].strip()
                row.append(str(mapping.get(val, "")))
            notes.append(f"Added category index '{new_col_name}' ({len(mapping)} distinct classes)")

    dataset["headers"] = headers
    dataset["current_rows"] = rows
    dataset["schema_notes"] = notes
    if "transform_schema_for_modeling" not in dataset.get("workflow_steps", []):
        dataset.setdefault("workflow_steps", []).append("transform_schema_for_modeling")
    return dataset


def export_cleaned_dataset(dataset, output_dir):
    """Save cleaned/preprocessed dataset to CSV."""
    source_path = Path(dataset["source_path"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = safe_filename(f"{source_path.stem}_reckoned.csv")
    path = output_dir / filename

    headers = dataset["headers"]
    rows = dataset["current_rows"]

    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(headers)
        writer.writerows(rows)

    dataset["path"] = path
    dataset["filename"] = filename
    if "export_cleaned_dataset" not in dataset.get("workflow_steps", []):
        dataset.setdefault("workflow_steps", []).append("export_cleaned_dataset")
    return dataset


def run_full_wrangling_pipeline(path, output_dir):
    """
    Executes the complete generalized data wrangling and preprocessing pipeline.
    Loads dataset, cleans missing values, standardizes text formatting,
    applies build_preprocessor() pipeline, and exports the clean dataset.
    """
    dataset = load_dataset_for_lab(path)
    dataset["missing_before"] = count_missing_cells(dataset["current_rows"])

    # 1. Profile and clean missing values
    profile_columns(dataset)
    clean_missing_values(dataset)

    # 2. Standardize text values
    standardize_text_values(dataset)

    # 3. Apply schema preprocessing pipeline via build_preprocessor()
    apply_preprocessor_pipeline(dataset)

    # 4. Add modeling category indices
    transform_schema_for_modeling(dataset)

    dataset["missing_after"] = count_missing_cells(dataset["current_rows"])

    # 5. Export cleaned dataset
    export_cleaned_dataset(dataset, output_dir)

    return {
        "headers": dataset["headers"],
        "rows": dataset["current_rows"],
        "path": dataset["path"],
        "filename": dataset["filename"],
        "imputation_notes": dataset["imputation_notes"],
        "corrections": dataset["corrections"],
        "schema_notes": dataset["schema_notes"],
        "missing_before": dataset["missing_before"],
        "missing_after": dataset["missing_after"],
        "workflow_steps": dataset["workflow_steps"],
    }
