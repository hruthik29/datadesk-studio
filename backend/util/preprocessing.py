
"""Preprocessing utilities for the hospital readmission project."""
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import MissingIndicator
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

def groupShuffleSplit4modeling(
    df: pd.DataFrame,
    GROUP_COLUMN,
    DROP_COLUMNS,
    TARGET
):

    # -----------------------------
    # 1. Separate X, y, groups
    # -----------------------------
    X, y, groups = split_xy_groups(
        df,
        TARGET,
        GROUP_COLUMN,
        DROP_COLUMNS
    )

    # -----------------------------
    # 2. Train / temporary split
    # -----------------------------
    gss1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_idx, temp_idx = next(
        gss1.split(
            X,
            y,
            groups=groups
        )
    )

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]
    groups_train = groups.iloc[train_idx]

    X_temp = X.iloc[temp_idx]
    y_temp = y.iloc[temp_idx]
    groups_temp = groups.iloc[temp_idx]

    # -----------------------------
    # 3. Validation / test split
    # -----------------------------
    gss2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    valid_idx, test_idx = next(
        gss2.split(
            X_temp,
            y_temp,
            groups=groups_temp
        )
    )

    X_valid = X_temp.iloc[valid_idx]
    y_valid = y_temp.iloc[valid_idx]

    X_test = X_temp.iloc[test_idx]
    y_test = y_temp.iloc[test_idx]

    return (
        X_train,
        y_train,
        groups_train,
        X_valid,
        y_valid,
        X_test,
        y_test
    )


def write_split_data(
    df: pd.DataFrame,
    GROUP_COLUMN,
    DROP_COLUMNS,
    TARGET,
    output_dir="data/splits"
):

    os.makedirs(output_dir, exist_ok=True)

    (
        X_train_4cv,
        y_train_4cv,
        groups_train,
        X_valid,
        y_valid,
        X_test,
        y_test
    ) = groupShuffleSplit4modeling(
        df,
        GROUP_COLUMN,
        DROP_COLUMNS,
        TARGET
    )

    # ==========================================================
    # 1. Save fixed train / validation / test split
    # ==========================================================

    train_df = X_train_4cv.copy()
    train_df[TARGET] = y_train_4cv

    valid_df = X_valid.copy()
    valid_df[TARGET] = y_valid

    test_df = X_test.copy()
    test_df[TARGET] = y_test

    train_df.to_csv(
        f"{output_dir}/train_4cv.csv",
        index=False
    )

    valid_df.to_csv(
        f"{output_dir}/valid.csv",
        index=False
    )

    test_df.to_csv(
        f"{output_dir}/test.csv",
        index=False
    )

    # ==========================================================
    # 2. Create and save 5 CV folds
    # ==========================================================

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for fold, (train_idx, valid_idx) in enumerate(
        cv.split(
            X_train_4cv,
            y_train_4cv,
            groups_train
        ),
        start=1
    ):

        # IMPORTANT:
        # Always index the ORIGINAL X_train_4cv
        X_train = X_train_4cv.iloc[train_idx].copy()
        y_train = y_train_4cv.iloc[train_idx]

        X_val = X_train_4cv.iloc[valid_idx].copy()
        y_val = y_train_4cv.iloc[valid_idx]

        # Add target
        X_train[TARGET] = y_train
        X_val[TARGET] = y_val

        # Save
        X_train.to_csv(
            f"{output_dir}/cv_train{fold}.csv",
            index=False
        )

        X_val.to_csv(
            f"{output_dir}/cv_val{fold}.csv",
            index=False
        )

        print(
            f"Fold {fold}: "
            f"train={len(X_train)}, "
            f"valid={len(X_val)}"
        )

    print("\nSaved:")
    print(f"  {output_dir}/train_4cv.csv")
    print(f"  {output_dir}/valid.csv")
    print(f"  {output_dir}/test.csv")
    print(f"  {output_dir}/cv_train1.csv ... cv_train5.csv")
    print(f"  {output_dir}/cv_val1.csv ... cv_val5.csv")


def read_split_data(
    input_dir="data/splits",
    TARGET="readmitted"
):
    """
    Read the saved train/validation/test split
    and the 5-fold CV datasets.

    Returns
    -------
    X_train_4cv : pd.DataFrame
    y_train_4cv : pd.Series

    X_valid : pd.DataFrame
    y_valid : pd.Series

    X_test : pd.DataFrame
    y_test : pd.Series

    cv_data : dict
        {
            1: {
                "X_train": ...,
                "y_train": ...,
                "X_val": ...,
                "y_val": ...
            },
            ...
            5: {...}
        }
    """

    # ==========================================================
    # 1. Read the fixed train / validation / test datasets
    # ==========================================================

    train_df = pd.read_csv(
        os.path.join(input_dir, "train_4cv.csv")
    )

    valid_df = pd.read_csv(
        os.path.join(input_dir, "valid.csv")
    )

    test_df = pd.read_csv(
        os.path.join(input_dir, "test.csv")
    )

    # Separate X and y
    X_train_4cv = train_df.drop(columns=[TARGET])
    y_train_4cv = train_df[TARGET]

    X_valid = valid_df.drop(columns=[TARGET])
    y_valid = valid_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    # ==========================================================
    # 2. Read the 5 CV folds
    # ==========================================================

    cv_data = {}

    for fold in range(1, 6):

        train_path = os.path.join(
            input_dir,
            f"cv_train{fold}.csv"
        )

        val_path = os.path.join(
            input_dir,
            f"cv_val{fold}.csv"
        )

        train_fold = pd.read_csv(train_path)
        val_fold = pd.read_csv(val_path)

        X_train = train_fold.drop(columns=[TARGET])
        y_train = train_fold[TARGET]

        X_val = val_fold.drop(columns=[TARGET])
        y_val = val_fold[TARGET]

        cv_data[fold] = {
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val,
            "y_val": y_val
        }

    return (
        X_train_4cv,
        y_train_4cv,
        X_valid,
        y_valid,
        X_test,
        y_test,
        cv_data
    )

def clean_raw_data(df_input: pd.DataFrame, target_col="target") -> pd.DataFrame:
    """Replace common placeholders with true missing values and standardize strings."""

    df = df_input.copy()

    # Replace common missing-value placeholders
    df = df.replace("?", np.nan)

    # Replace empty or whitespace-only cells
    df = df.replace(r"^\s*$", np.nan, regex=True)

    # Clean text columns WITHOUT converting to pandas StringDtype
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].map(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    # Convert any remaining pandas missing values to np.nan
    df = df.astype(object).where(df.notna(), np.nan)
    df = df.dropna(subset=[target_col])

    return df

def validate_bool_target(df: pd.DataFrame, target_col="target") -> None:
    if target_col not in df.columns:
        raise ValueError(f"Expected a {target_col} column.")
    if not set(pd.Series(df[target_col]).dropna().unique()).issubset({0, 1}):
        raise ValueError(f"{target_col} should be binary 0/1.")

def split_xy_groups(df: pd.DataFrame, target_col="target", grouping_col="patient_nbr", ID_COLS=["encounter_id", "patient_nbr"], TARGET_COLS=["readmitted", "target"]):
    """Return X, y, and patient groups without leaking identifiers into X."""
    validate_bool_target(df)
    y = df[target_col].astype(int)
    groups = df[grouping_col].copy() if grouping_col in df.columns else None
    drop_cols = [c for c in ID_COLS + TARGET_COLS if c in df.columns]
    X = df.drop(columns=drop_cols)
    return X, y, groups

def get_column_groups_by_type(X: pd.DataFrame):
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    return numeric, categorical

def update_missing_categories(X: pd.DataFrame) -> pd.DataFrame:
    """Row-independent cleanup; learned category handling is done by model pipelines."""
    X = X.copy()
    for c in X.select_dtypes(include=["object", "string", "category"]).columns:
        X[c] = X[c].astype("string").fillna("__MISSING__")
    return X

def update_missing_categories(X: pd.DataFrame, new_label="__MISSING__") -> pd.DataFrame:
    """Row-independent cleanup; learned category handling is done by model pipelines."""
    X = X.copy()
    for c in X.select_dtypes(include=["object", "string", "category"]).columns:
        X[c] = X[c].astype("string").fillna("new_label")
    return X

def rare_category_map_fit(
    X: pd.DataFrame,
    columns,
    SPECIAL_CATEGORIES = {
        "__MISSING__",
        "__NOT_MEASURED__"
    },
    min_count=50
):
    """Fit rare-category mappings using TRAINING data only."""
    mapping = {}
    for c in columns:
        vc = (
            X[c]
            .astype("string")
            .fillna("__MISSING__")
            .value_counts()
        )

        # Keep all sufficiently frequent categories.
        # Special categories are always preserved.
        frequent_categories = set(
            vc[vc >= min_count].index
        )

        frequent_categories.update(SPECIAL_CATEGORIES)
        mapping[c] = frequent_categories

    return mapping


def rare_category_map_transform(
    X_input: pd.DataFrame,
    mapping,
    SPECIAL_CATEGORIES = {
        "__MISSING__",
        "__NOT_MEASURED__"
    }
):
    """
    Transform categorical attributes by preserving special categories,
    keeping frequent categories, and mapping infrequent categories to
    __RARE__.
    """

    X = X_input.copy()

    for c, frequent_categories in mapping.items():

        # Convert missing values to __MISSING__
        X[c] = (
            X[c]
            .astype("string")
            .fillna("__MISSING__")
        )

        # Convert only ordinary infrequent categories to __RARE__
        is_rare = (
            ~X[c].isin(frequent_categories)
            & ~X[c].isin(SPECIAL_CATEGORIES)
        )

        X.loc[is_rare, c] = "__RARE__"

    return X

def drop_columns(X: pd.DataFrame, columns):
    X = df.drop(columns=drop_cols)
    return X

def add_missingness_indicators(X: pd.DataFrame, columns):
    """Add missingness indicators for those given numerical columns"""
    X = X.copy()

    for c in columns:
        X[f"{c}_was_missing"] = X[c].isna().astype(int)

    return X

def count_frequency_of_missing_value(X: pd.DataFrame, columns):
    results = []

    for c in columns:
        print(c)
        is_missing = X[c].isna() | X[c].astype("string").eq("?")

        missing_count = is_missing.sum()
        missing_percent = missing_count / len(X) * 100

        if missing_count > 0:
            results.append({
                "column": c,
                "missing_count": missing_count,
                "missing_percent": missing_percent
            })

    return pd.DataFrame(results)


class MissingnessIndicator(BaseEstimator, TransformerMixin):

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        for col in self.columns:
            X[f"{col}__missing"] = X[col].isna().astype("int8")

        return X

def build_preprocessor(
    X_train,
    not_measured_columns=None,
    missingness_indicator_columns=None,
    count_features=None,
    continuous_features=None,
    categorical_id_features=None,
    missing_label="__MISSING__",
    not_measured_label="__NOT_MEASURED__",
    min_frequency=10,
    scale_numeric=True,
):
    X_train = X_train.copy()

    # ---------------------------------------------------------
    # Clean feature lists
    # ---------------------------------------------------------
    not_measured_columns = [
        c for c in (not_measured_columns or [])
        if c in X_train.columns
    ]

    missingness_indicator_columns = [
        c for c in (missingness_indicator_columns or [])
        if c in X_train.columns
    ]

    count_features = [
        c for c in (count_features or [])
        if c in X_train.columns
    ]

    continuous_features = [
        c for c in (continuous_features or [])
        if c in X_train.columns
    ]

    categorical_id_features = [
        c for c in (categorical_id_features or [])
        if c in X_train.columns
    ]

    # ---------------------------------------------------------
    # Automatically identify numeric/categorical columns
    # ---------------------------------------------------------
    numeric_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    # Explicitly force ID-coded categorical variables to categorical
    categorical_features = list(dict.fromkeys(
        categorical_features + categorical_id_features
    ))

    # Remove categorical IDs from numeric features
    numeric_features = [
        c for c in numeric_features
        if c not in categorical_id_features
    ]

    # ---------------------------------------------------------
    # Separate categorical variables
    # ---------------------------------------------------------
    regular_categorical_features = [
        c for c in categorical_features
        if c not in not_measured_columns
    ]

    # ---------------------------------------------------------
    # Separate numeric variables
    # ---------------------------------------------------------
    count_features = [
        c for c in count_features
        if c in numeric_features
    ]

    continuous_features = [
        c for c in continuous_features
        if c in numeric_features
    ]

    other_numeric_features = [
        c for c in numeric_features
        if c not in count_features
        and c not in continuous_features
    ]

    # ---------------------------------------------------------
    # Build transformers
    # ---------------------------------------------------------
    transformers = []

    # Missingness indicators
    if missingness_indicator_columns:
        transformers.append(
            (
                "missing_indicators",
                MissingIndicator(features="all"),
                missingness_indicator_columns
            )
        )

    # Regular numeric features
    if other_numeric_features:

        numeric_steps = [
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]

        if scale_numeric:
            numeric_steps.append(
                (
                    "scaler",
                    StandardScaler()
                )
            )

        transformers.append(
            (
                "numeric",
                Pipeline(numeric_steps),
                other_numeric_features
            )
        )

    # Count features
    if count_features:

        transformers.append(
            (
                "count",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "log",
                        FunctionTransformer(
                            np.log1p,
                            feature_names_out="one-to-one"
                        )
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]),
                count_features
            )
        )

    # Continuous / ratio features
    if continuous_features:

        transformers.append(
            (
                "continuous",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(strategy="median")
                    ),
                    (
                        "scaler",
                        StandardScaler()
                    )
                ]),
                continuous_features
            )
        )

    # Regular categorical variables
    if regular_categorical_features:

        transformers.append(
            (
                "categorical",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value=missing_label
                        )
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="infrequent_if_exist",
                            min_frequency=min_frequency,
                            sparse_output=True
                        )
                    )
                ]),
                regular_categorical_features
            )
        )

    # Not-measured variables
    if not_measured_columns:

        transformers.append(
            (
                "not_measured",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value=not_measured_label
                        )
                    ),
                    (
                        "encoder",
                        OneHotEncoder(
                            handle_unknown="infrequent_if_exist",
                            min_frequency=min_frequency,
                            sparse_output=True
                        )
                    )
                ]),
                not_measured_columns
            )
        )

    # ---------------------------------------------------------
    # Final ColumnTransformer
    # ---------------------------------------------------------
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3
    )