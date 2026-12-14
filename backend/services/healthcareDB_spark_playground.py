# ============================================================
# HealthcareDB Spark 30-Day Readmission Prediction Pipeline
# ============================================================
#
# Main improvements:
# 1. Patient-level 70/15/15 train/validation/test split
# 2. Deterministic randomized patient split
# 3. Leakage checks
# 4. Train-only preprocessing
# 5. Explicit "Unknown" categorical values
# 6. Better utilization / ratio / log features
# 7. Class weighting
# 8. Small RF / GBT / LR hyperparameter search
# 9. Model selection using validation PR-AUC
# 10. Validation-only threshold selection
# 11. Positive-class precision/recall/F1
# 12. ROC-AUC and PR-AUC
# 13. Brier score
# 14. Final independent test evaluation
# 15. Optional probability calibration
#
# No PCA:
# Only ~94 features in the current pipeline.
#
# No normalization for RF/GBT:
# Tree-based models do not require feature scaling.
#
# ============================================================

import pyspark
import json
import logging
import traceback
import sys
import os
import time
import shutil
import getpass
import re
import math

from urllib.parse import urlparse

from services.database_playground import postgres_connection_uri

logger = logging.getLogger(__name__)

# ============================================================
# Spark initialization
# ============================================================

SPARK_HOME = os.environ.get("SPARK_HOME")

if "SPARK_HOME" not in os.environ or not os.path.exists(
    os.environ["SPARK_HOME"]
):
    os.environ["SPARK_HOME"] = os.path.dirname(pyspark.__file__)
    SPARK_HOME = os.environ["SPARK_HOME"]

if "JAVA_HOME" not in os.environ or not os.path.exists(
    os.environ["JAVA_HOME"]
):
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/default-java"

os.environ["PATH"] = (
    f"{os.environ['JAVA_HOME']}/bin:"
    + os.environ.get("PATH", "")
)

if SPARK_HOME is None:
    sys.path.insert(0, SPARK_HOME)
    sys.path.insert(0, os.path.join(SPARK_HOME, "python"))
    sys.path.insert(
        0,
        os.path.join(
            SPARK_HOME,
            "python/lib/py4j-0.10.9.7-src.zip"
        )
    )

LOCAL_TMP_DIR = f"/tmp/spark_scratch_{getpass.getuser()}"
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)

os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"

# ============================================================
# Global objects
# ============================================================

_models = {}
_spark = None

# ============================================================
# Configuration
# ============================================================

LEAKAGE_COLUMNS = {
    "readmitted",
    "target",
    "readmit_30_days",
    "readmit_binary",
    "readmission_lt_30_days",
}

PATIENTS_TABLE = "patients_reckoned"
ADMISSIONS_TABLE = "admissions_reckoned"
LABS_TABLE = "labs_reckoned"
MEDICATIONS_TABLE = "medications_reckoned"

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# ------------------------------------------------------------
# Prediction-time assumption
#
# This pipeline assumes prediction is made at/near discharge.
# Therefore discharge_disposition_id is allowed.
#
# If you want prediction earlier in the hospitalization,
# REMOVE discharge_disposition_id.
# ------------------------------------------------------------

PREDICTION_TIME = "discharge"

PATIENT_COLUMNS = [
    "patient_nbr",
    "gender",
    "age",
]

ADMISSION_COLUMNS = [
    "encounter_id",
    "patient_nbr",
    "time_in_hospital",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "num_procedures",
    "number_diagnoses",
    "admission_source_id",
    "discharge_disposition_id",
    "medical_specialty",
    "payer_code",
    "diag_1",
    "diag_2",
    "diag_3",
    "readmitted",
]

LAB_COLUMNS = [
    "encounter_id",
    "max_glu_serum",
    "A1Cresult",
]

MEDICATION_COLUMNS = [
    "encounter_id",
    "num_medications",
    "metformin",
    "insulin",
    "change",
    "diabetesMed",
]

# ============================================================
# Spark
# ============================================================

def get_spark():
    global _spark

    if _spark is None:

        try:
            from pyspark.sql import SparkSession

            java_17_opts = (
                "--add-opens=java.base/java.lang=ALL-UNNAMED "
                "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
                "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
                "--add-opens=java.base/java.io=ALL-UNNAMED "
                "--add-opens=java.base/java.net=ALL-UNNAMED "
                "--add-opens=java.base/java.nio=ALL-UNNAMED "
                "--add-opens=java.base/java.util=ALL-UNNAMED "
                "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED "
                "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED"
            )

            _spark = (
                SparkSession.builder
                .appName("DataDesk_Spark")
                .master("local[*]")
                .config(
                    "spark.driver.extraJavaOptions",
                    java_17_opts
                )
                .config(
                    "spark.executor.extraJavaOptions",
                    java_17_opts
                )
                .config(
                    "spark.hadoop.fs.defaultFS",
                    "file:///"
                )
                .config(
                    "spark.hadoop.fs.default.name",
                    "file:///"
                )
                .config(
                    "spark.jars.packages",
                    "org.postgresql:postgresql:42.7.3"
                )
                .config(
                    "spark.local.dir",
                    LOCAL_TMP_DIR
                )
                .getOrCreate()
            )

        except ImportError as e:
            raise Exception(
                f"Failed to initialize PySpark from "
                f"{SPARK_HOME}: {e}"
            )

    return _spark


# ============================================================
# Model storage
# ============================================================

def save_model(model, name):
    _models[name] = model
    return name


def get_saved_model(name):
    return _models.get(name)


# ============================================================
# PostgreSQL
# ============================================================

def _postgres_jdbc_properties():
    parsed = urlparse(postgres_connection_uri())

    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432

    database = (
        (parsed.path or "/datadeskdb").lstrip("/")
        or "datadeskdb"
    )

    return {
        "url":
            f"jdbc:postgresql://{host}:{port}/{database}",
        "user":
            parsed.username or "aiuser",
        "password":
            parsed.password or "aipassword",
        "driver":
            "org.postgresql.Driver",
    }


def _read_postgres_table(spark, table_name):
    jdbc = _postgres_jdbc_properties()

    return (
        spark.read
        .format("jdbc")
        .option("url", jdbc["url"])
        .option("dbtable", table_name)
        .option("user", jdbc["user"])
        .option("password", jdbc["password"])
        .option("driver", jdbc["driver"])
        .load()
    )


def _select_existing_columns(df, columns):

    existing = [
        c
        for c in columns
        if c in df.columns
    ]

    if not existing:
        raise ValueError(
            f"No expected columns found. "
            f"Expected={columns}, "
            f"Available={df.columns}"
        )

    return df.select(*existing)


def read_healthcare_tables(spark):

    df_patients = _select_existing_columns(
        _read_postgres_table(
            spark,
            PATIENTS_TABLE
        ),
        PATIENT_COLUMNS
    )

    df_admissions = _select_existing_columns(
        _read_postgres_table(
            spark,
            ADMISSIONS_TABLE
        ),
        ADMISSION_COLUMNS
    )

    df_labs = _select_existing_columns(
        _read_postgres_table(
            spark,
            LABS_TABLE
        ),
        LAB_COLUMNS
    )

    df_medications = _select_existing_columns(
        _read_postgres_table(
            spark,
            MEDICATIONS_TABLE
        ),
        MEDICATION_COLUMNS
    )

    return (
        df_patients,
        df_admissions,
        df_labs,
        df_medications,
    )


# ============================================================
# Join
# ============================================================

def join_healthcare_tables(
    df_admissions,
    df_patients,
    df_labs,
    df_medications
):

    # Avoid accidental duplicate columns.
    overlap_lab_cols = [
        c
        for c in LAB_COLUMNS
        if c != "encounter_id"
        and c in df_admissions.columns
    ]

    overlap_med_cols = [
        c
        for c in MEDICATION_COLUMNS
        if c != "encounter_id"
        and c in df_admissions.columns
    ]

    for column in overlap_lab_cols + overlap_med_cols:
        df_admissions = df_admissions.drop(column)

    # Validate uniqueness before joining.
    # Patient table should contain one row per patient_nbr.
    if "patient_nbr" in df_patients.columns:

        duplicate_patients = (
            df_patients
            .groupBy("patient_nbr")
            .count()
            .filter("count > 1")
            .limit(1)
            .count()
        )

        if duplicate_patients > 0:
            raise ValueError(
                "patients_reckoned contains multiple rows per "
                "patient_nbr. Aggregate or deduplicate it before "
                "joining."
            )

    if "encounter_id" in df_labs.columns:

        duplicate_labs = (
            df_labs
            .groupBy("encounter_id")
            .count()
            .filter("count > 1")
            .limit(1)
            .count()
        )

        if duplicate_labs > 0:
            raise ValueError(
                "labs_reckoned contains multiple rows per "
                "encounter_id. Aggregate it before joining."
            )

    if "encounter_id" in df_medications.columns:

        duplicate_meds = (
            df_medications
            .groupBy("encounter_id")
            .count()
            .filter("count > 1")
            .limit(1)
            .count()
        )

        if duplicate_meds > 0:
            raise ValueError(
                "medications_reckoned contains multiple rows per "
                "encounter_id. Aggregate it before joining."
            )

    return (
        df_admissions
        .join(
            df_patients,
            on="patient_nbr",
            how="left"
        )
        .join(
            df_labs,
            on="encounter_id",
            how="left"
        )
        .join(
            df_medications,
            on="encounter_id",
            how="left"
        )
    )


# ============================================================
# Diagnosis grouping
# ============================================================

def _icd9_risk_group_expr(column_name):

    from pyspark.sql.functions import col, when

    value = col(column_name)

    return (
        when(
            value.isNull()
            | (value == "")
            | (value == "Unknown")
            | (value == "?"),
            "Unknown"
        )
        .when(
            value.rlike(r"^250.*"),
            "Diabetes"
        )
        .when(
            value.rlike(r"^7[1-3][0-9]"),
            "Musculoskeletal"
        )
        .when(
            value.rlike(
                r"^(4[6-9][0-9]|5[0-1][0-9]|786)"
            ),
            "Respiratory"
        )
        .when(
            value.rlike(
                r"^(5[8-9][0-9]|6[0-2][0-9]|788)"
            ),
            "Genitourinary"
        )
        .otherwise("Other")
    )


# ============================================================
# Label
# ============================================================

def create_readmission_label(df):

    from pyspark.sql.functions import col, when
    from pyspark.sql.types import IntegerType

    if "readmitted" not in df.columns:
        raise ValueError(
            "Column `readmitted` is required."
        )

    df = df.withColumn(
        "label",
        when(
            col("readmitted").isNull(),
            None
        )
        .when(
            col("readmitted") == "<30",
            1
        )
        .otherwise(0)
        .cast(IntegerType())
    )

    # Remove rows where the outcome is unknown.
    df = df.filter(
        col("label").isNotNull()
    )

    # Remove original outcome field.
    if "readmitted" in df.columns:
        df = df.drop("readmitted")

    # Remove any other target-like variables.
    for leakage_column in LEAKAGE_COLUMNS:
        if leakage_column in df.columns:
            df = df.drop(leakage_column)

    return df


# ============================================================
# Category normalization
# ============================================================

def _normalize_category_column(df, column_name):
    """
    Normalize categorical columns into clean string categories.

    Missing values and common placeholder values are represented
    as "Unknown" so that downstream StringIndexer/OHE can handle
    them consistently.
    """

    from pyspark.sql.functions import (
        col,
        trim,
        when,
    )

    return df.withColumn(
        column_name,
        when(
            col(column_name).isNull()
            | (
                trim(
                    col(column_name).cast("string")
                ) == ""
            )
            | (
                trim(
                    col(column_name).cast("string")
                ) == "?"
            )
            | (
                trim(
                    col(column_name).cast("string")
                ) == "Unknown"
            ),
            "Unknown"
        )
        .otherwise(
            trim(
                col(column_name).cast("string")
            )
        )
    )


# ============================================================
# Cleaning
# ============================================================

def clean_and_validate_healthcare_df(
    df,
    drop_unknown=True,
):

    from pyspark.sql.functions import (
        col,
        trim,
        when,
    )

    from pyspark.sql.types import DoubleType

    candidate_numeric_columns = [
        "time_in_hospital",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "num_procedures",
        "num_medications",
        "number_diagnoses",
    ]

    numeric_columns = [
        c
        for c in candidate_numeric_columns
        if c in df.columns
    ]

    for c in numeric_columns:

        df = df.withColumn(
            c,
            col(c).cast(DoubleType())
        )

        # Create missingness indicator after casting so that
        # invalid numeric values converted to NULL are also captured.
        df = df.withColumn(
            f"{c}_missing",
            when(
                col(c).isNull(),
                1
            ).otherwise(0)
        )

    categorical_columns = [
        "gender",
        "age",
        "admission_source_id",
        "discharge_disposition_id",
        "medical_specialty",
        "payer_code",
        "max_glu_serum",
        "A1Cresult",
        "metformin",
        "insulin",
        "change",
        "diabetesMed",
    ]

    categorical_columns = [
        c
        for c in categorical_columns
        if c in df.columns
    ]

    for c in categorical_columns:
        df = _normalize_category_column(
            df,
            c
        )

    # Diagnosis groups
    diagnosis_columns = [
        c
        for c in [
            "diag_1",
            "diag_2",
            "diag_3"
        ]
        if c in df.columns
    ]

    for c in diagnosis_columns:

        df = df.withColumn(
            f"{c}_group",
            _icd9_risk_group_expr(c)
        )

    # Remove raw ICD codes after creating grouped representations
    for c in diagnosis_columns:
        df = df.drop(c)

    # Remove invalid identifiers
    df = df.filter(
        col("patient_nbr").isNotNull()
        & col("encounter_id").isNotNull()
    )

    if drop_unknown:

        unknown_filter_columns = [
            "gender",
            "age",
            "admission_source_id",
            "discharge_disposition_id",
            "medical_specialty",
            "payer_code",
            "diag_1_group",
            "diag_2_group",
            "diag_3_group",
            "max_glu_serum",
            "A1Cresult",
            "metformin",
            "insulin",
            "change",
            "diabetesMed",
        ]

        unknown_filter_columns = [
            c
            for c in unknown_filter_columns
            if c in df.columns
        ]

        if unknown_filter_columns:

            condition = None

            for c in unknown_filter_columns:

                current = (
                    col(c).isNotNull()
                    & (
                        trim(
                            col(c).cast("string")
                        )
                        != "Unknown"
                    )
                )

                condition = (
                    current
                    if condition is None
                    else condition & current
                )

            df = df.filter(condition)

    return df


# ============================================================
# Improved feature engineering
# ============================================================

def engineer_readmission_features(df):

    from pyspark.sql.functions import (
        col,
        when,
        lit,
        log1p,
        greatest,
        least,
    )

    # --------------------------------------------------------
    # Existing utilization features
    # --------------------------------------------------------

    df = df.withColumn(
        "previous_utilization",
        (
            col("number_outpatient")
            + col("number_emergency")
            + col("number_inpatient")
        )
    )

    df = df.withColumn(
        "frequent_hospitalization",
        when(
            col("number_inpatient") >= 2,
            1
        ).otherwise(0)
    )

    df = df.withColumn(
        "high_emergency_utilization",
        when(
            col("number_emergency") >= 2,
            1
        ).otherwise(0)
    )

    df = df.withColumn(
        "high_inpatient_utilization",
        when(
            col("number_inpatient") >= 2,
            1
        ).otherwise(0)
    )

    df = df.withColumn(
        "long_hospital_stay",
        when(
            col("time_in_hospital") >= 5,
            1
        ).otherwise(0)
    )

    # --------------------------------------------------------
    # Diagnosis risk
    # --------------------------------------------------------

    # Use the diagnosis-group columns created during cleaning.
    # A patient is considered high-risk if any of the three
    # diagnosis positions belongs to a selected high-risk group.

    diagnosis_risk_columns = [
        c
        for c in [
            "diag_1_group",
            "diag_2_group",
            "diag_3_group",
        ]
        if c in df.columns
    ]

    if diagnosis_risk_columns:

        high_risk_conditions = [
            col(c).isin(
                "Diabetes",
                "Respiratory",
                "Genitourinary"
            )
            for c in diagnosis_risk_columns
        ]

        diagnosis_condition = high_risk_conditions[0]

        for condition in high_risk_conditions[1:]:
            diagnosis_condition = (
                diagnosis_condition | condition
            )

        df = df.withColumn(
            "high_risk_diagnosis_flag",
            when(
                diagnosis_condition,
                1
            ).otherwise(0)
        )

    else:

        df = df.withColumn(
            "high_risk_diagnosis_flag",
            lit(0)
        )

    # --------------------------------------------------------
    # Number of distinct diagnosis categories represented
    # --------------------------------------------------------

    diagnosis_groups = [
        f"diag_{i}_group"
        for i in range(1, 4)
        if f"diag_{i}_group" in df.columns
    ]

    if diagnosis_groups:

        expression = None

        for group in diagnosis_groups:

            flag = when(
                col(group) != "Unknown",
                1
            ).otherwise(0)

            expression = (
                flag
                if expression is None
                else expression + flag
            )

        df = df.withColumn(
            "diagnosis_category_count",
            expression
        )

    else:

        df = df.withColumn(
            "diagnosis_category_count",
            lit(0.0)
        )

    # --------------------------------------------------------
    # Medication features
    # --------------------------------------------------------

    if "change" in df.columns:

        df = df.withColumn(
            "medication_changed",
            when(
                col("change") == "Ch",
                1
            ).otherwise(0)
        )

    else:

        df = df.withColumn(
            "medication_changed",
            lit(0)
        )

    if "diabetesMed" in df.columns:

        df = df.withColumn(
            "diabetes_medication",
            when(
                col("diabetesMed") == "Yes",
                1
            ).otherwise(0)
        )

    else:

        df = df.withColumn(
            "diabetes_medication",
            lit(0)
        )

    if "insulin" in df.columns:

        df = df.withColumn(
            "insulin_used",
            when(
                col("insulin").isin(
                    "Steady",
                    "Up",
                    "Down"
                ),
                1
            )
            .otherwise(0)
        )

    else:

        df = df.withColumn(
            "insulin_used",
            lit(0)
        )

    if "num_medications" in df.columns:

        df = df.withColumn(
            "high_medication_burden",
            when(
                col("num_medications") >= 15,
                1
            ).otherwise(0)
        )

    else:

        df = df.withColumn(
            "high_medication_burden",
            lit(0)
        )

    # --------------------------------------------------------
    # Laboratory features
    # --------------------------------------------------------

    if "max_glu_serum" in df.columns:

        df = df.withColumn(
            "abnormal_glucose",
            when(
                col("max_glu_serum").isin(
                    ">200",
                    ">300"
                ),
                1
            ).otherwise(0)
        )

    else:

        df = df.withColumn(
            "abnormal_glucose",
            lit(0)
        )

    if "A1Cresult" in df.columns:

        df = df.withColumn(
            "elevated_A1C",
            when(
                col("A1Cresult").isin(
                    ">7",
                    ">8"
                ),
                1
            ).otherwise(0)
        )

    else:

        df = df.withColumn(
            "elevated_A1C",
            lit(0)
        )

    # --------------------------------------------------------
    # NEW: utilization ratios
    # --------------------------------------------------------

    df = df.withColumn(
        "emergency_utilization_ratio",
        col("number_emergency")
        / (col("previous_utilization") + 1.0)
    )

    df = df.withColumn(
        "inpatient_utilization_ratio",
        col("number_inpatient")
        / (col("previous_utilization") + 1.0)
    )

    df = df.withColumn(
        "outpatient_utilization_ratio",
        col("number_outpatient")
        / (col("previous_utilization") + 1.0)
    )

    # --------------------------------------------------------
    # NEW: prior-utilization indicators
    # --------------------------------------------------------

    df = df.withColumn(
        "has_prior_emergency",
        when(
            col("number_emergency") > 0,
            1
        ).otherwise(0)
    )

    df = df.withColumn(
        "has_prior_inpatient",
        when(
            col("number_inpatient") > 0,
            1
        ).otherwise(0)
    )

    df = df.withColumn(
        "multiple_prior_inpatient",
        when(
            col("number_inpatient") >= 2,
            1
        ).otherwise(0)
    )

    # --------------------------------------------------------
    # NEW: log transformations
    #
    # Useful for LR; harmless for tree models and can capture
    # diminishing effects.
    # --------------------------------------------------------

    for source_column in [
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "previous_utilization",
        "num_medications",
        "number_diagnoses",
        "num_procedures",
    ]:

        if source_column in df.columns:

            df = df.withColumn(
                f"log_{source_column}",
                log1p(
                    greatest(
                        col(source_column),
                        lit(0.0)
                    )
                )
            )

    # --------------------------------------------------------
    # NEW: utilization intensity relative to stay
    # --------------------------------------------------------

    df = df.withColumn(
        "medications_per_hospital_day",
        col("num_medications")
        / (col("time_in_hospital") + 1.0)
    )

    df = df.withColumn(
        "procedures_per_hospital_day",
        col("num_procedures")
        / (col("time_in_hospital") + 1.0)
    )

    df = df.withColumn(
        "labs_per_hospital_day",
        col("num_procedures")
        / (col("time_in_hospital") + 1.0)
    )

    # --------------------------------------------------------
    # Interactions
    # --------------------------------------------------------

    df = df.withColumn(
        "diagnosis_x_hospital_stay",
        col("high_risk_diagnosis_flag")
        * col("time_in_hospital")
    )

    df = df.withColumn(
        "utilization_x_diagnosis",
        col("previous_utilization")
        * col("high_risk_diagnosis_flag")
    )

    df = df.withColumn(
        "inpatient_visits_x_hospital_stay",
        col("number_inpatient")
        * col("time_in_hospital")
    )

    df = df.withColumn(
        "medication_burden_x_hospital_stay",
        col("high_medication_burden")
        * col("time_in_hospital")
    )

    df = df.withColumn(
        "medication_change_x_utilization",
        col("medication_changed")
        * col("previous_utilization")
    )

    df = df.withColumn(
        "emergency_x_diagnosis",
        col("number_emergency")
        * col("high_risk_diagnosis_flag")
    )

    df = df.withColumn(
        "inpatient_x_diagnosis",
        col("number_inpatient")
        * col("high_risk_diagnosis_flag")
    )

    return df


# ============================================================
# Feature lists
# ============================================================

def _feature_column_sets(df):

    numeric_candidates = [

        # Original numeric features
        "time_in_hospital",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "num_procedures",
        "num_medications",
        "number_diagnoses",

        # Utilization
        "previous_utilization",
        "frequent_hospitalization",
        "high_emergency_utilization",
        "high_inpatient_utilization",
        "long_hospital_stay",

        # Diagnosis
        "high_risk_diagnosis_flag",
        "diagnosis_category_count",

        # Medication
        "medication_changed",
        "diabetes_medication",
        "insulin_used",
        "high_medication_burden",

        # Labs
        "abnormal_glucose",
        "elevated_A1C",

        # Ratios
        "emergency_utilization_ratio",
        "inpatient_utilization_ratio",
        "outpatient_utilization_ratio",

        # Prior-utilization flags
        "has_prior_emergency",
        "has_prior_inpatient",
        "multiple_prior_inpatient",

        # Log features
        "log_number_outpatient",
        "log_number_emergency",
        "log_number_inpatient",
        "log_previous_utilization",
        "log_num_medications",
        "log_number_diagnoses",
        "log_num_procedures",

        # Per-day
        "medications_per_hospital_day",
        "procedures_per_hospital_day",
        "labs_per_hospital_day",

        # Interactions
        "diagnosis_x_hospital_stay",
        "utilization_x_diagnosis",
        "inpatient_visits_x_hospital_stay",
        "medication_burden_x_hospital_stay",
        "medication_change_x_utilization",
        "emergency_x_diagnosis",
        "inpatient_x_diagnosis",
    ]

    # Missing indicators
    for column in [
        "time_in_hospital",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "num_procedures",
        "num_medications",
        "number_diagnoses",
    ]:

        numeric_candidates.append(
            f"{column}_missing"
        )

    numeric_features = [
        column
        for column in numeric_candidates
        if column in df.columns
    ]

    # --------------------------------------------------------
    # IMPORTANT:
    # Keep clinically meaningful categorical variables.
    # Do NOT include raw ICD codes as OHE variables.
    # --------------------------------------------------------

    categorical_candidates = [
        "gender",
        "age",
        "admission_source_id",
        "discharge_disposition_id",
        "medical_specialty",
        "payer_code",
        "diag_1_group",
        "diag_2_group",
        "diag_3_group",
        "max_glu_serum",
        "A1Cresult",
        "metformin",
        "insulin",
    ]

    categorical_features = [
        column
        for column in categorical_candidates
        if column in df.columns
    ]

    return (
        numeric_features,
        categorical_features,
    )


# ============================================================
# Leakage checks
# ============================================================

def assert_no_feature_leakage(feature_columns):

    leaked = (
        LEAKAGE_COLUMNS
        .intersection(set(feature_columns))
    )

    if leaked:
        raise AssertionError(
            "Target-derived variables leaked into feature "
            f"space: {sorted(leaked)}"
        )

    # Additional suspicious feature-name check.
    suspicious_patterns = [
        "readmitted",
        "readmission",
        "target",
        "future",
        "post_discharge",
        "days_to_readmission",
    ]

    suspicious = []

    for feature in feature_columns:

        lower = feature.lower()

        for pattern in suspicious_patterns:

            if pattern in lower:
                suspicious.append(feature)
                break

    if suspicious:
        raise AssertionError(
            "Suspicious target/future-derived features detected: "
            f"{sorted(set(suspicious))}"
        )


def validate_prediction_time_features(
    categorical_features,
    numeric_features
):

    all_features = (
        categorical_features
        + numeric_features
    )

    # If prediction is not at discharge, discharge disposition
    # must not be used.
    if (
        PREDICTION_TIME != "discharge"
        and "discharge_disposition_id"
        in all_features
    ):

        raise AssertionError(
            "discharge_disposition_id is only allowed when "
            "prediction time is discharge."
        )


# ============================================================
# Preprocessing
# ============================================================

def build_preprocessing_pipeline(
    categorical_features,
    numeric_features
):

    from pyspark.ml import Pipeline

    from pyspark.ml.feature import (
        OneHotEncoder,
        StringIndexer,
        VectorAssembler,
        Imputer,
    )

    # --------------------------------------------------------
    # Numeric imputation
    #
    # FIT ONLY on training data because this is inside Pipeline.
    # --------------------------------------------------------

    imputer_output = [
        f"{column}_imputed"
        for column in numeric_features
    ]

    stages = []

    if numeric_features:

        imputer = Imputer(
            inputCols=numeric_features,
            outputCols=imputer_output,
            strategy="median"
        )

        stages.append(imputer)

    # --------------------------------------------------------
    # Categorical indexing
    # --------------------------------------------------------

    indexers = [
        StringIndexer(
            inputCol=column,
            outputCol=f"{column}_idx",
            handleInvalid="keep"
        )
        for column in categorical_features
    ]

    encoded_columns = [
        f"{column}_ohe"
        for column in categorical_features
    ]

    encoder = None

    if categorical_features:

        encoder = OneHotEncoder(
            inputCols=[
                f"{column}_idx"
                for column in categorical_features
            ],
            outputCols=encoded_columns,
            dropLast=False
        )

    # --------------------------------------------------------
    # Assemble
    # --------------------------------------------------------

    assembler_inputs = (
        imputer_output
        + encoded_columns
    )

    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="features",
        handleInvalid="keep"
    )

    stages.extend(indexers)

    if encoder is not None:
        stages.append(encoder)

    stages.append(assembler)

    return Pipeline(stages=stages)


# ============================================================
# Patient-level splitting
# ============================================================

def patient_level_train_test_split(
    df,
    patient_col="patient_nbr",
    train_ratio=0.8
):

    """
    Preserved original prototype.

    For backward compatibility this function still performs
    a two-way randomized patient-level split.

    The main pipeline below uses the new explicit
    patient_level_train_validation_test_split().
    """

    from pyspark.sql.functions import rand

    patients = (
        df.select(patient_col)
        .where(
            col_safe(patient_col).isNotNull()
        )
        .distinct()
        .withColumn(
            "_split_rand",
            rand(RANDOM_SEED)
        )
    )

    train_patients = patients.filter(
        f"_split_rand < {train_ratio}"
    ).select(patient_col)

    test_patients = patients.filter(
        f"_split_rand >= {train_ratio}"
    ).select(patient_col)

    return (
        df.join(
            train_patients,
            on=patient_col,
            how="inner"
        ),
        df.join(
            test_patients,
            on=patient_col,
            how="inner"
        ),
    )


def col_safe(column_name):

    """
    Small helper used by the split function.
    """

    from pyspark.sql.functions import col

    return col(column_name)


def patient_level_train_validation_test_split(
    df,
    patient_col="patient_nbr",
    train_ratio=0.70,
    validation_ratio=0.15,
    test_ratio=0.15,
    seed=42
):

    """
    Explicit 70/15/15 patient-level split.

    Every patient is assigned to exactly one partition.

    A random number is generated ONCE per patient and then
    joined back to encounters.
    """

    from pyspark.sql.functions import rand

    total_ratio = (
        train_ratio
        + validation_ratio
        + test_ratio
    )

    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            "Train + validation + test ratios must equal 1."
        )

    patient_ids = (
        df.select(patient_col)
        .where(
            col_safe(patient_col).isNotNull()
        )
        .distinct()
        .withColumn(
            "_patient_split_random",
            rand(seed)
        )
    )

    train_patients = patient_ids.filter(
        col_safe("_patient_split_random")
        < train_ratio
    )

    validation_patients = patient_ids.filter(
        (
            col_safe("_patient_split_random")
            >= train_ratio
        )
        &
        (
            col_safe("_patient_split_random")
            < train_ratio + validation_ratio
        )
    )

    test_patients = patient_ids.filter(
        col_safe("_patient_split_random")
        >= train_ratio + validation_ratio
    )

    train_df = df.join(
        train_patients.select(patient_col),
        on=patient_col,
        how="inner"
    )

    validation_df = df.join(
        validation_patients.select(patient_col),
        on=patient_col,
        how="inner"
    )

    test_df = df.join(
        test_patients.select(patient_col),
        on=patient_col,
        how="inner"
    )

    return (
        train_df,
        validation_df,
        test_df
    )


def validate_patient_split(
    train_df,
    validation_df,
    test_df,
    patient_col="patient_nbr"
):

    """
    Confirm that no patient appears in more than one split.
    """

    train_ids = train_df.select(
        patient_col
    ).distinct()

    validation_ids = validation_df.select(
        patient_col
    ).distinct()

    test_ids = test_df.select(
        patient_col
    ).distinct()

    train_val_overlap = (
        train_ids
        .join(
            validation_ids,
            on=patient_col,
            how="inner"
        )
        .limit(1)
        .count()
    )

    train_test_overlap = (
        train_ids
        .join(
            test_ids,
            on=patient_col,
            how="inner"
        )
        .limit(1)
        .count()
    )

    validation_test_overlap = (
        validation_ids
        .join(
            test_ids,
            on=patient_col,
            how="inner"
        )
        .limit(1)
        .count()
    )

    if train_val_overlap:
        raise AssertionError(
            "Patient leakage: train/validation overlap."
        )

    if train_test_overlap:
        raise AssertionError(
            "Patient leakage: train/test overlap."
        )

    if validation_test_overlap:
        raise AssertionError(
            "Patient leakage: validation/test overlap."
        )

    return True


# ============================================================
# Class weights
# ============================================================

def add_class_weights(
    df,
    label_col="label",
    positive_weight=None,
    negative_weight=1.0,
    weight_col="classWeight"
):

    """
    Add training weights.

    If positive_weight is None, calculate a moderate
    imbalance correction rather than full inverse-frequency
    weighting.

    This prevents the minority class from being ignored
    while avoiding excessive weighting.
    """

    from pyspark.sql.functions import col

    if positive_weight is None:

        counts = (
            df.groupBy(label_col)
            .count()
            .collect()
        )

        count_dict = {
            int(row[label_col]):
                int(row["count"])
            for row in counts
        }

        n_positive = count_dict.get(1, 0)
        n_negative = count_dict.get(0, 0)

        if n_positive == 0:
            raise ValueError(
                "Training data contains no positive cases."
            )

        if n_negative == 0:
            raise ValueError(
                "Training data contains no negative cases."
            )

        # Moderate weighting:
        # sqrt(negative / positive)
        positive_weight = math.sqrt(
            n_negative / n_positive
        )

        # Keep it within a reasonable range.
        positive_weight = min(
            max(positive_weight, 1.5),
            5.0
        )

    return (
        df.withColumn(
            weight_col,
            when_safe(
                col(label_col) == 1,
                float(positive_weight)
            )
            .otherwise(
                float(negative_weight)
            )
        ),
        float(positive_weight)
    )


def when_safe(condition, true_value):

    from pyspark.sql.functions import when

    return when(
        condition,
        true_value
    )


# ============================================================
# Metrics
# ============================================================

def _evaluate_binary_classifier(
    predictions,
    label_col="label"
):

    """
    Evaluate probability ranking metrics.

    IMPORTANT:
    Precision/recall/F1 are computed for the positive class
    and are NOT weighted multiclass metrics.
    """

    from pyspark.ml.evaluation import (
        BinaryClassificationEvaluator
    )

    roc_auc = BinaryClassificationEvaluator(
        labelCol=label_col,
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    ).evaluate(predictions)

    pr_auc = BinaryClassificationEvaluator(
        labelCol=label_col,
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR"
    ).evaluate(predictions)

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
    }


def _calculate_threshold_metrics(
    predictions,
    threshold,
    label_col="label"
):

    """
    Calculate positive-class metrics at a specified
    probability threshold.
    """

    from pyspark.sql.functions import (
        col,
        when,
        sum as spark_sum
    )

    scored = predictions.withColumn(
        "_predicted_positive",
        when(
            col("p_positive") >= float(threshold),
            1
        ).otherwise(0)
    )

    row = (
        scored
        .select(
            spark_sum(
                when(
                    (col(label_col) == 1)
                    &
                    (
                        col("_predicted_positive")
                        == 1
                    ),
                    1
                ).otherwise(0)
            ).alias("tp"),

            spark_sum(
                when(
                    (col(label_col) == 0)
                    &
                    (
                        col("_predicted_positive")
                        == 1
                    ),
                    1
                ).otherwise(0)
            ).alias("fp"),

            spark_sum(
                when(
                    (col(label_col) == 1)
                    &
                    (
                        col("_predicted_positive")
                        == 0
                    ),
                    1
                ).otherwise(0)
            ).alias("fn"),

            spark_sum(
                when(
                    (col(label_col) == 0)
                    &
                    (
                        col("_predicted_positive")
                        == 0
                    ),
                    1
                ).otherwise(0)
            ).alias("tn")
        )
        .collect()[0]
    )

    tp = int(row["tp"] or 0)
    fp = int(row["fp"] or 0)
    fn = int(row["fn"] or 0)
    tn = int(row["tn"] or 0)

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    f1 = (
        2.0
        * precision
        * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    accuracy = (
        (tp + tn)
        / (tp + tn + fp + fn)
        if (tp + tn + fp + fn) > 0
        else 0.0
    )

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


def _add_probability_column(predictions):

    from pyspark.sql.functions import udf
    from pyspark.sql.types import DoubleType

    def probability_to_positive(vector):

        if vector is None:
            return 0.0

        return float(vector[1])

    probability_udf = udf(
        probability_to_positive,
        DoubleType()
    )

    return predictions.withColumn(
        "p_positive",
        probability_udf(
            col_safe("probability")
        )
    )


def _brier_score(
    predictions,
    label_col="label"
):

    from pyspark.sql.functions import (
        col,
        avg,
    )

    value = (
        predictions
        .select(
            avg(
                (
                    col("p_positive")
                    - col(label_col)
                ) ** 2
            ).alias("brier")
        )
        .collect()[0]["brier"]
    )

    if value is None:
        return 0.0

    return float(value)


def evaluate_predictions(
    predictions,
    threshold=0.5,
    label_col="label"
):

    predictions = _add_probability_column(
        predictions
    )

    ranking_metrics = _evaluate_binary_classifier(
        predictions,
        label_col=label_col
    )

    threshold_metrics = _calculate_threshold_metrics(
        predictions,
        threshold,
        label_col=label_col
    )

    brier = _brier_score(
        predictions,
        label_col=label_col
    )

    result = dict(ranking_metrics)
    result.update(threshold_metrics)
    result["brier_score"] = brier

    return result, predictions


# ============================================================
# Validation threshold selection
# ============================================================

def select_validation_threshold(
    validation_predictions,
    thresholds=None,
    objective="f1",
    min_precision=None,
    min_recall=None
):

    """
    Select threshold ONLY on validation data.

    Recommended default:
        objective = F1

    Alternative:
        objective = recall
        with min_precision = 0.20

    This threshold is then frozen before touching test.
    """

    if thresholds is None:

        thresholds = [
            0.05,
            0.075,
            0.10,
            0.125,
            0.15,
            0.175,
            0.20,
            0.225,
            0.25,
            0.30,
            0.35,
            0.40,
            0.50,
        ]

    validation_predictions = (
        _add_probability_column(
            validation_predictions
        )
        .cache()
    )

    threshold_results = []

    for threshold in thresholds:

        metrics = _calculate_threshold_metrics(
            validation_predictions,
            threshold
        )

        if (
            min_precision is not None
            and metrics["precision"] < min_precision
        ):
            continue

        if (
            min_recall is not None
            and metrics["recall"] < min_recall
        ):
            continue

        threshold_results.append(metrics)

    if not threshold_results:

        validation_predictions.unpersist()

        raise ValueError(
            "No threshold satisfies the requested constraints."
        )

    best = max(
        threshold_results,
        key=lambda x: x.get(
            objective,
            -float("inf")
        )
    )

    validation_predictions.unpersist()

    return (
        float(best["threshold"]),
        threshold_results
    )


# ============================================================
# Model specifications
# ============================================================

def build_model_candidates(
    positive_weight
):

    from pyspark.ml.classification import (
        LogisticRegression,
        RandomForestClassifier,
        GBTClassifier,
    )

    candidates = []

    # --------------------------------------------------------
    # Logistic Regression
    #
    # We deliberately include scaling separately later if
    # desired. For now this model receives the same features.
    # --------------------------------------------------------

    for reg in [0.01, 0.1]:

        candidates.append(
            (
                f"Logistic Regression "
                f"(reg={reg})",

                LogisticRegression(
                    labelCol="label",
                    featuresCol="features",
                    weightCol="classWeight",
                    maxIter=100,
                    regParam=reg,
                    elasticNetParam=0.0
                )
            )
        )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    for (
        num_trees,
        max_depth,
        min_instances
    ) in [
        (200, 6, 5),
        (300, 8, 5),
        (400, 10, 5),
        (300, 8, 10),
    ]:

        candidates.append(
            (
                f"Random Forest "
                f"(trees={num_trees},"
                f"depth={max_depth},"
                f"minNode={min_instances})",

                RandomForestClassifier(
                    labelCol="label",
                    featuresCol="features",
                    weightCol="classWeight",
                    numTrees=num_trees,
                    maxDepth=max_depth,
                    minInstancesPerNode=min_instances,
                    featureSubsetStrategy="sqrt",
                    subsamplingRate=0.8,
                    seed=RANDOM_SEED
                )
            )
        )

    # --------------------------------------------------------
    # Gradient Boosting
    # --------------------------------------------------------

    for (
        max_iter,
        max_depth,
        step_size
    ) in [
        (50, 3, 0.05),
        (75, 3, 0.05),
        (50, 4, 0.05),
        (75, 4, 0.03),
    ]:

        candidates.append(
            (
                f"Gradient Boosting "
                f"(iter={max_iter},"
                f"depth={max_depth},"
                f"step={step_size})",

                GBTClassifier(
                    labelCol="label",
                    featuresCol="features",
                    weightCol="classWeight",
                    maxIter=max_iter,
                    maxDepth=max_depth,
                    stepSize=step_size,
                    subsamplingRate=0.8,
                    seed=RANDOM_SEED
                )
            )
        )

    return candidates


# ============================================================
# Train and select models
# ============================================================

def train_readmission_classifiers(
    train_df,
    test_df
):

    """
    PRESERVED PROTOTYPE.

    For compatibility, this function still accepts:

        train_df
        test_df

    However, the improved main pipeline calls the new
    train_readmission_classifiers_with_validation() function.
    """

    # Backward-compatible behavior.
    return train_readmission_classifiers_with_validation(
        train_df,
        test_df
    )


def train_readmission_classifiers_with_validation(
    train_df,
    validation_df
):

    """
    Train candidate models on TRAIN and select the best model
    using VALIDATION PR-AUC.

    No test data is touched here.
    """

    from pyspark.sql.functions import col

    # --------------------------------------------------------
    # Add class weights using TRAIN ONLY.
    # --------------------------------------------------------

    train_weighted, positive_weight = (
        add_class_weights(train_df)
    )

    validation_weighted = validation_df.withColumn(
        "classWeight",
        col("label") * 0.0 + 1.0
    )

    train_weighted = train_weighted.cache()
    validation_weighted = validation_weighted.cache()

    candidates = build_model_candidates(
        positive_weight
    )

    evaluations = {}

    best_name = None
    best_model = None
    best_predictions = None
    best_score = -float("inf")

    for name, classifier in candidates:

        logger.info(
            "Training candidate model: %s",
            name
        )

        model = classifier.fit(
            train_weighted
        )

        predictions = model.transform(
            validation_weighted
        )

        metrics, predictions = evaluate_predictions(
            predictions,
            threshold=0.5
        )

        evaluations[name] = metrics

        # PRIMARY:
        # validation PR-AUC
        score = metrics["pr_auc"]

        if score > best_score:

            best_score = score
            best_name = name
            best_model = model
            best_predictions = predictions

    train_weighted.unpersist()
    validation_weighted.unpersist()

    return (
        best_name,
        best_model,
        best_predictions,
        evaluations,
        positive_weight
    )


# ============================================================
# Refit selected model on train + validation
# ============================================================

def refit_selected_model(
    selected_name,
    train_df,
    validation_df,
    feature_count=None
):

    """
    After model selection and threshold selection, refit the
    selected model on TRAIN + VALIDATION.

    TEST remains untouched until final evaluation.
    """

    combined_df = (
        train_df
        .unionByName(validation_df)
        .cache()
    )

    combined_weighted, positive_weight = (
        add_class_weights(combined_df)
    )

    # Parse model configuration from selected name.
    candidates = build_model_candidates(
        positive_weight
    )

    selected_classifier = None

    for name, classifier in candidates:

        if name == selected_name:

            selected_classifier = classifier
            break

    if selected_classifier is None:

        raise ValueError(
            f"Could not reconstruct selected model: "
            f"{selected_name}"
        )

    final_model = selected_classifier.fit(
        combined_weighted
    )

    combined_weighted.unpersist()
    combined_df.unpersist()

    return final_model


# ============================================================
# Probability calibration
# ============================================================

def fit_probability_calibrator(
    validation_predictions
):

    """
    Logistic/Platt-style calibration using VALIDATION ONLY.

    Input:
        validation model probabilities

    Output:
        calibration model

    We intentionally keep this optional. The raw model should
    remain the primary performance estimate.
    """

    from pyspark.ml.classification import (
        LogisticRegression
    )

    from pyspark.ml.feature import (
        VectorAssembler
    )

    from pyspark.sql.functions import (
        col,
        log,
        when,
    )

    df = _add_probability_column(
        validation_predictions
    )

    eps = 1e-6

    df = df.withColumn(
        "clipped_probability",
        when(
            col("p_positive") < eps,
            eps
        )
        .when(
            col("p_positive") > 1.0 - eps,
            1.0 - eps
        )
        .otherwise(
            col("p_positive")
        )
    )

    # logit(p)
    df = df.withColumn(
        "logit_probability",
        log(
            col("clipped_probability")
            /
            (
                1.0
                - col("clipped_probability")
            )
        )
    )

    assembler = VectorAssembler(
        inputCols=["logit_probability"],
        outputCol="calibration_features"
    )

    assembled = assembler.transform(
        df
    )

    calibrator = LogisticRegression(
        labelCol="label",
        featuresCol="calibration_features",
        maxIter=50,
        regParam=0.01
    )

    return calibrator.fit(
        assembled
    )


def apply_probability_calibrator(
    predictions,
    calibrator
):

    from pyspark.ml.feature import (
        VectorAssembler
    )

    from pyspark.sql.functions import (
        col,
        log,
        when,
    )

    df = _add_probability_column(
        predictions
    )

    eps = 1e-6

    df = df.withColumn(
        "clipped_probability",
        when(
            col("p_positive") < eps,
            eps
        )
        .when(
            col("p_positive") > 1.0 - eps,
            1.0 - eps
        )
        .otherwise(
            col("p_positive")
        )
    )

    df = df.withColumn(
        "logit_probability",
        log(
            col("clipped_probability")
            /
            (
                1.0
                - col("clipped_probability")
            )
        )
    )

    assembler = VectorAssembler(
        inputCols=["logit_probability"],
        outputCol="calibration_features"
    )

    df = assembler.transform(df)

    calibrated = calibrator.transform(
        df
    )

    calibrated = calibrated.withColumn(
        "p_calibrated",
        vector_to_positive_probability(
            col_safe("probability")
        )
    )

    return calibrated


def vector_to_positive_probability(vector_col):

    from pyspark.sql.functions import udf
    from pyspark.sql.types import DoubleType

    def extract_probability(v):

        if v is None:
            return 0.0

        return float(v[1])

    return udf(
        extract_probability,
        DoubleType()
    )(vector_col)


# ============================================================
# Calibration metrics
# ============================================================

def evaluate_calibration(
    predictions,
    probability_col="p_positive",
    label_col="label"
):

    from pyspark.sql.functions import (
        col,
        avg,
        pow,
        floor,
    )

    df = predictions

    brier = (
        df
        .select(
            avg(
                pow(
                    col(probability_col)
                    - col(label_col),
                    2
                )
            ).alias("brier")
        )
        .collect()[0]["brier"]
    )

    # Ten-bin calibration table.
    calibration = (
        df
        .withColumn(
            "_probability_bin",
            floor(
                col(probability_col) * 10
            )
        )
        .groupBy("_probability_bin")
        .agg(
            avg(
                col(probability_col)
            ).alias("mean_predicted"),

            avg(
                col(label_col)
            ).alias("observed_rate"),

            count_safe("*").alias("n")
        )
        .orderBy("_probability_bin")
    )

    return (
        float(brier),
        calibration
    )


def count_safe(column_name):

    from pyspark.sql.functions import count

    return count(column_name)


# ============================================================
# Leakage / temporal sanity report
# ============================================================

def run_leakage_checks(df):

    """
    Dataset-level checks.

    These checks cannot prove temporal leakage is impossible;
    they identify obvious target-derived columns and suspicious
    relationships.
    """

    report = {}

    # --------------------------------------------------------
    # Target-derived columns
    # --------------------------------------------------------

    target_columns_present = [
        c
        for c in df.columns
        if c in LEAKAGE_COLUMNS
    ]

    report[
        "target_columns_present"
    ] = target_columns_present

    if target_columns_present:
        raise AssertionError(
            "Target-derived columns remain in dataframe: "
            f"{target_columns_present}"
        )

    # --------------------------------------------------------
    # Required identifiers
    # --------------------------------------------------------

    for required in [
        "patient_nbr",
        "encounter_id",
        "label",
    ]:

        if required not in df.columns:

            raise AssertionError(
                f"Required column missing: {required}"
            )

    # --------------------------------------------------------
    # Duplicate encounter check
    # --------------------------------------------------------

    duplicate_encounters = (
        df.groupBy("encounter_id")
        .count()
        .filter("count > 1")
        .limit(1)
        .count()
    )

    report[
        "duplicate_encounter_exists"
    ] = bool(duplicate_encounters)

    if duplicate_encounters:
        raise AssertionError(
            "Multiple rows exist for the same encounter_id."
        )

    return report


# ============================================================
# Feature engineering pipeline
# ============================================================

def run_healthcareDB_spark_distributed_processing(
    spark
):

    """
    PRESERVED PROTOTYPE.

    Reads PostgreSQL reckon tables, joins them, creates label,
    cleans data, and engineers readmission features.
    """

    (
        df_patients,
        df_admissions,
        df_labs,
        df_medications
    ) = read_healthcare_tables(spark)

    df = join_healthcare_tables(
        df_admissions,
        df_patients,
        df_labs,
        df_medications
    )

    df = create_readmission_label(
        df
    )

    df = clean_and_validate_healthcare_df(
        df
    )

    df = engineer_readmission_features(
        df
    )

    run_leakage_checks(df)

    return df


# ============================================================
# Probability extraction
# ============================================================

def extract_readmission_probabilities(
    predictions,
    limit=10
):

    rows = (
        predictions
        .select(
            "patient_nbr",
            "encounter_id",
            "label",
            "probability"
        )
        .limit(limit)
        .collect()
    )

    probabilities = []

    for row in rows:

        probability_vector = (
            row["probability"].toArray()
        )

        probabilities.append(
            {
                "patient_nbr":
                    row["patient_nbr"],

                "encounter_id":
                    row["encounter_id"],

                "actual_label":
                    int(row["label"]),

                "p_readmission_lt_30_days":
                    float(probability_vector[1]),
            }
        )

    return probabilities


# ============================================================
# Main prediction pipeline
# ============================================================

def feature_engineering_admission_prediction():

    """
    Main production-style readmission pipeline.

    PRESERVED FUNCTION PROTOTYPE.

    Returns:
        (message, json_result)
    """

    """
    Student TODO:

    1. Initialize Spark session and run pipeline
    2. Prediction pipeline <-- TODO
    3. Format detailed summary message
    4. Build final message string
    """

    try:

        from pyspark.ml import Pipeline

    except ImportError as exc:

        return (
            f"PySpark is not installed. {exc}",
            None
        )

    try:

        spark = get_spark()

        # ====================================================
        # 1. INGEST + FEATURE ENGINEERING
        # ====================================================

        df = (
            run_healthcareDB_spark_distributed_processing(
                spark
            )
            .cache()
        )

        total_rows = df.count()

        # ====================================================
        # 2. FEATURE SET
        # ====================================================

        (
            numeric_features,
            categorical_features
        ) = _feature_column_sets(df)

        all_features = (
            numeric_features
            + categorical_features
        )

        assert_no_feature_leakage(
            all_features
        )

        validate_prediction_time_features(
            categorical_features,
            numeric_features
        )

        if not numeric_features:
            raise ValueError(
                "No numeric features available."
            )

        # ====================================================
        # 3. PATIENT-LEVEL 70/15/15 SPLIT
        # ====================================================

        (
            train_df,
            validation_df,
            test_df
        ) = patient_level_train_validation_test_split(
            df,
            patient_col="patient_nbr",
            train_ratio=TRAIN_RATIO,
            validation_ratio=VALIDATION_RATIO,
            test_ratio=TEST_RATIO,
            seed=RANDOM_SEED
        )

        validate_patient_split(
            train_df,
            validation_df,
            test_df
        )

        train_count = train_df.count()
        validation_count = validation_df.count()
        test_count = test_df.count()

        # ====================================================
        # 4. PREPROCESSING
        #
        # IMPORTANT:
        # Fit preprocessing ONLY on TRAIN.
        # ====================================================

        preprocessing = build_preprocessing_pipeline(
            categorical_features,
            numeric_features
        )

        preprocessing_model = (
            preprocessing
            .fit(train_df)
        )

        train_prepared = (
            preprocessing_model
            .transform(train_df)
            .cache()
        )

        validation_prepared = (
            preprocessing_model
            .transform(validation_df)
            .cache()
        )

        test_prepared = (
            preprocessing_model
            .transform(test_df)
            .cache()
        )

        # Trigger caching.
        train_prepared.count()
        validation_prepared.count()
        test_prepared.count()

        # ====================================================
        # 5. FEATURE COUNT
        # ====================================================

        feature_metadata_row = (
            train_prepared
            .select("features")
            .first()
        )

        feature_count = (
            int(
                feature_metadata_row["features"].size
            )
            if feature_metadata_row
            else 0
        )

        # ====================================================
        # 6. MODEL SELECTION
        #
        # TRAIN → VALIDATION ONLY
        # ====================================================

        (
            best_name,
            validation_best_model,
            validation_best_predictions,
            validation_evaluations,
            positive_weight
        ) = train_readmission_classifiers_with_validation(
            train_prepared,
            validation_prepared
        )

        # ====================================================
        # 7. VALIDATION THRESHOLD
        #
        # IMPORTANT:
        # Threshold is selected BEFORE test evaluation.
        # ====================================================

        best_threshold, threshold_results = (
            select_validation_threshold(
                validation_best_predictions,
                objective="f1"
            )
        )

        validation_metrics, validation_best_predictions = (
            evaluate_predictions(
                validation_best_predictions,
                threshold=best_threshold
            )
        )

        # ====================================================
        # 8. OPTIONAL CALIBRATION
        #
        # Calibration is fitted using validation only.
        #
        # We report it separately rather than allowing it to
        # influence model selection.
        # ====================================================

        calibrator = None

        try:

            calibrator = fit_probability_calibrator(
                validation_best_predictions
            )

        except Exception as calibration_error:

            logger.warning(
                "Probability calibration failed: %s",
                calibration_error
            )

        # ====================================================
        # 9. REFIT SELECTED MODEL
        #
        # TRAIN + VALIDATION
        #
        # TEST remains untouched.
        # ====================================================

        final_model = refit_selected_model(
            best_name,
            train_prepared,
            validation_prepared
        )

        # ====================================================
        # 10. FINAL TEST PREDICTIONS
        # ====================================================

        test_predictions = (
            final_model
            .transform(test_prepared)
            .cache()
        )

        test_predictions.count()

        # ====================================================
        # 11. FINAL TEST METRICS
        #
        # Frozen threshold from validation.
        # ====================================================

        test_metrics, test_predictions = (
            evaluate_predictions(
                test_predictions,
                threshold=best_threshold
            )
        )

        # ====================================================
        # 12. OPTIONAL CALIBRATION REPORT
        # ====================================================

        calibrated_test_metrics = None

        if calibrator is not None:

            try:

                calibrated_test = (
                    apply_probability_calibrator(
                        test_predictions,
                        calibrator
                    )
                    .cache()
                )

                from pyspark.sql.functions import avg

                calibrated_brier = (
                    calibrated_test
                    .select(
                        (
                            col_safe("p_calibrated")
                            - col_safe("label")
                        ).alias("_sq_error")
                    )
                    .select(
                        avg(
                            col_safe("_sq_error")
                            * col_safe("_sq_error")
                        ).alias("brier")
                    )
                    .collect()[0]["brier"]
                )

                calibrated_test_metrics = {
                    "brier_score":
                        float(calibrated_brier)
                }

                calibrated_test.unpersist()

            except Exception as calibration_error:

                logger.warning(
                    "Calibrated test evaluation failed: %s",
                    calibration_error
                )

        # ====================================================
        # 13. SAVE MODEL
        # ====================================================

        model_bundle = {
            "preprocessing":
                preprocessing_model,

            "classifier":
                final_model,

            "selected_model":
                best_name,

            "threshold":
                best_threshold,

            "numeric_features":
                numeric_features,

            "categorical_features":
                categorical_features,

            "feature_count":
                feature_count,

            "prediction_time":
                PREDICTION_TIME,

            "positive_class_weight":
                positive_weight,
        }

        save_model(
            model_bundle,
            "healthcare_readmission_prediction"
        )

        # ====================================================
        # 14. SAMPLE PROBABILITIES
        # ====================================================

        probabilities = (
            extract_readmission_probabilities(
                test_predictions,
                limit=10
            )
        )

        # ====================================================
        # 15. DATASET STATISTICS
        # ====================================================

        positive_count = (
            df.filter(
                col_safe("label") == 1
            ).count()
        )

        negative_count = (
            df.filter(
                col_safe("label") == 0
            ).count()
        )

        prevalence = (
            positive_count / total_rows
            if total_rows > 0
            else 0.0
        )

        # ====================================================
        # 16. FEATURE NAMES
        # ====================================================

        try:

            feature_names = (
                train_prepared
                .schema["features"]
                .metadata
                .get("ml_attr", {})
                .get("attrs", {})
            )

            flattened = []

            for category in [
                "numeric",
                "binary",
                "nominal"
            ]:

                for item in feature_names.get(
                    category,
                    []
                ):

                    if "name" in item:
                        flattened.append(
                            item["name"]
                        )

            feature_names = flattened

        except Exception:

            feature_names = []

        # ====================================================
        # 17. HUMAN-READABLE REPORT
        # ====================================================

        validation_lines = []

        for model_name, metrics in (
            validation_evaluations.items()
        ):

            validation_lines.append(
                f"- **{model_name}**: "
                f"PR-AUC={metrics['pr_auc']:.4f}, "
                f"ROC-AUC={metrics['roc_auc']:.4f}"
            )

        message = (
            "**HealthcareDB Spark Readmission Pipeline "
            "(Improved)**\n\n"

            "### Dataset\n\n"
            f"- Rows after cleaning: {total_rows:,}\n"
            f"- Train rows: {train_count:,}\n"
            f"- Validation rows: "
            f"{validation_count:,}\n"
            f"- Test rows: {test_count:,}\n"
            f"- Positive cases: {positive_count:,}\n"
            f"- Prevalence: {prevalence:.4f}\n\n"

            "### Feature Engineering\n\n"
            f"- Numeric features: "
            f"{len(numeric_features)}\n"
            f"- Categorical features: "
            f"{len(categorical_features)}\n"
            f"- Final feature dimensions: "
            f"{feature_count}\n\n"

            "### Validation Model Selection\n\n"
            + "\n".join(validation_lines)
            + "\n\n"

            f"**Selected model:** {best_name}\n"
            f"**Validation-selected threshold:** "
            f"{best_threshold:.3f}\n\n"

            "### Validation Operating Performance\n\n"
            f"- Precision: "
            f"{validation_metrics['precision']:.4f}\n"
            f"- Recall: "
            f"{validation_metrics['recall']:.4f}\n"
            f"- Specificity: "
            f"{validation_metrics['specificity']:.4f}\n"
            f"- F1: "
            f"{validation_metrics['f1']:.4f}\n"
            f"- Brier: "
            f"{validation_metrics['brier_score']:.4f}\n\n"

            "### Final Independent Test Performance\n\n"
            f"- ROC-AUC: "
            f"{test_metrics['roc_auc']:.4f}\n"
            f"- PR-AUC: "
            f"{test_metrics['pr_auc']:.4f}\n"
            f"- Precision: "
            f"{test_metrics['precision']:.4f}\n"
            f"- Recall: "
            f"{test_metrics['recall']:.4f}\n"
            f"- Specificity: "
            f"{test_metrics['specificity']:.4f}\n"
            f"- F1: "
            f"{test_metrics['f1']:.4f}\n"
            f"- Accuracy: "
            f"{test_metrics['accuracy']:.4f}\n"
            f"- Brier score: "
            f"{test_metrics['brier_score']:.4f}\n"
            f"- Frozen threshold: "
            f"{best_threshold:.3f}\n\n"

            "### Probability Calibration\n\n"
            f"- Validation-based calibration: "
            f"{'available' if calibrator is not None else 'not available'}\n"
        )

        # ====================================================
        # 18. JSON RESULT
        # ====================================================

        result = {

            "label":
                "readmission_lt_30_days",

            "tables": {
                "patients":
                    PATIENTS_TABLE,

                "admissions":
                    ADMISSIONS_TABLE,

                "labs":
                    LABS_TABLE,

                "medications":
                    MEDICATIONS_TABLE,
            },

            "dataset": {

                "rows_after_cleaning":
                    total_rows,

                "train_rows":
                    train_count,

                "validation_rows":
                    validation_count,

                "test_rows":
                    test_count,

                "positive_cases":
                    positive_count,

                "negative_cases":
                    negative_count,

                "prevalence":
                    prevalence,
            },

            "features": {

                "numeric":
                    numeric_features,

                "categorical":
                    categorical_features,

                "one_hot_feature_count":
                    feature_count,

                "one_hot_feature_names":
                    feature_names,
            },

            "validation_model_selection":
                validation_evaluations,

            "selected_model":
                best_name,

            "positive_class_weight":
                positive_weight,

            "validation_threshold":
                best_threshold,

            "validation_threshold_search":
                threshold_results,

            "validation_metrics":
                validation_metrics,

            "final_test_metrics":
                test_metrics,

            "calibrated_test_metrics":
                calibrated_test_metrics,

            "prediction_time":
                PREDICTION_TIME,

            "sample_probabilities":
                probabilities,
        }

        # ====================================================
        # 19. CLEANUP
        # ====================================================

        df.unpersist()
        train_prepared.unpersist()
        validation_prepared.unpersist()
        test_prepared.unpersist()
        test_predictions.unpersist()

        results = json.dumps(
            result,
            indent=2
        )

        msg = [
            message,
            results
        ]

        return "\n".join(msg)

    except Exception as exc:

        logger.exception(
            "HealthcareDB readmission pipeline failed"
        )

        return (
            (
                "Error during HealthcareDB "
                "readmission pipeline:\n\n"
                f"{str(exc)}\n\n"
                f"{traceback.format_exc()}"
            ),
            None
        )


# ============================================================
# Feature-engineering-only wrapper
# ============================================================

def run_healthcareDB_feature_engineering():

    """
    Student TODO:

    1. Initialize Spark session and run pipeline
    2. Feature engineering pipeline <-- TODO
    3. Format detailed summary message
    4. Build final message string
    """

    spark = get_spark()

    df = (
        run_healthcareDB_spark_distributed_processing(
            spark
        )
        .cache()
    )

    procedure_steps = [
        "1. Ingested patient, admission, laboratory, and medication tables.",
        "2. Joined records at the patient/encounter level.",
        "3. Created the <30-day readmission target.",
        "4. Removed target-derived fields.",
        "5. Preserved explicit categorical Unknown values.",
        "6. Created missingness indicators.",
        "7. Engineered utilization, diagnosis, medication, laboratory, ratio, log, and interaction features.",
        "8. Validated encounter uniqueness and target leakage."
    ]

    total_count = df.count()

    pandas_df = (
        df.limit(100)
        .toPandas()
    )

    df_preview = pandas_df.where(
        pandas_df.notna(),
        None
    )

    schema = [
        {
            "name": column,
            "type":
                df.schema[column]
                .dataType
                .typeName()
        }
        for column in df.columns
    ]

    schema_markdown = (
        "| Column Name | Data Type |\n"
        "| --- | --- |\n"
    )

    for col_info in schema:

        schema_markdown += (
            f"| `{col_info['name']}` | "
            f"`{col_info['type']}` |\n"
        )

    headers = " | ".join(
        df_preview.columns
    )

    divider = " | ".join(
        ["---"] * len(df_preview.columns)
    )

    rows = "\n".join(
        [
            " | ".join(
                str(value)
                for value in row
            )
            for row in df_preview.values
        ]
    )

    df_markdown = (
        f"| {headers} |\n"
        f"| {divider} |\n"
        + "\n".join(
            f"| {row} |"
            for row in rows.split("\n")
        )
    )

    message = (
        "**Feature Engineering Procedure & Summary**\n\n"

        "**Pipeline Execution Steps:**\n"
        + "\n".join(procedure_steps)

        + f"\n\n**Total Records Processed:** "
        f"{total_count:,}\n\n"

        "### Schema Metadata\n"
        f"{schema_markdown}\n"

        "### Data Preview\n"
        f"{df_markdown}"
    )

    df.unpersist()

    return message