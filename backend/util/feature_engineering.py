from sklearn.base import BaseEstimator, TransformerMixin

import pandas as pd
import numpy as np


# ================================================================
# ICD-9 DIAGNOSIS GROUPING
# ================================================================

def group_diagnosis(code):

    if pd.isna(code):
        return "__MISSING__"

    code = str(code).strip()

    if code in ["?", "", "nan", "None"]:
        return "__MISSING__"

    if code.startswith("V"):
        return "supplementary_V"

    if code.startswith("E"):
        return "external_E"

    try:
        code_num = float(code)
    except (ValueError, TypeError):
        return "other"

    if 1 <= code_num <= 139:
        return "infectious_parasitic"

    elif 140 <= code_num <= 239:
        return "neoplasms"

    elif 240 <= code_num <= 279:
        return "endocrine_metabolic"

    elif 280 <= code_num <= 289:
        return "blood_disorders"

    elif 290 <= code_num <= 319:
        return "mental_disorders"

    elif 320 <= code_num <= 389:
        return "nervous_system"

    elif 390 <= code_num <= 459:
        return "circulatory"

    elif 460 <= code_num <= 519:
        return "respiratory"

    elif 520 <= code_num <= 579:
        return "digestive"

    elif 580 <= code_num <= 629:
        return "genitourinary"

    elif 630 <= code_num <= 679:
        return "pregnancy"

    elif 680 <= code_num <= 709:
        return "skin"

    elif 710 <= code_num <= 739:
        return "musculoskeletal"

    elif 740 <= code_num <= 759:
        return "congenital"

    elif 760 <= code_num <= 779:
        return "perinatal"

    elif 780 <= code_num <= 799:
        return "symptoms"

    elif 800 <= code_num <= 999:
        return "injury_poisoning"

    return "other"


# ================================================================
# FEATURE ENGINEERING TRANSFORMER
# ================================================================

class FeatureEngineeringTransformer(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        create_diagnosis_features=False,
        create_medication_features=False,
        create_missingness_features=False,
        create_utilization_features=False,
        create_complexity_features=False,
        create_ratio_features=False,
        create_log_features=False,
        missingness_threshold=0.50
    ):

        # --------------------------------------------------------
        # Feature switches
        # --------------------------------------------------------

        self.create_diagnosis_features = create_diagnosis_features

        self.create_medication_features = create_medication_features

        self.create_missingness_features = (
            create_missingness_features
        )

        self.create_utilization_features = (
            create_utilization_features
        )

        self.create_complexity_features = (
            create_complexity_features
        )

        self.create_ratio_features = (
            create_ratio_features
        )

        self.create_log_features = (
            create_log_features
        )

        # --------------------------------------------------------
        # Missingness threshold
        # --------------------------------------------------------

        self.missingness_threshold = missingness_threshold

    # ============================================================
    # FIT
    # ============================================================

    def fit(self, X, y=None):

        X = X.copy()

        # sklearn-compatible feature names
        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        # --------------------------------------------------------
        # Medication columns
        # --------------------------------------------------------

        medication_features = [
            "metformin",
            "repaglinide",
            "nateglinide",
            "chlorpropamide",
            "glimepiride",
            "acetohexamide",
            "glipizide",
            "glyburide",
            "tolbutamide",
            "pioglitazone",
            "rosiglitazone",
            "acarbose",
            "miglitol",
            "troglitazone",
            "tolazamide",
            "insulin",
            "glyburide-metformin",
            "glipizide-metformin",
            "glimepiride-pioglitazone",
            "metformin-rosiglitazone",
            "metformin-pioglitazone"
        ]

        self.medication_features_ = [
            c for c in medication_features
            if c in X.columns
        ]

        # --------------------------------------------------------
        # Missingness columns
        # --------------------------------------------------------

        missing_features = [
            "race",
            "payer_code",
            "medical_specialty",
            "diag_1",
            "diag_2",
            "diag_3",
            "A1Cresult",
            "max_glu_serum"
        ]

        self.missing_features_ = [
            c for c in missing_features
            if c in X.columns
        ]

        # --------------------------------------------------------
        # Count features
        # --------------------------------------------------------

        count_features = [
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "num_medications",
            "num_lab_procedures",
            "num_procedures",
            "number_diagnoses"
        ]

        self.count_features_ = [
            c for c in count_features
            if c in X.columns
        ]

        # --------------------------------------------------------
        # Determine highly missing columns
        # --------------------------------------------------------

        self.missingness_rates_ = X.isna().mean()

        self.high_missing_columns_ = (
            self.missingness_rates_[
                self.missingness_rates_
                >= self.missingness_threshold
            ]
            .index
            .tolist()
        )

        return self

    # ============================================================
    # TRANSFORM
    # ============================================================

    def transform(self, X):

        X = X.copy()

        # ========================================================
        # B. DIAGNOSIS FEATURES
        # ========================================================

        if self.create_diagnosis_features:

            for col in [
                "diag_1",
                "diag_2",
                "diag_3"
            ]:

                if col in X.columns:

                    X[f"{col}_group"] = (
                        X[col]
                        .apply(group_diagnosis)
                        .astype(str)
                    )

        # ========================================================
        # C. MEDICATION FEATURES
        # ========================================================

        if self.create_medication_features:

            meds = self.medication_features_

            if meds:

                X["num_active_diabetes_meds"] = (
                    X[meds] != "No"
                ).sum(axis=1).astype("int16")

                X["num_med_up"] = (
                    X[meds] == "Up"
                ).sum(axis=1).astype("int16")

                X["num_med_down"] = (
                    X[meds] == "Down"
                ).sum(axis=1).astype("int16")

                X["num_med_changes"] = (
                    X[meds]
                    .isin(["Up", "Down"])
                ).sum(axis=1).astype("int16")

                X["num_med_steady"] = (
                    X[meds] == "Steady"
                ).sum(axis=1).astype("int16")

                X["num_med_not_prescribed"] = (
                    X[meds] == "No"
                ).sum(axis=1).astype("int16")

                X["any_med_adjustment"] = (
                    X["num_med_changes"] > 0
                ).astype("int8")

        # ========================================================
        # D. MISSINGNESS FEATURES
        # ========================================================

        if self.create_missingness_features:

            for col in self.missing_features_:

                X[f"{col}_missing"] = (
                    X[col]
                    .isna()
                    .astype("int8")
                )

        # ========================================================
        # E. UTILIZATION FEATURES
        # ========================================================

        if self.create_utilization_features:

            required = [
                "number_outpatient",
                "number_emergency",
                "number_inpatient"
            ]

            if all(
                col in X.columns
                for col in required
            ):

                outpatient = pd.to_numeric(
                    X["number_outpatient"],
                    errors="coerce"
                ).fillna(0)

                emergency = pd.to_numeric(
                    X["number_emergency"],
                    errors="coerce"
                ).fillna(0)

                inpatient = pd.to_numeric(
                    X["number_inpatient"],
                    errors="coerce"
                ).fillna(0)

                # Total previous visits

                X["total_prior_visits"] = (
                    outpatient
                    + emergency
                    + inpatient
                )

                # Acute previous visits

                X["acute_prior_visits"] = (
                    emergency
                    + inpatient
                )

                # Binary indicators

                X["has_prior_outpatient"] = (
                    outpatient > 0
                ).astype("int8")

                X["has_prior_emergency"] = (
                    emergency > 0
                ).astype("int8")

                X["has_prior_inpatient"] = (
                    inpatient > 0
                ).astype("int8")

                # Inpatient utilization level

                X["prior_inpatient_level"] = (
                    pd.cut(
                        inpatient,
                        bins=[
                            -1,
                            0,
                            1,
                            2,
                            np.inf
                        ],
                        labels=[
                            "0",
                            "1",
                            "2",
                            "3+"
                        ]
                    )
                    .astype("object")
                )

                # High utilization

                X["many_prior_visits"] = (
                    X["total_prior_visits"] >= 3
                ).astype("int8")

                X["high_acute_utilization"] = (
                    X["acute_prior_visits"] >= 2
                ).astype("int8")

        # ========================================================
        # F. COMPLEXITY FEATURES
        # ========================================================

        if self.create_complexity_features:

            numeric_columns = [
                "time_in_hospital",
                "num_lab_procedures",
                "num_procedures",
                "num_medications",
                "number_diagnoses"
            ]

            for col in numeric_columns:

                if col in X.columns:

                    X[col] = pd.to_numeric(
                        X[col],
                        errors="coerce"
                    )

            # ----------------------------------------------------
            # Treatment complexity
            # ----------------------------------------------------

            if all(
                c in X.columns
                for c in [
                    "num_lab_procedures",
                    "num_procedures",
                    "num_medications"
                ]
            ):

                X["treatment_complexity"] = (
                    X["num_lab_procedures"].fillna(0)
                    + X["num_procedures"].fillna(0)
                    + X["num_medications"].fillna(0)
                )

            # ----------------------------------------------------
            # Clinical complexity
            # ----------------------------------------------------

            if all(
                c in X.columns
                for c in [
                    "number_diagnoses",
                    "num_procedures"
                ]
            ):

                X["clinical_complexity"] = (
                    X["number_diagnoses"].fillna(0)
                    + X["num_procedures"].fillna(0)
                )

            # ----------------------------------------------------
            # Medication-diagnosis burden
            # ----------------------------------------------------

            if all(
                c in X.columns
                for c in [
                    "number_diagnoses",
                    "num_medications"
                ]
            ):

                X["medication_diagnosis_burden"] = (
                    X["number_diagnoses"].fillna(0)
                    * X["num_medications"].fillna(0)
                )

            # ----------------------------------------------------
            # Interactions
            # ----------------------------------------------------

            if all(
                c in X.columns
                for c in [
                    "number_inpatient",
                    "number_diagnoses"
                ]
            ):

                X["inpatient_x_diagnoses"] = (
                    X["number_inpatient"].fillna(0)
                    * X["number_diagnoses"].fillna(0)
                )

            if all(
                c in X.columns
                for c in [
                    "number_inpatient",
                    "num_medications"
                ]
            ):

                X["inpatient_x_medications"] = (
                    X["number_inpatient"].fillna(0)
                    * X["num_medications"].fillna(0)
                )

            if all(
                c in X.columns
                for c in [
                    "time_in_hospital",
                    "number_diagnoses"
                ]
            ):

                X["stay_x_diagnoses"] = (
                    X["time_in_hospital"].fillna(0)
                    * X["number_diagnoses"].fillna(0)
                )

            # ----------------------------------------------------
            # Threshold indicators
            # ----------------------------------------------------

            if "time_in_hospital" in X.columns:

                X["long_stay"] = (
                    X["time_in_hospital"] >= 7
                ).astype("int8")

            if "number_diagnoses" in X.columns:

                X["many_diagnoses"] = (
                    X["number_diagnoses"] >= 8
                ).astype("int8")

            if "num_medications" in X.columns:

                X["many_medications"] = (
                    X["num_medications"] >= 15
                ).astype("int8")

        # ========================================================
        # G. RATIO / INTENSITY FEATURES
        # ========================================================

        if self.create_ratio_features:

            # ----------------------------------------------------
            # Utilization ratios
            # ----------------------------------------------------

            required = [
                "number_outpatient",
                "number_emergency",
                "number_inpatient"
            ]

            if all(
                c in X.columns
                for c in required
            ):

                outpatient = pd.to_numeric(
                    X["number_outpatient"],
                    errors="coerce"
                ).fillna(0)

                emergency = pd.to_numeric(
                    X["number_emergency"],
                    errors="coerce"
                ).fillna(0)

                inpatient = pd.to_numeric(
                    X["number_inpatient"],
                    errors="coerce"
                ).fillna(0)

                total = (
                    outpatient
                    + emergency
                    + inpatient
                )

                acute = (
                    emergency
                    + inpatient
                )

                X["acute_visit_ratio"] = (
                    acute / (total + 1)
                )

                X["inpatient_visit_ratio"] = (
                    inpatient / (total + 1)
                )

                X["emergency_visit_ratio"] = (
                    emergency / (total + 1)
                )

            # ----------------------------------------------------
            # Treatment intensity
            # ----------------------------------------------------

            if "time_in_hospital" in X.columns:

                stay = pd.to_numeric(
                    X["time_in_hospital"],
                    errors="coerce"
                ).clip(lower=1)

                if "num_medications" in X.columns:

                    X["medications_per_day"] = (
                        pd.to_numeric(
                            X["num_medications"],
                            errors="coerce"
                        )
                        / stay
                    )

                if "num_lab_procedures" in X.columns:

                    X["labs_per_day"] = (
                        pd.to_numeric(
                            X["num_lab_procedures"],
                            errors="coerce"
                        )
                        / stay
                    )

                if "num_procedures" in X.columns:

                    X["procedures_per_day"] = (
                        pd.to_numeric(
                            X["num_procedures"],
                            errors="coerce"
                        )
                        / stay
                    )

                if "number_diagnoses" in X.columns:

                    X["diagnoses_per_day"] = (
                        pd.to_numeric(
                            X["number_diagnoses"],
                            errors="coerce"
                        )
                        / stay
                    )

        # ========================================================
        # H. LOG FEATURES
        # ========================================================

        if self.create_log_features:

            for col in self.count_features_:

                if col in X.columns:

                    values = pd.to_numeric(
                        X[col],
                        errors="coerce"
                    )

                    values = values.clip(lower=0)

                    X[f"{col}_log"] = (
                        np.log1p(values)
                    )

        return X
    
    # ============================================================
    # FEATURE NAMES
    # ============================================================

    def get_feature_names_out(
        self,
        input_features=None
    ):

        if input_features is None:

            input_features = (
                self.feature_names_in_
            )

        output_features = list(
            input_features
        )

        # --------------------------------------------------------
        # Diagnosis
        # --------------------------------------------------------

        if self.create_diagnosis_features:

            for col in [
                "diag_1",
                "diag_2",
                "diag_3"
            ]:

                if col in input_features:

                    output_features.append(
                        f"{col}_group"
                    )

        # --------------------------------------------------------
        # Medication
        # --------------------------------------------------------

        if self.create_medication_features:

            output_features.extend([
                "num_active_diabetes_meds",
                "num_med_up",
                "num_med_down",
                "num_med_changes",
                "num_med_steady",
                "num_med_not_prescribed",
                "any_med_adjustment"
            ])

        # --------------------------------------------------------
        # Missingness
        # --------------------------------------------------------

        if self.create_missingness_features:

            output_features.extend([
                f"{c}_missing"
                for c in self.missing_features_
            ])

        # --------------------------------------------------------
        # Utilization
        # --------------------------------------------------------

        if self.create_utilization_features:

            output_features.extend([
                "total_prior_visits",
                "acute_prior_visits",
                "has_prior_outpatient",
                "has_prior_emergency",
                "has_prior_inpatient",
                "prior_inpatient_level",
                "many_prior_visits",
                "high_acute_utilization"
            ])

        # --------------------------------------------------------
        # Complexity
        # --------------------------------------------------------

        if self.create_complexity_features:

            output_features.extend([
                "treatment_complexity",
                "clinical_complexity",
                "medication_diagnosis_burden",
                "inpatient_x_diagnoses",
                "inpatient_x_medications",
                "stay_x_diagnoses",
                "long_stay",
                "many_diagnoses",
                "many_medications"
            ])

        # --------------------------------------------------------
        # Ratios
        # --------------------------------------------------------

        if self.create_ratio_features:

            output_features.extend([
                "acute_visit_ratio",
                "inpatient_visit_ratio",
                "emergency_visit_ratio",
                "medications_per_day",
                "labs_per_day",
                "procedures_per_day",
                "diagnoses_per_day"
            ])

        # --------------------------------------------------------
        # Log features
        # --------------------------------------------------------

        if self.create_log_features:

            output_features.extend([
                f"{c}_log"
                for c in self.count_features_
            ])

        # --------------------------------------------------------
        # Remove duplicates
        # --------------------------------------------------------

        output_features = list(
            dict.fromkeys(output_features)
        )

        return np.asarray(
            output_features,
            dtype=object
        )
