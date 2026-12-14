import logging
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, r2_score

logger = logging.getLogger("datadesk.feature_analysis")


class FeatureAnalysisService:
    def __init__(self, max_sample_rows=5000):
        self.max_sample_rows = max_sample_rows

    def load_dataframe(self, file_path):
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset '{path.name}' not found.")

        ext = path.suffix.lower()
        if ext == ".csv":
            df = pd.read_csv(path, nrows=self.max_sample_rows, encoding="utf-8", on_bad_lines="skip")
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(path, nrows=self.max_sample_rows)
        elif ext in {".json", ".jsonl"}:
            try:
                df = pd.read_json(path)
            except Exception:
                import json
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    first_val = next(iter(data.values())) if data else {}
                    if isinstance(first_val, list):
                        df = pd.DataFrame(first_val)
                    else:
                        df = pd.json_normalize(data)
                elif isinstance(data, list):
                    df = pd.json_normalize(data)
                else:
                    df = pd.DataFrame([data])
        else:
            raise ValueError(f"Unsupported file format '{ext}' for feature analysis.")

        df.columns = [str(col).strip() for col in df.columns]
        return df

    def _is_identifier_column(self, col_name, series, total_rows):
        col_lower = str(col_name).lower().strip()
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        if unique_count == 0:
            return True

        # True unique identifiers
        strong_id_names = {"patient_nbr", "patient_id", "encounter_id", "encounter", "mrn", "row_id", "record_id", "id", "uuid", "guid", "ssn", "user_id", "customer_id"}
        if col_lower in strong_id_names:
            return True

        is_id_suffix = any(col_lower.endswith(sfx) for sfx in ["_id", "_nbr", "_num", "_key"])
        # If it has an ID suffix AND high cardinality (>40 unique values or >30% unique rows)
        if is_id_suffix and (unique_count > 40 or (total_rows > 0 and (unique_count / total_rows) >= 0.30)):
            return True

        # Very high cardinality non-continuous or index-like column
        if total_rows > 30 and (unique_count / total_rows >= 0.85):
            return True

        return False

    def get_candidate_targets(self, dataset_or_df):
        if isinstance(dataset_or_df, (str, Path)):
            df = self.load_dataframe(dataset_or_df)
        else:
            df = dataset_or_df

        candidates = []
        total_rows = len(df)
        for col in df.columns:
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            unique_count = int(non_null.nunique())
            col_lower = str(col).lower()
            is_id = self._is_identifier_column(col, non_null, total_rows)

            is_likely_target = any(
                term in col_lower
                for term in ["target", "label", "outcome", "class", "disease", "readmit", "status", "churn", "diagnosis", "admit"]
            ) and not is_id

            if unique_count == 2:
                task_type = "binary_classification"
            elif unique_count <= 10:
                task_type = "multiclass_classification"
            elif pd.api.types.is_numeric_dtype(non_null) and unique_count > 10 and not is_id:
                task_type = "regression"
            else:
                task_type = "multiclass_classification" if unique_count <= 25 else "high_cardinality"

            candidates.append({
                "name": col,
                "column": col,
                "type": task_type,
                "task_type": task_type,
                "unique_values": unique_count,
                "sample_values": [str(v) for v in non_null.unique()[:5]],
                "is_likely_target": is_likely_target,
                "is_recommended": is_likely_target,
                "is_identifier": is_id,
            })

        candidates.sort(key=lambda c: (not c["is_likely_target"], c["is_identifier"], c["unique_values"] > 25, c["name"]))
        return candidates

    def get_candidate_features(self, dataset_or_df, target_column=None):
        if isinstance(dataset_or_df, (str, Path)):
            df = self.load_dataframe(dataset_or_df)
        else:
            df = dataset_or_df

        total_rows = len(df)
        features = []
        for col in df.columns:
            if target_column and col == target_column:
                continue
            non_null = df[col].dropna()
            if len(non_null) == 0:
                continue
            unique_count = int(non_null.nunique())
            is_id = self._is_identifier_column(col, non_null, total_rows)

            series_num = pd.to_numeric(non_null, errors="coerce")
            is_num = (series_num.notnull().sum() / len(non_null)) >= 0.7 and not is_id

            data_type = "Identifier" if is_id else ("Numeric" if is_num else "Categorical")

            features.append({
                "name": col,
                "column": col,
                "data_type": data_type,
                "type": data_type,
                "is_identifier": is_id,
                "is_recommended": not is_id,
                "unique_values": unique_count,
                "missing_count": int(df[col].isnull().sum()),
            })

        features.sort(key=lambda f: (f["is_identifier"], f["name"]))
        return features

    def analyze(self, file_path, target_column=None, selected_features=None):
        df = self.load_dataframe(file_path)
        if df.empty:
            raise ValueError("The dataset contains no records.")

        candidates = self.get_candidate_targets(df)
        if not candidates:
            raise ValueError("No valid columns found for analysis.")

        if not target_column or target_column not in df.columns:
            target_column = candidates[0]["column"]

        target_info = next((c for c in candidates if c["column"] == target_column), candidates[0])
        task_type = target_info["task_type"]
        is_classification = "classification" in task_type

        valid_df = df.dropna(subset=[target_column]).copy()
        if len(valid_df) < 5:
            raise ValueError(f"Insufficient valid rows for target '{target_column}'.")

        all_candidate_features = self.get_candidate_features(valid_df, target_column)
        available_features = [c["name"] for c in all_candidate_features]

        if selected_features and len(selected_features) > 0:
            features = [c for c in selected_features if c in available_features]
        else:
            # Default to recommended non-identifier features
            recommended = [c["name"] for c in all_candidate_features if c["is_recommended"]]
            features = recommended if recommended else available_features

        if not features:
            raise ValueError("No features available for analysis.")

        numeric_features = []
        categorical_features = []
        for feat in features:
            feat_info = next((f for f in all_candidate_features if f["name"] == feat), None)
            is_id = feat_info["is_identifier"] if feat_info else False
            series = pd.to_numeric(valid_df[feat], errors="coerce")
            if not is_id and (series.notnull().sum() / len(valid_df) >= 0.7):
                numeric_features.append(feat)
                valid_df[feat] = series
            else:
                categorical_features.append(feat)

        distributions = self._compute_distributions(valid_df, target_column, numeric_features, categorical_features, is_classification)
        correlations = self._compute_correlations(valid_df, target_column, numeric_features)
        mutual_info = self._compute_mutual_information(valid_df, target_column, features, numeric_features, is_classification)
        single_feature_models = self._compute_single_feature_predictions(valid_df, target_column, features, numeric_features, is_classification)
        integrated = self._compute_integrated_results(features, numeric_features, categorical_features, correlations, mutual_info, single_feature_models, all_candidate_features)

        return {
            "status": "success",
            "dataset_filename": Path(file_path).name,
            "target_column": target_column,
            "task_type": task_type,
            "is_classification": is_classification,
            "total_rows": len(valid_df),
            "total_features": len(features),
            "selected_features": features,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "candidate_targets": candidates,
            "candidate_features": all_candidate_features,
            "distributions": distributions,
            "distribution_comparison": distributions,
            "correlation_analysis": correlations,
            "mutual_information": mutual_info,
            "single_feature_predictions": single_feature_models,
            "integrated_results": integrated,
        }

    def _compute_distributions(self, df, target_col, numeric_features, categorical_features, is_classification):
        distributions = {
            "target_groups": [str(g) for g in df[target_col].dropna().unique()[:6]],
            "numerical": {},
            "categorical": {},
        }

        if not is_classification:
            try:
                group_series = pd.qcut(df[target_col], q=3, labels=["Low", "Medium", "High"], duplicates="drop")
            except Exception:
                group_series = pd.cut(df[target_col], bins=3, labels=["Low", "Medium", "High"])
            df["_target_group"] = group_series.astype(str)
            target_groups = [g for g in df["_target_group"].unique() if g != "nan"]
            distributions["target_groups"] = target_groups
        else:
            df["_target_group"] = df[target_col].astype(str)
            target_groups = distributions["target_groups"]

        for feat in numeric_features:
            feat_series = df[feat].dropna()
            if len(feat_series) == 0:
                continue

            global_min = float(feat_series.min())
            global_max = float(feat_series.max())
            if math.isclose(global_min, global_max):
                global_max += 1.0

            group_violins = []
            for group_val in target_groups:
                subset = df[df["_target_group"] == str(group_val)][feat].dropna().values
                if len(subset) == 0:
                    continue

                q25, median_val, q75 = np.percentile(subset, [25, 50, 75])
                min_val = float(np.min(subset))
                max_val = float(np.max(subset))
                mean_val = float(np.mean(subset))
                std_val = float(np.std(subset))

                density_points = []
                if len(subset) >= 3 and std_val > 1e-6:
                    try:
                        kde = stats.gaussian_kde(subset)
                        eval_points = np.linspace(min_val, max_val, 25)
                        densities = kde(eval_points)
                        max_d = np.max(densities) if np.max(densities) > 0 else 1.0
                        norm_densities = (densities / max_d).tolist()
                        density_points = [
                            {"y": round(float(y_val), 3), "density": round(float(d_val), 4)}
                            for y_val, d_val in zip(eval_points, norm_densities)
                        ]
                    except Exception:
                        density_points = []

                group_violins.append({
                    "group": str(group_val),
                    "count": int(len(subset)),
                    "min": round(min_val, 3),
                    "q25": round(float(q25), 3),
                    "median": round(float(median_val), 3),
                    "q75": round(float(q75), 3),
                    "max": round(max_val, 3),
                    "mean": round(mean_val, 3),
                    "std": round(std_val, 3),
                    "density_points": density_points,
                })

            group_dict = {}
            for v in group_violins:
                v["kde"] = [{"x": pt["y"], "density": pt["density"]} for pt in v["density_points"]]
                group_dict[v["group"]] = v

            distributions["numerical"][feat] = group_dict

        for feat in categorical_features:
            subset_df = df[[feat, "_target_group"]].dropna()
            if len(subset_df) == 0:
                continue

            top_cats = subset_df[feat].value_counts().head(8).index.tolist()
            crosstab = pd.crosstab(subset_df[feat], subset_df["_target_group"], normalize="index") * 100

            cat_dict = {}
            for cat in top_cats:
                cat_dict[str(cat)] = {}
                for g in target_groups:
                    pct = float(crosstab.loc[cat, str(g)]) if cat in crosstab.index and str(g) in crosstab.columns else 0.0
                    cat_dict[str(cat)][str(g)] = round(pct, 1)

            distributions["categorical"][feat] = cat_dict

        return distributions

    def _compute_correlations(self, df, target_col, numeric_features):
        target_series = pd.to_numeric(df[target_col], errors="coerce")
        num_cols = [col for col in numeric_features if col in df.columns]

        include_target_in_matrix = target_series.notnull().sum() / len(df) >= 0.7
        matrix_cols = list(num_cols)
        if include_target_in_matrix and target_col not in matrix_cols:
            matrix_cols.append(target_col)

        if not matrix_cols:
            return {
                "features": [],
                "columns": [],
                "matrix": {},
                "sorted_correlations": [],
                "target_correlations": [],
            }

        sub_df = df[matrix_cols].apply(pd.to_numeric, errors="coerce")
        corr_matrix = sub_df.corr(method="pearson").fillna(0.0)

        matrix_dict = {}
        for c1 in matrix_cols:
            matrix_dict[c1] = {}
            for c2 in matrix_cols:
                val = float(corr_matrix.loc[c1, c2])
                matrix_dict[c1][c2] = 0.0 if math.isnan(val) else round(val, 3)

        sorted_corrs = []
        if include_target_in_matrix and target_col in corr_matrix.columns:
            for feat in num_cols:
                r_val = float(corr_matrix.loc[feat, target_col])
                if not math.isnan(r_val):
                    sorted_corrs.append({
                        "feature": feat,
                        "correlation": round(r_val, 4),
                        "pearson": round(r_val, 4),
                        "abs_correlation": round(abs(r_val), 4),
                        "direction": "positive" if r_val >= 0 else "negative",
                    })
            sorted_corrs.sort(key=lambda item: item["abs_correlation"], reverse=True)
        else:
            try:
                target_encoded = pd.factorize(df[target_col])[0]
                for feat in num_cols:
                    feat_vals = sub_df[feat].fillna(sub_df[feat].median()).values
                    r_val, _ = stats.pearsonr(feat_vals, target_encoded)
                    if not math.isnan(r_val):
                        sorted_corrs.append({
                            "feature": feat,
                            "correlation": round(float(r_val), 4),
                            "pearson": round(float(r_val), 4),
                            "abs_correlation": round(float(abs(r_val)), 4),
                            "direction": "positive" if r_val >= 0 else "negative",
                        })
                sorted_corrs.sort(key=lambda item: item["abs_correlation"], reverse=True)
            except Exception:
                sorted_corrs = []

        return {
            "features": matrix_cols,
            "columns": matrix_cols,
            "matrix": matrix_dict,
            "sorted_correlations": sorted_corrs,
            "target_correlations": sorted_corrs,
        }

    def _compute_mutual_information(self, df, target_col, features, numeric_features, is_classification):
        X_df = pd.DataFrame(index=df.index)
        discrete_mask = []

        for feat in features:
            series = pd.to_numeric(df[feat], errors="coerce")
            if feat in numeric_features and series.notnull().sum() / len(df) >= 0.7:
                X_df[feat] = series.fillna(series.median())
                discrete_mask.append(False)
            else:
                encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                encoded = encoder.fit_transform(df[[feat]].astype(str))
                X_df[feat] = encoded.flatten()
                discrete_mask.append(True)

        y_raw = df[target_col]
        if is_classification:
            y = pd.factorize(y_raw)[0]
            mi_func = mutual_info_classif
        else:
            y = pd.to_numeric(y_raw, errors="coerce").fillna(0).values
            mi_func = mutual_info_regression

        try:
            mi_scores = mi_func(
                X_df.values,
                y,
                discrete_features=discrete_mask,
                random_state=42,
                n_neighbors=3,
            )
        except Exception as e:
            logger.exception("Mutual information calculation failed: %s", e)
            mi_scores = np.zeros(len(features))

        max_score = float(np.max(mi_scores)) if len(mi_scores) > 0 and np.max(mi_scores) > 0 else 1.0

        results = []
        for feat, score in zip(features, mi_scores):
            score_val = float(score) if not math.isnan(score) else 0.0
            norm_score = min(1.0, score_val / max_score) if max_score > 0 else 0.0
            feat_type = "Numeric" if feat in numeric_features else "Categorical"
            results.append({
                "feature": feat,
                "type": feat_type,
                "data_type": feat_type,
                "mutual_info_score": round(score_val, 4),
                "normalized_score": round(norm_score, 4),
                "percentage": round(norm_score * 100, 1),
            })

        results.sort(key=lambda r: r["mutual_info_score"], reverse=True)
        return {
            "rankings": results,
            "max_score": round(max_score, 4),
        }

    def _compute_single_feature_predictions(self, df, target_col, features, numeric_features, is_classification):
        results = []

        y_raw = df[target_col]
        if is_classification:
            y, class_labels = pd.factorize(y_raw)
            unique_classes = len(np.unique(y))
            majority_count = max(pd.Series(y).value_counts())
            baseline_score = majority_count / len(y)
            baseline_metric_name = "Accuracy"
        else:
            y = pd.to_numeric(y_raw, errors="coerce").fillna(0).values
            unique_classes = 0
            baseline_score = 0.0
            baseline_metric_name = "R² Score"

        n_splits = min(5, max(2, len(df) // 10))

        for feat in features:
            is_numeric = feat in numeric_features
            series = pd.to_numeric(df[feat], errors="coerce")
            if is_numeric and series.notnull().sum() / len(df) >= 0.7:
                x = series.fillna(series.median()).values.reshape(-1, 1)
            else:
                x = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(df[[feat]].astype(str))

            if is_classification:
                model = LogisticRegression(max_iter=300, random_state=42) if is_numeric else DecisionTreeClassifier(max_depth=4, random_state=42)
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                try:
                    acc_scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
                    mean_acc = float(np.mean(acc_scores))
                except Exception:
                    mean_acc = baseline_score

                roc_auc = None
                if unique_classes == 2:
                    try:
                        auc_scores = cross_val_score(model, x, y, cv=cv, scoring="roc_auc")
                        roc_auc = round(float(np.mean(auc_scores)), 4)
                    except Exception:
                        roc_auc = 0.500
                elif unique_classes > 2:
                    try:
                        auc_scores = cross_val_score(model, x, y, cv=cv, scoring="roc_auc_ovr_weighted")
                        roc_auc = round(float(np.mean(auc_scores)), 4)
                    except Exception:
                        try:
                            auc_scores = cross_val_score(model, x, y, cv=cv, scoring="roc_auc_ovr")
                            roc_auc = round(float(np.mean(auc_scores)), 4)
                        except Exception:
                            roc_auc = round(1.0 / unique_classes, 3)

                try:
                    f1_scores = cross_val_score(model, x, y, cv=cv, scoring="f1_weighted")
                    mean_f1 = round(float(np.mean(f1_scores)), 4)
                except Exception:
                    mean_f1 = 0.0

                delta = round((mean_acc - baseline_score) * 100, 2)
                if mean_acc >= 0.75 or delta >= 15.0 or (roc_auc and roc_auc >= 0.75):
                    rating = "Strong"
                    rating_badge = "metric-badge-high"
                elif mean_acc >= 0.60 or delta >= 5.0 or (roc_auc and roc_auc >= 0.60):
                    rating = "Moderate"
                    rating_badge = "metric-badge-med"
                else:
                    rating = "Weak"
                    rating_badge = "metric-badge-low"

                explanation = f"CV Accuracy is {round(mean_acc*100, 1)}% ({delta:+.1f}% vs baseline {round(baseline_score*100, 1)}%). Model: {model.__class__.__name__}."

                metrics = {
                    "cv_accuracy": round(mean_acc, 4),
                    "roc_auc": roc_auc,
                    "f1_score": mean_f1,
                }
                results.append({
                    "feature": feat,
                    "type": "Numeric" if is_numeric else "Categorical",
                    "model_type": "Logistic Regression" if is_numeric else "Decision Tree",
                    "accuracy": round(mean_acc, 4),
                    "cv_accuracy": round(mean_acc, 4),
                    "roc_auc": roc_auc,
                    "f1_score": mean_f1,
                    "rating": rating,
                    "rating_badge": rating_badge,
                    "rating_explanation": explanation,
                    "metrics": metrics,
                    "primary_metric": round(mean_acc, 4),
                    "primary_metric_name": "Accuracy",
                    "delta_vs_baseline": delta,
                })
            else:
                model = Ridge(alpha=1.0) if is_numeric else DecisionTreeRegressor(max_depth=4, random_state=42)
                cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                try:
                    r2_scores = cross_val_score(model, x, y, cv=cv, scoring="r2")
                    mean_r2 = float(np.mean(r2_scores))
                except Exception:
                    mean_r2 = 0.0

                try:
                    mae_scores = cross_val_score(model, x, y, cv=cv, scoring="neg_mean_absolute_error")
                    mean_mae = round(float(-np.mean(mae_scores)), 3)
                except Exception:
                    mean_mae = 0.0

                if mean_r2 >= 0.50:
                    rating = "Strong"
                    rating_badge = "metric-badge-high"
                elif mean_r2 >= 0.15:
                    rating = "Moderate"
                    rating_badge = "metric-badge-med"
                else:
                    rating = "Weak"
                    rating_badge = "metric-badge-low"

                explanation = f"R² score is {round(mean_r2, 3)} (explains {max(0, round(mean_r2*100, 1))}% variance). Model: {model.__class__.__name__}."

                metrics = {
                    "cv_r2": round(mean_r2, 4),
                    "cv_mae": mean_mae,
                    "cv_rmse": 0.0,
                }
                results.append({
                    "feature": feat,
                    "type": "Numeric" if is_numeric else "Categorical",
                    "model_type": "Ridge Regression" if is_numeric else "Decision Tree Regressor",
                    "r2_score": round(mean_r2, 4),
                    "cv_r2": round(mean_r2, 4),
                    "mae": mean_mae,
                    "cv_mae": mean_mae,
                    "rating": rating,
                    "rating_badge": rating_badge,
                    "rating_explanation": explanation,
                    "metrics": metrics,
                    "primary_metric": round(max(0.0, mean_r2), 4),
                    "primary_metric_name": "R² Score",
                    "delta_vs_baseline": round(mean_r2 * 100, 2),
                })

        results.sort(key=lambda r: r["primary_metric"], reverse=True)

        return {
            "baseline_score": round(baseline_score, 4),
            "baseline_metric_name": baseline_metric_name,
            "rankings": results,
            "features": results,
            "models": results,
        }

    def _compute_integrated_results(self, features, numeric_features, categorical_features, correlations, mutual_info, single_predictions, all_candidate_features=None):
        corr_map = {item["feature"]: item["abs_correlation"] for item in correlations.get("sorted_correlations", [])}
        mi_map = {item["feature"]: item["normalized_score"] for item in mutual_info.get("rankings", [])}
        mi_raw_map = {item["feature"]: item["mutual_info_score"] for item in mutual_info.get("rankings", [])}
        pred_map = {item["feature"]: item["primary_metric"] for item in single_predictions.get("rankings", [])}

        id_set = set()
        if all_candidate_features:
            for c in all_candidate_features:
                if c.get("is_identifier"):
                    id_set.add(c["name"])

        integrated_rows = []
        for feat in features:
            feat_type = "Numeric" if feat in numeric_features else "Categorical"
            is_id = feat in id_set
            corr_val = corr_map.get(feat, 0.0)
            mi_norm = mi_map.get(feat, 0.0)
            mi_raw = mi_raw_map.get(feat, 0.0)
            pred_val = pred_map.get(feat, 0.0)

            composite_score = (corr_val * 0.30) + (mi_norm * 0.35) + (pred_val * 0.35)
            composite_percent = round(composite_score * 100, 1)

            if is_id:
                driver_cat = "ID / Identifier"
            elif composite_percent >= 60:
                driver_cat = "Strong Driver"
            elif composite_percent >= 35:
                driver_cat = "Moderate"
            else:
                driver_cat = "Weak / Noise"

            integrated_rows.append({
                "feature": feat,
                "type": feat_type,
                "feature_type": feat_type,
                "is_identifier": is_id,
                "correlation_abs": round(corr_val, 4),
                "correlation_score": round(corr_val, 4),
                "correlation_percent": round(corr_val * 100, 1),
                "mutual_info_norm": round(mi_norm, 4),
                "mutual_info_raw": round(mi_raw, 4),
                "mutual_info_score": round(mi_raw, 4),
                "mutual_info_percent": round(mi_norm * 100, 1),
                "prediction_metric": round(pred_val, 4),
                "model_predictive_score": round(pred_val * 100, 1),
                "composite_score": composite_percent,
                "composite_percent": composite_percent,
                "driver_category": driver_cat,
            })

        integrated_rows.sort(key=lambda r: (r["is_identifier"], -r["composite_percent"]))

        for rank, row in enumerate(integrated_rows, start=1):
            row["rank"] = rank

        top_drivers = [r for r in integrated_rows if not r.get("is_identifier")][:3]
        if not top_drivers:
            top_drivers = integrated_rows[:3]

        return {
            "summary_table": integrated_rows,
            "composite_rankings": integrated_rows,
            "top_drivers": top_drivers,
            "top_features": [r["feature"] for r in integrated_rows if not r.get("is_identifier")][:5],
        }
