import pytest
import pandas as pd
import numpy as np
from services.feature_analysis_service import FeatureAnalysisService

def test_identifier_detection():
    service = FeatureAnalysisService()
    df = pd.DataFrame({
        "encounter_id": list(range(100, 200)),
        "patient_nbr": [f"P{i}" for i in range(100)],
        "age": np.random.randint(20, 80, size=100),
        "admission_type_id": np.random.choice([1, 2, 3], size=100),
        "readmitted": np.random.choice(["<30", ">30", "NO"], size=100)
    })
    
    features = service.get_candidate_features(df, target_column="readmitted")
    feat_map = {f["name"]: f for f in features}
    
    assert feat_map["encounter_id"]["is_identifier"] is True
    assert feat_map["encounter_id"]["is_recommended"] is False
    assert feat_map["patient_nbr"]["is_identifier"] is True
    assert feat_map["patient_nbr"]["is_recommended"] is False
    assert feat_map["age"]["is_identifier"] is False
    assert feat_map["age"]["is_recommended"] is True
    assert feat_map["admission_type_id"]["is_identifier"] is False

def test_multiclass_roc_auc_and_analysis(tmp_path):
    service = FeatureAnalysisService()
    np.random.seed(42)
    df = pd.DataFrame({
        "patient_nbr": list(range(1000, 1100)),
        "time_in_hospital": np.random.randint(1, 14, size=100),
        "num_medications": np.random.randint(1, 30, size=100),
        "medical_specialty": np.random.choice(["Cardiology", "InternalMedicine", "FamilyPractice"], size=100),
        "readmitted": np.random.choice(["<30", ">30", "NO"], size=100)
    })
    
    csv_file = tmp_path / "test_diabetes.csv"
    df.to_csv(csv_file, index=False)
    
    result = service.analyze(str(csv_file), target_column="readmitted")
    
    assert result["status"] == "success"
    # By default, patient_nbr should be excluded from recommended features
    assert "patient_nbr" not in result["selected_features"]
    
    # Mutual information rankings should include type
    for r in result["mutual_information"]["rankings"]:
        assert "type" in r
        assert r["type"] in ["Numeric", "Categorical"]
    
    # Single feature predictions should have valid ROC-AUC (not None) for multiclass
    for m in result["single_feature_predictions"]["rankings"]:
        assert m["roc_auc"] is not None
        assert isinstance(m["roc_auc"], float)
        assert "rating" in m
        assert "rating_explanation" in m
        
    # Integrated results top drivers should exclude patient_nbr
    top_drivers = result["integrated_results"]["top_drivers"]
    assert all(d["feature"] != "patient_nbr" for d in top_drivers)

    # Integrated scorecard mutual_info_score should match raw mutual_info_score
    mi_raw_dict = {r["feature"]: r["mutual_info_score"] for r in result["mutual_information"]["rankings"]}
    for row in result["integrated_results"]["composite_rankings"]:
        expected_raw_mi = mi_raw_dict.get(row["feature"])
        assert row["mutual_info_score"] == expected_raw_mi
