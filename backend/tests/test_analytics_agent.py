import pytest

from services.query_planner import QueryPlanner
from services.schema_mapper import SchemaMapper
from services.schema_profiler import SchemaProfiler
from services.sql_agent import SQLAgent
from services.sql_validator import SQLValidationError, SQLValidator


def write_csv(path):
    path.write_text(
        "patient_nbr,readmitted,age,time_in_hospital,medical_specialty\n"
        "1,NO,[50-60),3,InternalMedicine\n"
        "1,<30,[50-60),6,InternalMedicine\n"
        "2,>30,[60-70),5,Cardiology\n"
        "3,NO,[70-80),2,Cardiology\n",
        encoding="utf-8",
    )


def build_agent(path):
    profiler = SchemaProfiler()
    mapper = SchemaMapper()
    planner = QueryPlanner(mapper, llm_service=None, confidence_threshold=0.75)
    validator = SQLValidator(max_rows=200)
    return SQLAgent(lambda _name: path, profiler, planner, validator, max_rows=200)


def healthcare_profile(tmp_path):
    path = tmp_path / "patients.csv"
    write_csv(path)
    return SchemaProfiler().profile(path)


def build_planner():
    return QueryPlanner(SchemaMapper(), llm_service=None, confidence_threshold=0.75)


def write_filtered_healthcare_csv(path):
    path.write_text(
        "patient_nbr,gender,age,age_mid,time_in_hospital,num_medications,diabetesMed,primary_diagnosis\n"
        "1,Female,[70-80),75,3,12,Yes,Diabetes\n"
        "1,Female,[70-80),75,4,10,Yes,Diabetes\n"
        "2,Female,[60-70),65,2,8,Yes,Other\n"
        "3,Male,[70-80),75,5,9,Yes,Diabetes\n"
        "4,Female,[80-90),85,6,11,Yes,Other\n",
        encoding="utf-8",
    )


def filtered_healthcare_profile(tmp_path):
    path = tmp_path / "diabetic_data.csv"
    write_filtered_healthcare_csv(path)
    return SchemaProfiler().profile(path)


def test_schema_profiler_and_mapper(tmp_path):
    path = tmp_path / "patients.csv"
    write_csv(path)

    profile = SchemaProfiler().profile(path)
    mapped = SchemaMapper().map_phrase("hospital stay", profile)

    assert profile["row_count"] == 4
    assert profile["column_count"] == 5
    assert mapped["column"] == "time_in_hospital"


def test_query_planner_direct_row_distinct_and_group_plans(tmp_path):
    planner = build_planner()
    profile = healthcare_profile(tmp_path)

    row_count = planner.plan("How many rows are in the dataset?", profile)
    distinct = planner.plan("distinct count of patient", profile)
    grouped = planner.plan("count records by medical specialty", profile)

    assert row_count["intent"] == "row_count"
    assert "COUNT(*)" in row_count["sql"]
    assert distinct["intent"] == "distinct_count"
    assert "COUNT(DISTINCT" in distinct["sql"]
    assert grouped["intent"] == "group_count"
    assert grouped["visualization"]["type"] == "bar"


def test_query_planner_direct_aggregate_and_top_n_plans(tmp_path):
    planner = build_planner()
    profile = healthcare_profile(tmp_path)

    aggregate = planner.plan("average hospital stay by age", profile)
    top = planner.plan("top 2 medical specialty", profile)

    assert aggregate["intent"] == "aggregate"
    assert "AVG" in aggregate["sql"]
    assert aggregate["visualization"]["x"] == "age"
    assert top["intent"] == "top_n"
    assert "LIMIT 2" in top["sql"]


def test_query_planner_direct_clarification_paths(tmp_path):
    planner = build_planner()
    profile = healthcare_profile(tmp_path)

    readmission = planner.plan("How many patients were readmitted more than 5 times?", profile)
    trend = planner.plan("Show trend over time", profile)

    assert readmission["intent"] == "clarification"
    assert readmission["sql"] is None
    assert "Please clarify" in readmission["clarification"]
    assert trend["intent"] == "clarification"
    assert "date or time-period column" in trend["clarification"]


def test_query_planner_filtered_female_patients_over_65(tmp_path):
    planner = build_planner()
    profile = filtered_healthcare_profile(tmp_path)

    result = planner.plan("How many female patients over 65 have diabetes?", profile)

    assert result["intent"] == "filtered_count"
    assert "COUNT(DISTINCT" in result["sql"]
    assert '"patient_nbr"' in result["sql"]
    assert '"gender"' in result["sql"]
    assert "'FEMALE'" in result["sql"]
    assert '"age_mid"' in result["sql"]
    assert "> 65" in result["sql"]
    assert "dataset cohort context" in result["explanation"]


def test_query_planner_filtered_encounters_use_row_count(tmp_path):
    planner = build_planner()
    profile = filtered_healthcare_profile(tmp_path)

    result = planner.plan("How many encounters are female and age over 65?", profile)

    assert result["intent"] == "filtered_count"
    assert "COUNT(*) AS record_count" in result["sql"]
    assert "COUNT(DISTINCT" not in result["sql"]


def test_query_planner_clarifies_bracket_age_without_age_mid(tmp_path):
    path = tmp_path / "patients.csv"
    path.write_text(
        "patient_nbr,gender,age,time_in_hospital,num_medications\n"
        "1,Female,[70-80),3,12\n",
        encoding="utf-8",
    )
    profile = SchemaProfiler().profile(path)

    result = build_planner().plan("How many female patients over 65?", profile)

    assert result["intent"] == "clarification"
    assert "Age is stored in ranges" in result["clarification"]


def test_query_planner_clarifies_ambiguous_diabetes_meaning(tmp_path):
    path = tmp_path / "patients.csv"
    path.write_text(
        "patient_nbr,gender,age_mid,primary_diagnosis\n"
        "1,Female,75,Diabetes\n",
        encoding="utf-8",
    )
    profile = SchemaProfiler().profile(path)

    result = build_planner().plan("How many female patients over 65 have diabetes?", profile)

    assert result["intent"] == "clarification"
    assert "Please clarify whether `diabetes`" in result["clarification"]


def test_sql_validator_blocks_mutating_sql():
    validator = SQLValidator()

    with pytest.raises(SQLValidationError):
        validator.validate("DROP TABLE active_data", ["patient_nbr"])

    with pytest.raises(SQLValidationError):
        validator.validate("SELECT * FROM other_table", ["patient_nbr"])

    assert "LIMIT" in validator.validate("SELECT patient_nbr FROM active_data", ["patient_nbr"])


def test_sql_agent_row_count_and_group_chart(tmp_path):
    path = tmp_path / "patients.csv"
    write_csv(path)
    agent = build_agent(path)

    count = agent.query("How many rows are in the dataset?", "patients.csv")
    grouped = agent.query("Average time in hospital by age group", "patients.csv")

    assert count["route"] == "analytics"
    assert count["analytics"]["rows"][0][0] == 4
    assert "SELECT COUNT" in count["analytics"]["sql"]
    assert grouped["analytics"]["visualization"]["type"] == "bar"
    assert grouped["analytics"]["columns"][0] == "age"


def test_sql_agent_clarifies_readmission_semantics(tmp_path):
    path = tmp_path / "patients.csv"
    write_csv(path)

    result = build_agent(path).query(
        "How many patients were readmitted more than 5 times?",
        "patients.csv",
    )

    assert result["needs_clarification"] is True
    assert result["analytics"]["sql"] is None
    assert "Please clarify" in result["answer"]


def test_sql_agent_executes_explicit_readmission_definition(tmp_path):
    path = tmp_path / "patients.csv"
    path.write_text(
        "patient_nbr,readmitted\n"
        "1,<30\n1,>30\n1,<30\n1,>30\n1,<30\n1,>30\n"
        "2,<30\n2,NO\n",
        encoding="utf-8",
    )

    result = build_agent(path).query(
        "How many patients have more than 5 non-NO readmitted encounters?",
        "patients.csv",
    )

    assert not result.get("needs_clarification", False)
    assert result["analytics"]["rows"][0][0] == 1
    assert "readmitted" in result["analytics"]["sql"]


def test_sql_agent_executes_filtered_distinct_patient_count(tmp_path):
    path = tmp_path / "diabetic_data.csv"
    write_filtered_healthcare_csv(path)

    result = build_agent(path).query(
        "How many female patients over 65 have diabetes?",
        "diabetic_data.csv",
    )

    assert result["route"] == "analytics"
    assert result["analytics"]["intent"] == "filtered_count"
    assert result["analytics"]["rows"][0][0] == 2
    assert "WHERE" in result["analytics"]["sql"]
    assert "COUNT(DISTINCT" in result["analytics"]["sql"]
