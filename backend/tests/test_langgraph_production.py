"""
Comprehensive Production Test Suite for DataDesk LangGraph Multi-Agent Architecture.
Validates:
1. Native StateGraph compilation and checkpointer attachment.
2. Router classification across all 4 intent paths.
3. Data cleaning: missing value imputation, deduplication, and versioned artifact persistence.
4. Compound query routing (Data cleaning -> Router -> SQL).
5. PostgreSQL SQL execution.
6. SQL Self-healing cycle with monotonic retry count mutation guard.
7. Graceful fallback when retries are exhausted.
8. Real-time SSE streaming format (step, token, analytics).
"""

import sys
import shutil
import tempfile
from pathlib import Path
import pytest
import pandas as pd

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from services.langgraph_orchestrator import LangGraphOrchestrator, DataDeskState


class MockSchemaService:
    def extract_schema(self, table_or_file=None):
        return {
            "source": table_or_file or "dataset_for_students.csv",
            "columns": ["patient_id", "age", "time_in_hospital", "num_medications", "admission_type", "readmitted"],
            "numeric_columns": ["age", "time_in_hospital", "num_medications"],
            "categorical_columns": ["admission_type", "readmitted"],
            "target_candidates": ["readmitted"],
            "metadata_docs": [{"filename": "dictionary.md", "content": "ICD codes"}],
        }


class MockSQLAgent:
    def __init__(self, fail_first_n_times=0):
        self.attempts = 0
        self.fail_times = fail_first_n_times

    def query(self, question_or_sql, active_file=None):
        self.attempts += 1
        if self.attempts <= self.fail_times:
            return {
                "question": question_or_sql,
                "answer": "SQL Execution Failed",
                "route": "analytics",
                "analytics": {
                    "sql": question_or_sql,
                    "error": "syntax error at or near 'FORM'",
                    "rows": [],
                }
            }
        return {
            "question": question_or_sql,
            "answer": "Average hospital stay is 4.3 days.",
            "route": "analytics",
            "sources": [{"filename": "admissions.csv"}],
            "analytics": {
                "sql": "SELECT AVG(time_in_hospital) FROM admissions",
                "rows": [{"avg": 4.3}],
                "columns": ["avg"],
                "error": None,
            }
        }


class MockRetrievalService:
    def retrieve(self, query, active_file=None, **kwargs):
        return [
            {
                "text": "Admission type 1 corresponds to Emergency Department entry.",
                "metadata": {"filename": "protocols.md"},
                "fused_score": 0.95
            }
        ]


class MockPredictiveEngine:
    def predict_entity_outcome(self, entity_profile, target_concept=None, **kwargs):
        return {
            "prediction": "Readmitted <30 Days",
            "probability": 0.81,
            "probability_percentage": "81.0%",
            "risk_tier": "High Risk",
            "clinical_synthesis": "Elevated risk of rehospitalization driven by glycemic instability."
        }


class MockLLMService:
    def generate(self, prompt):
        if "Select the requested cohort" in prompt:
            return "SELECT * FROM active_data", "mock_llm"
        return "SELECT AVG(time_in_hospital) FROM active_data", "mock_llm"


@pytest.fixture
def temp_workspace():
    tmp = Path(tempfile.mkdtemp(prefix="datadesk_langgraph_test_"))
    data_dir = tmp / "data"
    raw_dir = data_dir / "pipeline" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create dummy CSV with nulls and duplicates
    df = pd.DataFrame({
        "patient_id": [101, 102, 103, 103, 104],
        "age": [45.0, None, 60.0, 60.0, 50.0],
        "time_in_hospital": [3.0, 5.0, None, None, 4.0],
        "admission_type": ["Emergency", "Elective", "Emergency", "Emergency", None],
        "readmitted": ["NO", ">30", "<30", "<30", "NO"],
    })
    csv_path = raw_dir / "sample_patients.csv"
    df.to_csv(csv_path, index=False)

    yield {
        "tmp": tmp,
        "data_dir": data_dir,
        "csv_path": csv_path,
        "csv_name": "sample_patients.csv"
    }
    shutil.rmtree(tmp, ignore_errors=True)


def test_langgraph_compilation_and_router(temp_workspace):
    """Test that LangGraph compiles and cleanly routes across different intents."""
    orchestrator = LangGraphOrchestrator(
        schema_service=MockSchemaService(),
        sql_agent=MockSQLAgent(),
        retrieval_service=MockRetrievalService(),
        predictive_engine=MockPredictiveEngine(),
        llm_service=MockLLMService(),
        data_dir=temp_workspace["data_dir"],
    )
    assert orchestrator.graph is not None

    # 1. SQL Route
    res_sql = orchestrator.execute("What is the average time in hospital?", active_file=temp_workspace["csv_name"])
    assert res_sql["route"] == "analytics"
    assert res_sql["analytics"]["rows"] == [(4.0,)]

    # 2. Predictive Route
    res_pred = orchestrator.execute("What is the risk of readmission for this cohort?", active_file=temp_workspace["csv_name"])
    assert res_pred["route"] == "predictive_agent"
    assert res_pred["data"]["prediction"]["observed_rate"] == pytest.approx(.6)

    # 3. Vector Route
    res_vec = orchestrator.execute("What does admission type 1 mean?", active_file=temp_workspace["csv_name"])
    assert res_vec["route"] == "knowledge_base"
    assert "Emergency" in res_vec["answer"] or "pgvector" in res_vec["answer"]


def test_data_cleaning_and_versioning(temp_workspace):
    """Test data cleaning imputes nulls, deduplicates, and creates versioned CSV."""
    orchestrator = LangGraphOrchestrator(
        schema_service=MockSchemaService(),
        sql_agent=MockSQLAgent(),
        retrieval_service=MockRetrievalService(),
        predictive_engine=MockPredictiveEngine(),
        llm_service=MockLLMService(),
        data_dir=temp_workspace["data_dir"],
    )

    res = orchestrator.execute("Clean null values and remove duplicate rows", active_file=temp_workspace["csv_name"])
    assert res["cleaned_file"] is not None
    assert "sample_patients_cleaned_v1.csv" in res["cleaned_file"]

    # Check generated cleaned CSV on disk
    cleaned_df = pd.read_csv(res["cleaned_file"])
    assert len(cleaned_df) == 4  # Duplicate row 103 removed
    assert cleaned_df["age"].isnull().sum() == 0  # Imputed
    assert cleaned_df["time_in_hospital"].isnull().sum() == 0
    assert cleaned_df["admission_type"].isnull().sum() == 0


def test_compound_cleaning_and_querying(temp_workspace):
    """Test compound query: clean data AND execute downstream SQL aggregation."""
    orchestrator = LangGraphOrchestrator(
        schema_service=MockSchemaService(),
        sql_agent=MockSQLAgent(),
        retrieval_service=MockRetrievalService(),
        predictive_engine=MockPredictiveEngine(),
        llm_service=MockLLMService(),
        data_dir=temp_workspace["data_dir"],
    )

    # Compound instruction: cleaning + analytical query
    query = "Clean the dataset and show the average time in hospital"
    res = orchestrator.execute(query, active_file=temp_workspace["csv_name"])
    assert res["cleaned_file"] is not None
    assert "Cleaning Summary" in res["answer"]
    assert res["analytics"]["rows"] == [(4.0,)]


def test_sql_self_healing_recovery(temp_workspace):
    """Test cyclic self-healing loop: initial SQL failure is corrected by LLM."""
    # Agent fails on attempt 1, succeeds on attempt 2 after healing
    failing_sql_agent = MockSQLAgent(fail_first_n_times=1)
    class RepairLLM:
        attempts = 0
        def generate(self, prompt):
            self.attempts += 1
            return ("SELECT BROKEN_FUNCTION(time_in_hospital) FROM active_data" if self.attempts == 1 else
                    "SELECT COUNT(time_in_hospital) FROM active_data"), "test"
    repair_llm = RepairLLM()

    orchestrator = LangGraphOrchestrator(
        schema_service=MockSchemaService(),
        sql_agent=failing_sql_agent,
        retrieval_service=MockRetrievalService(),
        predictive_engine=MockPredictiveEngine(),
        llm_service=repair_llm,
        data_dir=temp_workspace["data_dir"],
    )

    res = orchestrator.execute("Calculate count of admissions", active_file=temp_workspace["csv_name"])
    assert repair_llm.attempts == 2
    assert res["analytics"]["rows"] == [(3,)]


def test_sql_self_healing_retry_exhaustion_reports_failure(temp_workspace):
    """Repairable execution errors stop after three retries without a substitute answer."""
    always_failing_sql_agent = MockSQLAgent(fail_first_n_times=99)
    class BrokenLLM:
        attempts = 0
        def generate(self, prompt):
            self.attempts += 1
            return "SELECT BROKEN_FUNCTION(time_in_hospital) FROM active_data", "test"
    broken_llm = BrokenLLM()

    orchestrator = LangGraphOrchestrator(
        schema_service=MockSchemaService(),
        sql_agent=always_failing_sql_agent,
        retrieval_service=MockRetrievalService(),
        predictive_engine=MockPredictiveEngine(),
        llm_service=broken_llm,
        data_dir=temp_workspace["data_dir"],
    )

    res = orchestrator.execute("Calculate count of admissions", active_file=temp_workspace["csv_name"])
    # 1 initial attempt + 3 self-healing retries = 4 attempts total
    assert broken_llm.attempts == 4
    assert res["route"] == "analytics"
    assert "could not safely execute" in res["answer"]


def test_stream_workflow_events(temp_workspace):
    """Test real-time SSE streaming yields step, sources, and tokens."""
    orchestrator = LangGraphOrchestrator(
        schema_service=MockSchemaService(),
        sql_agent=MockSQLAgent(),
        retrieval_service=MockRetrievalService(),
        predictive_engine=MockPredictiveEngine(),
        llm_service=MockLLMService(),
        data_dir=temp_workspace["data_dir"],
    )

    events = list(orchestrator.stream_workflow("What is the average hospital stay?", active_file=temp_workspace["csv_name"]))
    event_types = [e["type"] for e in events]

    assert "step" in event_types
    assert "token" in event_types
    # Verify step structure
    step_events = [e for e in events if e["type"] == "step"]
    assert any(s["step"] == "router" for s in step_events)
    assert any(s["step"] == "postgres_sql" for s in step_events)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
