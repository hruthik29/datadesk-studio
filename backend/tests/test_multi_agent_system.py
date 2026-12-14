"""
Automated Test Suite for DataDesk Multi-Agent System:
1. Schema & Metadata Extraction
2. Salesforce AgentLite ReAct Manager-Worker Orchestration
3. LangGraph StateGraph Conditional Edge Orchestration
4. Decision Routing: SQL vs. pgvector vs. Predictive AI
"""

import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

import pytest
from services.schema_metadata_service import SchemaMetadataService
from services.agentlite_orchestrator import (
    BaseAction, BaseAgent, AgentLiteManagerAgent,
    PostgresSQLAction, PGVectorAction, PredictiveMLAction
)
from services.langgraph_orchestrator import LangGraphOrchestrator, LANGGRAPH_AVAILABLE


class MockSQLAgent:
    def query(self, question, active_file=None):
        return {
            "question": question,
            "answer": "Average stay is 4.5 days.",
            "route": "analytics",
            "sources": [{"filename": "admissions.csv"}],
            "analytics": {
                "sql": "SELECT AVG(time_in_hospital) FROM admissions;",
                "rows": [{"avg_stay": 4.5}],
                "columns": ["avg_stay"]
            }
        }


class MockRetrievalService:
    def retrieve(self, query, active_file=None, **kwargs):
        return [
            {
                "text": "ICD code 250.0 represents diabetes mellitus without mention of complication.",
                "metadata": {"filename": "clinical_guideline.pdf"},
                "fused_score": 0.92
            }
        ]


class MockPredictiveEngine:
    def predict_entity_outcome(self, entity_profile, target_concept=None, **kwargs):
        return {
            "prediction": "Readmitted <30 Days",
            "probability": 0.78,
            "probability_percentage": "78.0%",
            "risk_tier": "High Risk",
            "clinical_synthesis": "High likelihood of early rehospitalization driven by HbA1c elevation."
        }


class MockLLMService:
    def generate(self, prompt):
        if "medical protocol" in prompt or "insulin" in prompt:
            return '{"mode": "knowledge", "entity_id": ""}', "mock_llm"
        if "select the requested cohort" in prompt.lower():
            return "SELECT * FROM active_data", "mock_llm"
        if "plan this request" in prompt.lower():
            return '{"mode": "sql", "sql": "SELECT COUNT(*) AS patient_count FROM t1", "grain": "encounter"}', "mock_llm"
        if "Generate SQL only" in prompt or "DuckDB SELECT" in prompt or "valid, read-only SQL" in prompt:
            return "SELECT COUNT(*) AS patient_count FROM active_data", "mock_llm"
        return "Simulated LLM synthesis.", "mock_llm"


@pytest.fixture
def schema_service():
    return SchemaMetadataService()


@pytest.fixture
def mock_tools():
    return {
        "sql_agent": MockSQLAgent(),
        "retrieval": MockRetrievalService(),
        "predictive_engine": MockPredictiveEngine(),
        "llm": MockLLMService(),
    }


def test_schema_metadata_extraction(schema_service):
    """Test dynamic schema profiling and domain layer discovery."""
    schema = schema_service.extract_schema("admissions.csv")
    assert schema is not None
    assert "columns" in schema
    assert "numeric_columns" in schema
    assert "target_candidates" in schema
    assert isinstance(schema.get("metadata_docs"), list)


def test_agentlite_sql_routing(schema_service, mock_tools):
    """Test AgentLite manager correctly delegates to PostgresSQLWorker for aggregations."""
    manager = AgentLiteManagerAgent(
        schema_service=schema_service,
        sql_agent=mock_tools["sql_agent"],
        retrieval_service=mock_tools["retrieval"],
        predictive_engine=mock_tools["predictive_engine"],
        llm_service=mock_tools["llm"],
    )

    result = manager.execute("What is the average time in hospital?", active_file="admissions.csv")
    assert result["route"] == "analytics"
    assert result["worker"] == "PostgresSQLWorker"
    assert "4.5" in result["answer"] or "SQL Query" in result["answer"]


def test_agentlite_pgvector_routing(schema_service, mock_tools):
    """Test AgentLite manager correctly delegates to PGVectorWorker for semantic questions."""
    manager = AgentLiteManagerAgent(
        schema_service=schema_service,
        sql_agent=mock_tools["sql_agent"],
        retrieval_service=mock_tools["retrieval"],
        predictive_engine=mock_tools["predictive_engine"],
        llm_service=mock_tools["llm"],
    )

    result = manager.execute("Explain diabetes ICD code 250.0", active_file="admissions.csv")
    assert result["route"] == "knowledge_base"
    assert result["worker"] == "PGVectorWorker"
    assert "pgvector" in result["answer"].lower() or "diabetes" in result["answer"].lower()


def test_agentlite_predictive_routing(schema_service, mock_tools):
    """Test AgentLite manager correctly delegates to PredictiveWorker for risk/likelihood."""
    manager = AgentLiteManagerAgent(
        schema_service=schema_service,
        sql_agent=mock_tools["sql_agent"],
        retrieval_service=mock_tools["retrieval"],
        predictive_engine=mock_tools["predictive_engine"],
        llm_service=mock_tools["llm"],
    )

    result = manager.execute("What is the risk probability of readmission?", active_file="admissions.csv")
    assert result["route"] == "predictive_agent"
    assert result["worker"] == "PredictiveWorker"
    assert any(k in result["answer"].lower() for k in ["readmit", "rehospitalization", "likelihood", "risk"])


def test_langgraph_stategraph_execution(schema_service, mock_tools):
    """Test LangGraph StateGraph compiles and conditionally routes through nodes."""
    orchestrator = LangGraphOrchestrator(
        schema_service=schema_service,
        sql_agent=mock_tools["sql_agent"],
        retrieval_service=mock_tools["retrieval"],
        predictive_engine=mock_tools["predictive_engine"],
        llm_service=mock_tools["llm"],
    )

    # 1. SQL Query through LangGraph
    res_sql = orchestrator.execute("Count total number of patients admitted", active_file="admissions.csv")
    assert res_sql["route"] == "analytics"
    assert "LangGraph" in res_sql["orchestrator"]

    # 2. Vector Query through LangGraph
    res_vec = orchestrator.execute("Explain medical protocol for insulin management", active_file="admissions.csv")
    assert res_vec["route"] == "knowledge_base"
    assert "LangGraph" in res_vec["orchestrator"]

    # 3. Predictive Query through LangGraph
    res_pred = orchestrator.execute("Predict the likelihood of readmission for this cohort", active_file="admissions.csv")
    assert res_pred["route"] == "predictive_agent"
    assert "LangGraph" in res_pred["orchestrator"]
    assert any(k in res_pred["answer"].lower() for k in ["readmission", "readmit", "rehospitalization", "likelihood", "risk"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
