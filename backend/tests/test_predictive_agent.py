import sys
import unittest
from pathlib import Path

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from services.entity_resolver import EntityResolver
from services.predictive_engine import PredictiveEngine
from services.agent_orchestrator import AgentOrchestrator
from services.conversation_memory import ConversationMemory
from services.cache_service import CacheService
from services.llm_service import LLMService


class MockLLMService:
    def generate(self, prompt):
        return "Mock response grounded in context", "mock_llm"
    def stream(self, prompt):
        yield {"token": "Mock stream response", "model": "mock_llm"}


class TestPredictiveAgent(unittest.TestCase):
    def setUp(self):
        data_dirs = [
            BASE_DIR / "data",
            BASE_DIR / "data" / "uploads",
            BASE_DIR / "data" / "pipeline" / "raw",
            BASE_DIR / "data" / "pipeline" / "storage_exports",
            BASE_DIR / "data" / "documents",
        ]
        self.entity_resolver = EntityResolver(data_dirs=data_dirs)
        self.predictive_engine = PredictiveEngine(data_dirs=data_dirs)
        self.memory = ConversationMemory(10)
        self.cache = CacheService(300)
        self.llm = MockLLMService()

        self.orchestrator = AgentOrchestrator(
            entity_resolver=self.entity_resolver,
            predictive_engine=self.predictive_engine,
            sql_agent=None,
            retrieval_service=None,
            llm_service=self.llm,
            conversation_memory=self.memory,
            cache_service=self.cache,
        )

    def test_extract_entity_candidates(self):
        query = "Based on doctor notes and admission data, can you predict whether the patient - 8222157 will be readmitted"
        candidates = self.entity_resolver.extract_entity_candidates(query)
        self.assertIn("8222157", candidates)

    def test_entity_360_lookup(self):
        query = "Tell me about patient 8222157"
        profile = self.entity_resolver.build_entity_360(query)
        self.assertIsNotNone(profile)
        self.assertEqual(profile["entity_id"], "8222157")
        self.assertTrue(len(profile["tabular_records"]) > 0 or len(profile["document_records"]) > 0)
        
        # Verify doctor note JSON was found
        doc_files = [d.get("source_file") for d in profile["document_records"]]
        self.assertIn("doctor-note.json", doc_files)

    def test_patient_readmission_prediction(self):
        query = "Based on doctor notes and admission data, can you predict whether the patient - 8222157 will be readmitted in hospital after the visit that the doctor gave the notes"
        result = self.orchestrator.execute(query)
        
        self.assertEqual(result["route"], "predictive_agent")
        self.assertIn("8222157", result["answer"])
        self.assertIn("HbA1c", result["answer"])
        self.assertIn("Low Risk", result["answer"])
        self.assertTrue(result["analytics"]["probability"] < 0.30)
        
        # Verify citations are present
        citations = [s.get("filename") for s in result.get("sources", [])]
        self.assertTrue("admissions.csv" in citations or "doctor-note.json" in citations)


if __name__ == "__main__":
    unittest.main()
