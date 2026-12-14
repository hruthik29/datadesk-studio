"""
Salesforce AgentLite Implementation for DataDesk Studio.
Implements the ReAct Manager-Worker hierarchical multi-agent coordination pattern:
- BaseAction: Standard tool abstraction
- BaseAgent: Autonomous single-capability worker agent
- ABMAgent (ManagerAgent): Coordinates workers using schema metadata
"""

import re
import json
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("datadesk.agentlite")


class BaseAction:
    """Base class for AgentLite executable actions."""
    def __init__(self, action_name: str, action_desc: str, params_doc: Dict[str, str]):
        self.action_name = action_name
        self.action_desc = action_desc
        self.params_doc = params_doc

    def __call__(self, *args, **kwargs) -> Any:
        raise NotImplementedError


class BaseAgent:
    """AgentLite Single-Capability Worker Agent."""
    def __init__(self, name: str, role: str, actions: Optional[List[BaseAction]] = None, llm=None):
        self.name = name
        self.role = role
        self.actions = {action.action_name: action for action in (actions or [])}
        self.llm = llm

    def execute(self, task: str, **kwargs) -> Dict[str, Any]:
        """Executes the specialized worker capability."""
        # By default, runs primary action if available
        if self.actions:
            first_action = next(iter(self.actions.values()))
            return first_action(task=task, **kwargs)
        return {"result": f"Executed by {self.name}", "task": task}


# =====================================================================
# Specialized Actions for PostgreSQL, pgvector, and Predictive ML
# =====================================================================

class PostgresSQLAction(BaseAction):
    def __init__(self, sql_agent):
        super().__init__(
            action_name="PostgresSQLQuery",
            action_desc="Executes deterministic analytical aggregations, counts, sums, averages, and group-bys on PostgreSQL tables.",
            params_doc={"question": "The analytical user query", "active_file": "Target table or file name"}
        )
        self.sql_agent = sql_agent

    def __call__(self, question: str, active_file: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        if not self.sql_agent:
            return {"error": "SQL Agent not configured", "rows": []}
        return self.sql_agent.query(question, active_file)


class PGVectorAction(BaseAction):
    def __init__(self, retrieval_service):
        super().__init__(
            action_name="PGVectorSearch",
            action_desc="Performs HNSW cosine semantic similarity search over document embeddings and domain metadata layers.",
            params_doc={"query": "The conceptual/semantic search phrase", "active_file": "Filter file name"}
        )
        self.retrieval = retrieval_service

    def __call__(self, query: str, active_file: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        if not self.retrieval:
            return {"error": "Retrieval service not configured", "chunks": []}
        chunks = self.retrieval.retrieve(query, active_file=active_file)
        return {"chunks": chunks}


class PredictiveMLAction(BaseAction):
    def __init__(self, predictive_engine, entity_resolver=None):
        super().__init__(
            action_name="PredictiveMLInference",
            action_desc="Runs the configured predictive engine using verified schema and excluded identifier columns.",
            params_doc={"question": "The predictive question", "entity_id": "Optional specific patient or record ID"}
        )
        self.engine = predictive_engine
        self.entity_resolver = entity_resolver

    def __call__(self, question: str, active_file: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        if not self.engine:
            return {"error": "Predictive engine not configured"}
        
        # Check if query references an entity profile
        entity_profile = None
        if self.entity_resolver:
            entity_profile = self.entity_resolver.build_entity_360(question, active_file=active_file)
        
        if entity_profile:
            return self.engine.predict_entity_outcome(entity_profile, target_concept=question,
                    active_dataset_profile=kwargs.get("active_dataset_profile"))
        
        # General feature-level evaluation
        return self.engine.predict_entity_outcome(
            {"entity_id": "Cohort", "tabular_records": [], "document_records": []},
            target_concept=question, active_dataset_profile=kwargs.get("active_dataset_profile")
        )


# =====================================================================
# Manager Agent (ABMAgent) Coordinating Workers via Schemas
# =====================================================================

class AgentLiteManagerAgent:
    """
    Salesforce AgentLite Manager Agent coordinating specialized workers:
    - PostgresSQLWorker
    - PGVectorWorker
    - PredictiveMLWorker
    """
    def __init__(
        self,
        schema_service,
        sql_agent,
        retrieval_service,
        predictive_engine,
        llm_service,
        entity_resolver=None
    ):
        self.schema_service = schema_service
        self.llm = llm_service
        
        # 1. Initialize Worker Agents
        self.sql_worker = BaseAgent(
            name="PostgresSQLWorker",
            role="Deterministic SQL aggregations and table math",
            actions=[PostgresSQLAction(sql_agent)]
        )
        self.vector_worker = BaseAgent(
            name="PGVectorWorker",
            role="Semantic similarity search in PostgreSQL pgvector embeddings",
            actions=[PGVectorAction(retrieval_service)]
        )
        self.ml_worker = BaseAgent(
            name="PredictiveWorker",
            role="Supervised ML modeling, ROC-AUC evaluation, and risk stratification",
            actions=[PredictiveMLAction(predictive_engine, entity_resolver)]
        )
        self.sub_agents = [self.sql_worker, self.vector_worker, self.ml_worker]

    def execute(self, question: str, active_file: Optional[str] = None) -> Dict[str, Any]:
        # 1. Extract Runtime Schema
        schema = self.schema_service.extract_schema(active_file or "admissions.csv")
        q_low = question.lower().strip()

        # 2. Decision Logic via Schema Metadata & Query Intent
        selected_agent = self._select_worker(q_low, schema)
        logger.info("[AgentLite Manager] Delegating to worker: %s", selected_agent.name)

        # 3. Worker Execution
        worker_output = {}
        if selected_agent == self.sql_worker:
            worker_output = self.sql_worker.execute(task=question, question=question, active_file=active_file)
            route = "analytics"
        elif selected_agent == self.ml_worker:
            worker_output = self.ml_worker.execute(task=question, question=question, active_file=active_file, active_dataset_profile=schema)
            route = "predictive_agent"
        else:
            worker_output = self.vector_worker.execute(task=question, query=question, active_file=active_file)
            route = "knowledge_base"

        # 4. Manager Synthesizes Grounded Answer
        final_answer = self._synthesize_response(question, selected_agent.name, worker_output, schema)

        return {
            "question": question,
            "answer": final_answer,
            "route": route,
            "orchestrator": "AgentLite (Salesforce AI Research)",
            "worker": selected_agent.name,
            "schema_source": schema.get("source"),
            "data": worker_output,
        }

    def _select_worker(self, q_low: str, schema: Dict[str, Any]) -> BaseAgent:
        # A. Predictive Intent
        predictive_signals = [r"\bpredict\b", r"\brisk\b", r"\blikelihood\b", r"\bchance\b", r"\bprobability\b", r"\bforecast\b", r"\bimportance\b", r"\bdriver\b"]
        if any(re.search(p, q_low) for p in predictive_signals):
            return self.ml_worker

        # B. Semantic Knowledge Intent (e.g. "what does X mean", "explain", "guidelines")
        semantic_signals = [r"\bwhat does\b", r"\bexplain\b", r"\bdescribe\b", r"\bdefinition\b", r"\bguidelines?\b", r"\bprotocol\b", r"\bmeaning\b", r"\bsummarize\b"]
        if any(re.search(p, q_low) for p in semantic_signals):
            return self.vector_worker

        # C. SQL / Aggregation Intent (requires math/stats context)
        sql_signals = [
            r"\bhow many\b", r"\bcount\b", r"\baverage\b", r"\bavg\b",
            r"\bmathematical mean\b", r"\bmean of\b", r"\bsum\b", r"\btotal\b",
            r"\btop \d+\b", r"\bgroup by\b", r"\bmaximum\b", r"\bmax\b", r"\bminimum\b", r"\bmin\b"
        ]
        if any(re.search(p, q_low) for p in sql_signals):
            return self.sql_worker

        # D. Default to Semantic Retrieval (pgvector)
        return self.vector_worker

    def _synthesize_response(self, question: str, worker_name: str, worker_output: Dict[str, Any], schema: Dict[str, Any]) -> str:
        if worker_name == "PostgresSQLWorker":
            if isinstance(worker_output, dict) and worker_output.get("answer"):
                return worker_output["answer"]
            rows = worker_output.get("analytics", {}).get("rows", [])
            sql = worker_output.get("analytics", {}).get("sql", "")
            if rows:
                return f"**SQL Query Executed:** `{sql}`\n\n**Result:** The query returned {len(rows)} record(s):\n{json.dumps(rows[:5], indent=2)}"
            return "The analytical query was processed against the active relational tables."

        if worker_name == "PredictiveWorker":
            if isinstance(worker_output, dict) and worker_output.get("clinical_synthesis"):
                return worker_output["clinical_synthesis"]
            if isinstance(worker_output, dict) and worker_output.get("prediction"):
                prob = worker_output.get("probability_percentage", "N/A")
                tier = worker_output.get("risk_tier", "Standard")
                return f"**Predictive Evaluation:** Outcome predicted as **{worker_output['prediction']}** with an estimated probability of **{prob}** (Risk Tier: **{tier}**)."
            return "The predictive engine evaluated the feature matrix against the target outcome column."

        # Vector retrieval synthesis
        chunks = worker_output.get("chunks", [])
        if chunks:
            top_texts = [f"• {c.get('text', '')[:200]}..." for c in chunks[:3]]
            return f"**Retrieved from pgvector embeddings:**\n\n" + "\n\n".join(top_texts)
        return "No direct semantic matches were found in the indexed knowledge base."
