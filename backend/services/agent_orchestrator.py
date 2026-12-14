import os
import re
import logging
from typing import Dict, Any, Optional

from services.schema_metadata_service import SchemaMetadataService
from services.agentlite_orchestrator import AgentLiteManagerAgent
from services.langgraph_orchestrator import LangGraphOrchestrator

logger = logging.getLogger("datadesk.agent_orchestrator")


class AgentOrchestrator:
    """
    Autonomous ReAct-style Multi-Tool Agent Orchestrator.
    Dynamically routes and synthesizes queries using:
    1. EntityResolver (Exact PostgreSQL/DuckDB tabular + JSON document resolution)
    2. PredictiveEngine (Clinical risk stratification + ML inference + XAI)
    3. SQLAgent (PostgreSQL / DuckDB analytical aggregations)
    4. RetrievalService (Dense + Sparse Hybrid RAG / pgvector)
    5. LLMService (Context-grounded reasoning and narrative generation)
    6. AgentLite (Salesforce ReAct Manager-Worker Orchestration)
    7. LangGraph (Production stateful StateGraph Orchestration)
    """

    PREDICTION_KEYWORDS = [
        "predict", "readmitted", "readmission", "re-admitted",
        "will be", "risk", "chance", "likelihood", "probability",
        "forecast", "prognosis", "outcome", "rehospitalization"
    ]

    def __init__(
        self,
        entity_resolver,
        predictive_engine,
        sql_agent,
        retrieval_service,
        llm_service,
        conversation_memory,
        cache_service,
    ):
        self.entity_resolver = entity_resolver
        self.predictive_engine = predictive_engine
        self.sql_agent = sql_agent
        self.retrieval = retrieval_service
        self.llm = llm_service
        self.memory = conversation_memory
        self.cache = cache_service

        # Initialize Metadata & Schema Service
        self.schema_service = SchemaMetadataService()

        # Initialize AgentLite Orchestrator
        self.agentlite = AgentLiteManagerAgent(
            schema_service=self.schema_service,
            sql_agent=sql_agent,
            retrieval_service=retrieval_service,
            predictive_engine=predictive_engine,
            llm_service=llm_service,
            entity_resolver=entity_resolver,
        )

        # Initialize LangGraph Orchestrator
        self.langgraph = LangGraphOrchestrator(
            schema_service=self.schema_service,
            sql_agent=sql_agent,
            retrieval_service=retrieval_service,
            predictive_engine=predictive_engine,
            llm_service=llm_service,
            entity_resolver=entity_resolver,
        )

    def execute(
        self,
        question: str,
        session_id: str = "default",
        active_file: Optional[str] = None,
        metadata_filter: Optional[dict] = None,
        uploaded_files: Optional[list] = None,
        orchestrator_mode: Optional[str] = None,
        request_context=None,
    ) -> Dict[str, Any]:
        """
        Executes autonomous multi-step reasoning and tool invocation.
        Supports switching between:
        - 'agentlite': Salesforce AgentLite ReAct Manager-Worker orchestration
        - 'langgraph': LangGraph stateful StateGraph orchestration
        - None / 'default': DataDesk autonomous multi-tool ReAct pipeline
        """
        mode = (orchestrator_mode or os.getenv("DATADESK_ORCHESTRATOR", "langgraph")).lower().strip()
        if mode == "agentlite":
            context = request_context or self.langgraph.workspace.prepare(question, active_file, uploaded_files, metadata_filter)
            if not self.langgraph.workspace.needs_guidance(context, question):
                return self.agentlite.execute(question, active_file=context['resolved_sources'][0])
            # Multi-source work uses the same validated graph rather than giving
            # the legacy workers unrestricted cross-file tools.
            return self.langgraph.execute(question, session_id=session_id, active_file=active_file,
                uploaded_files=uploaded_files, metadata_filter=metadata_filter, request_context=context)
        if mode in {"langgraph", "default", ""}:
            return self.langgraph.execute(question, session_id=session_id, active_file=active_file, uploaded_files=uploaded_files, metadata_filter=metadata_filter, request_context=request_context)

        q_low = question.lower().strip()

        # Step 1: Check for Exact Entity Resolution (Zero-loss path)
        entity_profile = self.entity_resolver.build_entity_360(question, active_file=active_file)

        is_prediction_query = any(kw in q_low for kw in self.PREDICTION_KEYWORDS)

        # Branch 1: Specific Entity + Prediction / Risk Request
        if is_prediction_query and not entity_profile:
            return {"question": question, "answer": "Please specify the entity ID and target to predict from the active dataset.",
                    "sources": [], "route": "predictive_agent", "needs_clarification": True, "cached": False}
        if entity_profile and is_prediction_query:
            logger.info("Executing Dynamic Predictive Engine for Entity: %s", entity_profile.get("entity_id"))
            prediction_result = self.predictive_engine.predict_entity_outcome(
                entity_profile,
                target_concept=question,
                active_dataset_profile=self.schema_service.extract_schema(active_file) if active_file else {},
            )
            
            answer = prediction_result.get("clinical_synthesis") or prediction_result.get("prediction")
            sources = prediction_result.get("sources", [])

            return {
                "question": question,
                "answer": answer,
                "sources": sources,
                "route": "predictive_agent",
                "analytics": {
                    "prediction": prediction_result.get("prediction"),
                    "probability": prediction_result.get("probability"),
                    "probability_percentage": prediction_result.get("probability_percentage"),
                    "risk_tier": prediction_result.get("risk_tier"),
                    "key_risk_drivers": prediction_result.get("key_risk_drivers", []),
                    "protective_factors": prediction_result.get("protective_factors", []),
                },
                "cached": False,
                "model": "dynamic_predictive_engine",
            }

        # Branch 2: Specific Entity Details / Profile Request
        if entity_profile and not is_prediction_query:
            logger.info("Executing Entity 360 Lookup for Entity: %s", entity_profile.get("entity_id"))
            context = entity_profile.get("summary_context", "")
            
            # Use LLM or dynamic synthesis to answer questions about this entity
            prompt = (
                "You are DataDesk's AI Clinical & Data Intelligence Assistant.\n"
                "Provide a clear, detailed, evidence-grounded summary for the requested entity using the exact records below.\n\n"
                f"{context}\n\n"
                f"Question: {question}\n\n"
                "Answer:"
            )
            llm_reply, model = self.llm.generate(prompt)
            if not llm_reply or "not found" in llm_reply.lower():
                llm_reply = context

            sources = []
            for tr in entity_profile.get("tabular_records", []):
                sources.append({
                    "filename": tr.get("source_file"),
                    "title": f"Tabular Record ({tr.get('source_file')})",
                    "citation": f"[S{len(sources)+1}] `{tr.get('source_file')}`",
                    "download_url": f"/api/download/raw/{tr.get('source_file')}",
                })
            for dr in entity_profile.get("document_records", []):
                sources.append({
                    "filename": dr.get("source_file"),
                    "title": f"Clinical Note ({dr.get('source_file')})",
                    "citation": f"[S{len(sources)+1}] `{dr.get('source_file')}`",
                    "download_url": f"/api/download/raw/{dr.get('source_file')}",
                })

            return {
                "question": question,
                "answer": llm_reply,
                "sources": sources,
                "route": "entity_360",
                "cached": False,
                "model": model or "entity_resolver",
            }

        # Branch 3: Structured Tabular Analytical Aggregation (SQL)
        if self._is_structured_analytics_query(q_low):
            structured = self.sql_agent.query(question, active_file)
            if structured and structured.get("analytics", {}).get("rows"):
                return {
                    **structured,
                    "question": question,
                    "route": "analytics",
                    "cached": False,
                }

        # Branch 4: General Hybrid Document QA (RAG)
        retrieval_query = self.memory.contextualize(session_id, question)
        try:
            retrieved = self.retrieval.retrieve(
                retrieval_query,
                active_file=active_file,
                metadata_filter=metadata_filter,
            )
        except Exception as exc:
            logger.warning("Retrieval failed: %s", exc)
            retrieved = []

        context_blocks = []
        sources = []
        for idx, chunk in enumerate(retrieved[:6], start=1):
            metadata = chunk.get("metadata") or {}
            fn = str(metadata.get("source_filename") or metadata.get("filename") or "document")
            fn = re.sub(r"_(?:postgresql|mongodb|duckdb|sqlite|mysql)_export(?:\.csv)?$", "", fn, flags=re.IGNORECASE)
            context_blocks.append(f"Source ({fn}):\n{str(chunk.get('text') or '')}")
            sources.append({
                "filename": fn,
                "title": fn,
                "citation": f"[S{idx}] `{fn}`",
                "download_url": metadata.get("download_url") or f"/api/download/raw/{fn}",
                "relevance": float(chunk.get("fused_score") or 0.8),
            })
        # Inject Active Dataset Schema & Metadata Layer as Grounding Guidance
        schema_info = self.schema_service.extract_schema(active_file) if active_file else {}
        if schema_info.get("columns"):
            col_list = ", ".join(schema_info["columns"][:25])
            context_blocks.insert(0, f"Active Dataset Schema ({schema_info.get('source')}):\nColumns: {col_list}")
        for doc in schema_info.get("metadata_docs", [])[:2]:
            if doc.get("content"):
                context_blocks.insert(0, f"Domain Metadata Layer ({doc.get('filename')}):\n{doc.get('content')}")

        rag_context = "\n\n".join(context_blocks)
        prompt = (
            "You are DataDesk's AI Assistant for data intelligence, tabular analytics, and clinical reasoning.\n"
            "Guidelines:\n"
            "1. Answer thoroughly using the provided context, explaining dataset attributes, clinical details, or statistics.\n"
            "2. If asked for predictions or risk evaluations, provide an objective, evidence-based assessment correlating findings.\n"
            "3. Write in clean, fluent, conversational prose like ChatGPT without inserting bracketed citation tags (like [S1] or [S2]).\n\n"
            f"Context:\n{rag_context}\n\n"
            f"Question: {question}\n\n"
            "Answer:"
        )

        llm_reply, model = self.llm.generate(prompt)
        return {
            "question": question,
            "answer": llm_reply or "The requested information was not found in the available knowledge base.",
            "sources": sources if llm_reply else [],
            "route": "knowledge_base",
            "cached": False,
            "model": model,
        }

    def _is_structured_analytics_query(self, text):
        patterns = [
            r"\bhow many\b", r"\bcount\b", r"\bsum\b", r"\btotal\b",
            r"\baverage\b", r"\bavg\b", r"\bmean\b", r"\bminimum\b",
            r"\bmaximum\b", r"\btop \d+\b", r"\bgroup by\b", r"\bdistinct\b"
        ]
        return any(re.search(p, text) for p in patterns)
