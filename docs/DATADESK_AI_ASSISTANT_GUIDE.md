# DataDesk AI Assistant: Complete Architecture & User Guide

DataDesk Studio features an intelligent, multi-engine local AI assistant designed to bridge the gap between tabular data engineering, deterministic SQL analytics, machine learning prediction, and natural language question answering.

---

## 1. Executive Summary & Capabilities

The DataDesk AI Assistant is a **local-first, multi-agent AI system** capable of answering complex analytical questions, evaluating machine learning predictability, explaining data wrangling transformations, and retrieving domain knowledge from uploaded documents and user metadata layers.

```mermaid
flowchart TD
    UserQuery["User Natural Language Question"] --> QueryRouter["Query Router (Intent Classification)"]
    
    QueryRouter -->|Analytical Query / Aggregation| SQLAgent["DuckDB Analytics Agent<br/>(Schema Profiling + AST Validation + SQL Execution)"]
    QueryRouter -->|Predictive Question / Importance| PredEngine["Predictive Engine<br/>(5-Fold CV + Single Feature ML Models)"]
    QueryRouter -->|Contextual / Domain / Document QA| HybridRAG["Two-Stage Hybrid RAG Pipeline<br/>(ChromaDB Dense + BM25 Sparse + Cross-Encoder)"]
    
    SQLAgent --> Orchestrator["Agent Orchestrator"]
    PredEngine --> Orchestrator
    HybridRAG --> Orchestrator
    
    Orchestrator --> LocalLLM["Local LLM (Ollama Qwen3:8b / Qwen3.5:4b)"]
    LocalLLM --> StreamedResponse["Grounded Response + SQL Execution + Auto Charts + Citations"]
```

---

## 2. Do We Predict? (Predictive Engine vs. Analytics Agent)

**Yes, DataDesk features both predictive machine learning and deterministic analytical querying.** The system cleanly separates these two paradigms to prevent LLM hallucinations:

### A. Predictive Engine (Machine Learning & Feature Predictiveness)
When a user asks predictive questions (e.g., *"Which features predict readmission best?"*, *"What is the predictive accuracy of diagnostic codes?"*, *"Is patient age a strong predictor?"*), the assistant leverages the **Predictive Engine**:

1. **Automatic Task Identification**: Detects whether the target variable is Binary Classification, Multiclass Classification, or Continuous Regression based on unique value counts and dtypes.
2. **Model Selection**:
   - **Continuous Numeric Features**: Evaluated using **Logistic Regression** (classification) or **Ridge Regression** (regression) to test linear signal.
   - **Discrete / Categorical Features**: Evaluated using **Decision Trees** (max depth = 4) to test non-linear partitioning.
3. **5-Fold Cross-Validation**: Uses `StratifiedKFold` or `KFold` across 5 independent test folds to prevent overfitting.
4. **Calculated Metrics**:
   - **Baseline Majority Accuracy**: Baseline accuracy achieved by always guessing the majority class.
   - **CV Accuracy & Lift ($\Delta$)**: Cross-validated accuracy and percentage improvement over baseline.
   - **Multiclass ROC-AUC**: One-vs-Rest (OvR) weighted Area Under the Curve ($0.50$ = random, $1.00$ = perfect).
   - **F1-Score**: Weighted harmonic mean of precision and recall.
   - **$R^2$ Score & MAE**: For continuous regression targets.
5. **Driver Classification**:
   - 🟢 **Strong Driver**: $\ge 75\%$ ROC-AUC/Accuracy or $>+15\%$ lift over baseline.
   - 🟡 **Moderate Driver**: $60\% - 75\%$ ROC-AUC/Accuracy or $>+5\%$ lift over baseline.
   - 🔴 **Weak / Noise**: $< 60\%$ or negligible lift over baseline.

---

### B. DuckDB Analytics Agent (Deterministic Text-to-SQL)
When a user asks for concrete mathematical numbers, sums, counts, group-bys, comparisons, or rankings (e.g., *"What is the average spend by category?"*, *"How many patients were admitted for more than 5 days?"*):

1. **Schema Profiling**: Profiles the active CSV/Parquet dataset in DuckDB memory, mapping synonyms and identifying column types.
2. **SQL Generation & AST Validation**: Generates standard SQL and validates the Abstract Syntax Tree using `sqlglot` to guarantee safe, read-only analytical queries.
3. **Deterministic Execution**: Runs directly inside an in-memory DuckDB database engine, returning exact mathematical calculations.
4. **Automated Visualization**: If the SQL output contains grouped or categorical dimensions, the engine automatically emits charting metadata (Bar charts, Donut charts, Line graphs) rendered directly in the chat UI.

---

### C. Two-Stage Hybrid RAG Engine (Domain & Context Retrieval)
When a user asks conceptual, background, or data-governance questions (e.g., *"What does column diag_1 mean?"*, *"Explain the policy in the attached protocol PDF"*):

1. **Stage 1 (Hybrid Retrieval)**:
   - **Dense Semantic Retrieval**: Vector embeddings generated via `sentence-transformers/all-MiniLM-L6-v2` stored in persistent **ChromaDB**.
   - **Sparse Lexical Search**: BM25 keyword matching for exact medical terms, codes, acronyms, and column names.
   - **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse rankings with rank-constant weighting ($k=60$).
2. **Stage 2 (Cross-Encoder Reranking)**:
   - Top candidate chunks are evaluated with a neural Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to compute deep semantic query-context relevance.
3. **Grounded Synthesis**: Grounded context is passed to the local **Ollama** LLM (`qwen3:8b`), providing exact citations and file references.

---

## 3. How the AI Assistant is Built (Technical Stack)

| Component | Technology | Role / Function |
| :--- | :--- | :--- |
| **Primary LLM** | Ollama `qwen3:8b` (Fallback: `qwen3.5:4b`) | Local inference, natural language reasoning, and answer synthesis |
| **SQL Engine** | DuckDB & `sqlglot` | In-memory relational analytics, AST query validation, and aggregation |
| **ML Engine** | Scikit-Learn & SciPy | Cross-validated single-feature models, ROC-AUC, Mutual Information |
| **Vector Database** | ChromaDB | Persistent embeddings storage for tabular chunks and documents |
| **Dense Embeddings** | `all-MiniLM-L6-v2` (384-dim) | Semantic sentence-level vector representations |
| **Reranker Model** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Neural relevance reranking of retrieved context |
| **Memory** | Sliding-Window Conversation Memory | Multi-turn conversational context tracking |
| **Metadata Layer** | JSON Registry & Markdown Indexing | User-provided dataset documentation layers |

---

## 4. Question Taxonomy & What the AI Answers

The AI Assistant handles five distinct categories of user inquiries:

### 1. Analytical & Aggregation Queries
* *"Show me the count of transactions grouped by category."*
* *"What is the average time spent in hospital by age group?"*
* *"List the top 5 highest earners in the company."*
* *"Compare the total revenue between Q1 and Q2."*

### 2. Predictive & ML Significance Queries
* *"Which column has the strongest predictive signal for the outcome?"*
* *"What is the mutual information score of diag_1 with respect to readmission?"*
* *"Does tenure have a high correlation with employee churn?"*
* *"Can we predict customer rating using price and discount features?"*

### 3. Data Wrangling & Quality Queries
* *"How many missing values are in this dataset?"*
* *"What data cleaning steps were performed during Data Reckoning?"*
* *"Which columns were standardized or label-encoded?"*
* *"Are there any identifier columns that present a data leakage risk?"*

### 4. Domain Knowledge & Contextual Retrieval
* *"What does the metadata layer say about medical specialty codes?"*
* *"Summarize the clinical guidelines in the uploaded document."*
* *"Explain the difference between primary diagnosis and secondary diagnosis."*

### 5. Live Stream & Pipeline Monitoring
* *"How many records have been captured from the live SSE stream so far?"*
* *"What is the latest patient record captured from the stream?"*

---

## 5. Adding User-Defined Metadata Layers

Students and data scientists can enrich the AI's understanding by uploading a **Metadata Layer**:
1. In the AI Workspace chat panel, click **Add Metadata Layer** (`+`).
2. Upload a text (`.txt`) or markdown (`.md`) file describing the schema, definitions, measurement units, or business rules of the active dataset.
3. The backend indexes this file as high-priority domain context in ChromaDB.
4. Future answers automatically cite the uploaded metadata layer when interpreting column definitions.
