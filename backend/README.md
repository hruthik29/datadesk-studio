# DataDesk Studio

DataDesk Studio is a local Flask web app for uploading datasets, cleaning data, storing data, capturing streaming records, visualizing datasets, and asking an assistant questions about the active data pipeline.

## Run The App

From the project folder, use two terminals.

Terminal 1 starts the Flask backend:

```powershell
.\backend\run.ps1
```

The backend runs at:

```text
http://127.0.0.1:5501
```

Opening this backend URL directly shows a JSON backend status message. The web interface is served separately from the frontend URL.

Terminal 2 starts the frontend:

```powershell
.\run-frontend.ps1
```

The frontend runs at:

```text
http://127.0.0.1:5500
```

`backend/run.ps1` creates a project-local `.venv`, installs `requirements.txt`, and starts Flask with that isolated interpreter. This avoids package mismatches with unrelated global Python projects.

If PowerShell blocks scripts for this session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\backend\run.ps1
```

Open the website from the frontend server:

```text
http://127.0.0.1:5500/
```

The frontend uses port `5500`; the Flask backend uses port `5501`.

Important: `server.mjs` is only the static frontend server. Uploads, data reckoning, storage, streaming, RAG, analytics, and metadata-layer APIs run in Flask on port `5501`.

## UI Layout

The app has three main divisions:

- **Sources**: upload files and connect to a live stream.
- **AI Workspace**: chat with the assistant, review workflow activity, or switch to visualization.
- **Studio**: launch actions such as Data Reckoning, Data Storage, Prediction, and Visualization.

The center workspace has three tabs:

- **Chat**: AI assistant conversation only. The input stays fixed at the bottom.
- **Activity**: detailed workflow output and download links.
- **Visualization**: dataset charts, column profiles, quality notes, and preview rows.

Studio shows short workflow status cards so long outputs do not clutter the chat.

Each division has a NotebookLM-style collapse button. Collapsed panels stay visible as a narrow rail, and clicking the same icon restores the panel.

## Data Reckoning

Data Reckoning is the cleaning step. Click `Data Reckoning`, then `Run Data Reckoning`.

It does three things:

- **Missing data**: fills missing numeric values with the column mean and missing text/category values with the column mode.
- **Inconsistent data**: standardizes values like gender labels, email casing, and major/specialty casing.
- **Schema transformation**: adds AI/model-friendly fields such as category index columns.

Output:

- Cleaned CSV files are saved in `data/pipeline/cleaned/`.
- The app updates `data/pipeline/metadata/manifest.json`.
- The Studio panel shows a short status.
- The Activity tab shows details and a browser download link for the cleaned file.

### Internal Workflow Placeholder

The one-button workflow is represented internally as ordered named steps:

```python
DEFAULT_RECKONING_WORKFLOW = [
    "handle_missing_values",
    "standardize_inconsistent_values",
    "apply_schema_transformations",
    "export_cleaned_csv",
]
```

The backend runs these steps through:

```python
run_reckoning_workflow(context, DEFAULT_RECKONING_WORKFLOW)
```

This is a placeholder mechanism for students to understand how a data-processing workflow can be chained. A full drag-and-drop or user-configurable workflow builder is future work.

## Data Storage And Multi-Engine Management

DataDesk Studio supports multi-engine storage playgrounds to initialize schemas, populate records, and execute queries across different database architectures:

- **HDFS Uploading**: calculates block distribution details and outputs cluster upload commands (`hdfs dfs -put`).
- **Schema**: analyzes the active dataset and generates SQL DDL schemas (PostgreSQL / DuckDB) or document layouts (MongoDB).
- **Primary Key Column(s)**: automatically suggests candidate primary keys (or supports multi-column composite keys) and dynamically updates whenever switching active datasets. MongoDB automatically manages the `_id` identifier.
- **Target Databases**:
  - **PostgreSQL**: relational table creation, batch row insertion with `psycopg`, and standard SQL query execution.
  - **MongoDB**: NoSQL collection creation, BSON document ingestion with `pymongo`, and JSON query filter execution.
  - **DuckDB**: embedded analytical warehouse table creation and high-performance OLAP query execution.
  - **SQLite Snapshot**: legacy `datadesk.db` fallback and CSV export snapshots in `data/pipeline/storage_exports/`.

## Streaming Capture

Streaming Capture receives records from a Server-Sent Events stream.

Default demo stream:

```text
/api/stream/healthcare
```

The backend now finds an available healthcare CSV dynamically, including files like `dataset_for_students_1.csv`. If no stream source exists, the app shows a clear message instead of displaying a fake patient record.

When records arrive:

- The left panel shows recent captured records.
- Each record is posted to `/api/stream/capture`.
- Each new Connect Stream session creates a fresh captured CSV in `data/pipeline/streaming/`.
- The captured stream CSV becomes the active workflow target.
- Data Reckoning, Data Storage, Prediction, and Visualization run on the captured stream file after live records are captured.
- The assistant can use the captured stream records for answers.

## Pipeline Folders

The local data pipeline is stored under `data/pipeline/`:

- `raw/`: original uploaded files.
- `cleaned/`: data reckoning outputs.
- `storage_exports/`: CSV snapshots created when data is stored.
- `streaming/`: captured live stream records.
- `metadata/manifest.json`: index of pipeline files, row counts, columns, missing cells, stage, and summaries.

## AI Assistant

The assistant now uses a production-style local RAG pipeline:

```text
Question -> Conversation Memory -> Query Router
  -> DuckDB Analytics Agent for analytical questions
  -> ChromaDB semantic search + BM25 keyword search
  -> Reciprocal Rank Fusion -> Cross-Encoder reranking
  -> Grounded context -> Ollama Qwen -> streamed answer + citations
```

The query router sends counts, sums, averages, top-N queries, group-bys, distinct counts, comparisons, and trend requests to a read-only DuckDB Analytics Agent. The agent profiles the active CSV/XLSX schema, maps synonyms to columns, validates SQL with `sqlglot`, and returns SQL, explanation, confidence, result rows, and chart metadata. Knowledge questions use RAG retrieval, while mixed analytical questions combine SQL metrics with retrieved context.

The Chat tab also supports user-written metadata layers. Click **Add Metadata Layer** beside the assistant input and upload a `.txt` or `.md` file that explains the active dataset. The backend stores it under `data/metadata_layers/`, indexes it as high-priority RAG context, and cites it as metadata context in future answers.

The **AI ready** badge shows chunks for the currently active file, not the total accumulated vector-store count from older experiments. The backend still keeps the total count for diagnostics at `/api/ai-health`.

The RAG context reads:

- uploaded source files,
- cleaned files,
- storage exports,
- streaming captures,
- pipeline metadata.

It prefers the active workflow dataset first. For normal dataset questions, it also prefers cleaned files over raw files. For stream questions, it prefers captured streaming CSV files.

Local AI requirements:

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Primary LLM: Ollama `qwen3:8b`
- Fallback LLM: Ollama `qwen3.5:4b`
- Vector storage: persistent ChromaDB under `data/vector_store/`
- Analytics: DuckDB plus sqlglot validation

Example Ollama setup:

```powershell
ollama pull qwen3:8b
ollama pull qwen3.5:4b
```

Copy `.env.example` to `.env` to customize model names, retrieval limits, chunking, caching, logging, and upload limits.

### RAG APIs

```text
POST /upload-documents   Upload and automatically queue supported documents
POST /metadata-layer     Attach a TXT/Markdown metadata layer to the active dataset
POST /index-documents    Incrementally index pipeline or selected documents
GET  /index-status       Read per-source indexing state
POST /query              Return a complete grounded answer and citations
POST /query/stream       Stream answer tokens with Server-Sent Events
GET  /api/ai-health      Check Ollama, ChromaDB, and indexed chunk status
```

Supported knowledge files are CSV, PDF, TXT, Markdown, and XLSX. Source citations include page, sheet, row range, pipeline stage, relevance, and a download URL when available.

Start indexing all existing pipeline artifacts:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5501/index-documents `
  -ContentType "application/json" -Body "{}"
```

Useful questions:

- `Show pipeline status`
- `What missing values are in this dataset?`
- `How are the uploaded student files related?`
- `Compare average GPA across majors`
- `Average time in hospital by age group`
- `How many patients were readmitted more than 5 times?`
- `What data has been captured from the stream?`

## Project Files

```text
app.py                         Flask routes and existing workflow APIs
config.py                      Environment-backed AI configuration
services/                      RAG, indexing, retrieval, routing, memory, and LLM services
evaluation/                    RAG evaluation cases and report helpers
tests/                         Deterministic unit and API tests
app.js                         Frontend interactions, profiling, charts, streaming
styles.css                     Three-panel dashboard styling
index.html                     Main web page layout
requirements.txt               Python dependencies
data/                          Local datasets and pipeline artifacts
datadesk.db                    SQLite database created by storage workflow
server.mjs                     Static frontend server for port 5500
```

Run tests with:

```powershell
pytest -q
```
