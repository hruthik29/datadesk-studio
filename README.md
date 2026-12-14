# DataDesk Studio

Upload a dataset, clean it, store it, and ask questions about it in plain language. The assistant writes the SQL, checks it, fixes its own mistakes and shows how it reached the answer.

![Asking for average spend by plan: the assistant shows the SQL it ran and the results](docs/img/chat.png)

| What it does | How |
|---|---|
| Answers questions about your data | Several agents in LangGraph choose between SQL, document search and prediction. Failed SQL is repaired and checked again before it runs. |
| Searches your documents | Keyword and vector search together, then reranking, with pgvector or ChromaDB. Each session only sees its own files. |
| Finds what matters in a dataset | Correlation, mutual information and single-feature models, combined into one ranking |
| Stores data | PostgreSQL, MongoDB, DuckDB and HDFS |
| Handles live data | Spark streaming into PostgreSQL, MongoDB and HDFS at once |

![Features ranked by how well they predict which customers cancel](docs/img/features.png)

Both pictures use [sample_data/customers.csv](sample_data/customers.csv), 600 made-up customers.

## Who made it

Built by [Hruthik Sarva](https://github.com/hruthik29) with Dr. Qiong Cheng at UNC Charlotte.

- **Hruthik:** the original app, the LangGraph agents and SQL repair, document search across several files, pgvector, streaming to several databases, feature analysis, composite keys and the matching parts of the web page
- **Dr. Cheng:** work on the Docker, GPU and HDFS setup, the healthcare prediction module and the student version

This is a cleaned copy of the project's CPU branch, so it starts with a new history. Datasets, settings files and old versions of files were left out.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend Layer (Port 5500)"]
        UI["DataDesk Web UI (HTML5 / Vanilla JS / CSS)"]
        StreamSim["Live Stream Simulator & Visualizer"]
        Studio["Workflow Studio & DB Playground"]
    end

    subgraph API["Backend Layer (Flask API - Port 5501)"]
        Router["Flask API Gateway & Endpoints"]
        Profiler["Dataset Profiler & Schema Mapper"]
        Reckoning["Data Cleaning & Preprocessing Engine"]
        Predictive["ML Predictive Engine (Scikit-Learn)"]
        RAG["Hybrid RAG & NL-to-SQL Agent"]
    end

    subgraph Storage["Multi-Engine Storage Layer"]
        PG[("PostgreSQL 17\n(Relational DB)")]
        Mongo[("MongoDB 8.0\n(Document Data Lake)")]
        Duck[("DuckDB Warehouse\n(Embedded OLAP)")]
        HDFS["HDFS 3.2.1\n(Distributed File System)"]
    end

    subgraph VectorAI["Vector Store & LLM Engine"]
        Chroma[("ChromaDB\nVector Store")]
        Ollama["Ollama LLM Engine\n(Qwen / Mistral / Nomic)"]
        Embedder["Sentence-Transformers\n(all-MiniLM-L6-v2)"]
    end

    subgraph Streaming["Distributed Streaming Engine"]
        SparkMaster["Apache Spark 3.5.0\nMaster & Workers"]
        SocketStream["Socket Streaming Ingest"]
        FileStream["File Streaming Ingest"]
    end

    UI -->|REST / HTTP Proxy| Router
    StreamSim -->|WebSocket / Batch Ingestion| Router
    Studio -->|DB Actions| Router

    Router --> Profiler
    Router --> Reckoning
    Router --> Predictive
    Router --> RAG

    Router -->|psycopg| PG
    Router -->|pymongo| Mongo
    Router -->|duckdb driver| Duck
    Router -->|WebHDFS / CLI| HDFS

    RAG --> Chroma
    RAG --> Ollama
    RAG --> Embedder

    Streaming --> SparkMaster
    SparkMaster -->|Micro-batches| Storage
```

---

## ✨ Core Features & Workflows

### 1. Data Ingestion & Interactive Profiling
- Supports `.csv`, `.xlsx`, `.xls`, `.json`, `.jsonl`, `.pdf`, `.txt`, and `.md` files.
- Real-time schema inference, column statistics, type classification (numeric, categorical, datetime), and missing value analytics.
- Dynamic primary key candidate auto-detection (single column or composite keys) that automatically synchronizes when switching active datasets.

### 2. Automated Data Reckoning (Cleaning & Preprocessing)
- One-click missing value imputation, text standardization, anomaly detection, and schema alignment.
- Generates downloadable cleaned CSV files ready for analytical consumption.

### 3. Multi-Engine Database Playground
DataDesk allows you to initialize tables/collections, populate datasets, and run live queries across three target storage paradigms:
- **PostgreSQL (Relational DB):** Creates DDL tables with primary/composite keys, populates typed rows via `psycopg`, and executes standard SQL queries.
- **MongoDB (Document Data Lake):** Creates collections, stores raw and nested records as BSON documents via `pymongo`, and executes JSON-based queries (e.g. `{"age": {"$gt": 25}}`).
- **DuckDB (Analytical Warehouse):** Embedded columnar OLAP engine for zero-overhead analytical SQL querying on local `.duckdb` warehouse files.
- **HDFS Simulation:** Generates commands and workflows for distributed filesystem uploads and cluster management.

### 4. Machine Learning & Predictive Analytics
- Trains and evaluates Classifiers and Regressors directly on active tabular data.
- Feature importance analysis, correlation ranking, and performance metrics (Accuracy, F1, RMSE, R²).

### 5. Vector Database & Hybrid RAG Engine
- **Vector Databases:** Integrated **`pgvector`** (PostgreSQL native `vector` extension with HNSW indexing) and **ChromaDB** (`PersistentClient`) with cosine similarity distance search (`<=>`).
- **Embeddings:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (384-dim) or Ollama `nomic-embed-text` (768-dim).
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` for cross-attention contextual reranking.
- **Natural Language to SQL / Database Agent:** Translates conversational prompts into optimized queries against active datasets, PostgreSQL tables, MongoDB collections, and DuckDB databases.

### 6. Vector Database & Knowledge Plane Control Interface
- **Status & Metrics Dashboard:** Inspect active vector engine (`pgvector` / ChromaDB), total embeddings, vector dimensions, index types, and sample chunk previews.
- **Live Similarity Search (ANN) Tester:** Test real-time vector queries with configurable Top-K and minimum similarity threshold filters.
- **Lifecycle Management:** Re-index pipeline datasets and purge vector embeddings on demand.

### 7. Distributed Stream Processing & Multi-Sink Storage
- **Live Ingestion Sinks:** Stream records can be routed simultaneously to **PostgreSQL** (`streaming_events`), **MongoDB** (`streaming_events`), **HDFS** (`/user/datadesk/streaming/`), and local CSV snapshots.
- **PySpark Structured Streaming:** Includes `spark_streaming_multisink.py` demonstrating enterprise `foreachBatch` sinks to PostgreSQL, MongoDB, and direct partitioned Parquet output to HDFS.

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10 - 3.12**
- **Node.js LTS (v18+)**
- **Docker & Docker Compose** (optional, for full containerized cluster)

---

### Option A: Local Setup (Recommended for Development)

From the project root directory, run the frontend and backend in two separate terminal windows:

#### 1. Start the Flask Backend (Terminal 1)
```powershell
# Windows PowerShell
.\backend\run.ps1

# Or manual setup:
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```
* The backend API starts on: **`http://127.0.0.1:5501`**

#### 2. Start the Frontend (Terminal 2)
```powershell
# Windows PowerShell
.\run-frontend.ps1

# Or manual setup:
cd frontend
npm install
node server.mjs
```
* The web studio will be accessible at: **`http://127.0.0.1:5500`**

---

### Option B: Docker Compose (Full Cluster)

Launch the full distributed environment (Frontend, Backend, PostgreSQL 17, MongoDB 8.0, Ollama, Hadoop NameNode/DataNode, Spark Master/Worker):

```bash
# Start all containers in the background
docker compose up -d

# Check status
docker compose ps

# View logs
docker compose logs -f backend
```

Additional compose profiles available:
- `docker-compose-cpu.yml`: Optimized for CPU-only LLM inference.
- `docker-compose-gpu.yml`: Enables NVIDIA GPU acceleration for Ollama and transformers.
- `docker-compose-ollama-only.yml`: Runs only the Ollama LLM service alongside local apps.

---

## 💾 Storage & Query Playground Reference

### 1. PostgreSQL (Relational Engine)
* **Default URI:** `postgresql://aiuser:aipassword@127.0.0.1:5432/datadesk`
* **Query Format:** Standard SQL
```sql
SELECT "department", COUNT(*) AS total_employees, AVG("salary") AS avg_salary
FROM "employees"
GROUP BY "department"
ORDER BY avg_salary DESC;
```

### 2. MongoDB (Data Lake Engine)
* **Default URI:** `mongodb://aiuser:aipassword@127.0.0.1:27017`
* **Query Format:** JSON filter query or command document
```json
{
  "collection": "customers",
  "query": { "status": "active", "total_spend": { "$gte": 500 } },
  "limit": 50
}
```
*Or simple document filter:*
```json
{ "status": "active" }
```

### 3. DuckDB (Analytical Warehouse)
* **Storage File:** `datadesk_warehouse.duckdb`
* **Query Format:** Vectorized Analytical SQL
```sql
SELECT 
    date_trunc('month', sale_date) AS sales_month,
    SUM(revenue) AS total_revenue
FROM sales_records
GROUP BY 1
ORDER BY 1 ASC;
```

---

## ⚡ Streaming Ingestion & Sinks

DataDesk includes Spark Streaming ingest scripts:

### 1. Socket Streaming (`backend/spark_streaming_socket_wordcount.py`)
Listens to a TCP socket on port 9999 and performs windowed/stateful processing:
```bash
# Open socket publisher in a terminal
nc -lk 9999

# Run spark streaming job
python backend/spark_streaming_socket_wordcount.py
```

### 2. File Directory Streaming (`backend/spark_streaming_file_wordcount.py`)
Monitors an ingestion directory and processes new files automatically:
```bash
python backend/spark_streaming_file_wordcount.py
```

### 3. Storing Streaming Micro-Batches into Storage Engines
To sink streaming DataFrames into target stores in PySpark:

* **HDFS Parquet Sink:**
  ```python
  query = stream_df.writeStream \
      .format("parquet") \
      .option("path", "hdfs://hadoop-namenode:9000/user/datadesk/streaming/") \
      .option("checkpointLocation", "hdfs://hadoop-namenode:9000/checkpoints/stream1") \
      .start()
  ```

* **PostgreSQL Sink:**
  ```python
  def write_to_postgres(batch_df, batch_id):
      batch_df.write \
          .format("jdbc") \
          .option("url", "jdbc:postgresql://postgresdb:5432/datadesk") \
          .option("dbtable", "streaming_events") \
          .option("user", "aiuser") \
          .option("password", "aipassword") \
          .mode("append") \
          .save()

  query = stream_df.writeStream.foreachBatch(write_to_postgres).start()
  ```

* **MongoDB Sink:**
  ```python
  from pymongo import MongoClient

  def write_to_mongo(batch_df, batch_id):
      records = [row.asDict() for row in batch_df.collect()]
      if records:
          client = MongoClient("mongodb://aiuser:aipassword@mongodb:27017")
          client["datadesk"]["streaming_events"].insert_many(records)
          client.close()

  query = stream_df.writeStream.foreachBatch(write_to_mongo).start()
  ```

---

## 🔧 Environment Configuration

Create a `.env` file in `backend/` based on `backend/env.example`:

| Environment Variable | Default Value | Description |
|---|---|---|
| `POSTGRES_HOST` | `127.0.0.1` | PostgreSQL database host |
| `POSTGRES_PORT` | `5432` | PostgreSQL database port |
| `POSTGRES_USER` | `aiuser` | PostgreSQL database user |
| `POSTGRES_PASSWORD` | `aipassword` | PostgreSQL database password |
| `POSTGRES_DB` | `datadesk` | PostgreSQL database name |
| `MONGO_HOST` | `127.0.0.1` | MongoDB host |
| `MONGO_PORT` | `27017` | MongoDB port |
| `MONGO_USER` | `aiuser` | MongoDB root username |
| `MONGO_PASSWORD` | `aipassword` | MongoDB root password |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama LLM endpoint |
| `DATADESK_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model for vector store |
| `DATADESK_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranking model |
| `DUCKDB_PATH` | `datadesk_warehouse.duckdb` | Local DuckDB database file path |

---

## 📂 Project Directory Structure

```text
datadesk-studio/
├── backend/
│   ├── app.py                             # Main Flask application & API routes
│   ├── config.py                          # Environment & path configuration
│   ├── requirements.txt                   # Python dependencies
│   ├── run-backend.ps1                    # PowerShell startup script for backend
│   ├── spark_streaming_socket_wordcount.py# Spark socket streaming script
│   ├── spark_streaming_file_wordcount.py  # Spark file streaming script
│   ├── services/
│   │   ├── database_playground.py         # Postgres, MongoDB, DuckDB execution engine
│   │   ├── indexing_service.py            # RAG document indexing & status
│   │   ├── vector_store.py                # ChromaDB vector store wrapper
│   │   ├── embedding_service.py           # Text embedding generator
│   │   ├── reranker_service.py            # Cross-encoder reranker
│   │   ├── rag_pipeline.py                # Retrieval-Augmented Generation pipeline
│   │   ├── predictive_engine.py           # ML training and evaluation engine
│   │   ├── feature_analysis_service.py    # Correlation & feature stats
│   │   └── hdfs_service.py                # HDFS cluster command service
│   └── util/
│       ├── preprocessing.py               # Data cleaning & imputation utilities
│       └── feature_engineering.py         # Feature engineering tools
├── frontend/
│   ├── index.html                         # Studio user interface layout
│   ├── app.js                             # Frontend application logic & state
│   ├── styles.css                         # UI styling & themes
│   ├── server.mjs                         # Node.js static & proxy server
│   └── run-frontend.ps1                   # PowerShell startup script for frontend
├── sample_data/                           # Made-up customers to try it with
├── docs/                                  # Guides
├── docker-compose.yml                     # Full distributed environment definition
└── README.md                              # Main documentation (this file)
```

---

## 🧪 Testing

```powershell
cd backend
pytest tests/ -v
```

171 tests: 161 pass and 10 fail. The 10 were already failing before this copy was made:

- 5 expect an analysis, a forecast or a patient lookup, but the assistant now asks a clarifying question or finds nothing
- 3 check metadata details that have since changed
- 2 call the metadata upload and get "not found"

They need to be updated or fixed.

## 🏥 Healthcare prediction data

The healthcare module uses the public [Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) from UCI. It is not included here. The module reads it from four PostgreSQL tables: patients, admissions, labs and medications.

## ⚠️ Before you put it online

It was made to run on your own computer. The database passwords in the Docker files are simple defaults, and the backend container can control Docker. Change both before anyone else can reach it.
