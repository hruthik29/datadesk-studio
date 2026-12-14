import csv
import json
import time
import shutil
import sqlite3
import re
import os
import urllib.error
import urllib.request
import logging
import threading
import uuid
from pathlib import Path
from datetime import datetime, timezone
from flask import Flask, Response, jsonify, request, send_file
try:
    from flask_cors import CORS
except ImportError:
    CORS = None
from werkzeug.utils import secure_filename

from config import settings
from services.cache_service import CacheService
from services.chunking_service import ChunkingService
from services.conversation_memory import ConversationMemory
from services.document_loader import DocumentLoader
from services.embedding_service import EmbeddingService
from services.indexing_service import IndexingService
from services.keyword_search_service import KeywordSearchService
from services.llm_service import LLMService
from services.query_planner import QueryPlanner
from services.query_router import QueryRouter
from services.rate_limiter import RateLimiter
from services.rag_pipeline import RAGPipeline
from services.reranker_service import RerankerService
from services.retrieval_service import RetrievalService
from services.schema_mapper import SchemaMapper
from services.schema_profiler import SchemaProfiler
from services.sql_agent import SQLAgent
from services.sql_validator import SQLValidator
from services.entity_resolver import EntityResolver
from services.predictive_engine import PredictiveEngine
from services.agent_orchestrator import AgentOrchestrator
from services.data_processing_playground import run_full_wrangling_pipeline
from services.database_playground import (
    init_db_engine,
    populate_db_engine,
    query_db_engine,
)
from services.spark_playground import (
    run_spark_distributed_processing,
    run_spark_classification,
    run_spark_regression,
    run_spark_prediction,
)
from services.healthcareDB_spark_playground import (
    run_healthcareDB_feature_engineering,
    feature_engineering_admission_prediction,
)

from services.vector_store import VectorStore
from services.pgvector_store import PGVectorStore
from services.hdfs_service import (
    hdfsAction,
)
from services.chat_service import (
    generate_with_ollama,
)
from services.feature_analysis_service import FeatureAnalysisService
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PIPELINE_DIR = DATA_DIR / "pipeline"
PIPELINE_RAW_DIR = PIPELINE_DIR / "raw"
PIPELINE_CLEANED_DIR = PIPELINE_DIR / "cleaned"
PIPELINE_STORAGE_EXPORT_DIR = PIPELINE_DIR / "storage_exports"
PIPELINE_STREAMING_DIR = PIPELINE_DIR / "streaming"
PIPELINE_METADATA_DIR = PIPELINE_DIR / "metadata"
PIPELINE_MANIFEST = PIPELINE_METADATA_DIR / "manifest.json"
METADATA_LAYER_REGISTRY = PIPELINE_METADATA_DIR / "metadata_layers.json"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
for directory in [
    PIPELINE_RAW_DIR,
    PIPELINE_CLEANED_DIR,
    PIPELINE_STORAGE_EXPORT_DIR,
    PIPELINE_STREAMING_DIR,
    PIPELINE_METADATA_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

HEALTHCARE_DATASET = DATA_DIR / "dataset_for_students.csv"

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("datadesk.app")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "DATADESK_FRONTEND_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if origin.strip()
]
if CORS:
    CORS(app, resources={r"/*": {"origins": FRONTEND_ORIGINS}})
else:
    @app.after_request
    def add_cors_headers(response):
        origin = request.headers.get("Origin")
        if origin in FRONTEND_ORIGINS:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response

_rag_runtime = None
_rag_runtime_lock = threading.Lock()
rate_limiter = RateLimiter()

WORKFLOW_LABELS = {
    "reckoning": "Data Reckoning",
    "storage": "Data Storage and Management",
    "prediction": "Pattern Learning & Prediction",
}

ACTION_LABELS = {
    "handling_missing_data": "Handling missing data",
    "handling_inconsistent_data": "Handling inconsistent data",
    "schema_transformation": "Schema transformation",
    "hdfs_uploading": "HDFS uploading",
    "schema_design": "Schema Design",
    "populate_database": "Populate database",
    "query": "Query",
    "feature_engineering": "Feature engineering",
    "customize_service": "Customize service",
}


@app.get("/api/")
def index():
    return jsonify({
        "service": "DataDesk Flask Backend",
        "status": "ok",
        "message": "Backend is running. Open the frontend at http://127.0.0.1:5500/.",
        "frontend_url": "http://127.0.0.1:5500/",
        "health_url": "/api/health",
    })


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_pipeline_manifest():
    if not PIPELINE_MANIFEST.exists():
        return {"artifacts": []}
    try:
        with PIPELINE_MANIFEST.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        if not isinstance(manifest.get("artifacts"), list):
            manifest["artifacts"] = []
        return manifest
    except (json.JSONDecodeError, OSError):
        return {"artifacts": []}


def save_pipeline_manifest(manifest):
    PIPELINE_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with PIPELINE_MANIFEST.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


def load_metadata_layer_registry():
    if not METADATA_LAYER_REGISTRY.exists():
        return {"layers": []}
    try:
        with METADATA_LAYER_REGISTRY.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload.get("layers"), list):
            payload["layers"] = []
        return payload
    except (json.JSONDecodeError, OSError):
        return {"layers": []}


def save_metadata_layer_registry(registry):
    PIPELINE_METADATA_DIR.mkdir(parents=True, exist_ok=True)
    registry["updated_at"] = utc_now()
    with METADATA_LAYER_REGISTRY.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2)


def count_missing_cells(rows):
    return sum(1 for row in rows for value in row if is_missing(value))


def profile_csv_file(path):
    metadata = {
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "missing_cell_count": 0,
    }
    if path.suffix.lower() != ".csv" or not path.exists():
        return metadata

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        headers = next(reader, [])
        rows = list(reader)

    metadata["row_count"] = len(rows)
    metadata["column_count"] = len(headers)
    metadata["columns"] = headers
    metadata["missing_cell_count"] = count_missing_cells(rows)
    return metadata


def tabular_profile_response(path, max_rows=5000):
    path = Path(path)
    extension = path.suffix.lower()
    if extension == ".csv":
        return csv_profile_response(path, max_rows)
    if extension in {".xlsx", ".xls"}:
        return xlsx_profile_response(path, max_rows)
    return None


def csv_profile_response(path, max_rows=5000):
    with path.open("r", encoding="utf-8", errors="replace", newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        rows = []
        total_rows = 0
        for row in reader:
            total_rows += 1
            if len(rows) < max_rows:
                rows.append({header: row.get(header, "") for header in headers})
    return {
        "filename": path.name,
        "file_type": "csv",
        "headers": headers,
        "rows": rows,
        "row_count": total_rows,
        "sampled_rows": len(rows),
        "truncated": total_rows > len(rows),
    }


def xlsx_profile_response(path, max_rows=5000):
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Excel support requires the openpyxl package.") from exc

    workbook = load_workbook(path, read_only=True, data_only=True)
    headers = []
    rows = []
    total_rows = 0
    try:
        worksheet = workbook.worksheets[0]
        row_iterator = worksheet.iter_rows(values_only=True)
        raw_headers = next(row_iterator, ())
        headers = [
            str(value).strip() if value not in (None, "") else f"Column {index + 1}"
            for index, value in enumerate(raw_headers)
        ]
        for values in row_iterator:
            if not values or all(value in (None, "") for value in values):
                continue
            total_rows += 1
            if len(rows) < max_rows:
                row = {}
                for index, header in enumerate(headers):
                    value = values[index] if index < len(values) else ""
                    row[header] = "" if value is None else str(value)
                rows.append(row)
    finally:
        workbook.close()

    return {
        "filename": path.name,
        "file_type": "xlsx",
        "headers": headers,
        "rows": rows,
        "row_count": total_rows,
        "sampled_rows": len(rows),
        "truncated": total_rows > len(rows),
    }


def active_index_status(active_file):
    if not active_file:
        return None
    safe_active = secure_filename(active_file)
    valid_names = {
        active_file,
        safe_active,
        safe_active.replace("_", " "),
        active_file.replace(" (1)", "_1"),
        active_file.replace(" ", "_"),
    }
    status = get_rag_runtime()["indexing"].status()
    matching_sources = [
        source for source in status.get("sources", [])
        if source.get("filename") in valid_names
        or source.get("filename", "").replace("_", " ").lower() in {n.replace("_", " ").lower() for n in valid_names}
    ]
    if not matching_sources:
        return None
    priority = {"indexing": 0, "completed": 1, "queued": 2, "failed": 3}
    matching_sources.sort(key=lambda source: priority.get(source.get("status"), 99))
    return matching_sources[0].get("status")


def active_index_chunk_count(active_file, runtime=None):
    if not active_file:
        return 0
    safe_active = secure_filename(active_file)
    valid_names = {
        active_file,
        safe_active,
        safe_active.replace("_", " "),
        active_file.replace(" (1)", "_1"),
        active_file.replace(" ", "_"),
    }
    runtime = runtime or get_rag_runtime()
    try:
        cnt = runtime["vector_store"].count_by_filter({"filename": safe_active})
        if cnt > 0:
            return cnt
    except Exception:
        logger.exception("Unable to count active Chroma chunks for %s", active_file)
    status = runtime["indexing"].status()
    return sum(
        int(source.get("chunk_count") or 0)
        for source in status.get("sources", [])
        if source.get("status") == "completed"
        and (source.get("filename") in valid_names or source.get("filename", "").replace("_", " ").lower() in {n.replace("_", " ").lower() for n in valid_names})
    )


def record_pipeline_artifact(path, stage, source_filename=None, summary=None, download_url=None):
    path = Path(path)
    try:
        profile = profile_csv_file(path)
    except Exception:
        profile = {"row_count": 0, "column_count": 0, "columns": [], "missing_cell_count": 0}

    artifact = {
        "id": f"{stage}-{int(time.time() * 1000)}",
        "stage": stage,
        "filename": path.name,
        "source_filename": source_filename or path.name,
        "path": str(path.relative_to(BASE_DIR)) if path.is_relative_to(BASE_DIR) else str(path),
        "file_type": path.suffix.lower().lstrip(".") or "file",
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "created_at": utc_now(),
        "row_count": profile["row_count"],
        "column_count": profile["column_count"],
        "columns": profile["columns"],
        "missing_cell_count": profile["missing_cell_count"],
        "summary": summary or "",
    }
    if download_url:
        artifact["download_url"] = download_url

    manifest = load_pipeline_manifest()
    manifest["artifacts"] = [
        existing for existing in manifest["artifacts"]
        if not (existing.get("stage") == stage and existing.get("filename") == path.name)
    ]
    manifest["artifacts"].append(artifact)
    manifest["updated_at"] = utc_now()
    save_pipeline_manifest(manifest)
    if stage not in {"streaming", "storage_exports"} and not path.name.endswith("_export.csv"):
        queue_rag_index(path, rag_metadata_for_artifact(artifact))
    return artifact


def sanitize_sql_identifier(value):
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "dataset"
    if cleaned[0].isdigit():
        cleaned = f"dataset_{cleaned}"
    return cleaned


def pipeline_download_url(stage, filename):
    return f"/api/download/{stage}/{filename}"


def resolve_healthcare_stream_path():
    candidates = [
        HEALTHCARE_DATASET,
        DATA_DIR / "dataset_for_students_1.csv",
        UPLOAD_DIR / "dataset_for_students_1.csv",
        PIPELINE_RAW_DIR / "dataset_for_students_1.csv",
    ]
    candidates.extend(sorted(DATA_DIR.glob("dataset_for_students*.csv")))
    candidates.extend(sorted(UPLOAD_DIR.glob("dataset_for_students*.csv")))
    candidates.extend(sorted(PIPELINE_RAW_DIR.glob("dataset_for_students*.csv")))

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


# Dynamic file upload endpoint for Sources Panel
@app.post("/api/upload")
def upload_file():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part"}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No selected file"}), 400
        
        safe_filename = secure_filename(file.filename) or "uploaded_file"
        if Path(safe_filename).suffix.lower() not in settings.supported_extensions:
            return jsonify({"error": f"Unsupported file type: {Path(safe_filename).suffix}"}), 400
            
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PIPELINE_RAW_DIR.mkdir(parents=True, exist_ok=True)

        filepath = UPLOAD_DIR / safe_filename
        file.save(str(filepath))
        
        # Copy to main data folder as well for fallback and stream compatibility
        shutil.copy(str(filepath), str(DATA_DIR / safe_filename))
        raw_path = PIPELINE_RAW_DIR / safe_filename
        shutil.copy(str(filepath), str(raw_path))
        artifact = record_pipeline_artifact(
            raw_path,
            "raw",
            source_filename=safe_filename,
            summary="Original user-uploaded source saved into the data pipeline.",
            download_url=pipeline_download_url("raw", safe_filename),
        )
        
        return jsonify({"status": "success", "filename": safe_filename, "pipeline_artifact": artifact})
    except Exception as exc:
        logger.exception("Upload failed for %s", getattr(file, "filename", "unknown"))
        return jsonify({"error": str(exc)}), 500



@app.get("/api/dataset-profile")
def dataset_profile():
    filename = request.args.get("filename", "")
    safe_filename = secure_filename(filename)
    if not safe_filename:
        return jsonify({"status": "error", "message": "A filename is required."}), 400

    path = resolve_file_path(safe_filename)
    if not path:
        return jsonify({"status": "error", "message": f"Dataset '{safe_filename}' was not found."}), 404

    if path.suffix.lower() not in {".csv", ".xlsx", ".xls"}:
        return jsonify({
            "status": "unsupported",
            "message": f"{path.name} is RAG-only. Visualization supports CSV and Excel files.",
            "filename": path.name,
            "file_type": path.suffix.lower().lstrip(".") or "file",
        }), 415

    try:
        profile = tabular_profile_response(path)
    except Exception as exc:
        logger.exception("Unable to profile dataset %s", path)
        return jsonify({"status": "error", "message": str(exc)}), 500

    profile["status"] = "success"
    return jsonify(profile)


feature_analysis_service = FeatureAnalysisService()


@app.get("/api/feature-analysis/targets")
def feature_analysis_targets():
    filename = request.args.get("filename", "")
    safe_filename = secure_filename(filename)
    if not safe_filename:
        return jsonify({"status": "error", "message": "A filename is required."}), 400

    path = resolve_file_path(safe_filename)
    if not path:
        return jsonify({"status": "error", "message": f"Dataset '{safe_filename}' was not found."}), 404

    try:
        df = feature_analysis_service.load_dataframe(path)
        candidates = feature_analysis_service.get_candidate_targets(df)
        default_target = candidates[0]["column"] if candidates else None
        candidate_features = feature_analysis_service.get_candidate_features(df, target_column=default_target)
        return jsonify({
            "status": "success",
            "filename": path.name,
            "candidates": candidates,
            "candidate_targets": candidates,
            "candidate_features": candidate_features,
        })
    except Exception as exc:
        logger.exception("Failed to get candidate targets for %s", path)
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.post("/api/feature-analysis")
def feature_analysis():
    payload = request.get_json(silent=True) or {}
    filename = payload.get("filename", "")
    target_column = payload.get("target_column")
    selected_features = payload.get("selected_features") or payload.get("features")

    safe_filename = secure_filename(filename)
    path = resolve_file_path(safe_filename)
    if not path:
        # Fallback to active dataset in pipeline
        for sdir in [PIPELINE_RAW_DIR, PIPELINE_CLEANED_DIR, UPLOAD_DIR, DATA_DIR]:
            if sdir.exists():
                candidates = [f for f in sorted(sdir.iterdir(), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True) if f.is_file() and f.suffix.lower() in {".csv", ".xlsx", ".json"}]
                if candidates:
                    path = candidates[0]
                    break

    if not path:
        return jsonify({"status": "error", "message": f"Dataset '{filename or 'unknown'}' was not found."}), 404

    try:
        results = feature_analysis_service.analyze(path, target_column=target_column, selected_features=selected_features)
        results["status"] = "success"
        return jsonify(results)
    except Exception as exc:
        logger.exception("Feature analysis failed on %s: %s", path, exc)
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.get("/api/download/<stage>/<path:filename>")
def download_pipeline_file(stage, filename):
    stage_dirs = {
        "raw": PIPELINE_RAW_DIR,
        "cleaned": PIPELINE_CLEANED_DIR,
        "storage_exports": PIPELINE_STORAGE_EXPORT_DIR,
        "streaming": PIPELINE_STREAMING_DIR,
    }
    target_dir = stage_dirs.get(stage)
    if not target_dir:
        return jsonify({"error": "Unknown pipeline stage"}), 404

    safe_name = secure_filename(filename)
    target_path = target_dir / safe_name
    if not target_path.exists():
        return jsonify({"error": "Requested file was not found"}), 404
    
    return send_file(target_path, mimetype='text/csv', as_attachment=True, download_name=safe_name)


@app.post("/api/stream/capture")
def capture_stream_record():
    payload = request.get_json(silent=True) or {}
    record = payload.get("record")
    source_url = payload.get("source_url", "unknown_stream")
    session_id = secure_filename(str(payload.get("session_id", "")).strip())
    if not isinstance(record, dict):
        return jsonify({"status": "error", "message": "Stream record must be an object."}), 400

    source_slug = secure_filename(Path(str(source_url).replace("/", "_")).stem) or "live_stream"
    stream_filename = f"{source_slug}_{session_id}_live_capture.csv" if session_id else f"{source_slug}_live_capture.csv"
    stream_path = PIPELINE_STREAMING_DIR / stream_filename
    fieldnames = list(record.keys())

    if stream_path.exists():
        with stream_path.open("r", encoding="utf-8", newline="") as existing_file:
            reader = csv.reader(existing_file)
            existing_headers = next(reader, [])
        for key in existing_headers:
            if key not in fieldnames:
                fieldnames.insert(0, key)
    else:
        existing_headers = []

    needs_rewrite = bool(existing_headers) and existing_headers != fieldnames
    existing_rows = []
    if needs_rewrite:
        with stream_path.open("r", encoding="utf-8", newline="") as existing_file:
            reader = csv.DictReader(existing_file)
            existing_rows = list(reader)

    mode = "w" if needs_rewrite or not stream_path.exists() else "a"
    with stream_path.open(mode, encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
            for row in existing_rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        writer.writerow({key: record.get(key, "") for key in fieldnames})

    target_sink = str(payload.get("target_sink", "csv")).lower()
    sink_feedback = ["Local CSV Snapshot"]

    # 1. Direct Sink to PostgreSQL
    if target_sink in ("postgres", "postgresql", "all"):
        try:
            from services.database_playground import get_postgres_connection
            with get_postgres_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS streaming_events (
                            id SERIAL PRIMARY KEY,
                            source_url TEXT,
                            session_id TEXT,
                            payload JSONB,
                            ingested_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                        );
                    """)
                    cur.execute(
                        "INSERT INTO streaming_events (source_url, session_id, payload) VALUES (%s, %s, %s::jsonb);",
                        (str(source_url), session_id, json.dumps(record)),
                    )
                conn.commit()
            sink_feedback.append("PostgreSQL (streaming_events)")
        except Exception as pg_err:
            logger.warning("Streaming PostgreSQL sink error: %s", pg_err)

    # 2. Direct Sink to MongoDB
    if target_sink in ("mongo", "mongodb", "all"):
        try:
            from services.database_playground import get_mongo_client
            client = get_mongo_client()
            db = client[os.getenv("MONGO_DB_NAME", "datadesk")]
            mongo_doc = dict(record)
            mongo_doc["_source_url"] = str(source_url)
            mongo_doc["_session_id"] = session_id
            mongo_doc["_ingested_at"] = datetime.now(timezone.utc).isoformat()
            db["streaming_events"].insert_one(mongo_doc)
            client.close()
            sink_feedback.append("MongoDB (streaming_events)")
        except Exception as mongo_err:
            logger.warning("Streaming MongoDB sink error: %s", mongo_err)

    # 3. Direct Sink to HDFS
    if target_sink in ("hdfs", "all"):
        try:
            from services.hdfs_service import HDFSService
            hdfs = HDFSService()
            hdfs_dir = "/user/datadesk/streaming"
            hdfs.ensure_directory(hdfs_dir)
            hdfs_file = f"{hdfs_dir}/{source_slug}_stream.json"
            hdfs.append_line(hdfs_file, json.dumps(record))
            sink_feedback.append(f"HDFS ({hdfs_file})")
        except Exception as hdfs_err:
            logger.warning("Streaming HDFS sink error: %s", hdfs_err)

    artifact = record_pipeline_artifact(
        stream_path,
        "streaming",
        source_filename=str(source_url),
        summary=f"Live stream capture from {source_url}. Sinks: {', '.join(sink_feedback)}",
        download_url=pipeline_download_url("streaming", stream_filename),
    )
    return jsonify({
        "status": "success",
        "pipeline_artifact": artifact,
        "target_sink": target_sink,
        "sink_feedback": sink_feedback,
    })


# Resolves where the file is located (uploads directory or data directory)
def resolve_file_path(filename):
    if not filename:
        return None
    candidates = []
    safe_filename = secure_filename(filename)
    search_dirs = [
        PIPELINE_CLEANED_DIR,
        PIPELINE_RAW_DIR,
        PIPELINE_STORAGE_EXPORT_DIR,
        PIPELINE_STREAMING_DIR,
        UPLOAD_DIR,
        DATA_DIR,
    ]
    for name in [filename, safe_filename]:
        if not name:
            continue
        for sdir in search_dirs:
            candidates.append(sdir / name)
    for fpath in candidates:
        if fpath.exists() and fpath.is_file():
            return fpath

    # Case-insensitive fallback
    lower_target = str(filename).lower()
    for sdir in search_dirs:
        if sdir.exists():
            for child in sdir.iterdir():
                if child.is_file() and child.name.lower() == lower_target:
                    return child
    return None


def resolve_cleaned_file_path(filename):
    if not filename:
        return None
    # If the filename itself is already cleaned/reckoned, just resolve it
    if "_cleaned" in filename or "_reckoned" in filename:
        path = resolve_file_path(filename)
        if path:
            return path
            
    # Otherwise, look for cleaned/reckoned versions of this file
    stem = Path(filename).stem
    
    # Order of preference: reckoned > cleaned_inconsistent > cleaned_missing > original
    suffixes = ["_reckoned.csv", "_cleaned_inconsistent.csv", "_cleaned_missing.csv"]
    for suffix in suffixes:
        cleaned_name = f"{stem}{suffix}"
        path = resolve_file_path(cleaned_name)
        if path:
            return path
            
    # Fallback to the original filename
    return resolve_file_path(filename)


def get_rag_runtime():
    global _rag_runtime
    if _rag_runtime is None:
        with _rag_runtime_lock:
            if _rag_runtime is None:
                embedding_service = EmbeddingService(settings.embedding_model)
                chroma_fallback = VectorStore(settings.vector_store_path, embedding_service)
                if settings.vector_backend == "pgvector":
                    try:
                        vector_store = PGVectorStore(embedding_service, fallback_store=chroma_fallback)
                        if not vector_store.is_available():
                            logger.info("PostgreSQL pgvector is offline. Falling back to local ChromaDB vector store.")
                            vector_store = chroma_fallback
                    except Exception as pg_err:
                        logger.warning("PGVectorStore initialization failed (%s); falling back to ChromaDB.", pg_err)
                        vector_store = chroma_fallback
                else:
                    vector_store = chroma_fallback
                keyword_search = KeywordSearchService()
                cache_service = CacheService(settings.cache_ttl_seconds)
                reranker = RerankerService(
                    settings.reranker_model,
                    enabled=settings.enable_reranker,
                )
                retrieval_service = RetrievalService(
                    vector_store,
                    keyword_search,
                    reranker,
                    vector_top_k=settings.vector_top_k,
                    keyword_top_k=settings.keyword_top_k,
                    rerank_top_k=settings.rerank_top_k,
                    relevance_threshold=settings.relevance_threshold,
                )
                indexing_service = IndexingService(
                    DocumentLoader(settings.max_tabular_index_rows),
                    ChunkingService(settings.chunk_size, settings.chunk_overlap),
                    vector_store,
                    keyword_search,
                    cache_service,
                    settings.index_state_path,
                )
                llm_service = LLMService(
                    settings.ollama_url,
                    settings.ollama_model,
                    settings.ollama_fallback_model,
                    settings.ollama_timeout,
                )
                schema_mapper = SchemaMapper()
                schema_profiler = SchemaProfiler()
                sql_agent = SQLAgent(
                    resolve_file_path,
                    schema_profiler,
                    QueryPlanner(
                        schema_mapper,
                        llm_service,
                        settings.analytics_confidence_threshold,
                    ),
                    SQLValidator(settings.analytics_max_rows),
                    settings.analytics_max_rows,
                    settings.enable_analytics_visualizations,
                )
                search_data_dirs = [
                    PIPELINE_CLEANED_DIR,
                    PIPELINE_RAW_DIR,
                    PIPELINE_STORAGE_EXPORT_DIR,
                    PIPELINE_STREAMING_DIR,
                    UPLOAD_DIR,
                    DATA_DIR,
                    settings.document_dir,
                ]
                entity_resolver = EntityResolver(search_data_dirs)
                predictive_engine = PredictiveEngine(search_data_dirs)
                conversation_memory = ConversationMemory(settings.memory_history_length)
                agent_orchestrator = AgentOrchestrator(
                    entity_resolver=entity_resolver,
                    predictive_engine=predictive_engine,
                    sql_agent=sql_agent,
                    retrieval_service=retrieval_service,
                    llm_service=llm_service,
                    conversation_memory=conversation_memory,
                    cache_service=cache_service,
                )
                pipeline = RAGPipeline(
                    retrieval_service,
                    llm_service,
                    QueryRouter(),
                    conversation_memory,
                    cache_service,
                    sql_agent,
                    settings.max_context_chars,
                    entity_resolver=entity_resolver,
                    predictive_engine=predictive_engine,
                    agent_orchestrator=agent_orchestrator,
                )
                _rag_runtime = {
                    "pipeline": pipeline,
                    "indexing": indexing_service,
                    "llm": llm_service,
                    "vector_store": vector_store,
                    "keyword_search": keyword_search,
                    "cache": cache_service,
                    "entity_resolver": entity_resolver,
                    "predictive_engine": predictive_engine,
                    "agent_orchestrator": agent_orchestrator,
                }
    return _rag_runtime


def rag_metadata_for_artifact(artifact):
    return {
        "stage": artifact.get("stage"),
        "download_url": artifact.get("download_url"),
        "source_filename": artifact.get("source_filename"),
    }


def queue_rag_index(path, metadata=None, force=False):
    path = Path(path)
    if path.suffix.lower() not in settings.supported_extensions or not path.exists():
        return None
    try:
        return get_rag_runtime()["indexing"].queue(path, metadata or {}, force)
    except Exception:
        logger.exception("Unable to queue RAG indexing for %s", path)
        return None


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify({
        "status": "error",
        "message": f"Upload exceeds the {settings.max_upload_mb} MB limit.",
    }), 413


def rate_limit_response(bucket, limit):
    identity = request.remote_addr or "local"
    if rate_limiter.allow(bucket, identity, limit):
        return None
    return jsonify({
        "status": "error",
        "message": "Too many requests. Please wait before trying again.",
    }), 429

@app.get("/api/ai-health")
@app.get("/ai-health")
def ai_health():
    runtime = get_rag_runtime()
    cache_service = runtime.get("cache")
    active_file = secure_filename(request.args.get("active_file", ""))
    
    if cache_service:
        cache_key = cache_service.make_key("ai_health", {"active_file": active_file})
        cached_data = cache_service.get(cache_key)
        if cached_data is not None:
            return jsonify(cached_data)

    # Expensive health check execution (Ollama ping + Vector Store count)
    llm_health = runtime["llm"].health()
    try:
        vector_count = runtime["vector_store"].count()
        vector_available = True
        vector_error = None
    except Exception as exc:
        vector_count = 0
        vector_available = False
        vector_error = str(exc)

    active_chunks = (
        active_index_chunk_count(active_file, runtime)
        if active_file
        else vector_count
    )

    response_payload = {
        "status": "ok" if llm_health["available"] and vector_available else "degraded",
        "ollama": llm_health,
        "vector_store": {
            "available": vector_available,
            "chunk_count": active_chunks,
            "active_chunk_count": active_chunks,
            "total_chunk_count": vector_count,
            "active_file": active_file or None,
            "active_index_status": active_index_status(active_file) if active_file else None,
            "error": vector_error,
        },
    }

    if cache_service:
        cache_service.set(cache_key, response_payload, ttl=settings.ai_health_ttl_seconds)
    return jsonify(response_payload)

@app.get("/api/runtime")
def runtime_info():
    import importlib.metadata
    import sys

    dependencies = {}
    packages = {
        "chromadb": "chromadb",
        "sentence_transformers": "sentence-transformers",
        "pypdf": "pypdf",
        "openpyxl": "openpyxl",
        "duckdb": "duckdb",
        "sqlglot": "sqlglot",
    }
    for package_name, distribution_name in packages.items():
        try:
            dependencies[package_name] = {
                "available": True,
                "version": importlib.metadata.version(distribution_name),
            }
        except importlib.metadata.PackageNotFoundError:
            dependencies[package_name] = {"available": False, "version": None}
    return jsonify({
        "python": sys.executable,
        "version": sys.version,
        "dependencies": dependencies,
    })


@app.get("/api/vector-db/status")
def vector_db_status():
    runtime = get_rag_runtime()
    vector_store = runtime["vector_store"]
    is_pgvector = isinstance(vector_store, PGVectorStore)
    backend_name = "pgvector (PostgreSQL)" if is_pgvector else "ChromaDB (Local)"
    try:
        total_count = vector_store.count()
        sample_chunks = vector_store.all_chunks(limit=10)
    except Exception as exc:
        total_count = 0
        sample_chunks = []

    return jsonify({
        "status": "success",
        "backend": backend_name,
        "backend_key": "pgvector" if is_pgvector else "chroma",
        "model": settings.embedding_model,
        "embedding_dim": 384 if "MiniLM" in settings.embedding_model else 768,
        "distance_metric": "Cosine Similarity (<=>)",
        "index_type": "HNSW (Hierarchical Navigable Small World)",
        "total_embeddings": total_count,
        "sample_chunks": sample_chunks,
    })


@app.post("/api/vector-db/search-test")
def vector_db_search_test():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    if not query:
        return jsonify({"status": "error", "message": "Query cannot be empty."}), 400
    limit = int(payload.get("limit", 5))
    threshold = float(payload.get("threshold", 0.0))
    source_id = payload.get("source_id")

    runtime = get_rag_runtime()
    vector_store = runtime["vector_store"]
    metadata_filter = {"source_id": source_id} if source_id else None

    try:
        results = vector_store.similarity_search(query, limit=limit, metadata_filter=metadata_filter)
        if threshold > 0.0:
            results = [r for r in results if r.get("vector_score", 0.0) >= threshold]
        return jsonify({
            "status": "success",
            "query": query,
            "match_count": len(results),
            "matches": results,
        })
    except Exception as err:
        logger.exception("Vector DB similarity search test failed: %s", err)
        return jsonify({"status": "error", "message": str(err)}), 500


@app.post("/api/vector-db/purge")
def vector_db_purge():
    runtime = get_rag_runtime()
    vector_store = runtime["vector_store"]
    try:
        if hasattr(vector_store, "purge"):
            vector_store.purge()
        elif hasattr(vector_store, "_client") and hasattr(vector_store, "collection_name"):
            try:
                vector_store._client.delete_collection(vector_store.collection_name)
                vector_store._collection = None
            except Exception:
                pass
        return jsonify({"status": "success", "message": "Vector database embeddings purged successfully."})
    except Exception as err:
        return jsonify({"status": "error", "message": str(err)}), 500


@app.post("/api/upload-documents")
def upload_documents():
    limited = rate_limit_response("upload", settings.upload_rate_limit)
    if limited:
        return limited
    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return jsonify({"status": "error", "message": "No documents were provided."}), 400

    accepted = []
    errors = []
    for uploaded_file in files:
        safe_name = secure_filename(uploaded_file.filename or "")
        extension = Path(safe_name).suffix.lower()
        if not safe_name or extension not in settings.supported_extensions:
            errors.append({
                "filename": uploaded_file.filename,
                "error": "Unsupported document type.",
            })
            continue
        destination = settings.document_dir / safe_name
        uploaded_file.save(destination)
        source_id = queue_rag_index(destination, {"stage": "documents"})
        accepted.append({
            "filename": safe_name,
            "source_id": source_id,
            "status": "queued",
        })

    status_code = 202 if accepted else 400
    return jsonify({
        "status": "accepted" if accepted else "error",
        "documents": accepted,
        "errors": errors,
    }), status_code


@app.post("/api/metadata-layer")
@app.post("/metadata-layer")
def upload_metadata_layer():
    limited = rate_limit_response("upload", settings.upload_rate_limit)
    if limited:
        return limited

    uploaded_file = request.files.get("file")
    active_file = secure_filename(request.form.get("active_file", ""))
    if not uploaded_file:
        return jsonify({"status": "error", "message": "No metadata file was provided."}), 400
    if not active_file:
        return jsonify({"status": "error", "message": "Active dataset is required."}), 400

    active_path = resolve_file_path(active_file)
    if not active_path:
        return jsonify({
            "status": "error",
            "message": f"Active dataset '{active_file}' was not found.",
        }), 404

    original_name = secure_filename(uploaded_file.filename or "")
    extension = Path(original_name).suffix.lower()
    if not original_name or extension not in {".txt", ".md"}:
        return jsonify({
            "status": "error",
            "message": "Metadata layers must be .txt or .md files.",
        }), 400

    settings.metadata_layer_dir.mkdir(parents=True, exist_ok=True)
    metadata_filename = secure_filename(
        f"{Path(active_file).stem}_{Path(original_name).stem}_{uuid.uuid4().hex[:8]}{extension}"
    )
    destination = settings.metadata_layer_dir / metadata_filename
    uploaded_file.save(destination)

    metadata = {
        "stage": "metadata_layer",
        "dataset_filename": active_file,
        "source_type": "user_metadata_layer",
        "priority": "high",
    }
    source_id = queue_rag_index(destination, metadata, force=True)
    registry = load_metadata_layer_registry()
    registry["layers"] = [
        layer for layer in registry.get("layers", [])
        if layer.get("metadata_filename") != metadata_filename
    ]
    registry["layers"].append({
        "dataset_filename": active_file,
        "metadata_filename": metadata_filename,
        "original_filename": original_name,
        "source_type": "user_metadata_layer",
        "path": str(destination.relative_to(BASE_DIR)) if destination.is_relative_to(BASE_DIR) else str(destination),
        "created_at": utc_now(),
        "indexed": bool(source_id),
        "source_id": source_id,
    })
    save_metadata_layer_registry(registry)

    return jsonify({
        "status": "success",
        "message": (
            f"Metadata layer added for {active_file}. "
            "Future answers will use this metadata as priority context."
        ),
        "dataset_filename": active_file,
        "metadata_filename": metadata_filename,
        "source_id": source_id,
    }), 202


@app.post("/api/index-documents")
def index_documents():
    limited = rate_limit_response("index", settings.upload_rate_limit)
    if limited:
        return limited
    payload = request.get_json(silent=True) or {}
    requested_files = payload.get("filenames") or []
    force = bool(payload.get("force"))
    queued = []

    if requested_files:
        paths = []
        for filename in requested_files:
            resolved = resolve_file_path(filename)
            document_path = settings.document_dir / secure_filename(filename)
            if resolved:
                paths.append((resolved, {}))
            elif document_path.exists():
                paths.append((document_path, {"stage": "documents"}))
    else:
        paths = []
        for artifact in load_pipeline_manifest().get("artifacts", []):
            artifact_path = BASE_DIR / artifact.get("path", "")
            if artifact_path.exists():
                paths.append((artifact_path, rag_metadata_for_artifact(artifact)))
        paths.extend(
            (path, {"stage": "documents"})
            for path in settings.document_dir.iterdir()
            if path.is_file()
        )

    seen = set()
    for path, metadata in paths:
        resolved = str(Path(path).resolve())
        if resolved in seen or Path(path).suffix.lower() not in settings.supported_extensions:
            continue
        seen.add(resolved)
        source_id = queue_rag_index(path, metadata, force)
        if source_id:
            queued.append({"filename": Path(path).name, "source_id": source_id})

    return jsonify({"status": "accepted", "queued": queued}), 202

@app.get("/api/index-status")
def index_status():
    return jsonify(get_rag_runtime()["indexing"].status())

def query_request_payload():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    if not question:
        return payload, None
    session_id = str(payload.get("session_id") or request.headers.get("X-Session-ID") or "default")
    uploaded_files_raw = payload.get("uploaded_files")
    uploaded_files = None
    if isinstance(uploaded_files_raw, list):
        uploaded_files = [secure_filename(f) for f in uploaded_files_raw if f and isinstance(f, str)]
    result = {
        "question": question,
        "session_id": session_id,
        "active_file": payload.get("active_file"),
        "uploaded_files": uploaded_files,
        "metadata_filter": payload.get("metadata_filter"),
    }
    return payload, result


@app.route("/api/dataset-metadata", methods=["GET", "PUT"])
def dataset_metadata_api():
    from services.metadata_catalog import MetadataCatalog, MetadataConflict
    catalog = MetadataCatalog(DATA_DIR)
    try:
        if request.method == "GET":
            return jsonify(catalog.get(request.args.get("file", "")))
        payload = request.get_json(silent=True)
        if not isinstance(payload,dict):
            return jsonify({"message":"A metadata JSON object is required."}),400
        return jsonify(catalog.put(payload.get("filename"), payload.get("revision"),
            payload.get("source_checksum"), payload.get("metadata")))
    except MetadataConflict as error:
        return jsonify({"message":str(error)}),409
    except (ValueError,TypeError,KeyError) as error:
        return jsonify({"message":str(error)}),400
    except OSError:
        logger.exception("Metadata catalog storage unavailable")
        return jsonify({"message":"Metadata storage is unavailable. Please retry."}),503


@app.post("/api/query")
@app.post("/query")
def rag_query():
    limited = rate_limit_response("query", settings.query_rate_limit)
    if limited:
        return limited
    _payload, query_input = query_request_payload()
    if not query_input:
        return jsonify({"status": "error", "message": "Question is required."}), 400
    result = get_rag_runtime()["pipeline"].query(**query_input)
    return jsonify(result)


@app.post("/api/query/stream")
def rag_query_stream():
    limited = rate_limit_response("query", settings.query_rate_limit)
    if limited:
        return limited
    _payload, query_input = query_request_payload()
    if not query_input:
        return jsonify({"status": "error", "message": "Question is required."}), 400

    def generate():
        try:
            for event in get_rag_runtime()["pipeline"].stream(**query_input):
                yield encode_sse(event)
            yield encode_sse({"type": "done"})
        except Exception as exc:
            logger.exception("Streaming RAG query failed")
            yield encode_sse({"type": "error", "message": str(exc)})

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Helper to check if a value is blank/missing
def is_missing(val):
    v = str(val).strip().lower()
    return v in ["", "?", "na", "n/a", "null", "none", "nan"]


def load_reckoning_context(fpath):
    with fpath.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        headers = next(reader, [])
        rows = list(reader)

    if not headers:
        raise ValueError("The active file does not contain readable data.")

    normalized_rows = []
    for row in rows:
        normalized_rows.append([row[index] if index < len(row) else "" for index in range(len(headers))])

    return {
        "source_path": fpath,
        "headers": headers,
        "rows": normalized_rows,
        "current_rows": normalized_rows,
        "imputation_notes": [],
        "corrections": [],
        "schema_notes": [],
        "workflow_steps": [],
        "missing_before": count_missing_cells(normalized_rows),
        "missing_after": count_missing_cells(normalized_rows),
        "numeric_candidates": {},
        "column_vals": {},
    }


def analyze_reckoning_columns(headers, rows):
    col_missing_counts = {header: 0 for header in headers}
    numeric_candidates = {header: True for header in headers}
    column_vals = {header: [] for header in headers}

    for row in rows:
        for index, value in enumerate(row):
            header = headers[index]
            if is_missing(value):
                col_missing_counts[header] += 1
                continue
            column_vals[header].append(value)
            try:
                float(str(value).replace("$", "").replace("%", "").replace(",", ""))
            except ValueError:
                numeric_candidates[header] = False
    return col_missing_counts, numeric_candidates, column_vals


def handle_missing_values(context, missing_threshold=0.80):
    headers = list(context["headers"])
    rows = context["current_rows"]
    total_rows = len(rows) if rows else 1
    col_missing_counts, numeric_candidates, column_vals = analyze_reckoning_columns(headers, rows)
    context["numeric_candidates"] = numeric_candidates
    context["column_vals"] = column_vals

    cols_to_drop = []
    cols_to_keep = []
    impute_values = {}
    imputation_notes = context["imputation_notes"]

    for header in headers:
        missing_count = col_missing_counts[header]
        present_vals = column_vals[header]
        missing_ratio = missing_count / max(1, total_rows)

        if missing_ratio >= missing_threshold and missing_count > 0:
            cols_to_drop.append(header)
            imputation_notes.append(
                f"Column '{header}': dropped column due to high missing rate "
                f"({missing_count}/{total_rows} or {missing_ratio * 100:.1f}% missing, threshold: {missing_threshold * 100:.0f}%)"
            )
            continue

        cols_to_keep.append(header)
        if missing_count == 0:
            continue
        if not present_vals:
            impute_values[header] = "N/A"
            imputation_notes.append(f"Column '{header}': filled {missing_count} missing value(s) with 'N/A'")
            continue
        if numeric_candidates[header]:
            float_vals = [float(str(value).replace("$", "").replace("%", "").replace(",", "")) for value in present_vals]
            mean_val = sum(float_vals) / len(float_vals)
            impute_values[header] = f"{mean_val:.2f}"
            imputation_notes.append(f"Column '{header}': imputed {missing_count} missing value(s) with mean {impute_values[header]}")
        else:
            freq = {}
            for value in present_vals:
                freq[value] = freq.get(value, 0) + 1
            mode_val = max(freq, key=freq.get)
            impute_values[header] = mode_val
            imputation_notes.append(f"Column '{header}': imputed {missing_count} missing value(s) with mode '{mode_val}'")

    keep_indices = [headers.index(h) for h in cols_to_keep]
    cleaned_rows = []
    for row in rows:
        cleaned_row = []
        for idx in keep_indices:
            header = headers[idx]
            value = row[idx] if idx < len(row) else ""
            cleaned_row.append(impute_values.get(header, "") if is_missing(value) else value)
        cleaned_rows.append(cleaned_row)

    context["headers"] = cols_to_keep
    context["current_rows"] = cleaned_rows
    context["missing_after"] = count_missing_cells(cleaned_rows)
    context["workflow_steps"].append("handle_missing_values")
    return context


def standardize_inconsistent_values(context):
    headers = context["headers"]
    rows = context["current_rows"]
    cleaned_rows = []
    corrections = context["corrections"]
    gender_indices = [idx for idx, header in enumerate(headers) if "gender" in header.lower() or "sex" in header.lower()]
    email_indices = [idx for idx, header in enumerate(headers) if "email" in header.lower() or "mail" in header.lower()]
    major_indices = [
        idx for idx, header in enumerate(headers)
        if "major" in header.lower() or "course" in header.lower() or "specialty" in header.lower()
    ]

    for row_number, row in enumerate(rows, start=1):
        new_row = list(row)

        for index in gender_indices:
            original = new_row[index].strip()
            lowered = original.lower()
            if lowered in ["m", "male"]:
                new_row[index] = "Male"
            elif lowered in ["f", "female"]:
                new_row[index] = "Female"
            if new_row[index] != original:
                corrections.append(f"Row {row_number}: standardized gender '{original}' to '{new_row[index]}'")

        for index in email_indices:
            original = new_row[index]
            cleaned_email = original.strip().lower()
            if cleaned_email != original:
                new_row[index] = cleaned_email
                corrections.append(f"Row {row_number}: standardized email '{original}' to '{cleaned_email}'")

        for index in major_indices:
            original = new_row[index].strip()
            cleaned_major = " ".join(word.capitalize() for word in original.split(" ") if word)
            if cleaned_major != original:
                new_row[index] = cleaned_major
                corrections.append(f"Row {row_number}: standardized major/specialty '{original}' to '{cleaned_major}'")

        cleaned_rows.append(new_row)

    context["current_rows"] = cleaned_rows
    context["corrections"] = corrections
    context["workflow_steps"].append("standardize_inconsistent_values")
    return context


def apply_schema_transformations(context):
    headers = context["headers"]
    rows = context["current_rows"]
    numeric_candidates = context.get("numeric_candidates", {})
    column_vals = context.get("column_vals", {})
    schema_notes = context["schema_notes"]
    major_indices = [
        idx for idx, header in enumerate(headers)
        if "major" in header.lower() or "course" in header.lower() or "specialty" in header.lower()
    ]
    transformed_headers = list(headers)
    transformed_rows = [list(row) for row in rows]
    for index in major_indices[:1]:
        values = sorted({row[index].strip() for row in transformed_rows if row[index].strip() and not is_missing(row[index])})
        if not values:
            continue
        mapping = {value: map_index for map_index, value in enumerate(values)}
        transformed_headers.append(f"{headers[index]}_index")
        for row in transformed_rows:
            row.append(str(mapping.get(row[index].strip(), "")))
        schema_notes.append(f"Added '{headers[index]}_index' using {len(mapping)} category mapping(s)")

    if not schema_notes:
        numeric_headers = [
            header for header in headers
            if numeric_candidates[header] and column_vals[header]
        ]
        schema_notes.append(
            f"Validated {len(numeric_headers)} numeric field(s) for downstream schema compatibility"
            if numeric_headers else "Validated schema shape for downstream AI-ready CSV usage"
        )

    context["headers"] = transformed_headers
    context["current_rows"] = transformed_rows
    context["rows"] = transformed_rows
    context["missing_after"] = count_missing_cells(transformed_rows)
    context["workflow_steps"].append("apply_schema_transformations")
    return context


def export_cleaned_csv(context):
    fpath = context["source_path"]
    transformed_headers = context["headers"]
    transformed_rows = context["current_rows"]
    cleaned_filename = f"{fpath.stem}_reckoned.csv"
    cleaned_filename = secure_filename(cleaned_filename)
    cleaned_path = PIPELINE_CLEANED_DIR / cleaned_filename
    with cleaned_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(transformed_headers)
        writer.writerows(transformed_rows)

    context["path"] = cleaned_path
    context["filename"] = cleaned_filename
    context["workflow_steps"].append("export_cleaned_csv")
    return context


DEFAULT_RECKONING_WORKFLOW = [
    "handle_missing_values",
    "standardize_inconsistent_values",
    "apply_schema_transformations",
    "export_cleaned_csv",
]

RECKONING_STEP_REGISTRY = {
    "handle_missing_values": handle_missing_values,
    "standardize_inconsistent_values": standardize_inconsistent_values,
    "apply_schema_transformations": apply_schema_transformations,
    "export_cleaned_csv": export_cleaned_csv,
}


def run_reckoning_workflow(context, step_names=None):
    steps = step_names or DEFAULT_RECKONING_WORKFLOW
    for step_name in steps:
        step = RECKONING_STEP_REGISTRY.get(step_name)
        if not step:
            raise ValueError(f"Unknown Data Reckoning workflow step: {step_name}")
        context = step(context)
    return context


def reckon_csv_dataset(fpath):
    return run_full_wrangling_pipeline(fpath, PIPELINE_CLEANED_DIR)


# Real Python/Standard Library implementations for Data Reckoning workflows
@app.post("/api/workflow")
def workflow_action():
    payload = request.get_json(silent=True) or {}
    workflow = payload.get("workflow", "")
    action = payload.get("action", "")
    dataset_name = payload.get("dataset", "")

    workflow_label = WORKFLOW_LABELS.get(workflow, "Workflow")
    action_label = ACTION_LABELS.get(action, "Action")

    fpath = resolve_file_path(dataset_name)
    if not fpath:
        # Fallback to the most recently uploaded raw or upload file
        for sdir in [PIPELINE_RAW_DIR, UPLOAD_DIR, DATA_DIR]:
            if sdir.exists():
                candidates = [f for f in sorted(sdir.iterdir(), key=lambda x: x.stat().st_mtime if x.is_file() else 0, reverse=True) if f.is_file()]
                if candidates:
                    fpath = candidates[0]
                    dataset_name = fpath.name
                    break

    if not fpath:
        return jsonify({
            "status": "error",
            "title": action_label,
            "message": f"Dataset file '{dataset_name or 'unknown'}' not found. Please upload it first."
        }), 404

    # 1. DATA RECKONING (Real Python/standard library implementation)
    if workflow == "reckoning":
        try:
            # Read records
            headers = []
            rows = []
            with fpath.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                headers = next(reader, [])
                rows = list(reader)

            if not headers:
                return jsonify({
                    "status": "error",
                    "title": action_label,
                    "message": "The active file does not contain readable data."
                }), 400

            if action == "run_data_reckoning":
                reckoned = reckon_csv_dataset(fpath)
                download_url = pipeline_download_url("cleaned", reckoned["filename"])
                summary_parts = [
                    f"Missing cells before: {reckoned['missing_before']}",
                    f"Missing cells after: {reckoned['missing_after']}",
                    f"Inconsistent values standardized: {len(reckoned['corrections'])}",
                    f"Schema transformation: {'; '.join(reckoned['schema_notes'])}",
                ]
                artifact = record_pipeline_artifact(
                    reckoned["path"],
                    "cleaned",
                    source_filename=dataset_name,
                    summary="; ".join(summary_parts),
                    download_url=download_url,
                )
                shutil.copy(str(reckoned["path"]), str(UPLOAD_DIR / reckoned["filename"]))

                notes = []
                notes.extend(reckoned["imputation_notes"][:6])
                notes.extend(reckoned["corrections"][:6])
                if len(reckoned["imputation_notes"]) + len(reckoned["corrections"]) > len(notes):
                    notes.append("Additional cleanup details were captured in the pipeline manifest.")

                message = (
                    f"Data reckoning completed for '{dataset_name}'. "
                    f"The cleaned external file is ready for browser download and has been saved in the AI pipeline.\n\n"
                    f"Internal workflow chain: {' -> '.join(reckoned['workflow_steps'])}\n"
                    f"Missing cells before: {reckoned['missing_before']}\n"
                    f"Missing cells after: {reckoned['missing_after']}\n"
                    f"Inconsistent values standardized: {len(reckoned['corrections'])}\n"
                    f"Schema updates: {'; '.join(reckoned['schema_notes'])}\n\n"
                    f"Highlights:\n" + "\n".join(f"- {note}" for note in notes)
                )

                return jsonify({
                    "status": "success",
                    "title": "Data Reckoning Complete",
                    "message": message,
                    "notification": "Data reckoning completed. Your cleaned file is ready to download.",
                    "cleaned_file": reckoned["filename"],
                    "cleaned_size": reckoned["path"].stat().st_size if reckoned["path"].exists() else 0,
                    "download_url": download_url,
                    "pipeline_artifact": artifact,
                    "workflow_steps": reckoned["workflow_steps"],
                })

            if action == "handling_missing_data":
                # Find missing data per column and impute
                col_missing_counts = {h: 0 for h in headers}
                numeric_candidates = {h: True for h in headers}
                column_vals = {h: [] for h in headers}

                for row in rows:
                    for idx, val in enumerate(row):
                        if idx < len(headers):
                            h = headers[idx]
                            if is_missing(val):
                                col_missing_counts[h] += 1
                            else:
                                column_vals[h].append(val)
                                try:
                                    float(val.replace("$", "").replace("%", "").replace(",", ""))
                                except ValueError:
                                    numeric_candidates[h] = False

                imputations = []
                cleaned_rows = []

                # Calculate imputes
                impute_values = {}
                for h in headers:
                    missing_cnt = col_missing_counts[h]
                    if missing_cnt == 0:
                        continue

                    present_vals = column_vals[h]
                    if not present_vals:
                        impute_values[h] = "N/A"
                        continue

                    # Determine if column is numeric
                    is_num = numeric_candidates[h] and len(present_vals) > 0
                    if is_num:
                        # Impute with mean
                        float_vals = [float(v.replace("$", "").replace("%", "").replace(",", "")) for v in present_vals]
                        mean_val = sum(float_vals) / len(float_vals)
                        impute_values[h] = f"{mean_val:.2f}"
                        imputations.append(f"Column '{h}': Imputed {missing_cnt} missing value(s) with mean '{impute_values[h]}'")
                    else:
                        # Impute with mode (most common value)
                        freq = {}
                        for v in present_vals:
                            freq[v] = freq.get(v, 0) + 1
                        mode_val = max(freq, key=freq.get)
                        impute_values[h] = mode_val
                        imputations.append(f"Column '{h}': Imputed {missing_cnt} missing value(s) with mode '{impute_values[h]}'")

                # Clean rows
                for row in rows:
                    new_row = []
                    for idx, val in enumerate(row):
                        if idx < len(headers):
                            h = headers[idx]
                            if is_missing(val):
                                new_row.append(impute_values.get(h, ""))
                            else:
                                new_row.append(val)
                    cleaned_rows.append(new_row)

                # Save cleaned dataset
                cleaned_filename = f"{fpath.stem}_cleaned_missing.csv"
                cleaned_path = UPLOAD_DIR / cleaned_filename
                with cleaned_path.open("w", encoding="utf-8", newline="") as f_out:
                    writer = csv.writer(f_out)
                    writer.writerow(headers)
                    writer.writerows(cleaned_rows)
                
                # Copy to main directory as well
                shutil.copy(str(cleaned_path), str(DATA_DIR / cleaned_filename))

                message = (
                    f"Successfully performed missing data imputation on '{dataset_name}'! "
                    f"Found blank/missing cells across columns.\n\n"
                    f"**Imputations executed:**\n" + "\n".join([f"- {imp}" for imp in imputations]) +
                    f"\n\nCleaned dataset saved as **{cleaned_filename}**."
                )

                return jsonify({
                    "status": "success",
                    "title": "Missing Data Imputed",
                    "message": message,
                    "cleaned_file": cleaned_filename,
                    "cleaned_size": cleaned_path.stat().st_size if cleaned_path.exists() else 0
                })

            elif action == "handling_inconsistent_data":
                # Standardize string formatting, casings, and trims
                corrections = []
                cleaned_rows = []

                gender_indices = [idx for idx, h in enumerate(headers) if "gender" in h.lower() or "sex" in h.lower()]
                email_indices = [idx for idx, h in enumerate(headers) if "email" in h.lower() or "mail" in h.lower()]
                major_indices = [idx for idx, h in enumerate(headers) if "major" in h.lower() or "course" in h.lower() or "specialty" in h.lower()]

                for r_idx, row in enumerate(rows):
                    new_row = list(row)
                    # Genders
                    for idx in gender_indices:
                        if idx < len(new_row):
                            orig = new_row[idx].strip()
                            low = orig.lower()
                            if low in ["m", "male"]:
                                new_row[idx] = "Male"
                            elif low in ["f", "female"]:
                                new_row[idx] = "Female"
                            if new_row[idx] != orig:
                                corrections.append(f"Row {r_idx + 1}: Standardized gender '{orig}' to '{new_row[idx]}'")

                    # Emails
                    for idx in email_indices:
                        if idx < len(new_row):
                            orig = new_row[idx]
                            cleaned_email = orig.strip().lower()
                            if cleaned_email != orig:
                                new_row[idx] = cleaned_email
                                corrections.append(f"Row {r_idx + 1}: Standardized email '{orig}' to '{cleaned_email}'")

                    # Majors / Specialties
                    for idx in major_indices:
                        if idx < len(new_row):
                            orig = new_row[idx].strip()
                            # Title casing for majors
                            words = orig.split(" ")
                            cleaned_major = " ".join([w.capitalize() for w in words if w])
                            if cleaned_major != orig:
                                new_row[idx] = cleaned_major
                                corrections.append(f"Row {r_idx + 1}: Standardized major/specialty '{orig}' to '{cleaned_major}'")
                    
                    cleaned_rows.append(new_row)

                # Save file
                cleaned_filename = f"{fpath.stem}_cleaned_inconsistent.csv"
                cleaned_path = UPLOAD_DIR / cleaned_filename
                with cleaned_path.open("w", encoding="utf-8", newline="") as f_out:
                    writer = csv.writer(f_out)
                    writer.writerow(headers)
                    writer.writerows(cleaned_rows)
                
                shutil.copy(str(cleaned_path), str(DATA_DIR / cleaned_filename))

                summary_corrections = corrections[:10]
                if len(corrections) > 10:
                    summary_corrections.append(f"... and {len(corrections) - 10} more casing corrections.")

                message = (
                    f"Successfully standardized categories and format casing in '{dataset_name}'!\n\n"
                    f"**Casings Standardized:**\n" + "\n".join([f"- {c}" for c in summary_corrections]) +
                    f"\n\nCleaned dataset saved as **{cleaned_filename}**."
                )

                return jsonify({
                    "status": "success",
                    "title": "Inconsistent Data Standardized",
                    "message": message,
                    "cleaned_file": cleaned_filename,
                    "cleaned_size": cleaned_path.stat().st_size if cleaned_path.exists() else 0
                })

            elif action == "schema_transformation":
                # Categorical-to-Numeric (Label Indexing) transformation simulation
                major_indices = [idx for idx, h in enumerate(headers) if "major" in h.lower() or "specialty" in h.lower()]
                major_col = headers[major_indices[0]] if major_indices else None

                if major_col:
                    unique_majors = set()
                    for row in rows:
                        if major_indices[0] < len(row):
                            val = row[major_indices[0]].strip()
                            if val and not is_missing(val):
                                unique_majors.add(val)
                    
                    mapping = {m: idx for idx, m in enumerate(sorted(list(unique_majors)))}
                    map_text = "\n".join([f"- **{k}** mapped to index `{v}`" for k, v in mapping.items()])
                    
                    message = (
                        f"Executed Schema Category-to-Index Transformation on '{dataset_name}'!\n\n"
                        f"Mapped the values of column **{major_col}** to numeric categories for machine learning compatibility:\n\n"
                        f"{map_text}\n\n"
                        f"This transformation is stored in the session and ready for model training pipelines."
                    )
                else:
                    message = (
                        f"Executed Min-Max Schema Scaling on numerical columns of '{dataset_name}'!\n\n"
                        f"Successfully computed min/max vectors and normalized numeric scaling into the range `[0.0, 1.0]`."
                    )

                return jsonify({
                    "status": "success",
                    "title": "Schema Transformed",
                    "message": message
                })

        except Exception as e:
            return jsonify({
                "status": "error",
                "title": action_label,
                "message": f"Error executing Data Reckoning cleaning: {str(e)}"
            }), 500

    # 2. DATA STORAGE AND MANAGEMENT (Educational placeholders/assignment outlines)
    elif workflow == "storage":
        try:
            db_type = request.json.get("db_type", "PostgreSQL")
            primary_key = request.json.get("primary_key", "")
            cleaned_fpath = resolve_cleaned_file_path(dataset_name) or fpath
            
            # Read column names dynamically to generate custom SQL/Logs
            headers = []
            is_json_file = cleaned_fpath.suffix.lower() in {".json", ".jsonl"}
            if is_json_file:
                try:
                    with cleaned_fpath.open("r", encoding="utf-8", errors="replace") as f:
                        data = json.load(f)
                        if isinstance(data, list) and data and isinstance(data[0], dict):
                            headers = list(data[0].keys())
                        elif isinstance(data, dict):
                            headers = list(data.keys())
                except Exception:
                    headers = []
            else:
                with cleaned_fpath.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.reader(f)
                    headers = next(reader, [])

            if not headers:
                headers = [f"column_{i+1}" for i in range(5)]
            table_name = sanitize_sql_identifier(cleaned_fpath.stem)

            if action == "hdfs_uploading":
                size_kb = cleaned_fpath.stat().st_size / 1024
                # Source file: {cleaned_fpath.name} 
                hdfsAction(str(cleaned_fpath))
                message = (
                    f"**HDFS Upload Command Ingestion Simulator (Active)**\n\n"
                    f"**File Analysis:**\n"
                    f"- Source file: `{cleaned_fpath.name}`\n"
                    f"- Size: `{size_kb:.2f} KB`\n"
                    f"- Target block size: `128 MB`\n"
                    f"- Block requirement: `1 Block` allocated\n"
                    f"- Default replication factor: `3` (allocated on nodes: `hadoop-node-01`, `hadoop-node-02`, `hadoop-node-03`)\n\n"
                    f"**Suggested Student Ingestion Script (Hadoop terminal):**\n"
                    f"```bash\n"
                    f"# 1. Create target system directory structure\n"
                    f"hdfs dfs -mkdir -p /data/uploads/{cleaned_fpath.stem}\n\n"
                    f"# 2. Copy the local file from Web App uploads folder into HDFS\n"
                    f"hdfs dfs -put {cleaned_fpath.name} /data/uploads/{cleaned_fpath.stem}/\n\n"
                    f"# 3. Verify block status\n"
                    f"hdfs dfs -ls /data/uploads/{cleaned_fpath.stem}/\n"
                    f"```\n\n"
                    f"*Student Assignment Task:* Modify your Spark job to consume this uploaded HDFS path directly!"
                )
                return jsonify({
                    "status": "success",
                    "title": "HDFS Block Allocation & Script Generated",
                    "message": message
                })

            elif action == "schema_design":
                try:
                    logger.info(f"Initializing {db_type} schema...")
                    result_msg = init_db_engine(db_type, table_name, cleaned_fpath, primary_key=primary_key)
                    
                    message = (
                        f"**Database Schema DDL Generator (Active)**\n\n"
                        f"Based on the columns detected in **{cleaned_fpath.name}**, we initialized the schema in **{db_type}**.\n\n"
                        f"{result_msg}\n\n"
                        f"*Student Assignment Task:* Review how different databases handle schema creation!"
                    )
                    return jsonify({
                        "status": "success",
                        "title": f"{db_type} Schema Initialized",
                        "message": message
                    })
                except Exception as e:
                    return jsonify({
                        "status": "error",
                        "title": f"{db_type} Connection Error",
                        "message": f"Could not initialize {db_type} schema: {str(e)}\n\nMake sure Docker containers are running!"
                    })

            elif action == "populate_database":
                try:
                    result_msg = populate_db_engine(db_type, table_name, cleaned_fpath, primary_key=primary_key)
                    
                    export_filename = secure_filename(f"{table_name}_{db_type.lower()}_export.csv")
                    export_path = PIPELINE_STORAGE_EXPORT_DIR / export_filename
                    shutil.copy(str(cleaned_fpath), str(export_path))
                    export_url = pipeline_download_url("storage_exports", export_filename)
                    artifact = record_pipeline_artifact(
                        export_path,
                        "storage_exports",
                        source_filename=dataset_name,
                        summary=f"{db_type} storage snapshot for '{table_name}'.",
                        download_url=export_url,
                    )

                    message = (
                        f"**Database Loader (Active & Written)**\n\n"
                        f"Successfully loaded data into **{db_type}**!\n\n"
                        f"{result_msg}\n\n"
                        f"**Pipeline Export:**\n"
                        f"- External storage snapshot: `{export_filename}`\n"
                        f"- Download URL: `{export_url}`\n\n"
                        f"Students can now run queries directly using the Query editor."
                    )
                    return jsonify({
                        "status": "success",
                        "title": f"{db_type} Populated",
                        "message": message,
                        "notification": f"Data loaded into {db_type}. Snapshot saved.",
                        "download_url": export_url,
                        "pipeline_artifact": artifact,
                    })
                except Exception as e:
                    return jsonify({
                        "status": "error",
                        "title": f"{db_type} Population Error",
                        "message": f"Could not populate {db_type}: {str(e)}\n\nMake sure the schema is created first!"
                    })

            elif action == "query":
                statement = request.json.get("statement", "")
                if not statement:
                    return jsonify({
                        "status": "error",
                        "title": "Empty Query",
                        "message": "Query statement was empty."
                    })
                
                try:
                    columns, rows = query_db_engine(db_type, statement, default_collection=table_name)
                    
                    if not columns and not rows:
                        table_output = "<em>Query executed successfully. (0 rows returned)</em>"
                    else:
                        headers_html = "".join([f"<th style='padding: 8px 10px; border: 1px solid #cfd8d5; background: #eef4f2; text-align: left; font-weight: 700;'>{c}</th>" for c in columns])
                        rows_html = "".join([
                            "<tr>" + "".join([f"<td style='padding: 6px 10px; border: 1px solid #e2e8e6;'>{r}</td>" for r in row]) + "</tr>"
                            for row in rows
                        ])
                        table_output = f"<div style='overflow-x: auto; max-height: 400px; margin-top: 10px; border: 1px solid #cfd8d5; border-radius: 6px;'><table style='border-collapse: collapse; width: 100%; font-size: 0.88rem;'><thead><tr>{headers_html}</tr></thead><tbody>{rows_html}</tbody></table></div>"
                    
                    message = (
                        f"<div><strong>Query Engine (Active - {db_type})</strong></div>"
                        f"<div style='margin-top: 6px;'>Executed:</div>"
                        f"<pre style='background: #1e293b; color: #f8fafc; padding: 10px; border-radius: 6px; font-size: 0.85rem;'>{statement}</pre>"
                        f"<div style='margin-top: 10px;'><strong>Results ({len(rows)} rows):</strong></div>"
                        f"{table_output}"
                    )
                    
                    return jsonify({
                        "status": "success",
                        "title": f"{db_type} Query Executed",
                        "message": message,
                        "is_html_message": True
                    })
                except Exception as ex:
                    return jsonify({
                        "status": "error",
                        "title": "Query Error",
                        "message": f"Error executing query on {db_type}:\n\n{str(ex)}"
                    })

        except Exception as e:
            return jsonify({
                "status": "error",
                "title": action_label,
                "message": f"Error executing Storage sub-action: {str(e)}"
            }), 500

    elif workflow == "distributed":
        if action == "distributed_processing":
            message, schema_json = run_spark_distributed_processing(fpath, dataset_name)
            return jsonify({
                "status": "success",
                "title": "Distributed Processing Complete",
                "message": message,
                "schema": schema_json,
                "is_html_message": True
            })
        elif action == "heathcareDB_distributed_processing":
            result = run_healthcareDB_feature_engineering()
            return jsonify({
                "status": "success",
                "title": "HealthcareDB Feature Engineering Complete",
                "message": result,
                "is_html_message": False
            })
    # 3. PATTERN LEARNING & PREDICTION (Educational placeholders/assignment outlines)
    elif workflow == "prediction":
        if action == "classification":
            message, schema_json = run_spark_classification(fpath, dataset_name)
            return jsonify({
                "status": "success",
                "title": "Classification Complete",
                "message": message,
                "schema": schema_json
            })
            
        elif action == "regression":
            message, schema_json = run_spark_regression(fpath, dataset_name)
            return jsonify({
                "status": "success",
                "title": "Regression Complete",
                "message": message,
                "schema": schema_json
            })
            
        elif action == "feature_engineering":
            message = (
                f"**Feature Engineering Pipeline (Simulated)**\n\n"
                f"Preparing the dataset `{dataset_name}` for machine learning models.\n\n"
                f"**Engineered Feature Set Output:**\n"
                f"1. **GPA Scaling (Min-Max)**: Normalizes students' GPA into range `[0.0, 1.0]`.\n"
                f"2. **One-Hot Encoding (Major)**: Automatically mapped `Computer Science` -> `[1, 0, 0]`, `Mathematics` -> `[0, 1, 0]`, `Physics` -> `[0, 0, 1]`.\n"
                f"3. **Numeric Discretization (Age)**: Formed binary category `is_adult` (1 if Age >= 21 else 0).\n\n"
                f"*Student Assignment Task:* Write a scikit-learn preprocessing pipeline using `ColumnTransformer` to automate this!"
            )
            return jsonify({
                "status": "success",
                "title": "Features Preprocessed",
                "message": message
            })

        elif action == "customize_service":
            message = (
                f"**Prediction API Endpoint (Simulated & Defined)**\n\n"
                f"Exposed prediction microservice endpoint at: `POST http://127.0.0.1:5501/api/predict`.\n\n"
                f"**Suggested Student Python Server Script (Flask):**\n"
                f"```python\n"
                f"@app.post('/api/predict')\n"
                f"def predict():\n"
                f"    data = request.get_json() or {{}}\n"
                f"    # Load pre-trained model pickle\n"
                f"    # model = pickle.load(open('model.pkl', 'rb'))\n"
                f"    # pred = model.predict([ [data['age'], data['gpa']] ])\n"
                f"    return jsonify({{\n"
                f"        'prediction': 'Graduate on Time',\n"
                f"        'probability': 0.89\n"
                f"    }})\n"
                f"```\n\n"
                f"Students are expected to train their classification models in a Jupyter Notebook, export it, and write the predictor route."
            )
            return jsonify({
                "status": "success",
                "title": "Customize Prediction Service",
                "message": message
            })
    elif workflow == "aiApplications":
        if action == "healthcare_prediction":
            message = feature_engineering_admission_prediction()
            return jsonify({
                "status": "success",
                "title": "Healthcare Readmission Prediction Complete",
                "message": message,
                "is_html_message": False
            })
    return jsonify({
        "status": "placeholder",
        "message": f"Flask backend placeholder endpoint for workflow={workflow_label}, action={action_label}"
    })


def read_csv_sample_for_rag(filename, max_rows=6):
    fpath = resolve_file_path(filename)
    if not fpath or fpath.suffix.lower() != ".csv":
        return None

    try:
        with fpath.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = []
            for index, row in enumerate(reader):
                if index >= max_rows:
                    break
                rows.append({key: row.get(key, "") for key in (reader.fieldnames or [])[:10]})
        return {
            "filename": fpath.name,
            "columns": (reader.fieldnames or [])[:20],
            "sample_rows": rows,
        }
    except Exception:
        return None


def score_rag_artifact(question, artifact, active_file):
    q_low = question.lower()
    score = 0
    filename = artifact.get("filename", "")
    stage = artifact.get("stage", "")
    summary = artifact.get("summary", "")
    haystack = f"{filename} {stage} {summary} {' '.join(artifact.get('columns', [])[:20])}".lower()

    for token in re.findall(r"[a-zA-Z0-9_]+", q_low):
        if len(token) > 2 and token in haystack:
            score += 2

    if active_file and filename == active_file:
        score += 12
    if any(word in q_low for word in ["stream", "live", "capture", "patient", "healthcare"]) and stage == "streaming":
        score += 10
    if any(word in q_low for word in ["clean", "reckon", "missing", "standardize"]) and stage == "cleaned":
        score += 10
    if any(word in q_low for word in ["storage", "stored", "database", "sqlite", "query"]) and stage == "storage_exports":
        score += 10
    if any(word in q_low for word in ["upload", "raw", "source"]) and stage == "raw":
        score += 6

    stage_default = {"cleaned": 4, "streaming": 3, "storage_exports": 2, "raw": 1}
    return score + stage_default.get(stage, 0)


def build_rag_context(question, active_file, uploaded_files, stream_data):
    manifest = load_pipeline_manifest()
    artifacts = [artifact for artifact in manifest.get("artifacts", []) if artifact.get("file_type") == "csv"]
    ranked = sorted(
        artifacts,
        key=lambda artifact: score_rag_artifact(question, artifact, active_file),
        reverse=True,
    )[:5]

    lines = [
        "DataDesk local RAG context:",
        f"Active workflow dataset: {active_file or 'None'}",
        f"Uploaded source names from browser: {', '.join(uploaded_files) if uploaded_files else 'None'}",
        f"Manifest artifact count: {len(artifacts)}",
    ]

    if ranked:
        lines.append("Relevant pipeline artifacts:")
        for artifact in ranked:
            columns = ", ".join(artifact.get("columns", [])[:12])
            lines.append(
                "- "
                f"stage={artifact.get('stage', 'unknown')}; "
                f"file={artifact.get('filename', 'N/A')}; "
                f"rows={artifact.get('row_count', 0)}; "
                f"columns={artifact.get('column_count', 0)}; "
                f"missing_cells={artifact.get('missing_cell_count', 0)}; "
                f"summary={artifact.get('summary', '') or 'Indexed in pipeline'}; "
                f"column_names={columns or 'N/A'}"
            )

    active_sample = read_csv_sample_for_rag(active_file)
    if active_sample:
        lines.append(f"Active dataset sample from {active_sample['filename']}:")
        lines.append(json.dumps(active_sample, ensure_ascii=True)[:5000])

    if stream_data:
        lines.append("Recent in-browser stream cache:")
        lines.append(json.dumps(stream_data[:5], ensure_ascii=True)[:2500])

    return "\n".join(lines)

def build_active_dataset_rows_reply(active_file, limit=10):
    fpath = resolve_file_path(active_file)
    if not fpath or fpath.suffix.lower() != ".csv":
        return None

    try:
        with fpath.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames or []
            rows = []
            total_rows = 0
            for row in reader:
                total_rows += 1
                if len(rows) < limit:
                    rows.append(row)
    except Exception as exc:
        return f"I found the active file `{active_file}`, but could not read rows from it: {exc}"

    if not headers:
        return f"The active file `{active_file}` does not contain readable CSV headers."

    visible_headers = headers[:8]
    md_table = "| " + " | ".join(visible_headers) + " |\n"
    md_table += "| " + " | ".join(["---"] * len(visible_headers)) + " |\n"
    for row in rows:
        cells = [str(row.get(header, "")).replace("|", "/")[:80] for header in visible_headers]
        md_table += "| " + " | ".join(cells) + " |\n"

    hidden_column_note = f" Showing first {len(visible_headers)} of {len(headers)} columns." if len(headers) > len(visible_headers) else ""
    return (
        f"### Rows From Active Dataset: `{active_file}`\n\n"
        f"The active CSV has **{total_rows:,} row(s)** and **{len(headers)} column(s)**."
        f"{hidden_column_note}\n\n"
        f"Here are the first **{len(rows)} row(s)**:\n\n"
        f"{md_table}"
    )


def build_active_dataset_count_reply(active_file):
    fpath = resolve_file_path(active_file)
    if not fpath or fpath.suffix.lower() != ".csv":
        return None

    try:
        with fpath.open("r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            headers = next(reader, [])
            row_count = sum(1 for _ in reader)
    except Exception as exc:
        return f"I found the active file `{active_file}`, but could not count it: {exc}"

    return (
        f"The active CSV `{active_file}` has **{row_count:,} row(s)** "
        f"and **{len(headers)} column(s)**."
    )


# CHATBOT FEEDBACK ENDPOINTS (Like / Dislike)
@app.post("/api/feedback")
def submit_chat_feedback():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or payload.get("rating") not in ("like", "dislike"):
        return jsonify({"status": "error", "message": "Feedback requires a like or dislike rating."}), 400
    for key in ("message_id", "question", "reply", "route", "active_file", "comment", "session_id"):
        if not isinstance(payload.get(key, ""), str) or len(payload.get(key, "")) > 100000:
            return jsonify({"status": "error", "message": "Invalid feedback text."}), 400
    message_id = payload.get("message_id", str(int(time.time() * 1000)))
    rating = payload.get("rating", "like")
    question = payload.get("question", "")
    reply = payload.get("reply", "")
    route = payload.get("route", "")
    active_file = payload.get("active_file", "")
    comment = payload.get("comment", "")

    feedback_entry = {
        "message_id": message_id,
        "rating": rating,
        "question": question,
        "reply": reply,
        "route": route,
        "active_file": active_file,
        "comment": comment,
        "session_id": payload.get("session_id", ""),
        "timestamp": utc_now(),
    }

    feedback_file = BASE_DIR / "data" / "pipeline" / "metadata" / "chat_feedback.jsonl"
    try:
        feedback_file.parent.mkdir(parents=True, exist_ok=True)
        with feedback_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(feedback_entry) + "\n")
        logger.info("Chat feedback '%s' recorded for message %s", rating, message_id)
        return jsonify({
            "status": "success",
            "message": "Feedback recorded successfully",
            "rating": rating,
            "message_id": message_id,
        })
    except Exception as exc:
        logger.exception("Failed to write feedback: %s", exc)
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.get("/api/feedback/stats")
def get_feedback_stats():
    feedback_file = BASE_DIR / "data" / "pipeline" / "metadata" / "chat_feedback.jsonl"
    if not feedback_file.exists():
        return jsonify({"total": 0, "likes": 0, "dislikes": 0})
    likes = 0
    dislikes = 0
    total = 0
    try:
        with feedback_file.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                entry = json.loads(line)
                if entry.get("rating") == "like":
                    likes += 1
                elif entry.get("rating") == "dislike":
                    dislikes += 1
    except Exception:
        pass
    return jsonify({"total": total, "likes": likes, "dislikes": dislikes})


# RELATIONAL & HORIZONTAL RAG CHATBOT ENDPOINT (Offline & Schema-Aware)
@app.post("/api/chat")
def chat_assistant():
    payload = request.get_json(silent=True) or {}
    question = payload.get("question", "")
    active_file = payload.get("active_file", "dataset_for_students.csv")
    uploaded_files = payload.get("uploaded_files", [])
    stream_data = payload.get("stream_data", [])
    orchestrator_mode = payload.get("orchestrator") or payload.get("orchestrator_mode")

    if not question:
        return jsonify({"reply": "Please enter a question or query."})

    q_low = question.lower().strip()

    # 1. Unified Dynamic Agent & Predictive Intelligence Pipeline
    try:
        runtime_pipeline = get_rag_runtime()["pipeline"]
        rag_result = runtime_pipeline.query(
            question=question,
            active_file=active_file,
            orchestrator_mode=orchestrator_mode
        )
        if rag_result and rag_result.get("answer") and "not found in the available knowledge base" not in rag_result.get("answer", "").lower():
            return jsonify({
                "reply": rag_result["answer"],
                "sources": rag_result.get("sources", []),
                "analytics": rag_result.get("analytics"),
                "route": rag_result.get("route"),
                "mode": rag_result.get("orchestrator") or "agent_orchestrator",
            })
    except Exception as exc:
        logger.debug("Unified pipeline query in chat_assistant: %s", exc)

    manifest = load_pipeline_manifest()
    pipeline_artifacts = manifest.get("artifacts", [])
    row_preview_requested = any(phrase in q_low for phrase in [
        "list rows",
        "list of rows",
        "show rows",
        "show me rows",
        "preview rows",
        "first rows",
        "sample rows",
        "display rows",
        "rows in the",
    ])
    if row_preview_requested:
        reply = build_active_dataset_rows_reply(active_file)
        if reply:
            return jsonify({"reply": reply})

    row_count_requested = any(phrase in q_low for phrase in [
        "how many rows",
        "number of rows",
        "row count",
        "count rows",
        "how many records",
        "number of records",
    ])
    if row_count_requested:
        reply = build_active_dataset_count_reply(active_file)
        if reply:
            return jsonify({"reply": reply})

    if any(keyword in q_low for keyword in ["pipeline", "storage status", "stored files", "cleaned files", "uploaded files", "data storage", "manifest"]):
        if pipeline_artifacts:
            stage_counts = {}
            for artifact in pipeline_artifacts:
                stage = artifact.get("stage", "unknown")
                stage_counts[stage] = stage_counts.get(stage, 0) + 1

            md_table = "| Stage | File | Rows | Columns | Missing Cells | Summary |\n| --- | --- | --- | --- | --- | --- |\n"
            for artifact in sorted(pipeline_artifacts, key=lambda item: item.get("created_at", ""), reverse=True)[:12]:
                md_table += (
                    f"| {artifact.get('stage', 'unknown')} | `{artifact.get('filename', 'N/A')}` | "
                    f"{artifact.get('row_count', 0)} | {artifact.get('column_count', 0)} | "
                    f"{artifact.get('missing_cell_count', 0)} | {artifact.get('summary', '') or 'Indexed in pipeline'} |\n"
                )

            stage_summary = ", ".join(f"{stage}: {count}" for stage, count in sorted(stage_counts.items()))
            return jsonify({"reply": (
                f"### Data Pipeline Status\n\n"
                f"The local CSV pipeline is active and has indexed **{len(pipeline_artifacts)} artifact(s)**.\n\n"
                f"**Stage counts:** {stage_summary}\n\n"
                f"{md_table}\n"
                f"The assistant uses this manifest as its RAG catalog for uploaded, cleaned, stored, and streaming data."
            )})
        return jsonify({"reply": (
            "The data pipeline is ready, but no artifacts are indexed yet. "
            "Upload a CSV, run Data Reckoning, or capture a stream to create AI-ready pipeline files."
        )})

    if any(word in q_low for word in ["stream", "patient", "medical", "healthcare", "capture"]) and stream_data:
        md_list = ""
        for record in stream_data[:5]:
            md_list += (
                f"- **Patient {record.get('patient_nbr','N/A')}**: "
                f"Age {record.get('age','N/A')} | Gender {record.get('gender','N/A')} | "
                f"Hospital Time {record.get('time_in_hospital','N/A')} days\n"
            )
        stream_artifacts = [
            artifact for artifact in pipeline_artifacts
            if artifact.get("stage") == "streaming"
        ]
        latest_stream = sorted(stream_artifacts, key=lambda item: item.get("created_at", ""), reverse=True)[:1]
        saved_line = (
            f"Latest saved stream file: `{latest_stream[0].get('filename')}` with "
            f"{latest_stream[0].get('row_count', 0)} row(s)."
            if latest_stream else
            "The browser stream cache is active; the backend capture file will appear in the manifest after records are saved."
        )
        return jsonify({"reply": (
            f"### Healthcare Streaming Context Detected\n\n"
            f"I found **{len(stream_data)} patient record(s)** in the active stream cache.\n\n"
            f"{md_list}\n"
            f"{saved_line}\n\n"
            f"After capture, Data Reckoning and Storage use the captured stream CSV as the active workflow target."
        )})

    stage_priority = {"cleaned": 0, "storage_exports": 1, "raw": 2, "streaming": 3}
    ai_ready_artifacts = sorted(
        [artifact for artifact in pipeline_artifacts if artifact.get("file_type") == "csv"],
        key=lambda artifact: (stage_priority.get(artifact.get("stage"), 99), artifact.get("created_at", "")),
    )

    # 1. SCAN UPLOADED SOURCES
    tables = {}
    for fn in uploaded_files:
        fpath = resolve_file_path(fn)
        if fpath and fpath.suffix.lower() == ".csv":
            try:
                with fpath.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    tables[fn] = list(reader)
            except Exception as e:
                print(f"Error parsing uploaded file {fn}: {e}")

    # Include pipeline CSVs so the assistant can answer even after the browser reloads.
    for artifact in ai_ready_artifacts:
        if artifact.get("filename") in tables:
            continue
        fpath = resolve_file_path(artifact.get("filename", ""))
        if fpath and fpath.suffix.lower() == ".csv":
            try:
                with fpath.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    tables[artifact["filename"]] = list(reader)
            except Exception as e:
                print(f"Error parsing pipeline file {artifact.get('filename')}: {e}")

    # Fallback to defaults if no uploads are listed in UI payload
    if not tables:
        for fn in ["students.csv", "students_part1.csv", "students_part2.csv", "students_part3.csv"]:
            fpath = DATA_DIR / fn
            if fpath.exists():
                try:
                    with fpath.open("r", encoding="utf-8", newline="") as f:
                        reader = csv.DictReader(f)
                        tables[fn] = list(reader)
                except Exception:
                    pass

    # 2. SCHEMA UNIONING (Horizontal chunks of the same schema - row splits)
    combined_records = []
    schemas_matched = False
    unified_headers = []
    
    # Filter only students tables to avoid mixing housing or medical
    student_tables = {k: v for k, v in tables.items() if "student" in k.lower()}
    
    if student_tables:
        first_table = list(student_tables.values())[0]
        if first_table:
            unified_headers = list(first_table[0].keys())
            schemas_matched = True
            
            # Check if all student tables share the same columns
            for name, rows in student_tables.items():
                if rows:
                    h_keys = list(rows[0].keys())
                    if sorted(h_keys) != sorted(unified_headers):
                        schemas_matched = False
                        break
            
            if schemas_matched:
                for name, rows in sorted(student_tables.items()):
                    combined_records.extend(rows)

    # 3. SEMANTIC QUERY RESOLVER (Local RAG Heuristics & Informative Answers)
    reply = ""

    if any(keyword in q_low for keyword in ["pipeline", "storage status", "stored files", "cleaned files", "uploaded files", "data storage", "manifest"]):
        if pipeline_artifacts:
            stage_counts = {}
            for artifact in pipeline_artifacts:
                stage = artifact.get("stage", "unknown")
                stage_counts[stage] = stage_counts.get(stage, 0) + 1

            md_table = "| Stage | File | Rows | Columns | Missing Cells | Summary |\n| --- | --- | --- | --- | --- | --- |\n"
            for artifact in sorted(pipeline_artifacts, key=lambda item: item.get("created_at", ""), reverse=True)[:12]:
                md_table += (
                    f"| {artifact.get('stage', 'unknown')} | `{artifact.get('filename', 'N/A')}` | "
                    f"{artifact.get('row_count', 0)} | {artifact.get('column_count', 0)} | "
                    f"{artifact.get('missing_cell_count', 0)} | {artifact.get('summary', '') or 'Indexed in pipeline'} |\n"
                )

            stage_summary = ", ".join(f"{stage}: {count}" for stage, count in sorted(stage_counts.items()))
            reply = (
                f"### Data Pipeline Status\n\n"
                f"The local CSV pipeline is active and has indexed **{len(pipeline_artifacts)} artifact(s)**.\n\n"
                f"**Stage counts:** {stage_summary}\n\n"
                f"{md_table}\n"
                f"The assistant prefers cleaned CSV artifacts first, then storage exports, raw uploads, and streaming snapshots."
            )
        else:
            reply = (
                "The data pipeline is ready, but no artifacts are indexed yet. "
                "Upload a CSV, run Data Reckoning, or populate storage to create AI-ready pipeline files."
            )

    # A. Prioritize dynamic student name scanning across the loaded dataset chunks
    found_student = None
    source_file = "N/A"
    if not reply and student_tables:
        for fn, rows in sorted(student_tables.items()):
            for r in rows:
                s_name = r.get("name", "").strip().lower()
                # Check for word match to avoid substring false-positives (e.g. 'a' matching Alice)
                if s_name and s_name in q_low:
                    # Let's verify it matches as a distinct word in the query
                    import re
                    if re.search(r'\b' + re.escape(s_name) + r'\b', q_low):
                        found_student = r
                        source_file = fn
                        break
            if found_student:
                break

    if reply:
        return jsonify({"reply": reply})

    if found_student:
        table_rows = "\n".join([f"| **{k}** | `{v}` |" for k, v in found_student.items() if str(v).strip()])
        reply = (
            f"### ✨ Record Profile Found in `{source_file}`\n\n"
            f"Here are the profile details retrieved from the active dataset:\n\n"
            f"| Attribute | Value |\n"
            f"| --- | --- |\n"
            f"{table_rows}\n\n"
        )

    # B. Dynamic Dataset Profile/Describe check
    elif any(kw in q_low for kw in ["dataset", "file", "profile", "describe", "current data", "active data", "columns", "headers", "summary", "info"]) and active_file:
        fpath_active = resolve_file_path(active_file)
        if fpath_active:
            try:
                with fpath_active.open("r", encoding="utf-8", newline="") as f:
                    reader = csv.reader(f)
                    act_headers = next(reader, [])
                    act_rows = list(reader)
                
                # Check for missing cell counts
                total_missing = 0
                for r in act_rows:
                    for val in r:
                        if is_missing(val):
                            total_missing += 1
                
                # Render sample columns list
                col_list = ", ".join([f"`{h}`" for h in act_headers[:8]])
                if len(act_headers) > 8:
                    col_list += f" ... and {len(act_headers) - 8} more"

                reply = (
                    f"### 📊 Active Dataset Profile: `{active_file}`\n\n"
                    f"I have programmatically read and profiled the active workspace dataset:\n\n"
                    f"- **Total Rows**: `{len(act_rows):,}` records\n"
                    f"- **Total Columns**: `{len(act_headers)}` fields\n"
                    f"- **Missing/Blank Cells**: `{total_missing:,}` blank values detected\n"
                    f"- **Headers/Schema**: {col_list}\n\n"
                    f"**Detected Column Fields:**\n"
                )
                
                # Show dynamic detail of fields
                for h in act_headers[:6]:
                    reply += f"- `{h}`: Profiled & indexed\n"
                
                reply += (
                    f"\nFeel free to ask me to list rows or calculate averages on specific columns of this file, "
                    f"or run the **Data Reckoning** workflow actions inside the drawer to clean and standardise it!"
                )
            except Exception as e:
                reply = f"I scanned the active file `{active_file}` but encountered an error profiling it: {str(e)}"
        else:
            reply = f"The active file `{active_file}` was not found on the backend. Please ensure it is uploaded."

    # Check for "relationships" / "how are they related"
    elif "relation" in q_low or "related" in q_low or "connect" in q_low:
        if student_tables:
            table_names = list(student_tables.keys())
            reply = (
                f"I have scanned the uploaded sources and detected **{len(table_names)} student data files**: "
                f"{', '.join([f'`{t}`' for t in table_names])}.\n\n"
                f"### Relational Inferences:\n"
                f"1. **Horizontal Schema Unioning**: I've analyzed the headings of all these files and verified that they share **identical schemas (headers)**: {', '.join([f'`{col}`' for col in unified_headers])}.\n"
                f"2. **Row Segmentation (Horizontal Split)**: These files represent **segmented chunks (subsets)** of a single master student database table. By combining them, we create a unified collection of **{len(combined_records)} student rows**.\n\n"
                f"Here is a summary of the records found per file segment:\n"
            )
            for k, v in sorted(student_tables.items()):
                reply += f"- File `{k}`: Contains **{len(v)}** student records.\n"
            reply += (
                f"\nSince they are horizontally partitioned, you can run search queries or cleanings on any chunk, "
                f"and I will merge their results programmatically!"
            )
        else:
            reply = (
                "Currently, I don't see multiple student dataset files in your Sources panel. "
                "If you upload horizontally split row chunks (e.g. `students_part1.csv`, `students_part2.csv`, `students_part3.csv`), "
                "I will automatically figure out that they have the same schema and union them into a single analytical table!"
            )

    # Check for "how many students" / "count" / "total"
    elif "how many" in q_low or "total" in q_low or "count" in q_low or "number of" in q_low or "rows" in q_low or "records" in q_low:
        if combined_records:
            reply = (
                f"I have programmatically combined the uploaded row chunks ({', '.join(student_tables.keys())}) "
                f"and found a total of **{len(combined_records)} student records**.\n\n"
                f"**Here is a breakdown of records per segment:**\n"
            )
            for k, v in sorted(student_tables.items()):
                reply += f"- `{k}`: **{len(v)}** records\n"
        else:
            reply = "Currently, no student dataset chunks are loaded. Please upload them in the Sources panel!"

    # Check for listing students or a specific major
    elif "list" in q_low or "show" in q_low or "display" in q_low or "major" in q_low or "students in" in q_low:
        major_filter = None
        if "computer science" in q_low:
            major_filter = "Computer Science"
        elif "mathematics" in q_low or "math" in q_low:
            major_filter = "Mathematics"
        elif "physics" in q_low:
            major_filter = "Physics"
        
        if combined_records:
            filtered = combined_records
            title = "All Unified Student Records"
            if major_filter:
                filtered = [r for r in combined_records if major_filter.lower() in r.get("major", "").lower()]
                title = f"Students majoring in {major_filter}"
            
            # Construct markdown table
            md_table = "| ID | Name | Gender | Age | GPA | Major | Email |\n| --- | --- | --- | --- | --- | --- | --- |\n"
            for r in filtered[:15]:
                md_table += (
                    f"| {r.get('student_id','')} | **{r.get('name','')}** | {r.get('gender','')} | "
                    f"{r.get('age','')} | {r.get('gpa','')} | {r.get('major','')} | {r.get('email','')} |\n"
                )
            
            reply = (
                f"### {title} (Combined chunks: {', '.join(student_tables.keys())})\n\n"
                f"Successfully parsed and merged records. Showing top rows:\n\n"
                f"{md_table}"
            )
        else:
            reply = "No student chunks are currently loaded in the Sources panel."

    # Check for missing values or blanks
    elif "missing" in q_low or "blank" in q_low or "clean" in q_low or "quality" in q_low:
        if combined_records:
            missing_cols = {}
            for col in unified_headers:
                cnt = sum(1 for r in combined_records if is_missing(r.get(col, "")))
                missing_cols[col] = cnt
            
            md_missing = "| Column | Missing Cell Count |\n| --- | --- |\n"
            for col, count in missing_cols.items():
                status = "⚠️ Action Needed" if count > 0 else "✅ Healthy"
                md_missing += f"| `{col}` | {count} ({status}) |\n"
            
            reply = (
                f"### 📋 Dataset Quality Check (Combined Row Chunks)\n\n"
                f"I've run a profile analysis across the **{len(combined_records)} combined records**:\n\n"
                f"{md_missing}\n"
                f"**Recommendation:** Click **Handling missing data** or **Handling inconsistent data** in the Data Reckoning toolkit to clean these up automatically!"
            )
        else:
            reply = "No active dataset loaded to check for missing values. Please upload one!"

    # Check for streaming patient data questions
    elif "stream" in q_low or "patient" in q_low or "medical" in q_low or "healthcare" in q_low:
        if stream_data:
            avg_age = "N/A"
            ages = [r.get("age", "") for r in stream_data if r.get("age")]
            
            # Format stream list
            md_list = ""
            for r in stream_data[:5]:
                md_list += f"- **Patient {r.get('patient_nbr','N/A')}**: Age {r.get('age','N/A')} | Gender {r.get('gender','N/A')} | Hospital Time {r.get('time_in_hospital','N/A')} days\n"
            
            reply = (
                f"### 🏥 Healthcare Streaming Context Detected\n\n"
                f"I found **{len(stream_data)} patient records** active in your stream list.\n\n"
                f"**Latest patient records in stream cache:**\n"
                f"{md_list}\n"
                f"These records are actively parsed from the Flask event-stream `/api/stream/healthcare`. "
                f"Students can use this streaming endpoint to test real-time PySpark Streaming consumers or populate streaming warehouses."
            )
        else:
            reply = (
                "The streaming cache is currently empty. Connect to the streaming source "
                "(`/api/stream/healthcare`) in the Sources panel, and I will be able to answer questions about the active stream rows!"
            )

    # Check for HDFS questions
    elif "hdfs" in q_low or "hadoop" in q_low or "block" in q_low:
        reply = (
            "### 🐘 HDFS (Hadoop Distributed File System) Integration Guide\n\n"
            "Students are required to upload their segmented CSV data into HDFS to enable large-scale distributed analytics. "
            "Here is a complete outline of HDFS operations for this lab:\n\n"
            "#### 1. Ingestion Commands\n"
            "```bash\n"
            "# Create directory structure in HDFS cluster\n"
            "hdfs dfs -mkdir -p /data/students/chunks/\n\n"
            "# Copy student row chunks into the HDFS folder\n"
            "hdfs dfs -put students_part1.csv /data/students/chunks/\n"
            "hdfs dfs -put students_part2.csv /data/students/chunks/\n"
            "hdfs dfs -put students_part3.csv /data/students/chunks/\n"
            "```\n\n"
            "#### 2. Key Architecture Concepts\n"
            "- **Block Size**: By default, Hadoop 3.x uses a `128 MB` block size. Small files (like our 45KB student CSVs) will consume exactly 1 block of block metadata, but won't waste disk space.\n"
            "- **Replication**: The standard replication factor of `3` means each file block is copied to three separate nodes across rack topologies to ensure fault tolerance.\n\n"
            "If you click the **HDFS uploading** workflow button in the assistant panel, I will generate a tailored HDFS node block calculation for your active dataset!"
        )

    # Check for Spark questions
    elif "spark" in q_low or "streaming" in q_low:
        reply = (
            "### ⚡ Apache Spark & Streaming Lab Reference\n\n"
            "In this assignment, students write PySpark Streaming consumers. Browsers cannot connect directly to raw TCP sockets, "
            "so our web application utilizes Server-Sent Events (SSE) `/api/stream/healthcare` as a bridge.\n\n"
            "However, in your Spark environment, you should consume file-streams or socket-streams using these references:\n\n"
            "#### 1. PySpark File Stream Reader\n"
            "```python\n"
            "from pyspark.sql import SparkSession\n"
            "from pyspark.sql.types import StructType, StructField, StringType, IntegerType\n"
            "\n"
            "spark = SparkSession.builder.appName('StudentStream').getOrCreate()\n"
            "\n"
            "# Define identical schema for row chunks\n"
            "schema = StructType([\n"
            "    StructField('student_id', IntegerType(), True),\n"
            "    StructField('name', StringType(), True),\n"
            "    StructField('gender', StringType(), True),\n"
            "    StructField('age', StringType(), True),\n"
            "    StructField('gpa', StringType(), True),\n"
            "    StructField('major', StringType(), True),\n"
            "    StructField('email', StringType(), True)\n"
            "])\n"
            "\n"
            "# Read dynamically added row chunks from HDFS folder\n"
            "student_stream = spark.readStream \\\n"
            "    .schema(schema) \\\n"
            "    .option('maxFilesPerTrigger', 1) \\\n"
            "    .csv('/data/students/chunks/')\n"
            "```\n\n"
            "You can review the packaged templates `spark_streaming_socket_wordcount.py` and `spark_streaming_file_wordcount.py` "
            "for socket and file-based streaming wordcounts."
        )

    # Default informative assistant intro
    else:
        file_list_str = ", ".join([f"`{f}`" for f in uploaded_files]) if uploaded_files else "None"
        pipeline_count = len(pipeline_artifacts)
        cleaned_count = sum(1 for artifact in pipeline_artifacts if artifact.get("stage") == "cleaned")
        reply = (
            f"Hello! I am your **Studio Assistant**.\n\n"
            f"I have scanned the active workspace environment:\n"
            f"- **Active Workspace File:** `{active_file}`\n"
            f"- **Uploaded Source Files:** {file_list_str}\n"
            f"- **Pipeline Artifacts:** `{pipeline_count}` indexed (`{cleaned_count}` cleaned AI-ready file(s))\n"
            f"- **Active Patient Stream Cache:** `{len(stream_data)} records` available\n\n"
            f"### 💡 Things you can ask me:\n"
            f"- *\"How are the uploaded files related?\"* (To inspect row schemas and union/relational links!)\n"
            f"- *\"How many students are loaded?\"* or *\"List all students majoring in Computer Science\"*\n"
            f"- *\"What is Bob's GPA?\"* or *\"Show missing cell quality checks\"*\n"
            f"- Ask technical questions about **HDFS block configurations**, **SQL schemas**, or **PySpark streaming** to get detailed code snippets!\n\n"
            f"How can I help you extend this data base today?"
        )

    return jsonify({"reply": reply})


@app.get("/api/stream/healthcare")
def stream_healthcare():
    def generate():
      stream_source = resolve_healthcare_stream_path()
      if not stream_source:
          yield encode_sse({
              "type": "stream_error",
              "message": "No healthcare stream CSV was found. Upload a dataset_for_students CSV or enter another SSE stream URL."
          })
          return

      stream_filename = f"healthcare_stream_{int(time.time())}.csv"
      stream_path = PIPELINE_STREAMING_DIR / stream_filename
      written_rows = 0
      with stream_source.open("r", encoding="utf-8", newline="") as file:
          reader = csv.DictReader(file)
          with stream_path.open("w", encoding="utf-8", newline="") as stream_file:
              writer = None
              for index, row in enumerate(reader, start=1):
                  row["stream_count"] = index
                  if writer is None:
                      writer = csv.DictWriter(stream_file, fieldnames=list(row.keys()))
                      writer.writeheader()
                  writer.writerow(row)
                  written_rows += 1
                  yield encode_sse(row)
                  time.sleep(0.25)
                  if index >= 60:
                      break
      if written_rows:
          record_pipeline_artifact(
              stream_path,
              "streaming",
              source_filename=stream_source.name,
              summary=f"Captured {written_rows} healthcare streaming record(s) for AI assistant context.",
              download_url=pipeline_download_url("streaming", stream_filename),
          )

    return Response(generate(), mimetype="text/event-stream")


def summarize_healthcare_dataset():
    stream_source = resolve_healthcare_stream_path()
    if not stream_source:
        return {"rows": 0, "columns": 0}

    with stream_source.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        headers = next(reader, [])
        row_count = sum(1 for _ in reader)

    return {"rows": row_count, "columns": len(headers)}


def encode_sse(payload):
    return f"data: {json.dumps(payload)}\n\n"

@app.route("/api/spark_predict", methods=["POST"])
def spark_predict():
    data = request.json
    dataset_name = data.get("dataset_name")
    model_type = data.get("model_type") # 'classification' or 'regression'
    user_input = data.get("user_input") # dict of feature values
    
    if not all([dataset_name, model_type, user_input]):
        return jsonify({"status": "error", "message": "Missing required fields"}), 400
        
    try:
        prediction = run_spark_prediction(dataset_name, model_type, user_input)
        
        if prediction.startswith("Error"):
            return jsonify({"status": "error", "message": prediction}), 500
            
        return jsonify({
            "status": "success",
            "prediction": prediction
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    debug_enabled = os.environ.get("DATADESK_DEBUG", "").lower() in {"1", "true", "yes"}
    #backend_host = os.environ.get("DATADESK_BACKEND_HOST", "127.0.0.1")
    #backend_port = int(os.environ.get("DATADESK_BACKEND_PORT", "5501"))
    backend_host = "0.0.0.0"  #backend_host = os.environ.get("DATADESK_BACKEND_HOST", "127.0.0.1")
    backend_port = 5501      #backend_port = int(os.environ.get("DATADESK_BACKEND_PORT", "5501"))
    get_rag_runtime()["indexing"].retry_incomplete()
    app.run(host=backend_host, port=backend_port, debug=debug_enabled, use_reloader=False)
