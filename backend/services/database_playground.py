import logging
import os
import csv
import json
import duckdb
import psycopg
from pymongo import MongoClient
from pathlib import Path

DEFAULT_POSTGRES_URI = "postgresql://aiuser:aipassword@127.0.0.1:5432/datadesk"

logger = logging.getLogger(__name__)


def postgres_connection_uri():
    host = os.getenv("POSTGRES_HOST")
    if host:
        port = os.getenv("POSTGRES_PORT", "5432")
        user = os.getenv("POSTGRES_USER", "aiuser")
        password = os.getenv("POSTGRES_PASSWORD", "aipassword")
        database = os.getenv("POSTGRES_DB", "datadesk")
        return f"postgresql://{user}:{password}@{host}:{port}/{database}"
    return os.getenv("POSTGRES_URI", DEFAULT_POSTGRES_URI)


def get_postgres_connection():
    uri = postgres_connection_uri()
    logger.info("Connecting to PostgreSQL at %s", uri.split("@", 1)[-1])
    try:
        return psycopg.connect(uri, connect_timeout=5)
    except Exception as err:
        if "does not exist" in str(err).lower() or isinstance(err, psycopg.errors.InvalidCatalogName):
            base_uri = uri.rsplit("/", 1)[0]
            target_db = uri.rsplit("/", 1)[1]
            for fallback_db in ["datadesk", "postgres"]:
                try:
                    conn_fallback = psycopg.connect(f"{base_uri}/{fallback_db}", autocommit=True, connect_timeout=5)
                    cur = conn_fallback.cursor()
                    cur.execute(f'CREATE DATABASE "{target_db}"')
                    cur.close()
                    conn_fallback.close()
                    logger.info("Created missing PostgreSQL database '%s'", target_db)
                    return psycopg.connect(uri, connect_timeout=5)
                except Exception:
                    continue
        raise


def mongo_connection_uri():
    host = os.getenv("MONGO_HOST")
    if host:
        port = os.getenv("MONGO_PORT", "27017")
        user = os.getenv("MONGO_USER", "aiuser")
        password = os.getenv("MONGO_PASSWORD", "aipassword")
        return f"mongodb://{user}:{password}@{host}:{port}"
    return os.getenv("MONGO_URI", "mongodb://aiuser:aipassword@127.0.0.1:27017")


def get_mongo_client():
    return MongoClient(mongo_connection_uri(), serverSelectionTimeoutMS=5000, connectTimeoutMS=5000)

def get_duckdb_connection():
    path = os.getenv("DUCKDB_PATH", "datadesk_warehouse.duckdb")
    return duckdb.connect(path)

# Helper to infer column types from a CSV or JSON file sample
def infer_column_types(file_path, primary_key=None):
    headers = []
    types = {}
    path_str = str(file_path).lower()
    is_json = path_str.endswith(".json") or path_str.endswith(".jsonl")
    
    if is_json:
        sample_rows = []
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read().strip()
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    for item in parsed[:100]:
                        if isinstance(item, dict):
                            sample_rows.append(item)
                elif isinstance(parsed, dict):
                    sample_rows.append(parsed)
                    for k, v in parsed.items():
                        if isinstance(v, dict):
                            sample_rows.append(v)
            all_keys = []
            for r in sample_rows:
                for k in r.keys():
                    if k not in all_keys:
                        all_keys.append(k)
            headers = all_keys
        except Exception:
            headers = []
    else:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            headers = next(reader, [])
            sample_rows = []
            for _ in range(100):
                try:
                    row = next(reader)
                    sample_rows.append(row)
                except StopIteration:
                    break
                
    normalized_headers = [h.strip().lower().replace(" ", "_").replace("-", "_") for h in headers]
    pk_headers = []

    # Parse primary_key input: could be str, comma-separated str, or list/tuple/set
    raw_pk_list = []
    if primary_key:
        if isinstance(primary_key, (list, tuple, set)):
            for item in primary_key:
                if isinstance(item, str):
                    raw_pk_list.extend([p.strip() for p in item.split(",") if p.strip()])
                elif item is not None:
                    raw_pk_list.append(str(item).strip())
        elif isinstance(primary_key, str):
            raw_pk_list = [p.strip() for p in primary_key.split(",") if p.strip()]

    for raw_pk in raw_pk_list:
        norm = raw_pk.lower().replace(" ", "_").replace("-", "_")
        if norm in normalized_headers:
            matched_header = headers[normalized_headers.index(norm)]
            if matched_header not in pk_headers:
                pk_headers.append(matched_header)

    if not pk_headers:
        if "id" in normalized_headers:
            pk_headers.append(headers[normalized_headers.index("id")])
        else:
            for h, col_name in zip(headers, normalized_headers):
                if col_name.endswith("_id") or col_name.endswith("_pk") or col_name.endswith("_key") or col_name.endswith("_code"):
                    pk_headers.append(h)
                    break
    if not pk_headers and headers:
        pk_headers.append(headers[0])

    for idx, h in enumerate(headers):
        inferred = "VARCHAR(255)"
        
        if is_json:
            vals = [str(r[h]).strip() for r in sample_rows if isinstance(r, dict) and h in r and r[h] is not None and str(r[h]).strip()]
        else:
            vals = [row[idx].strip() for row in sample_rows if idx < len(row) and row[idx].strip()]

        if vals:
            is_int = True
            is_float = True
            for val in vals:
                val_clean = val.replace("$", "").replace("%", "").replace(",", "")
                try:
                    int(val_clean)
                except ValueError:
                    is_int = False
                try:
                    float(val_clean)
                except ValueError:
                    is_float = False
            
            if is_int:
                inferred = "INT"
            elif is_float:
                inferred = "DECIMAL(10,2)"
                
        types[h] = inferred
        
    return headers, types, pk_headers

# ---------------------------------------------------------------------------
# PostgreSQL Engine (Relational DB)
# ---------------------------------------------------------------------------

def init_reldb_engine(db_name, file_path, primary_key=None):
    headers, types, pk_headers = infer_column_types(file_path, primary_key=primary_key)
    logging.info(f"Creating table: {db_name}")
    conn = get_postgres_connection()
    conn.autocommit = True
    cursor = conn.cursor()
    
    table_name = db_name
    cursor.execute(f"DROP TABLE IF EXISTS {table_name}")
    
    sql_defs = []
    for h in headers:
        col_name = h.strip().lower().replace(" ", "_").replace("-", "_")
        col_type = types[h]
        if h in pk_headers:
            col_type += " NOT NULL"
        sql_defs.append(f"{col_name} {col_type}")

    if pk_headers:
        pk_cols = [h.strip().lower().replace(" ", "_").replace("-", "_") for h in pk_headers]
        sql_defs.append(f"PRIMARY KEY ({', '.join(pk_cols)})")
        
    create_stmt = f"CREATE TABLE {table_name} (\n  " + ",\n  ".join(sql_defs) + "\n)"
    cursor.execute(create_stmt)
    
    cursor.close()
    conn.close()
    
    pk_display = ", ".join(f"`{h}`" for h in pk_headers) if pk_headers else "None"
    pk_label = "Designated Composite Primary Key" if len(pk_headers) > 1 else "Designated Primary Key"
    return f"PostgreSQL table '{table_name}' created successfully.\n\n**{pk_label}:** {pk_display}\n\n```sql\n{create_stmt}\n```"

def populate_reldb_engine(db_name, file_path):
    """
    Student TODO:
    1. Populate PostgreSQL table with data from CSV file
    2. Get row count and sample rows
    3. Format sample table in markdown
    4. Build final message string
    """
    conn = get_postgres_connection()
    cursor = conn.cursor()
    
    table_name = db_name
    
    # Open file and copy directly using psycopg3 copy protocol
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        with cursor.copy(f"COPY {table_name} FROM STDIN WITH CSV HEADER") as copy:
            while data := f.read(1024 * 8):
                copy.write(data)
                
    # Get row count and sample rows
    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
    row_count = cursor.fetchone()[0]
    
    cursor.execute(f"SELECT * FROM {table_name} LIMIT 10")
    columns = [desc[0] for desc in cursor.description]
    sample_rows = cursor.fetchall()
    
    conn.commit()
    cursor.close()
    conn.close()
    
    # Format sample table in markdown
    table_md = f"| {' | '.join(columns)} |\n"
    table_md += f"| {' | '.join(['---'] * len(columns))} |\n"
    for row in sample_rows:
        table_md += f"| {' | '.join([str(val) for val in row])} |\n"
        
    return f"Imported **{row_count} rows** directly into PostgreSQL table '{table_name}' using Psycopg 3 COPY.\n\n**Data Preview (Top {len(sample_rows)} rows):**\n{table_md}"

def query_reldb_engine(statement):
    """
    Execute SQL statement on PostgreSQL with timeout protection.
    """
    conn = get_postgres_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SET statement_timeout = 5000;")
        cursor.execute(statement)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall() if cursor.description else []
        conn.commit()
    finally:
        cursor.close()
        conn.close()
    return columns, rows


# ---------------------------------------------------------------------------
# MongoDB Engine (Data Lake)
# ---------------------------------------------------------------------------

def init_datalake_engine(db_name, file_path):
    """
    Student TODO:
    1. Create MongoDB collection
    2. Build final message string
    """
    client = get_mongo_client()
    db = client[os.getenv("MONGO_DB_NAME", "datadesk")]
    collection_name = db_name
    db.drop_collection(collection_name)
    db.create_collection(collection_name)
    client.close()
    return f"MongoDB collection '{collection_name}' created successfully.\n\n*Note: MongoDB is a NoSQL document store, so it is schema-less. Documents will define their own structure upon insertion!*"

def populate_datalake_engine(db_name, file_path):
    """
    Student TODO:
    1. Populate MongoDB collection with data from CSV or JSON file
    2. Get row count and sample rows
    3. Format sample table in markdown
    4. Build final message string
    """
    import json
    client = get_mongo_client()
    db = client[os.getenv("MONGO_DB_NAME", "datadesk")]
    collection = db[db_name]
    
    docs = []
    path_str = str(file_path).lower()
    if path_str.endswith(".json") or path_str.endswith(".jsonl"):
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw_content = f.read().strip()
            if raw_content:
                try:
                    parsed = json.loads(raw_content)
                    if isinstance(parsed, list):
                        docs = parsed
                    elif isinstance(parsed, dict):
                        docs = [parsed]
                    else:
                        docs = [{"data": parsed}]
                except json.JSONDecodeError:
                    for line in raw_content.splitlines():
                        line = line.strip()
                        if line:
                            try:
                                docs.append(json.loads(line))
                            except json.JSONDecodeError:
                                continue
    else:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Parse numbers if possible to store correct BSON types
                clean_row = {}
                for k, v in row.items():
                    val_strip = v.strip() if isinstance(v, str) else str(v)
                    # Try parsing as int
                    try:
                        clean_row[k] = int(val_strip)
                    except ValueError:
                        # Try parsing as float
                        try:
                            clean_row[k] = float(val_strip)
                        except ValueError:
                            # Fallback to string
                            clean_row[k] = val_strip
                docs.append(clean_row)
            
    if docs:
        collection.insert_many(docs)
        
    row_count = len(docs)
    sample_docs = list(collection.find().limit(10))
    for doc in sample_docs:
        doc['_id'] = str(doc['_id'])
        
    client.close()
    
    sample_json = json.dumps(sample_docs, indent=2)
    return f"Inserted **{row_count} documents** into MongoDB collection '{db_name}'.\n\n**Document Preview (Top {len(sample_docs)} docs):**\n```json\n{sample_json}\n```"

def query_datalake_engine(statement, default_collection=None):
    """
    Execute MongoDB query dynamically:
    Accepts either standard command format:
      { "collection": "my_collection", "query": { ... }, "limit": 100 }
    or direct document filter format:
      { "age": { "$gt": 25 } }
    """
    import json
    client = get_mongo_client()
    db = client[os.getenv("MONGO_DB_NAME", "datadesk")]
    
    try:
        query_dict = json.loads(statement)
        if not isinstance(query_dict, dict):
            raise ValueError("MongoDB query must be a JSON object.")
    except json.JSONDecodeError:
        client.close()
        raise ValueError("Invalid JSON query for MongoDB. Please provide a valid JSON object format.")
    
    collection_name = query_dict.get("collection")
    if not collection_name:
        collection_name = default_collection
    if not collection_name:
        existing_cols = db.list_collection_names()
        if existing_cols:
            collection_name = existing_cols[0]
        else:
            client.close()
            raise ValueError("No MongoDB collection found. Please specify a 'collection' field or populate the database first.")
    
    filter_query = query_dict.get("query")
    if filter_query is None:
        # If student provided a direct document filter query
        filter_query = {k: v for k, v in query_dict.items() if k not in {"collection", "limit"}}
    
    limit = query_dict.get("limit", 100)
    
    collection = db[collection_name]
    cursor = collection.find(filter_query).limit(limit)
    
    results = []
    columns = set()
    for doc in cursor:
        doc['_id'] = str(doc['_id']) # Convert ObjectId to string
        results.append(doc)
        columns.update(doc.keys())
        
    client.close()
    
    columns = list(columns)
    rows = []
    for res in results:
        rows.append([res.get(col, "") for col in columns])
        
    return columns, rows


# ---------------------------------------------------------------------------
# DuckDB Engine (Data Warehouse)
# ---------------------------------------------------------------------------

def init_warehouse_engine(db_name, file_path, primary_key=None):
    headers, types, pk_headers = infer_column_types(file_path, primary_key=primary_key)
    conn = get_duckdb_connection()
    table_name = db_name
    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    
    sql_defs = []
    for h in headers:
        col_name = h.strip().lower().replace(" ", "_").replace("-", "_")
        col_type = types[h]
        # Map postgres INT/VARCHAR to DuckDB compatible types
        duckdb_type = col_type.replace("VARCHAR(255)", "VARCHAR").replace("PRIMARY KEY", "")
        if h in pk_headers:
            duckdb_type += " NOT NULL"
        sql_defs.append(f"{col_name} {duckdb_type}")

    if pk_headers:
        pk_cols = [h.strip().lower().replace(" ", "_").replace("-", "_") for h in pk_headers]
        sql_defs.append(f"PRIMARY KEY ({', '.join(pk_cols)})")
        
    create_stmt = f"CREATE TABLE {table_name} (\n  " + ",\n  ".join(sql_defs) + "\n)"
    conn.execute(create_stmt)
    conn.close()
    
    pk_display = ", ".join(f"`{h}`" for h in pk_headers) if pk_headers else "None"
    pk_label = "Designated Composite Primary Key" if len(pk_headers) > 1 else "Designated Primary Key"
    return f"DuckDB table '{table_name}' created successfully.\n\n**{pk_label}:** {pk_display}\n\n```sql\n{create_stmt}\n```"

def populate_warehouse_engine(db_name, file_path, primary_key=None):
    headers, types, pk_headers = infer_column_types(file_path, primary_key=primary_key)
    conn = get_duckdb_connection()
    table_name = db_name
    
    # DuckDB can read directly from CSV path extremely fast
    # Double single-quotes for escaping single-quotes in the file path
    escaped_path = str(file_path).replace("'", "''")
    conn.execute(f"COPY {table_name} FROM '{escaped_path}' (HEADER, DELIMITER ',');")
    
    # Get row count
    res = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
    row_count = res[0] if res else 0
    
    # Get sample rows
    sample_res = conn.execute(f"SELECT * FROM {table_name} LIMIT 10")
    columns = [desc[0] for desc in sample_res.description]
    sample_rows = sample_res.fetchall()
    
    conn.close()
    
    table_md = f"| {' | '.join(columns)} |\n"
    table_md += f"| {' | '.join(['---'] * len(columns))} |\n"
    for row in sample_rows:
        table_md += f"| {' | '.join([str(val) for val in row])} |\n"
        
    pk_display = ", ".join(f"`{h}`" for h in pk_headers) if pk_headers else "None"
    pk_label = "Designated Composite Primary Key" if len(pk_headers) > 1 else "Designated Primary Key"
    return f"Imported **{row_count} rows** into DuckDB table '{table_name}' directly from cleaned CSV.\n\n**{pk_label}:** {pk_display}\n\n**Data Preview (Top {len(sample_rows)} rows):**\n{table_md}"

def query_warehouse_engine(statement):
    """
    Student TODO:
    1. Execute DuckDB query
    2. Get column names and rows
    3. Build final message string
    """
    conn = get_duckdb_connection()
    try:
        result = conn.execute(statement)
        columns = [desc[0] for desc in result.description] if result.description else []
        rows = result.fetchall() if result.description else []
    finally:
        conn.close()
    return columns, rows


# ---------------------------------------------------------------------------
# Router Functions
# ---------------------------------------------------------------------------

def init_db_engine(db_type, db_name, file_path, primary_key=None):
    if db_type == "PostgreSQL":
        return init_reldb_engine(db_name, file_path, primary_key=primary_key)
    elif db_type == "MongoDB":
        return init_datalake_engine(db_name, file_path)
    elif db_type == "DuckDB":
        return init_warehouse_engine(db_name, file_path, primary_key=primary_key)
    else:
        raise ValueError(f"Unknown db_type: {db_type}")

def populate_db_engine(db_type, db_name, file_path, primary_key=None):
    if db_type == "PostgreSQL":
        return populate_reldb_engine(db_name, file_path)
    elif db_type == "MongoDB":
        return populate_datalake_engine(db_name, file_path)
    elif db_type == "DuckDB":
        return populate_warehouse_engine(db_name, file_path, primary_key=primary_key)
    else:
        raise ValueError(f"Unknown db_type: {db_type}")

def query_db_engine(db_type, statement, default_collection=None):
    if db_type == "PostgreSQL":
        return query_reldb_engine(statement)
    elif db_type == "MongoDB":
        return query_datalake_engine(statement, default_collection=default_collection)
    elif db_type == "DuckDB":
        return query_warehouse_engine(statement)
    else:
        raise ValueError(f"Unknown db_type: {db_type}")
