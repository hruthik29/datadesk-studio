"""
=============================================================================
DataDesk Big Data Engineering: PySpark Structured Streaming Multi-Sink Pipeline
=============================================================================
This script demonstrates how to read real-time streaming data with PySpark
and sink incoming micro-batches into three target enterprise storage engines:

1. Hadoop Distributed File System (HDFS) - Columnar Parquet format
2. PostgreSQL (Relational Database) - Structured JDBC / psycopg batch insert
3. MongoDB (NoSQL Document Lake) - Raw JSON / BSON document batch insert

Prerequisites:
  - Apache Spark 3.5.0 cluster (or local standalone)
  - PostgreSQL with table 'streaming_patients'
  - MongoDB with collection 'streaming_patients'
  - HDFS running at hdfs://hadoop-namenode:9000

Usage:
  # In terminal 1 (start raw stream publisher on socket 9999):
  nc -lk 9999

  # In terminal 2 (run multi-sink PySpark streaming job):
  python spark_streaming_multisink.py
=============================================================================
"""

import os
import json
import logging
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, current_timestamp
from pyspark.sql.types import StructType, StringType, IntegerType, DoubleType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DataDeskSparkStreaming")

# Connection Configuration
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "127.0.0.1")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_USER = os.getenv("POSTGRES_USER", "aiuser")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "aipassword")
POSTGRES_DB = os.getenv("POSTGRES_DB", "datadesk")

MONGO_HOST = os.getenv("MONGO_HOST", "127.0.0.1")
MONGO_PORT = os.getenv("MONGO_PORT", "27017")
MONGO_USER = os.getenv("MONGO_USER", "aiuser")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD", "aipassword")

HDFS_NAMENODE = os.getenv("HDFS_NAMENODE", "hdfs://hadoop-namenode:9000")


def write_batch_to_postgres(batch_df, batch_id):
    """
    Micro-batch writer function for PostgreSQL relational database.
    """
    if batch_df.isEmpty():
        return
    logger.info(f"[PostgreSQL Sink] Processing micro-batch ID: {batch_id}")
    try:
        import psycopg
        uri = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
        records = batch_df.toPandas().to_dict(orient="records")
        with psycopg.connect(uri) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS streaming_patients (
                        patient_id VARCHAR(100),
                        age INT,
                        diagnosis VARCHAR(255),
                        admission_type VARCHAR(100),
                        ingested_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                for r in records:
                    cur.execute(
                        "INSERT INTO streaming_patients (patient_id, age, diagnosis, admission_type) VALUES (%s, %s, %s, %s);",
                        (str(r.get("patient_id", "")), r.get("age"), str(r.get("diagnosis", "")), str(r.get("admission_type", "")))
                    )
            conn.commit()
        logger.info(f"[PostgreSQL Sink] Successfully inserted {len(records)} rows for batch {batch_id}.")
    except Exception as err:
        logger.error(f"[PostgreSQL Sink Error] Batch {batch_id} failed: {err}")


def write_batch_to_mongo(batch_df, batch_id):
    """
    Micro-batch writer function for MongoDB document data lake.
    """
    if batch_df.isEmpty():
        return
    logger.info(f"[MongoDB Sink] Processing micro-batch ID: {batch_id}")
    try:
        from pymongo import MongoClient
        mongo_uri = f"mongodb://{MONGO_USER}:{MONGO_PASSWORD}@{MONGO_HOST}:{MONGO_PORT}"
        records = batch_df.toPandas().to_dict(orient="records")
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        db = client[POSTGRES_DB]
        db["streaming_patients"].insert_many(records)
        client.close()
        logger.info(f"[MongoDB Sink] Successfully inserted {len(records)} documents for batch {batch_id}.")
    except Exception as err:
        logger.error(f"[MongoDB Sink Error] Batch {batch_id} failed: {err}")


def main():
    logger.info("Starting PySpark Structured Streaming Engine...")
    spark = SparkSession.builder \
        .appName("DataDeskMultiSinkStreamingPipeline") \
        .master(os.getenv("SPARK_MASTER_URL", "local[2]")) \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    # Define incoming stream record schema
    patient_schema = StructType() \
        .add("patient_id", StringType()) \
        .add("age", IntegerType()) \
        .add("gender", StringType()) \
        .add("diagnosis", StringType()) \
        .add("admission_type", StringType()) \
        .add("blood_glucose", DoubleType())

    # 1. Read Stream from Socket (or swap with Kafka / FileStream)
    raw_stream = spark.readStream \
        .format("socket") \
        .option("host", "localhost") \
        .option("port", 9999) \
        .load()

    # Parse JSON stream payload
    parsed_stream = raw_stream \
        .select(from_json(col("value"), patient_schema).alias("data")) \
        .select("data.*") \
        .withColumn("processed_time", current_timestamp())

    # -------------------------------------------------------------------------
    # SINK 1: HDFS Storage (Parquet format with checkpointing)
    # -------------------------------------------------------------------------
    logger.info("Initializing HDFS Streaming Sink...")
    hdfs_checkpoint = "/tmp/spark_checkpoints/hdfs_patients"
    hdfs_output_path = f"{HDFS_NAMENODE}/user/datadesk/streaming/patients/"
    
    # In local development without HDFS, can fallback to local directory
    try:
        hdfs_query = parsed_stream.writeStream \
            .format("parquet") \
            .option("path", hdfs_output_path) \
            .option("checkpointLocation", hdfs_checkpoint) \
            .outputMode("append") \
            .start()
        logger.info("HDFS streaming sink started.")
    except Exception as e:
        logger.warning(f"HDFS sink skipped or running in fallback mode: {e}")
        hdfs_query = None

    # -------------------------------------------------------------------------
    # SINK 2: PostgreSQL Relational Database Sink (via foreachBatch)
    # -------------------------------------------------------------------------
    logger.info("Initializing PostgreSQL Streaming Sink...")
    pg_query = parsed_stream.writeStream \
        .foreachBatch(write_batch_to_postgres) \
        .option("checkpointLocation", "/tmp/spark_checkpoints/pg_patients") \
        .outputMode("append") \
        .start()

    # -------------------------------------------------------------------------
    # SINK 3: MongoDB Document Data Lake Sink (via foreachBatch)
    # -------------------------------------------------------------------------
    logger.info("Initializing MongoDB Streaming Sink...")
    mongo_query = parsed_stream.writeStream \
        .foreachBatch(write_batch_to_mongo) \
        .option("checkpointLocation", "/tmp/spark_checkpoints/mongo_patients") \
        .outputMode("append") \
        .start()

    logger.info("All streaming queries active! Awaiting incoming stream records on port 9999...")
    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
