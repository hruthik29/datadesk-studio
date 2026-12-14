import json
import logging
import traceback
import sys
import os
import time
import shutil
import getpass
import re
from urllib.parse import urlparse
from services.database_playground import postgres_connection_uri
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer, IndexToString
from pyspark.ml.stat import Correlation
from pyspark.sql.functions import mean, stddev, min as spark_min, max as spark_max
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
import pandas as pd
import pyspark
logger = logging.getLogger(__name__)

if "SPARK_HOME" not in os.environ or not os.path.exists(os.environ["SPARK_HOME"]):
    os.environ["SPARK_HOME"] = os.path.dirname(pyspark.__file__) 
    SPARK_HOME = os.environ["SPARK_HOME"]


if "JAVA_HOME" not in os.environ or not os.path.exists(os.environ["JAVA_HOME"]):
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/default-java"

os.environ["PATH"] = f"{os.environ['JAVA_HOME']}/bin:" + os.environ.get("PATH", "")

# 2. Add System Spark's Python libraries to sys.path
if SPARK_HOME not in sys.path:
    sys.path.insert(0, SPARK_HOME)
    sys.path.insert(0, os.path.join(SPARK_HOME, "python")) #cci-cluster1-node0
    sys.path.insert(0, os.path.join(SPARK_HOME, "python/lib/py4j-0.10.9.7-src.zip")) #cci-cluster1-node0 # Standard Py4J in Spark 3.5.x

# 3. Create a local temp directory for your user to avoid HDFS permission errors
#LOCAL_TMP_DIR = f"/tmp/spark_scratch_{os.getlogin()}"
LOCAL_TMP_DIR = f"/tmp/spark_scratch_{getpass.getuser()}"
os.makedirs(LOCAL_TMP_DIR, exist_ok=True)

# Important for PySpark on Windows without Hadoop setup
os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'

# Global Spark Session
_models = {}

_spark = None

def get_spark():
    global _spark
    if _spark is None:
        try:
            from pyspark.sql import SparkSession

            # Java 17 module opens required for Spark 3.5.5
            java_17_opts = (
                "--add-opens=java.base/java.lang=ALL-UNNAMED "
                "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
                "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
                "--add-opens=java.base/java.io=ALL-UNNAMED "
                "--add-opens=java.base/java.net=ALL-UNNAMED "
                "--add-opens=java.base/java.nio=ALL-UNNAMED "
                "--add-opens=java.base/java.util=ALL-UNNAMED "
                "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED "
                "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED"
            )

            _spark = (
                SparkSession.builder
                .appName("DataDesk_Spark")
                .master("local[*]")
                .config("spark.driver.extraJavaOptions", java_17_opts)
                .config("spark.executor.extraJavaOptions", java_17_opts)
                # Force local disk storage instead of HDFS /user/hadoop
                .config("spark.hadoop.fs.defaultFS", "file:///")
                .config("spark.hadoop.fs.default.name", "file:///")
                .config("spark.jars.packages", "org.postgresql:postgresql:42.7.3")
                .config("spark.local.dir", LOCAL_TMP_DIR)
                .getOrCreate()
            )
        except ImportError as e:
            raise Exception(f"Failed to initialize PySpark from {SPARK_HOME}: {e}")
            
    return _spark

def run_spark_distributed_processing(file_path, dataset_name):
    try:
        spark = get_spark()
        # Load CSV
        df = spark.read.csv(str(file_path), header=True, inferSchema=True)
        num_partitions = df.rdd.getNumPartitions()
        
        numeric_cols = [f.name for f in df.schema.fields if f.dataType.typeName() in ["integer", "double", "float", "long"]]
        
        if not numeric_cols:
            return "No numeric columns found for distributed processing."
            
        # Calculate extended statistics for first 5 numeric columns
        stats_msgs = []
        for i, col in enumerate(numeric_cols[:min(5, len(numeric_cols))]):
            stats = df.select(
                mean(col).alias('mean'),
                stddev(col).alias('stddev'),
                spark_min(col).alias('min'),
                spark_max(col).alias('max')
            ).collect()[0]
            
            median_val = df.approxQuantile(col, [0.5], 0.01)[0]
            
            stats_msgs.append(f"<li> - **{col}**: Mean = {stats['mean']:.2f}, Median = {median_val:.2f}, StdDev = {stats['stddev']:.2f}, Min = {stats['min']}, Max = {stats['max']}</li>")
            
        # Feature Matrix Assembler
        assembler = VectorAssembler(inputCols=numeric_cols, outputCol="features", handleInvalid="skip")
        assembled_df = assembler.transform(df)
        
        # StandardScaler
        scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures", withStd=True, withMean=True)
        scalerModel = scaler.fit(assembled_df)
        scaled_df = scalerModel.transform(assembled_df)
        
        # Take a sample of the scaled feature matrix
        feature_sample = scaled_df.select("scaledFeatures").head(5)
        
        # Create an HTML table for the scaled features
        table_header = "<thead><tr style='background-color:#f5f5f5;text-align:left;'><th>Row</th>" + "".join([f"<th style='padding:5px;'>{c}</th>" for c in numeric_cols[:5]]) + ("<th style='padding:5px;'>...</th>" if len(numeric_cols) > 5 else "") + "</tr></thead>"
        table_rows = "<tbody>"
        for i, row in enumerate(feature_sample):
            vals = row['scaledFeatures'].toArray()
            str_vals = [f"{v:.4f}" for v in vals[:min(5, len(vals))]]
            table_rows += "<tr style='border-bottom:1px solid #ddd;'><td style='padding:5px;'>" + str(i+1) + "</td>" + "".join([f"<td style='padding:5px;'>{v}</td>" for v in str_vals]) + ("<td style='padding:5px;'>...</td>" if len(numeric_cols) > 5 else "") + "</tr>"
        table_rows += "</tbody>"
            
        feature_preview = f"<table class='workflow-html-table' style='width:100%; border-collapse:collapse; margin-top:10px; border:1px solid #ddd;'>{table_header}{table_rows}</table>"
        
        message = (
            f"**PySpark Distributed Processing (Active)** \n\n "
            f"Loaded `{dataset_name}` into a Spark DataFrame using **{num_partitions} partitions** across local threads.\n\n"
            f"### Statistical Summary (Calculated via Spark SQL) \n\n"
            f"<ul>{chr(10).join(stats_msgs)}</ul>"
            f"### Feature Scaling (SparkML StandardScaler) \n\n"
            f"Assembled `{len(numeric_cols)}` numeric columns and standardized them to have mean=0 and std=1:\n\n"
            f"{feature_preview}"
        )
        return message
    except Exception as e:
        return f"Error during PySpark processing: {str(e)}\n\n{traceback.format_exc()}"

def save_model(model, name):
    global _models
    _models[name] = model
    return name

def get_schema_metadata(df, feature_cols, target_col=None):
    schema = []
    for col in feature_cols:
        field = df.schema[col]
        schema.append({
            "name": col,
            "type": field.dataType.typeName()
        })
    return json.dumps(schema)

def run_spark_classification(file_path, dataset_name):
    try:
        spark = get_spark()
        df = spark.read.csv(str(file_path), header=True, inferSchema=True)
        numeric_cols = [f.name for f in df.schema.fields if f.dataType.typeName() in ["integer", "double", "float", "long"]]
        
        # Use the last column as the label
        label_col = df.columns[-1]
        
        if label_col in numeric_cols:
            numeric_cols.remove(label_col)
            
        if not numeric_cols:
            return "Not enough numeric features for classification.", None
            
        # Index the label
        labelIndexer = StringIndexer(inputCol=label_col, outputCol="indexedLabel", handleInvalid="skip").fit(df)
        df = labelIndexer.transform(df)
        
        assembler = VectorAssembler(inputCols=numeric_cols, outputCol="features", handleInvalid="skip")
        
        rf = RandomForestClassifier(labelCol="indexedLabel", featuresCol="features", numTrees=10)
        
        labelConverter = IndexToString(inputCol="prediction", outputCol="predictedLabel", labels=labelIndexer.labels)
        
        pipeline = Pipeline(stages=[assembler, rf, labelConverter])
        
        train, test = df.randomSplit([0.8, 0.2], seed=42)
        model = pipeline.fit(train)
        predictions = model.transform(test)
        
        evaluator = MulticlassClassificationEvaluator(labelCol="indexedLabel", predictionCol="prediction", metricName="accuracy")
        accuracy = evaluator.evaluate(predictions)
        
        rfModel = model.stages[1]
        importances = rfModel.featureImportances
        top_features = sorted(zip(numeric_cols, importances), key=lambda x: x[1], reverse=True)[:3]
        importance_str = "\n".join([f"- {feat}: {imp:.4f}" for feat, imp in top_features])
        
        # Save model
        save_model(model, f"{dataset_name}_classification")
        
        schema_json = get_schema_metadata(df, numeric_cols, label_col)
        
        message = (
            f"**SparkML Classification Model (Random Forest)**\n\n"
            f"Trained a Random Forest classifier on `{dataset_name}` to predict `{label_col}`.\n\n"
            f"### Model Evaluation\n"
            f"- **Accuracy on Test Set**: {accuracy * 100:.2f}%\n\n"
            f"### Top Feature Importances\n"
            f"{importance_str}\n\n"
            f"*The model has been saved and is ready for predictions.*"
        )
        return message, schema_json
    except Exception as e:
        return f"Error during classification: {str(e)}\n\n{traceback.format_exc()}", None

def run_spark_regression(file_path, dataset_name):
        
    try:
        spark = get_spark()
        df = spark.read.csv(str(file_path), header=True, inferSchema=True)
        numeric_cols = [f.name for f in df.schema.fields if f.dataType.typeName() in ["integer", "double", "float", "long"]]
        
        if len(numeric_cols) < 2:
            return "Not enough numeric columns for regression.", None
            
        target_col = numeric_cols[0]
        feature_cols = numeric_cols[1:]
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
        lr = LinearRegression(featuresCol="features", labelCol=target_col, maxIter=10, regParam=0.3, elasticNetParam=0.8)
        
        pipeline = Pipeline(stages=[assembler, lr])
        
        train, test = df.randomSplit([0.8, 0.2], seed=42)
        model = pipeline.fit(train)
        predictions = model.transform(test)
        
        evaluator = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="rmse")
        rmse = evaluator.evaluate(predictions)
        
        r2_evaluator = RegressionEvaluator(labelCol=target_col, predictionCol="prediction", metricName="r2")
        r2 = r2_evaluator.evaluate(predictions)
        
        # Save model
        save_model(model, f"{dataset_name}_regression")
        
        schema_json = get_schema_metadata(df, feature_cols, target_col)
        
        message = (
            f"**SparkML Regression Model (Linear Regression)**\n\n"
            f"Trained a Linear Regression model on `{dataset_name}` to predict continuous variable `{target_col}`.\n\n"
            f"### Model Evaluation\n"
            f"- **Root Mean Squared Error (RMSE)**: {rmse:.4f}\n"
            f"- **R-Squared (R2)**: {r2:.4f}\n\n"
            f"*The model has been saved and is ready for predictions.*"
        )
        return message, schema_json
    except Exception as e:
        return f"Error during regression: {str(e)}\n\n{traceback.format_exc()}", None

def run_spark_prediction(dataset_name, model_type, user_input):
    try:
        from pyspark.ml import PipelineModel
        import pandas as pd
        spark = get_spark()
        
        model_name = f"{dataset_name}_{model_type}"
        
        global _models
        if model_name not in _models:
            return "Error: Model not found in memory. Please train the model first by running classification or regression again."
            
        model = _models[model_name]
        
        # Convert user_input dict to spark dataframe
        # Values in user_input arrive as strings from frontend, convert to floats
        processed_input = {k: [float(v)] for k, v in user_input.items()}
        pdf = pd.DataFrame(processed_input)
        input_df = spark.createDataFrame(pdf)
        
        prediction = model.transform(input_df)
        
        if model_type == "classification":
            pred_val = prediction.select("predictedLabel").collect()[0][0]
        else:
            pred_val = prediction.select("prediction").collect()[0][0]
            
        # Format based on type
        if isinstance(pred_val, float):
            return f"{pred_val:.4f}"
        return str(pred_val)
    except Exception as e:
        return f"Error during prediction: {str(e)}"
