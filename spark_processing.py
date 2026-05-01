"""
================================================================================
SPARK PROCESSING MODULE - Uber Trip Big Data Analysis
================================================================================
Handles:
  - Spark session initialization
  - Data loading with explicit schema
  - Data cleaning & null handling
  - Feature engineering (temporal + financial features)
  - Spark SQL analytics (hourly, city-wise, payment, window functions)
  - Anomaly detection (spike detection using Z-score on hourly trips)
  - Real-time streaming simulation

FUTURE SCOPE:
  - Replace CSV with Kafka topic ingestion for true streaming
  - Deploy on AWS EMR / Databricks for cluster-level processing
  - Integrate GeoSpark for spatial analytics on lat/lng data
  - Use Delta Lake for ACID transactions on trip data
================================================================================
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, hour, dayofweek, month, year, count, avg, sum as spark_sum,
    when, lit, to_timestamp, window, max as spark_max, min as spark_min,
    stddev, abs as spark_abs,
    regexp_replace, trim, lower, round as spark_round, coalesce,
    try_to_timestamp, date_format
)
from pyspark.sql.types import (
    StructType, StructField, IntegerType, StringType,
    DoubleType, TimestampType
)
from pyspark.sql.window import Window
from pyspark.sql.functions import row_number, rank, dense_rank, lag, lead
import os
import sys
import json


# ============================================================================
# SPARK SESSION FACTORY
# ============================================================================

def create_spark_session(app_name="UberBigDataAnalysis"):
    """
    Creates an optimized Spark session for local processing.
    In production, replace .master("local[*]") with cluster manager URL.

    FUTURE SCOPE:
      - Use .master("yarn") for Hadoop YARN cluster
      - Use .master("k8s://...") for Kubernetes deployment
    """
    # Fix Windows hostname issue
    os.environ['SPARK_LOCAL_HOSTNAME'] = 'localhost'

    # Windows Hadoop workaround
    if sys.platform == 'win32':
        hadoop_home = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hadoop')
        bin_dir = os.path.join(hadoop_home, 'bin')
        os.makedirs(bin_dir, exist_ok=True)
        os.environ['HADOOP_HOME'] = hadoop_home

        winutils_path = os.path.join(bin_dir, 'winutils.exe')
        if not os.path.exists(winutils_path):
            try:
                import urllib.request
                print("[Setup] Downloading winutils.exe for Windows...")
                url = "https://github.com/steveloughran/winutils/raw/master/hadoop-3.0.0/bin/winutils.exe"
                urllib.request.urlretrieve(url, winutils_path)
                print("[Setup] winutils.exe downloaded successfully")
            except Exception as e:
                print(f"[Setup] Could not download winutils: {e}")
                # Create empty placeholder
                with open(winutils_path, 'w') as f:
                    pass

    spark = SparkSession.builder \
        .appName(app_name) \
        .master("local[*]") \
        .config("spark.driver.host", "localhost") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "8") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    return spark


# ============================================================================
# SCHEMA DEFINITION (Explicit - Big Data Best Practice)
# ============================================================================

UBER_SCHEMA = StructType([
    StructField("trip_id", IntegerType(), False),
    StructField("driver_id", IntegerType(), True),
    StructField("rider_id", IntegerType(), True),
    StructField("city", StringType(), True),
    StructField("pickup_lat", DoubleType(), True),
    StructField("pickup_lng", DoubleType(), True),
    StructField("drop_lat", DoubleType(), True),
    StructField("drop_lng", DoubleType(), True),
    StructField("distance_km", DoubleType(), True),
    StructField("fare_amount", DoubleType(), True),
    StructField("status", StringType(), True),
    StructField("payment_method", StringType(), True),
    StructField("pickup_time", StringType(), True),
    StructField("drop_time", StringType(), True)
])


# ============================================================================
# DATA LOADING & REPARTITIONING
# ============================================================================

def load_data(spark, csv_path, num_partitions=8):
    """
    Load CSV data with schema enforcement and repartition for parallel processing.

    Args:
        spark: SparkSession instance
        csv_path: Path to CSV file
        num_partitions: Number of partitions for parallel processing

    Returns:
        DataFrame: Raw loaded data, repartitioned
    """
    print("\n" + "=" * 70)
    print("STEP 1: DISTRIBUTED DATA LOADING")
    print("=" * 70)

    df_raw = spark.read \
        .option("header", "true") \
        .schema(UBER_SCHEMA) \
        .csv(csv_path)

    initial_count = df_raw.count()
    print(f"\n  Records loaded: {initial_count:,}")
    print(f"  Initial partitions: {df_raw.rdd.getNumPartitions()}")

    # Repartition for parallel processing
    df = df_raw.repartition(num_partitions)
    print(f"  Optimized to {num_partitions} partitions for parallel processing")

    return df


# ============================================================================
# DATA CLEANING
# ============================================================================

def clean_data(df):
    """
    Distributed data cleaning pipeline:
      - Normalize city names
      - Handle null/missing values
      - Remove invalid records
      - Filter only completed trips

    Returns:
        DataFrame: Cleaned dataset with only valid completed trips
    """
    print("\n" + "=" * 70)
    print("STEP 2: DISTRIBUTED DATA CLEANING")
    print("=" * 70)

    original_count = df.count()

    # Normalize city names (trim whitespace, capitalize properly)
    df_clean = df.withColumn("city", trim(col("city")))

    # Handle missing values
    df_clean = df_clean.fillna({
        "fare_amount": 0.0,
        "distance_km": 0.0,
        "payment_method": "Unknown"
    })

    # Remove invalid records
    df_clean = df_clean.filter(
        (col("fare_amount") >= 0) &
        (col("distance_km") > 0) &
        (col("status").isNotNull())
    )

    # Filter only completed trips for analysis
    df_completed = df_clean.filter(col("status") == "Completed")

    cleaned_count = df_completed.count()
    print(f"\n  Original records:  {original_count:,}")
    print(f"  After cleaning:    {cleaned_count:,}")
    print(f"  Records removed:   {original_count - cleaned_count:,}")

    return df_completed


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """
    Create derived features for analytics and ML:
      - Temporal: hour, day_of_week, month, year, time_period
      - Financial: fare_per_km (revenue per km)
      - Duration: trip_duration_min

    Returns:
        DataFrame: Feature-enriched dataset
    """
    print("\n" + "=" * 70)
    print("STEP 3: FEATURE ENGINEERING AT SCALE")
    print("=" * 70)

    # Parse timestamps (handle multiple formats)
    df_feat = df.withColumn(
        "pickup_timestamp",
        coalesce(
            try_to_timestamp(col("pickup_time"), lit("yyyy-MM-dd HH:mm:ss.SSSSSSSSS")),
            try_to_timestamp(col("pickup_time"), lit("yyyy-MM-dd HH:mm:ss"))
        )
    ).withColumn(
        "drop_timestamp",
        coalesce(
            try_to_timestamp(col("drop_time"), lit("yyyy-MM-dd HH:mm:ss.SSSSSSSSS")),
            try_to_timestamp(col("drop_time"), lit("yyyy-MM-dd HH:mm:ss"))
        )
    )

    # Extract temporal features
    df_feat = df_feat \
        .withColumn("hour", hour(col("pickup_timestamp"))) \
        .withColumn("day_of_week", dayofweek(col("pickup_timestamp"))) \
        .withColumn("month", month(col("pickup_timestamp"))) \
        .withColumn("year", year(col("pickup_timestamp")))

    # Trip duration in minutes
    df_feat = df_feat.withColumn(
        "duration_min",
        spark_round(
            (col("drop_timestamp").cast("long") - col("pickup_timestamp").cast("long")) / 60.0,
            2
        )
    )

    # Filter unrealistic durations (keep 0 < duration <= 180 min)
    df_feat = df_feat.filter(
        (col("duration_min") > 0) & (col("duration_min") <= 180)
    )

    # Revenue per km
    df_feat = df_feat.withColumn(
        "fare_per_km",
        spark_round(col("fare_amount") / col("distance_km"), 2)
    )

    # Time period categories
    df_feat = df_feat.withColumn(
        "time_period",
        when((col("hour") >= 6) & (col("hour") < 12), "Morning")
        .when((col("hour") >= 12) & (col("hour") < 17), "Afternoon")
        .when((col("hour") >= 17) & (col("hour") < 21), "Evening")
        .otherwise("Night")
    )

    # Day name for readability
    df_feat = df_feat.withColumn(
        "day_name",
        date_format(col("pickup_timestamp"), "EEEE")
    )

    final_count = df_feat.count()
    print(f"\n  Records with features: {final_count:,}")
    print(f"  Features added: hour, day_of_week, month, year, duration_min,")
    print(f"                  fare_per_km, time_period, day_name")

    # Cache for reuse across multiple queries
    df_feat.cache()
    print(f"  → Data cached in memory for fast reuse")

    return df_feat


# ============================================================================
# SPARK SQL ANALYTICS
# ============================================================================

def run_spark_analytics(spark, df_features):
    """
    Execute comprehensive analytics using Spark SQL:
      - Total trips & revenue
      - Hourly trip distribution + peak hour detection
      - Daily trip patterns
      - City-wise revenue breakdown
      - Payment method analysis
      - Time period analysis
      - Window functions (rolling averages, hour-over-hour comparison)

    Returns:
        dict: All analytics results as DataFrames
    """
    print("\n" + "=" * 70)
    print("STEP 4: DISTRIBUTED ANALYTICS (Spark SQL)")
    print("=" * 70)

    # Register temporary view for SQL
    df_features.createOrReplaceTempView("uber_trips")

    results = {}

    # ---- Overall KPIs ----
    print("\n[KPI: Overall Summary]")
    kpis = spark.sql("""
        SELECT
            COUNT(*) as total_trips,
            ROUND(SUM(fare_amount), 2) as total_revenue,
            ROUND(AVG(fare_amount), 2) as avg_fare,
            ROUND(AVG(distance_km), 2) as avg_distance,
            ROUND(AVG(duration_min), 2) as avg_duration_min
        FROM uber_trips
    """)
    kpis.show(truncate=False)
    results['kpis'] = kpis

    # ---- Hourly Trip Distribution ----
    print("\n[Query 1: Trips Per Hour - Peak Hour Detection]")
    hourly = spark.sql("""
        SELECT
            hour,
            COUNT(*) as trip_count,
            ROUND(AVG(fare_amount), 2) as avg_fare,
            ROUND(SUM(fare_amount), 2) as total_revenue
        FROM uber_trips
        GROUP BY hour
        ORDER BY hour
    """)
    hourly.show(24, truncate=False)
    results['hourly'] = hourly

    # Peak hour
    peak = hourly.orderBy(col("trip_count").desc()).first()
    print(f"  ★ PEAK HOUR: {peak['hour']}:00 with {peak['trip_count']} trips")

    # ---- Daily Trip Distribution ----
    print("\n[Query 2: Trips Per Day of Week]")
    daily = spark.sql("""
        SELECT
            day_of_week,
            CASE day_of_week
                WHEN 1 THEN 'Sunday' WHEN 2 THEN 'Monday' WHEN 3 THEN 'Tuesday'
                WHEN 4 THEN 'Wednesday' WHEN 5 THEN 'Thursday'
                WHEN 6 THEN 'Friday' WHEN 7 THEN 'Saturday'
            END as day_name,
            COUNT(*) as trip_count,
            ROUND(AVG(fare_amount), 2) as avg_fare
        FROM uber_trips
        GROUP BY day_of_week
        ORDER BY day_of_week
    """)
    daily.show(truncate=False)
    results['daily'] = daily

    # ---- City-wise Revenue ----
    print("\n[Query 3: City-wise Revenue Breakdown]")
    city_stats = spark.sql("""
        SELECT
            city,
            COUNT(*) as total_trips,
            ROUND(SUM(fare_amount), 2) as total_revenue,
            ROUND(AVG(fare_amount), 2) as avg_fare,
            ROUND(AVG(distance_km), 2) as avg_distance,
            ROUND(AVG(duration_min), 2) as avg_duration
        FROM uber_trips
        GROUP BY city
        ORDER BY total_revenue DESC
    """)
    city_stats.show(truncate=False)
    results['city_stats'] = city_stats

    # ---- Payment Method Analysis ----
    print("\n[Query 4: Payment Method Analysis]")
    payment = spark.sql("""
        SELECT
            payment_method,
            COUNT(*) as trip_count,
            ROUND(AVG(fare_amount), 2) as avg_fare,
            ROUND(SUM(fare_amount), 2) as total_revenue,
            ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM uber_trips), 2) as pct_share
        FROM uber_trips
        GROUP BY payment_method
        ORDER BY trip_count DESC
    """)
    payment.show(truncate=False)
    results['payment'] = payment

    # ---- Time Period Analysis ----
    print("\n[Query 5: Time Period Analysis]")
    time_period = spark.sql("""
        SELECT
            time_period,
            COUNT(*) as trips,
            ROUND(AVG(fare_amount), 2) as avg_fare,
            ROUND(AVG(duration_min), 2) as avg_duration,
            ROUND(SUM(fare_amount), 2) as total_revenue
        FROM uber_trips
        GROUP BY time_period
        ORDER BY
            CASE time_period
                WHEN 'Morning' THEN 1
                WHEN 'Afternoon' THEN 2
                WHEN 'Evening' THEN 3
                WHEN 'Night' THEN 4
            END
    """)
    time_period.show(truncate=False)
    results['time_period'] = time_period

    # ---- Most Frequent Pickup Locations ----
    print("\n[Query 6: Most Frequent Pickup Locations (by grid)]")
    locations = spark.sql("""
        SELECT
            ROUND(pickup_lat, 1) as lat_zone,
            ROUND(pickup_lng, 1) as lng_zone,
            city,
            COUNT(*) as trip_count
        FROM uber_trips
        GROUP BY ROUND(pickup_lat, 1), ROUND(pickup_lng, 1), city
        ORDER BY trip_count DESC
        LIMIT 15
    """)
    locations.show(truncate=False)
    results['locations'] = locations

    return results


# ============================================================================
# WINDOW FUNCTIONS (Advanced Analytics)
# ============================================================================

def run_window_analytics(spark, results):
    """
    Advanced window functions:
      - City revenue ranking
      - Hour-over-hour trip change percentage
      - Rolling 3-hour average trips
    """
    print("\n" + "=" * 70)
    print("STEP 5: WINDOW ANALYTICS (Rolling Aggregations)")
    print("=" * 70)

    hourly = results['hourly']
    city_stats = results['city_stats']

    # City ranking by revenue
    print("\n[City Revenue Ranking]")
    w_rank = Window.orderBy(col("total_revenue").desc())
    city_ranked = city_stats.withColumn("revenue_rank", rank().over(w_rank))
    city_ranked.show()
    results['city_ranked'] = city_ranked

    # Hour-over-hour comparison
    print("\n[Hour-over-Hour Trip Change]")
    w_hour = Window.orderBy("hour")
    hourly_lag = hourly.withColumn(
        "prev_hour_trips", lag("trip_count", 1).over(w_hour)
    ).withColumn(
        "trip_change_pct",
        spark_round(
            (col("trip_count") - col("prev_hour_trips")) / col("prev_hour_trips") * 100,
            2
        )
    )
    hourly_lag.show(24)
    results['hourly_lag'] = hourly_lag

    # Rolling 3-hour average
    print("\n[Rolling 3-Hour Average Trips]")
    w_rolling = Window.orderBy("hour").rowsBetween(-1, 1)
    hourly_rolling = hourly.withColumn(
        "rolling_3h_avg",
        spark_round(avg("trip_count").over(w_rolling), 2)
    )
    hourly_rolling.show(24)
    results['hourly_rolling'] = hourly_rolling

    return results


# ============================================================================
# ANOMALY DETECTION (Spike Detection)
# ============================================================================

def detect_anomalies(spark, df_features):
    """
    BONUS: Anomaly detection using statistical approach.
    Detects hours with unusually high trip counts (>2 std dev from mean).

    FUTURE SCOPE:
      - Use Isolation Forest from sklearn for multivariate anomaly detection
      - Integrate with real-time streaming for live alerting via Kafka
    """
    print("\n" + "=" * 70)
    print("BONUS: ANOMALY DETECTION (Trip Spike Detection)")
    print("=" * 70)

    df_features.createOrReplaceTempView("uber_trips")

    # Count trips per hour per day
    hourly_daily = spark.sql("""
        SELECT
            month, day_of_week, hour,
            COUNT(*) as trip_count
        FROM uber_trips
        GROUP BY month, day_of_week, hour
    """)

    # Calculate mean and stddev of trips per hour
    stats = hourly_daily.agg(
        avg("trip_count").alias("mean_trips"),
        stddev("trip_count").alias("std_trips")
    ).collect()[0]

    mean_trips = stats["mean_trips"]
    std_trips = stats["std_trips"]

    print(f"\n  Mean trips/hour: {mean_trips:.2f}")
    print(f"  Std deviation:   {std_trips:.2f}")
    print(f"  Anomaly threshold: > {mean_trips + 2 * std_trips:.2f} trips")

    # Flag anomalies
    anomalies = hourly_daily.filter(
        col("trip_count") > (mean_trips + 2 * std_trips)
    ).orderBy(col("trip_count").desc())

    anomaly_count = anomalies.count()
    print(f"\n  Anomalies detected: {anomaly_count}")

    if anomaly_count > 0:
        print("\n  [Anomalous Hours - Potential Demand Spikes]")
        anomalies.show(20, truncate=False)
    else:
        print("  No significant anomalies detected - demand is relatively uniform.")

    return {
        "mean_trips": float(mean_trips),
        "std_trips": float(std_trips),
        "threshold": float(mean_trips + 2 * std_trips),
        "anomaly_count": anomaly_count
    }


# ============================================================================
# REAL-TIME STREAMING SIMULATION
# ============================================================================

def simulate_streaming(spark, df_features):
    """
    Simulate real-time streaming using windowed aggregations.
    In production, replace with Kafka + Spark Structured Streaming.

    FUTURE SCOPE:
      - Ingest from Apache Kafka topic `uber-trips-live`
      - Use watermarking for late data handling
      - Output to real-time dashboard via WebSocket
    """
    print("\n" + "=" * 70)
    print("STEP 7: SIMULATED REAL-TIME STREAMING")
    print("=" * 70)

    print("""
    [STREAMING ARCHITECTURE (Production)]
      Source:    Kafka Topic → uber-trips-live
      Process:  Spark Structured Streaming (micro-batches)
      Sink:     Real-time Dashboard + PostgreSQL
      
      For this demo, we simulate stream processing on historical data.
    """)

    # Windowed aggregation (simulating streaming windows)
    stream_agg = df_features \
        .groupBy(
            window(col("pickup_timestamp"), "1 hour"),
            col("city")
        ) \
        .agg(
            count("*").alias("trips_in_window"),
            spark_round(avg("fare_amount"), 2).alias("avg_fare"),
            spark_round(spark_sum("fare_amount"), 2).alias("window_revenue")
        ) \
        .orderBy("window")

    print("\n[1-Hour Window Aggregation (Simulated Stream)]")
    stream_agg.show(20, truncate=False)

    return stream_agg


# ============================================================================
# SAVE RESULTS TO JSON (for Dashboard consumption)
# ============================================================================

def save_results_json(spark, df_features, analytics_results, ml_metrics, anomaly_info, output_path="analysis_results.json"):
    """
    Serialize all analysis results to JSON for the Streamlit dashboard.
    """
    print("\n[Saving results for dashboard...]")

    # Convert DataFrames to Python dicts
    hourly_data = analytics_results['hourly'].toPandas().to_dict('records')
    city_data = analytics_results['city_stats'].toPandas().to_dict('records')
    payment_data = analytics_results['payment'].toPandas().to_dict('records')
    time_period_data = analytics_results['time_period'].toPandas().to_dict('records')
    daily_data = analytics_results['daily'].toPandas().to_dict('records')
    location_data = analytics_results['locations'].toPandas().to_dict('records')

    # Get KPIs
    kpi_row = analytics_results['kpis'].collect()[0]

    # Sample coordinate data for heatmap
    coords = df_features.select(
        "pickup_lat", "pickup_lng", "city", "fare_amount"
    ).limit(2000).toPandas().to_dict('records')

    # ML predictions sample
    ml_predictions = []
    if 'predictions' in ml_metrics:
        ml_predictions = ml_metrics['predictions']

    results = {
        "project": "Uber Trip Big Data Analysis using Apache Spark",
        "technologies": ["Apache Spark", "PySpark", "Spark SQL", "MLlib", "Structured Streaming"],
        "kpis": {
            "total_trips": int(kpi_row["total_trips"]),
            "total_revenue": float(kpi_row["total_revenue"]),
            "avg_fare": float(kpi_row["avg_fare"]),
            "avg_distance": float(kpi_row["avg_distance"]),
            "avg_duration": float(kpi_row["avg_duration_min"]),
            "partitions": df_features.rdd.getNumPartitions(),
        },
        "insights": {
            "peak_hour": int(analytics_results['hourly'].orderBy(col("trip_count").desc()).first()["hour"]),
            "top_city": str(analytics_results['city_stats'].first()["city"]),
            "top_payment": str(analytics_results['payment'].first()["payment_method"]),
        },
        "ml_performance": ml_metrics.get('performance', {}),
        "anomaly_detection": anomaly_info,
        "hourly_data": hourly_data,
        "city_data": city_data,
        "payment_data": payment_data,
        "time_period_data": time_period_data,
        "daily_data": daily_data,
        "location_data": location_data,
        "coordinates": coords,
        "ml_predictions": ml_predictions,
    }

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"  ✓ Results saved to {output_path}")
    return results


# ============================================================================
# SAVE OUTPUTS TO PARQUET / CSV
# ============================================================================

def save_outputs(df_features, analytics_results, predictions_df=None):
    """
    Save processed data in optimized formats.
    Parquet for analytics, CSV for human readability.
    """
    print("\n" + "=" * 70)
    print("STEP 8: SAVING RESULTS")
    print("=" * 70)

    output_dir = "bigdata_outputs"
    os.makedirs(output_dir, exist_ok=True)

    try:
        df_features.write.mode("overwrite").parquet(f"{output_dir}/processed_trips.parquet")
        print(f"  ✓ Processed trips → Parquet format")

        analytics_results['city_stats'].write.mode("overwrite").csv(
            f"{output_dir}/city_stats.csv", header=True
        )
        print(f"  ✓ City statistics → CSV")

        if predictions_df is not None:
            predictions_df.select("city", "hour", "trip_demand", "prediction") \
                .write.mode("overwrite") \
                .csv(f"{output_dir}/demand_predictions.csv", header=True)
            print(f"  ✓ ML predictions → CSV")

    except Exception as e:
        print(f"  ⚠ File writes encountered an issue: {str(e)[:120]}")
        print(f"    Analysis results are saved in analysis_results.json")
