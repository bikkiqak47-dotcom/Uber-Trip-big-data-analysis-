"""
================================================================================
MAIN ORCHESTRATOR - Uber Trip Big Data Analysis
================================================================================
This is the entry point that runs the complete pipeline:

  1. Initialize Spark Session
  2. Load & repartition data (8 partitions)
  3. Clean data (nulls, invalid records)
  4. Engineer features (temporal, financial)
  5. Run Spark SQL analytics
  6. Run window functions (rolling averages)
  7. Detect anomalies (spike detection)
  8. Train ML model (Random Forest)
  9. Simulate real-time streaming
  10. Save results to JSON
  11. Launch Streamlit dashboard (optional)

USAGE:
    python main.py                 # Run analysis + auto-launch dashboard
    python main.py --no-dashboard  # Run analysis only (no dashboard)
    python main.py --dashboard     # Launch dashboard only (skip analysis)

FUTURE SCOPE:
  - Integrate Apache Kafka for real-time data ingestion
  - Deploy on AWS EMR / Google Dataproc for cluster-scale processing
  - Use GeoSpark / Sedona for geospatial analytics
  - Add Delta Lake for ACID-compliant data lakehouse
  - MLflow for model versioning and deployment
  - Airflow/Prefect for scheduled pipeline orchestration
================================================================================
"""

import os
import sys
import time
import subprocess

# Ensure we're in the project directory
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

# Add project to path
sys.path.insert(0, PROJECT_DIR)


def print_banner():
    """Display project banner"""
    banner = """
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║   🚗  UBER TRIP BIG DATA ANALYSIS                                   ║
║       using Apache Spark                                             ║
║                                                                      ║
║   Technologies: PySpark | Spark SQL | MLlib | Streaming | Streamlit  ║
║   Dataset:      50,000+ trip records                                 ║
║   Processing:   8 parallel partitions                                ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_spark_analysis():
    """Execute the complete Spark analysis pipeline"""
    from spark_processing import (
        create_spark_session,
        load_data,
        clean_data,
        engineer_features,
        run_spark_analytics,
        run_window_analytics,
        detect_anomalies,
        simulate_streaming,
        save_results_json,
        save_outputs
    )
    from ml_model import prepare_ml_data, build_and_train_model

    start_time = time.time()

    # ---- Step 1: Initialize Spark ----
    print("=" * 70)
    print("INITIALIZING APACHE SPARK")
    print("=" * 70)

    spark = create_spark_session()

    print(f"\n  App Name:   {spark.sparkContext.appName}")
    print(f"  Master:     {spark.sparkContext.master}")
    print(f"  Cores:      {spark.sparkContext.defaultParallelism}")
    print(f"  Spark UI:   http://localhost:4040")

    # ---- Step 2: Load Data ----
    csv_path = os.path.join(PROJECT_DIR, "uber_trips_dataset_50k.csv")

    if not os.path.exists(csv_path):
        # Try alternate name
        alt_path = os.path.join(PROJECT_DIR, "dataset.csv")
        if os.path.exists(alt_path):
            csv_path = alt_path
        else:
            print(f"\n  ❌ ERROR: Dataset not found!")
            print(f"     Expected: {csv_path}")
            print(f"     Please place your CSV file in the project directory.")
            spark.stop()
            return

    df_raw = load_data(spark, csv_path, num_partitions=8)

    # ---- Step 3: Clean Data ----
    df_clean = clean_data(df_raw)

    # ---- Step 4: Feature Engineering ----
    df_features = engineer_features(df_clean)

    # ---- Step 5: Spark SQL Analytics ----
    analytics = run_spark_analytics(spark, df_features)

    # ---- Step 6: Window Functions ----
    analytics = run_window_analytics(spark, analytics)

    # ---- Step 7: Anomaly Detection (BONUS) ----
    anomaly_info = detect_anomalies(spark, df_features)

    # ---- Step 8: Machine Learning ----
    ml_data = prepare_ml_data(df_features)
    model, predictions, ml_metrics = build_and_train_model(ml_data)

    # ---- Step 9: Streaming Simulation ----
    simulate_streaming(spark, df_features)

    # ---- Step 10: Save Results ----
    save_results_json(
        spark, df_features, analytics, ml_metrics, anomaly_info,
        output_path=os.path.join(PROJECT_DIR, "analysis_results.json")
    )

    # Save Parquet/CSV outputs
    save_outputs(df_features, analytics, predictions)

    # ---- Final Summary ----
    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)

    total_trips = analytics['kpis'].collect()[0]['total_trips']
    total_revenue = analytics['kpis'].collect()[0]['total_revenue']
    peak_hour = analytics['hourly'].orderBy("trip_count", ascending=False).first()['hour']

    summary = f"""
┌──────────────────────────────────────────────────────────────────────┐
│                    PROCESSING SUMMARY                                │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  📊 DATASET                                                          │
│     Records Processed:    {total_trips:>8,}                                │
│     Processing Partitions: {df_features.rdd.getNumPartitions():>7}                                │
│     Total Revenue:        ${total_revenue:>12,.2f}                          │
│                                                                      │
│  🔍 KEY INSIGHTS                                                     │
│     Peak Hour:            {peak_hour:>8}:00                                │
│     Top City:             {analytics['city_stats'].first()['city']:>12}                          │
│     Top Payment:          {analytics['payment'].first()['payment_method']:>12}                          │
│                                                                      │
│  🤖 ML MODEL                                                         │
│     Algorithm:            Random Forest ({ml_metrics['performance']['num_trees']} trees)              │
│     RMSE:                 {ml_metrics['performance']['rmse']:>12.4f}                          │
│     R² Score:             {ml_metrics['performance']['r2_score']:>12.4f}                          │
│                                                                      │
│  ⚡ ANOMALIES                                                        │
│     Detected:             {anomaly_info['anomaly_count']:>8} spikes                             │
│                                                                      │
│  ⏱️  Total Time:           {elapsed:>8.1f} seconds                           │
│                                                                      │
│  ✅ BIG DATA TECHNIQUES DEMONSTRATED                                 │
│     ✓ Distributed Data Loading (Schema Enforcement)                  │
│     ✓ Data Repartitioning for Parallel Processing                    │
│     ✓ Distributed Feature Engineering                                │
│     ✓ Spark SQL Queries at Scale                                     │
│     ✓ Window Analytics (Rolling Aggregations)                        │
│     ✓ Machine Learning with MLlib (Random Forest)                    │
│     ✓ Anomaly Detection (Z-score based)                              │
│     ✓ Simulated Real-time Streaming                                  │
│     ✓ Columnar Storage (Parquet)                                     │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
"""
    print(summary)

    # Stop Spark
    spark.stop()
    print("Spark session stopped.\n")

    return True


def launch_dashboard():
    """Launch the Streamlit dashboard"""
    dashboard_path = os.path.join(PROJECT_DIR, "dashboard.py")

    if not os.path.exists(dashboard_path):
        print("❌ Dashboard file not found!")
        return

    results_path = os.path.join(PROJECT_DIR, "analysis_results.json")
    if not os.path.exists(results_path):
        print("⚠️  No analysis results found. Run analysis first.")
        print("   Running: python main.py")
        return

    print("\n" + "=" * 70)
    print("LAUNCHING STREAMLIT DASHBOARD")
    print("=" * 70)
    print(f"\n  Dashboard: {dashboard_path}")
    print(f"  URL:       http://localhost:8501")
    print(f"\n  Press Ctrl+C to stop the dashboard.\n")

    try:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", dashboard_path,
             "--server.headless", "true",
             "--browser.gatherUsageStats", "false",
             "--theme.base", "dark"],
            cwd=PROJECT_DIR
        )
    except KeyboardInterrupt:
        print("\n\nDashboard stopped.")
    except FileNotFoundError:
        print("\n❌ Streamlit not found! Install it:")
        print("   pip install streamlit plotly")


def main():
    """Main entry point"""
    print_banner()

    # Parse command line arguments
    args = sys.argv[1:]

    if "--dashboard" in args:
        # Dashboard only mode
        launch_dashboard()
    elif "--no-dashboard" in args:
        # Analysis only mode
        success = run_spark_analysis()
        if success:
            print("\n✅ Analysis complete! Results saved to analysis_results.json")
            print("   To view the dashboard, run:")
            print("   python main.py --dashboard")
            print("   OR")
            print("   streamlit run dashboard.py")
    else:
        # Full pipeline: Analysis + Dashboard
        success = run_spark_analysis()
        if success:
            print("\n" + "=" * 70)
            print("READY TO LAUNCH DASHBOARD")
            print("=" * 70)

            try:
                user_input = input("\nLaunch Streamlit dashboard now? (y/n): ").strip().lower()
                if user_input in ('y', 'yes', ''):
                    launch_dashboard()
                else:
                    print("\n✅ Analysis complete! To view dashboard later, run:")
                    print("   streamlit run dashboard.py")
            except (EOFError, KeyboardInterrupt):
                print("\n\n✅ Analysis complete! To view dashboard later, run:")
                print("   streamlit run dashboard.py")


if __name__ == "__main__":
    main()
