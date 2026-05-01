"""
================================================================================
MACHINE LEARNING MODULE - Uber Trip Demand Prediction
================================================================================
Uses Spark MLlib to build a Random Forest Regressor that predicts
trip demand (number of trips) based on:
  - City (categorical → indexed)
  - Hour of day
  - Day of week
  - Time period (Morning/Afternoon/Evening/Night)
  - Average fare and distance in that slot

Metrics:
  - RMSE (Root Mean Square Error)
  - R² Score
  - MAE (Mean Absolute Error)

FUTURE SCOPE:
  - Upgrade to GBT (Gradient Boosted Trees) for better accuracy
  - Add weather data as feature (API integration)
  - Deploy model using MLflow for serving predictions
  - Use cross-validation with ParamGridBuilder for hyperparameter tuning
  - Implement time-series forecasting with Prophet or LSTM
================================================================================
"""

from pyspark.sql.functions import (
    col, count, avg, round as spark_round
)
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline


def prepare_ml_data(df_features):
    """
    Aggregate trip data to create training samples.
    Each row = (city, hour, day_of_week, time_period) → trip_demand count

    This transforms raw trip-level data into demand-level data suitable
    for regression modeling.
    """
    print("\n[ML] Preparing training data...")

    ml_data = df_features.groupBy(
        "city", "hour", "day_of_week", "time_period"
    ).agg(
        count("*").alias("trip_demand"),
        avg("fare_amount").alias("avg_fare"),
        avg("distance_km").alias("avg_distance")
    ).na.fill(0)

    sample_count = ml_data.count()
    print(f"  Training samples created: {sample_count:,}")

    return ml_data


def build_and_train_model(ml_data, num_trees=50, max_depth=10, seed=42):
    """
    Build and train a Random Forest Regressor pipeline:
      1. StringIndexer for categorical features (city, time_period)
      2. VectorAssembler to combine all features
      3. RandomForestRegressor for prediction

    Args:
        ml_data: Aggregated DataFrame with trip_demand as label
        num_trees: Number of trees in the forest
        max_depth: Maximum depth of each tree
        seed: Random seed for reproducibility

    Returns:
        tuple: (trained_model, predictions_df, metrics_dict)
    """
    print("\n" + "=" * 70)
    print("STEP 6: MACHINE LEARNING - DEMAND PREDICTION (MLlib)")
    print("=" * 70)

    # ---- Pipeline Stages ----

    # Encode categorical variables
    city_indexer = StringIndexer(
        inputCol="city",
        outputCol="city_index",
        handleInvalid="keep"
    )
    time_indexer = StringIndexer(
        inputCol="time_period",
        outputCol="time_index",
        handleInvalid="keep"
    )

    # Assemble feature vector
    assembler = VectorAssembler(
        inputCols=["city_index", "hour", "day_of_week", "time_index", "avg_fare", "avg_distance"],
        outputCol="features",
        handleInvalid="keep"
    )

    # Random Forest Regressor
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="trip_demand",
        numTrees=num_trees,
        maxDepth=max_depth,
        seed=seed
    )

    # Build pipeline
    pipeline = Pipeline(stages=[city_indexer, time_indexer, assembler, rf])

    # ---- Train/Test Split ----
    train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=seed)
    train_count = train_data.count()
    test_count = test_data.count()

    print(f"\n  Training set: {train_count:,} samples")
    print(f"  Test set:     {test_count:,} samples")
    print(f"  Algorithm:    Random Forest ({num_trees} trees, depth={max_depth})")

    # ---- Train ----
    print("\n  Training model...")
    model = pipeline.fit(train_data)

    # ---- Predict ----
    predictions = model.transform(test_data)

    # ---- Evaluate ----
    rmse_eval = RegressionEvaluator(
        labelCol="trip_demand", predictionCol="prediction", metricName="rmse"
    )
    r2_eval = RegressionEvaluator(
        labelCol="trip_demand", predictionCol="prediction", metricName="r2"
    )
    mae_eval = RegressionEvaluator(
        labelCol="trip_demand", predictionCol="prediction", metricName="mae"
    )

    rmse = rmse_eval.evaluate(predictions)
    r2 = r2_eval.evaluate(predictions)
    mae = mae_eval.evaluate(predictions)

    print(f"\n  ┌─────────────────────────────────────┐")
    print(f"  │       MODEL PERFORMANCE              │")
    print(f"  ├─────────────────────────────────────┤")
    print(f"  │  RMSE:      {rmse:>10.4f}               │")
    print(f"  │  R² Score:  {r2:>10.4f}               │")
    print(f"  │  MAE:       {mae:>10.4f}               │")
    print(f"  └─────────────────────────────────────┘")

    # Show sample predictions
    print("\n  [Sample Predictions vs Actual]")
    predictions.select(
        "city", "hour", "day_of_week", "trip_demand",
        spark_round(col("prediction"), 2).alias("predicted_demand")
    ).show(15)

    # Prepare predictions for dashboard
    pred_sample = predictions.select(
        "city", "hour", "day_of_week", "time_period",
        "trip_demand",
        spark_round(col("prediction"), 2).alias("predicted_demand")
    ).toPandas().to_dict('records')

    metrics = {
        'performance': {
            'algorithm': 'Random Forest Regressor',
            'num_trees': num_trees,
            'max_depth': max_depth,
            'training_samples': train_count,
            'test_samples': test_count,
            'rmse': float(rmse),
            'r2_score': float(r2),
            'mae': float(mae)
        },
        'predictions': pred_sample,
        'model': model,
        'predictions_df': predictions
    }

    return model, predictions, metrics
