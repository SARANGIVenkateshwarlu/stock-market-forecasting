"""Command-line interface for the stock forecasting pipeline."""

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from stock_forecast.src.ensemble.stacker import StackedEnsemble
from stock_forecast.src.evaluation.evaluator import Evaluator
from stock_forecast.src.models.factory import create_model
from stock_forecast.src.optimization.optuna_tuner import HyperparameterOptimizer
from stock_forecast.src.pipeline.features import FeatureEngineer
from stock_forecast.src.pipeline.ingestion import DataIngestor
from stock_forecast.src.pipeline.preprocessing import DataCleaner
from stock_forecast.src.pipeline.scaling import SequenceScaler, TemporalSplitter
from stock_forecast.src.training.trainer import ModelTrainer
from stock_forecast.src.utils.config import Config
from stock_forecast.src.utils.io_utils import save_json
from stock_forecast.src.utils.logger import configure_logging, get_logger
from stock_forecast.src.utils.reproducibility import set_seed

logger = get_logger("cli")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Enterprise Stock Market Forecasting System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c", type=str, default=None, help="Path to config YAML file"
    )
    parser.add_argument(
        "--data", "-d", type=str, required=True, help="Path to CSV data file"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="outputs", help="Output directory"
    )
    parser.add_argument(
        "--models",
        "-m",
        type=str,
        default="all",
        help="Comma-separated model names or 'all'",
    )
    parser.add_argument(
        "--train", action="store_true", help="Run training pipeline"
    )
    parser.add_argument(
        "--optimize", action="store_true", help="Run hyperparameter optimization"
    )
    parser.add_argument(
        "--ensemble", action="store_true", help="Train stacked ensemble"
    )
    parser.add_argument(
        "--serve", action="store_true", help="Start API server"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed"
    )
    parser.add_argument(
        "--gpu-memory", type=int, default=None, help="GPU memory limit in MB"
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="API server port"
    )
    return parser.parse_args()


def run_pipeline(args):
    """Execute full ML pipeline."""
    # Configuration
    config = Config(args.config)
    os.makedirs(args.output, exist_ok=True)

    # Logging
    configure_logging(
        level=config.get("project.log_level", "INFO"),
        log_file=os.path.join(args.output, "pipeline.log"),
    )

    # Reproducibility
    set_seed(args.seed)
    logger.info(f"Stock Forecast Pipeline v{config.get('project.version')}")
    logger.info(f"Config: {args.config or 'default'}")
    logger.info(f"Data: {args.data}")
    logger.info(f"Output: {args.output}")

    # ========== Stage 1: Data Ingestion ==========
    logger.info("=" * 50)
    logger.info("Stage 1: Data Ingestion")
    logger.info("=" * 50)

    ingestor = DataIngestor(
        args.data,
        date_column=config.get("data.date_column", "date"),
        target_column=config.get("data.target_column", "close"),
    )
    df = ingestor.load()
    passed, issues = ingestor.validate(df)
    if not passed:
        for issue in issues:
            logger.warning(f"  Validation issue: {issue}")

    # ========== Stage 2: Preprocessing ==========
    logger.info("=" * 50)
    logger.info("Stage 2: Preprocessing")
    logger.info("=" * 50)

    cleaner = DataCleaner()
    df = cleaner.clean(df)

    # ========== Stage 3: Feature Engineering ==========
    logger.info("=" * 50)
    logger.info("Stage 3: Feature Engineering")
    logger.info("=" * 50)

    feature_config = config.section("features")
    engineer = FeatureEngineer(
        ma_windows=feature_config.get("moving_averages", {}).get("windows", [10, 20, 50]),
        rsi_window=feature_config.get("rsi", {}).get("window", 14),
        macd_fast=feature_config.get("macd", {}).get("fast", 12),
        macd_slow=feature_config.get("macd", {}).get("slow", 26),
        macd_signal=feature_config.get("macd", {}).get("signal", 9),
        bb_window=feature_config.get("bollinger_bands", {}).get("window", 20),
        bb_num_std=feature_config.get("bollinger_bands", {}).get("num_std", 2.0),
        atr_window=feature_config.get("atr", {}).get("window", 14),
        volume_ma_window=feature_config.get("volume", {}).get("ma_window", 20),
    )
    df_features = engineer.transform(df)
    feature_cols = engineer.feature_columns(df_features)
    logger.info(f"Features: {feature_cols}")

    seq_data = engineer.create_sequences(
        df_features,
        feature_cols,
        target_col=config.get("data.target_column", "close"),
        seq_length=config.get("data.sequence_length", 60),
    )
    X, y = seq_data["X"], seq_data["y"]
    logger.info(f"Sequences: X={X.shape}, y={y.shape}")

    # ========== Stage 4: Split & Scale ==========
    logger.info("=" * 50)
    logger.info("Stage 4: Split & Scale")
    logger.info("=" * 50)

    splitter = TemporalSplitter(
        train_ratio=config.get("data.train_ratio", 0.65),
        val_ratio=config.get("data.val_ratio", 0.15),
        test_ratio=config.get("data.test_ratio", 0.20),
    )
    splits = splitter.split(X, y)

    scaler = SequenceScaler(scaler_type=config.get("data.scaler_type", "robust"))
    scaled = scaler.fit_transform(splits)
    logger.info("Data split and scaled")

    # ========== Stage 5: Training ==========
    if args.train:
        logger.info("=" * 50)
        logger.info("Stage 5: Model Training")
        logger.info("=" * 50)

        model_names = (
            ["CNN", "RNN", "LSTM", "Bi-LSTM", "GRU", "GNN", "XGBoost"]
            if args.models == "all"
            else [m.strip() for m in args.models.split(",")]
        )

        trainer = ModelTrainer(config)
        results = trainer.train_all(
            scaled["X_train"],
            scaled["y_train"],
            scaled["X_val"],
            scaled["y_val"],
            model_names=model_names,
        )

        # Save models
        model_dir = os.path.join(args.output, "models")
        trainer.save_models(model_dir)

        # Generate predictions
        predictions = {}
        for name in trainer.models:
            try:
                preds_scaled = trainer.models[name].predict(scaled["X_test"])
                predictions[name] = scaler.inverse_transform_y(preds_scaled)
            except Exception as e:
                logger.error(f"Prediction failed for {name}: {e}")

        # ========== Stage 6: Hyperparameter Optimization ==========
        if args.optimize:
            logger.info("=" * 50)
            logger.info("Stage 6: Hyperparameter Optimization (Bi-LSTM)")
            logger.info("=" * 50)

            optimizer = HyperparameterOptimizer(config)
            opt_results = optimizer.optimize_bilstm(
                scaled["X_train"],
                scaled["y_train"],
                scaled["X_val"],
                scaled["y_val"],
            )
            save_json(opt_results, os.path.join(args.output, "optimization_results.json"))
            logger.info(f"Best params: {opt_results['best_params']}")

        # ========== Stage 7: Ensemble ==========
        if args.ensemble:
            logger.info("=" * 50)
            logger.info("Stage 7: Stacked Ensemble")
            logger.info("=" * 50)

            ensemble = StackedEnsemble(config)
            ensemble.build()
            ensemble.train(
                scaled["X_train"],
                scaled["y_train"],
                scaled["X_test"],
                scaled["y_test"],
            )
            ensemble_preds = ensemble.predict(scaled["X_test"])
            predictions["Stacked"] = scaler.inverse_transform_y(ensemble_preds)

            ensemble.save(os.path.join(args.output, "models", "ensemble_meta.pkl"))

        # ========== Stage 8: Evaluation ==========
        logger.info("=" * 50)
        logger.info("Stage 8: Evaluation")
        logger.info("=" * 50)

        evaluator = Evaluator(config)
        eval_results = evaluator.evaluate_all(
            splits["y_test"],
            predictions,
            prices=splits["y_test"],
        )

        # Print comparison table
        from stock_forecast.src.evaluation.evaluator import MetricsCalculator

        print("\n" + "=" * 70)
        print("MODEL COMPARISON RESULTS")
        print("=" * 70)
        table = MetricsCalculator.to_table(
            {name: r.get("metrics", {}) for name, r in eval_results.items()}
        )
        print(table.to_string(index=False))
        print("=" * 70)

        # Save results
        save_json(eval_results, os.path.join(args.output, "evaluation_results.json"))
        logger.info(f"Results saved to {args.output}")

    # ========== Stage 9: Serve ==========
    if args.serve:
        logger.info("=" * 50)
        logger.info("Stage 9: API Server")
        logger.info("=" * 50)

        import uvicorn
        from stock_forecast.src.deployment.api import create_app

        app = create_app(config)
        logger.info(f"Starting server on port {args.port}")
        uvicorn.run(app, host="0.0.0.0", port=args.port)

    logger.info("Pipeline complete!")


def main():
    args = parse_args()

    if not any([args.train, args.optimize, args.ensemble, args.serve]):
        print("Error: Specify at least one action: --train, --optimize, --ensemble, --serve")
        print("Example: stock-forecast --data AAPL.csv --train --ensemble")
        sys.exit(1)

    run_pipeline(args)


if __name__ == "__main__":
    main()
