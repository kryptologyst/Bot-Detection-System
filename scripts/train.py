#!/usr/bin/env python3
"""Training script for bot detection system."""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import yaml
from omegaconf import OmegaConf

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from bot_detection import (
    BotDetector, FeatureExtractor, DataLoader, SessionDataGenerator,
    Evaluator, setup_logging, set_deterministic_seed
)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train bot detection model")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to configuration file")
    parser.add_argument("--output-dir", type=str, default="assets",
                       help="Output directory for models and results")
    parser.add_argument("--data-path", type=str, default=None,
                       help="Path to existing data file (optional)")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else config["logging"]["level"]
    logger = setup_logging(level=log_level, log_dir=config["logging"]["log_dir"])
    
    # Set deterministic seed
    set_deterministic_seed(config["data"]["random_state"])
    
    logger.info("Starting bot detection model training")
    logger.info(f"Configuration: {config}")
    
    # Create output directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)
    (output_dir / "metrics").mkdir(exist_ok=True)
    
    # Load or generate data
    data_loader = DataLoader()
    
    if args.data_path and Path(args.data_path).exists():
        logger.info(f"Loading data from {args.data_path}")
        df = data_loader.load_from_file(args.data_path)
    else:
        logger.info("Generating synthetic data")
        df = data_loader.load_synthetic_data(
            n_sessions=config["data"]["n_sessions"],
            bot_ratio=config["data"]["bot_ratio"]
        )
    
    # Validate data
    data_loader.validate_data(df)
    
    # Extract features
    logger.info("Extracting features")
    feature_extractor = FeatureExtractor(
        include_network_features=config["features"]["include_network_features"]
    )
    
    # Prepare features and labels
    X = feature_extractor.extract_features(df)
    y = df["is_bot"]
    session_ids = df["session_id"]
    
    logger.info(f"Feature matrix shape: {X.shape}")
    logger.info(f"Label distribution: {y.value_counts().to_dict()}")
    
    # Split data
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"], stratify=y
    )
    
    # Train model
    logger.info("Training bot detection model")
    model = BotDetector(
        model_type=config["model"]["type"],
        random_state=config["model"]["random_state"],
        test_size=config["model"]["test_size"]
    )
    
    # Train model
    training_metrics = model.train(X_train, y_train, validation_split=True)
    logger.info(f"Training metrics: {training_metrics}")
    
    # Evaluate model
    logger.info("Evaluating model")
    evaluator = Evaluator(random_state=config["data"]["random_state"])
    
    evaluation_results = evaluator.evaluate_model(
        model, X_test, y_test, session_ids.iloc[X_test.index]
    )
    
    # Print evaluation report
    print("\n" + evaluation_results["report"])
    
    # Save model
    if config["output"]["save_model"]:
        model_path = output_dir / config["output"]["model_path"]
        model.save_model(str(model_path))
        logger.info(f"Model saved to {model_path}")
    
    # Save predictions
    if config["output"]["save_predictions"]:
        predictions_path = output_dir / config["output"]["predictions_path"]
        predictions_df = pd.DataFrame({
            "session_id": session_ids.iloc[X_test.index],
            "true_label": y_test,
            "predicted_label": evaluation_results["predictions"],
            "bot_probability": evaluation_results["probabilities"][:, 1]
        })
        predictions_df.to_parquet(predictions_path, index=False)
        logger.info(f"Predictions saved to {predictions_path}")
    
    # Save metrics
    if config["output"]["save_metrics"]:
        metrics_path = output_dir / config["output"]["metrics_path"]
        with open(metrics_path, 'w') as f:
            json.dump(evaluation_results["metrics"], f, indent=2)
        logger.info(f"Metrics saved to {metrics_path}")
    
    # Feature importance
    feature_importance = model.get_feature_importance()
    logger.info("Top 10 most important features:")
    for i, (feature, importance) in enumerate(list(feature_importance.items())[:10]):
        logger.info(f"{i+1:2d}. {feature:<30} {importance:.4f}")
    
    logger.info("Training completed successfully")


if __name__ == "__main__":
    main()
