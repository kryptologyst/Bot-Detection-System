"""Main evaluator for bot detection system."""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class Evaluator:
    """Main evaluator for bot detection models.
    
    Provides comprehensive evaluation capabilities including cross-validation,
    time-based splits, and entity-aware evaluation.
    """
    
    def __init__(self, random_state: int = 42):
        """Initialize the evaluator.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.metrics_calculator = MetricsCalculator()
        self.evaluation_results = []
    
    def evaluate_model(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        session_ids: Optional[pd.Series] = None,
        evaluation_type: str = "holdout"
    ) -> Dict[str, any]:
        """Evaluate a bot detection model.
        
        Args:
            model: Trained bot detection model
            X: Feature matrix
            y: True labels
            session_ids: Session IDs for entity-aware evaluation
            evaluation_type: Type of evaluation ("holdout", "cv", "time_split")
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info(f"Evaluating model with {evaluation_type} evaluation")
        
        if evaluation_type == "holdout":
            results = self._evaluate_holdout(model, X, y, session_ids)
        elif evaluation_type == "cv":
            results = self._evaluate_cross_validation(model, X, y, session_ids)
        elif evaluation_type == "time_split":
            results = self._evaluate_time_split(model, X, y, session_ids)
        else:
            raise ValueError(f"Unknown evaluation type: {evaluation_type}")
        
        # Store results
        self.evaluation_results.append(results)
        
        return results
    
    def _evaluate_holdout(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        session_ids: Optional[pd.Series] = None
    ) -> Dict[str, any]:
        """Evaluate model with holdout test set.
        
        Args:
            model: Trained model
            X: Feature matrix
            y: True labels
            session_ids: Session IDs
            
        Returns:
            Evaluation results
        """
        # Make predictions
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)
        
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_all_metrics(
            y.values, y_pred, y_proba, session_ids.values if session_ids is not None else None
        )
        
        # Generate report
        report = self.metrics_calculator.generate_report(
            y.values, y_pred, y_proba, session_ids.values if session_ids is not None else None
        )
        
        return {
            "evaluation_type": "holdout",
            "metrics": metrics,
            "report": report,
            "predictions": y_pred,
            "probabilities": y_proba,
            "true_labels": y.values,
        }
    
    def _evaluate_cross_validation(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        session_ids: Optional[pd.Series] = None,
        cv_folds: int = 5
    ) -> Dict[str, any]:
        """Evaluate model with cross-validation.
        
        Args:
            model: Model to evaluate
            X: Feature matrix
            y: True labels
            session_ids: Session IDs
            cv_folds: Number of CV folds
            
        Returns:
            Cross-validation results
        """
        from sklearn.model_selection import StratifiedKFold
        
        # Initialize cross-validation
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        cv_metrics = []
        cv_predictions = []
        cv_probabilities = []
        cv_true_labels = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            logger.info(f"Evaluating fold {fold + 1}/{cv_folds}")
            
            # Split data
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Train model on fold
            fold_model = self._clone_model(model)
            fold_model.train(X_train, y_train, validation_split=False)
            
            # Make predictions
            y_pred = fold_model.predict(X_test)
            y_proba = fold_model.predict_proba(X_test)
            
            # Calculate metrics
            fold_metrics = self.metrics_calculator.calculate_all_metrics(
                y_test.values, y_pred, y_proba
            )
            cv_metrics.append(fold_metrics)
            
            # Store predictions
            cv_predictions.extend(y_pred)
            cv_probabilities.extend(y_proba)
            cv_true_labels.extend(y_test.values)
        
        # Aggregate results
        aggregated_metrics = self._aggregate_cv_metrics(cv_metrics)
        
        # Generate report
        report = self.metrics_calculator.generate_report(
            np.array(cv_true_labels),
            np.array(cv_predictions),
            np.array(cv_probabilities)
        )
        
        return {
            "evaluation_type": "cross_validation",
            "cv_folds": cv_folds,
            "fold_metrics": cv_metrics,
            "aggregated_metrics": aggregated_metrics,
            "report": report,
            "predictions": np.array(cv_predictions),
            "probabilities": np.array(cv_probabilities),
            "true_labels": np.array(cv_true_labels),
        }
    
    def _evaluate_time_split(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        session_ids: Optional[pd.Series] = None,
        test_ratio: float = 0.2
    ) -> Dict[str, any]:
        """Evaluate model with time-based split.
        
        Args:
            model: Trained model
            X: Feature matrix
            y: True labels
            session_ids: Session IDs
            test_ratio: Ratio of data for testing
            
        Returns:
            Time-based evaluation results
        """
        # Assume data is sorted by timestamp
        # Split based on time (last test_ratio for testing)
        split_idx = int(len(X) * (1 - test_ratio))
        
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Train model on training data
        model.train(X_train, y_train, validation_split=False)
        
        # Make predictions on test data
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        # Calculate metrics
        metrics = self.metrics_calculator.calculate_all_metrics(
            y_test.values, y_pred, y_proba
        )
        
        # Generate report
        report = self.metrics_calculator.generate_report(
            y_test.values, y_pred, y_proba
        )
        
        return {
            "evaluation_type": "time_split",
            "test_ratio": test_ratio,
            "metrics": metrics,
            "report": report,
            "predictions": y_pred,
            "probabilities": y_proba,
            "true_labels": y_test.values,
        }
    
    def _clone_model(self, model):
        """Clone a model for cross-validation.
        
        Args:
            model: Model to clone
            
        Returns:
            Cloned model
        """
        # Simple cloning - in practice, you might need more sophisticated cloning
        import copy
        return copy.deepcopy(model)
    
    def _aggregate_cv_metrics(self, cv_metrics: List[Dict[str, float]]) -> Dict[str, float]:
        """Aggregate cross-validation metrics.
        
        Args:
            cv_metrics: List of metrics from each CV fold
            
        Returns:
            Aggregated metrics
        """
        if not cv_metrics:
            return {}
        
        # Get all metric names
        all_metrics = set()
        for fold_metrics in cv_metrics:
            all_metrics.update(fold_metrics.keys())
        
        # Calculate mean and std for each metric
        aggregated = {}
        for metric_name in all_metrics:
            values = [fold_metrics.get(metric_name, 0) for fold_metrics in cv_metrics]
            aggregated[f"{metric_name}_mean"] = np.mean(values)
            aggregated[f"{metric_name}_std"] = np.std(values)
        
        return aggregated
    
    def compare_models(
        self,
        models: Dict[str, any],
        X: pd.DataFrame,
        y: pd.Series,
        session_ids: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """Compare multiple models.
        
        Args:
            models: Dictionary of model names to models
            X: Feature matrix
            y: True labels
            session_ids: Session IDs
            
        Returns:
            DataFrame with model comparison results
        """
        logger.info(f"Comparing {len(models)} models")
        
        comparison_results = []
        
        for model_name, model in models.items():
            logger.info(f"Evaluating model: {model_name}")
            
            # Evaluate model
            results = self.evaluate_model(model, X, y, session_ids)
            
            # Extract key metrics
            metrics = results["metrics"]
            comparison_results.append({
                "model": model_name,
                "accuracy": metrics.get("accuracy", 0),
                "precision": metrics.get("precision", 0),
                "recall": metrics.get("recall", 0),
                "f1_score": metrics.get("f1_score", 0),
                "roc_auc": metrics.get("roc_auc", 0),
                "average_precision": metrics.get("average_precision", 0),
                "precision_at_100": metrics.get("precision_at_100", 0),
            })
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results)
        
        # Sort by F1 score
        comparison_df = comparison_df.sort_values("f1_score", ascending=False)
        
        return comparison_df
    
    def generate_leaderboard(
        self,
        models: Dict[str, any],
        X: pd.DataFrame,
        y: pd.Series,
        session_ids: Optional[pd.Series] = None
    ) -> str:
        """Generate model leaderboard.
        
        Args:
            models: Dictionary of model names to models
            X: Feature matrix
            y: True labels
            session_ids: Session IDs
            
        Returns:
            Formatted leaderboard string
        """
        # Compare models
        comparison_df = self.compare_models(models, X, y, session_ids)
        
        # Generate leaderboard
        leaderboard = []
        leaderboard.append("=" * 80)
        leaderboard.append("BOT DETECTION MODEL LEADERBOARD")
        leaderboard.append("=" * 80)
        leaderboard.append("")
        
        # Header
        leaderboard.append(f"{'Rank':<4} {'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'ROC AUC':<10}")
        leaderboard.append("-" * 80)
        
        # Models
        for rank, (_, row) in enumerate(comparison_df.iterrows(), 1):
            leaderboard.append(
                f"{rank:<4} {row['model']:<20} {row['accuracy']:<10.4f} "
                f"{row['precision']:<10.4f} {row['recall']:<10.4f} "
                f"{row['f1_score']:<10.4f} {row['roc_auc']:<10.4f}"
            )
        
        leaderboard.append("")
        leaderboard.append("=" * 80)
        
        return "\n".join(leaderboard)
    
    def get_evaluation_summary(self) -> pd.DataFrame:
        """Get summary of all evaluations.
        
        Returns:
            DataFrame with evaluation summary
        """
        if not self.evaluation_results:
            return pd.DataFrame()
        
        summary_data = []
        for result in self.evaluation_results:
            summary_data.append({
                "evaluation_type": result["evaluation_type"],
                "accuracy": result["metrics"].get("accuracy", 0),
                "precision": result["metrics"].get("precision", 0),
                "recall": result["metrics"].get("recall", 0),
                "f1_score": result["metrics"].get("f1_score", 0),
                "roc_auc": result["metrics"].get("roc_auc", 0),
            })
        
        return pd.DataFrame(summary_data)
