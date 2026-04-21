"""Metrics calculation for bot detection evaluation."""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, precision_recall_curve,
    roc_curve, confusion_matrix, classification_report
)

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate comprehensive metrics for bot detection evaluation.
    
    Provides both standard ML metrics and security-specific metrics
    relevant for bot detection systems.
    """
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.metrics_history = []
    
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        session_ids: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate all relevant metrics for bot detection.
        
        Args:
            y_true: True labels (0=human, 1=bot)
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            session_ids: Session IDs for entity-aware metrics (optional)
            
        Returns:
            Dictionary with all calculated metrics
        """
        metrics = {}
        
        # Standard classification metrics
        metrics.update(self._calculate_classification_metrics(y_true, y_pred))
        
        # Probability-based metrics
        if y_proba is not None:
            metrics.update(self._calculate_probability_metrics(y_true, y_proba))
        
        # Security-specific metrics
        metrics.update(self._calculate_security_metrics(y_true, y_pred, y_proba))
        
        # Entity-aware metrics
        if session_ids is not None:
            metrics.update(self._calculate_entity_metrics(y_true, y_pred, session_ids))
        
        # Store metrics history
        self.metrics_history.append(metrics)
        
        return metrics
    
    def _calculate_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate standard classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with classification metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
        metrics["f1_score"] = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix components
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["true_negatives"] = int(tn)
            metrics["false_positives"] = int(fp)
            metrics["false_negatives"] = int(fn)
            metrics["true_positives"] = int(tp)
            
            # Derived metrics
            metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics["false_positive_rate"] = fp / (fp + tn) if (fp + tn) > 0 else 0
            metrics["false_negative_rate"] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        return metrics
    
    def _calculate_probability_metrics(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Dict[str, float]:
        """Calculate probability-based metrics.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            
        Returns:
            Dictionary with probability metrics
        """
        metrics = {}
        
        # ROC AUC
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
        except ValueError:
            metrics["roc_auc"] = 0.0
        
        # Average Precision (PR AUC)
        try:
            metrics["average_precision"] = average_precision_score(y_true, y_proba[:, 1])
        except ValueError:
            metrics["average_precision"] = 0.0
        
        # Precision-Recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba[:, 1])
        
        # Find optimal threshold (maximize F1)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        metrics["optimal_threshold"] = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
        metrics["optimal_f1"] = f1_scores[optimal_idx]
        
        return metrics
    
    def _calculate_security_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate security-specific metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            
        Returns:
            Dictionary with security metrics
        """
        metrics = {}
        
        # Precision@K metrics (important for security)
        if y_proba is not None:
            # Sort by bot probability
            sorted_indices = np.argsort(y_proba[:, 1])[::-1]
            sorted_y_true = y_true[sorted_indices]
            
            # Precision@K for different K values
            for k in [10, 50, 100, 500]:
                if k <= len(sorted_y_true):
                    precision_at_k = sorted_y_true[:k].mean()
                    metrics[f"precision_at_{k}"] = precision_at_k
        
        # False positive rate at different thresholds
        if y_proba is not None:
            for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
                y_pred_thresh = (y_proba[:, 1] >= threshold).astype(int)
                fp_rate = self._calculate_false_positive_rate(y_true, y_pred_thresh)
                metrics[f"fpr_at_threshold_{threshold}"] = fp_rate
        
        # Alert volume metrics
        total_alerts = y_pred.sum()
        metrics["total_alerts"] = int(total_alerts)
        metrics["alert_rate"] = total_alerts / len(y_pred)
        
        # Workload metrics (assuming each alert requires human review)
        metrics["estimated_review_time"] = total_alerts * 2  # 2 minutes per alert
        
        return metrics
    
    def _calculate_entity_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        session_ids: np.ndarray
    ) -> Dict[str, float]:
        """Calculate entity-aware metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            session_ids: Session IDs
            
        Returns:
            Dictionary with entity metrics
        """
        metrics = {}
        
        # Group by session ID
        df = pd.DataFrame({
            'session_id': session_ids,
            'y_true': y_true,
            'y_pred': y_pred
        })
        
        # Entity-level predictions (majority vote per entity)
        entity_predictions = df.groupby('session_id').agg({
            'y_true': 'mean',  # Average label per entity
            'y_pred': 'mean'   # Average prediction per entity
        })
        
        # Convert to binary (threshold at 0.5)
        entity_y_true = (entity_predictions['y_true'] >= 0.5).astype(int)
        entity_y_pred = (entity_predictions['y_pred'] >= 0.5).astype(int)
        
        # Entity-level metrics
        metrics["entity_accuracy"] = accuracy_score(entity_y_true, entity_y_pred)
        metrics["entity_precision"] = precision_score(entity_y_true, entity_y_pred, zero_division=0)
        metrics["entity_recall"] = recall_score(entity_y_true, entity_y_pred, zero_division=0)
        metrics["entity_f1"] = f1_score(entity_y_true, entity_y_pred, zero_division=0)
        
        # Entity consistency
        entity_consistency = df.groupby('session_id').apply(
            lambda x: (x['y_pred'] == x['y_pred'].mode().iloc[0]).mean()
        ).mean()
        metrics["entity_consistency"] = entity_consistency
        
        return metrics
    
    def _calculate_false_positive_rate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Calculate false positive rate.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            False positive rate
        """
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            return fp / (fp + tn) if (fp + tn) > 0 else 0
        return 0.0
    
    def calculate_precision_at_k(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        k: int
    ) -> float:
        """Calculate precision at K.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            k: Number of top predictions to consider
            
        Returns:
            Precision at K
        """
        if k > len(y_true):
            k = len(y_true)
        
        # Sort by probability (descending)
        sorted_indices = np.argsort(y_proba[:, 1])[::-1]
        top_k_indices = sorted_indices[:k]
        
        # Calculate precision
        precision_at_k = y_true[top_k_indices].mean()
        
        return precision_at_k
    
    def calculate_recall_at_precision(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        target_precision: float
    ) -> float:
        """Calculate recall at target precision.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            target_precision: Target precision level
            
        Returns:
            Recall at target precision
        """
        # Sort by probability (descending)
        sorted_indices = np.argsort(y_proba[:, 1])[::-1]
        sorted_y_true = y_true[sorted_indices]
        
        # Find threshold that achieves target precision
        cumulative_precision = np.cumsum(sorted_y_true) / np.arange(1, len(sorted_y_true) + 1)
        
        # Find first index where precision drops below target
        valid_indices = np.where(cumulative_precision >= target_precision)[0]
        
        if len(valid_indices) == 0:
            return 0.0
        
        # Calculate recall at this threshold
        threshold_idx = valid_indices[-1]
        recall = sorted_y_true[:threshold_idx + 1].sum() / y_true.sum()
        
        return recall
    
    def generate_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        session_ids: Optional[np.ndarray] = None
    ) -> str:
        """Generate comprehensive evaluation report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            session_ids: Session IDs (optional)
            
        Returns:
            Formatted evaluation report
        """
        # Calculate all metrics
        metrics = self.calculate_all_metrics(y_true, y_pred, y_proba, session_ids)
        
        # Generate report
        report = []
        report.append("=" * 60)
        report.append("BOT DETECTION EVALUATION REPORT")
        report.append("=" * 60)
        
        # Classification metrics
        report.append("\nCLASSIFICATION METRICS:")
        report.append("-" * 30)
        report.append(f"Accuracy:           {metrics['accuracy']:.4f}")
        report.append(f"Precision:          {metrics['precision']:.4f}")
        report.append(f"Recall:             {metrics['recall']:.4f}")
        report.append(f"F1 Score:           {metrics['f1_score']:.4f}")
        report.append(f"Specificity:        {metrics['specificity']:.4f}")
        
        # Probability metrics
        if y_proba is not None:
            report.append("\nPROBABILITY METRICS:")
            report.append("-" * 30)
            report.append(f"ROC AUC:            {metrics['roc_auc']:.4f}")
            report.append(f"Average Precision:  {metrics['average_precision']:.4f}")
            report.append(f"Optimal F1:         {metrics['optimal_f1']:.4f}")
            report.append(f"Optimal Threshold:  {metrics['optimal_threshold']:.4f}")
        
        # Security metrics
        report.append("\nSECURITY METRICS:")
        report.append("-" * 30)
        report.append(f"Total Alerts:       {metrics['total_alerts']}")
        report.append(f"Alert Rate:         {metrics['alert_rate']:.4f}")
        report.append(f"Estimated Review Time: {metrics['estimated_review_time']} minutes")
        
        # Precision@K metrics
        if y_proba is not None:
            report.append("\nPRECISION@K METRICS:")
            report.append("-" * 30)
            for k in [10, 50, 100, 500]:
                if f"precision_at_{k}" in metrics:
                    report.append(f"Precision@{k}:       {metrics[f'precision_at_{k}']:.4f}")
        
        # Entity metrics
        if session_ids is not None:
            report.append("\nENTITY-LEVEL METRICS:")
            report.append("-" * 30)
            report.append(f"Entity Accuracy:    {metrics['entity_accuracy']:.4f}")
            report.append(f"Entity Precision:   {metrics['entity_precision']:.4f}")
            report.append(f"Entity Recall:      {metrics['entity_recall']:.4f}")
            report.append(f"Entity F1:          {metrics['entity_f1']:.4f}")
            report.append(f"Entity Consistency: {metrics['entity_consistency']:.4f}")
        
        report.append("\n" + "=" * 60)
        
        return "\n".join(report)
    
    def get_metrics_summary(self) -> pd.DataFrame:
        """Get summary of all calculated metrics.
        
        Returns:
            DataFrame with metrics summary
        """
        if not self.metrics_history:
            return pd.DataFrame()
        
        return pd.DataFrame(self.metrics_history)
