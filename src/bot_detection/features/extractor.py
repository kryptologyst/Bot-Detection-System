"""Main feature extractor for bot detection system."""

import logging
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .behavioral import BehavioralFeatures
from .network import NetworkFeatures

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Main feature extractor for bot detection.
    
    Combines behavioral and network features to create comprehensive
    feature vectors for bot detection models.
    """
    
    def __init__(self, include_network_features: bool = True):
        """Initialize the feature extractor.
        
        Args:
            include_network_features: Whether to include network-based features
        """
        self.include_network_features = include_network_features
        self.behavioral_extractor = BehavioralFeatures()
        self.network_extractor = NetworkFeatures() if include_network_features else None
        
        # Feature names for reference
        self.feature_names = self._get_feature_names()
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all features from session data.
        
        Args:
            df: DataFrame containing session data
            
        Returns:
            DataFrame with extracted features
        """
        logger.info("Starting feature extraction")
        
        # Extract behavioral features
        behavioral_features = self.behavioral_extractor.extract_features(df)
        
        # Extract network features if enabled
        if self.include_network_features and self.network_extractor:
            network_features = self.network_extractor.extract_features(df)
            # Combine features
            all_features = pd.concat([behavioral_features, network_features], axis=1)
        else:
            all_features = behavioral_features
        
        # Add session metadata
        metadata_features = self._extract_metadata_features(df)
        all_features = pd.concat([all_features, metadata_features], axis=1)
        
        # Handle missing values
        all_features = self._handle_missing_values(all_features)
        
        # Normalize features
        all_features = self._normalize_features(all_features)
        
        logger.info(f"Extracted {len(all_features.columns)} features for {len(all_features)} sessions")
        return all_features
    
    def _extract_metadata_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract metadata features from session data.
        
        Args:
            df: Session data
            
        Returns:
            DataFrame with metadata features
        """
        metadata = pd.DataFrame(index=df.index)
        
        # Session duration features
        duration = df.get("duration", 0)
        metadata["duration_log"] = np.log1p(duration)
        metadata["duration_normalized"] = duration / duration.max() if duration.max() > 0 else 0
        
        # Time-based features
        if "timestamp" in df.columns:
            timestamps = pd.to_datetime(df["timestamp"])
            metadata["hour_of_day"] = timestamps.dt.hour
            metadata["day_of_week"] = timestamps.dt.dayofweek
            metadata["is_weekend"] = (timestamps.dt.dayofweek >= 5).astype(int)
        
        # Session ID features (for entity-aware splits)
        if "session_id" in df.columns:
            metadata["session_id_hash"] = df["session_id"].astype(str).str.len()
        
        return metadata
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in feature data.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with missing values handled
        """
        # Fill missing values with median for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df[col].isnull().any():
                median_value = df[col].median()
                df[col] = df[col].fillna(median_value)
                logger.warning(f"Filled missing values in {col} with median: {median_value}")
        
        # Fill missing values with mode for categorical columns
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df[col].isnull().any():
                mode_value = df[col].mode().iloc[0] if not df[col].mode().empty else "unknown"
                df[col] = df[col].fillna(mode_value)
                logger.warning(f"Filled missing values in {col} with mode: {mode_value}")
        
        return df
    
    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize features to standard scale.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            Normalized DataFrame
        """
        # Only normalize numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            # Skip columns that are already normalized (0-1 range)
            if df[col].min() >= 0 and df[col].max() <= 1:
                continue
            
            # Use robust scaling (median and IQR)
            median = df[col].median()
            q75, q25 = df[col].quantile([0.75, 0.25])
            iqr = q75 - q25
            
            if iqr > 0:
                df[col] = (df[col] - median) / iqr
            else:
                # If IQR is 0, use standard scaling
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - df[col].mean()) / std
        
        return df
    
    def _get_feature_names(self) -> List[str]:
        """Get list of all feature names.
        
        Returns:
            List of feature names
        """
        feature_names = []
        
        # Behavioral features
        feature_names.extend(self.behavioral_extractor.feature_names)
        
        # Network features
        if self.include_network_features and self.network_extractor:
            feature_names.extend(self.network_extractor.feature_names)
        
        # Metadata features
        feature_names.extend([
            "duration_log",
            "duration_normalized",
            "hour_of_day",
            "day_of_week",
            "is_weekend",
            "session_id_hash",
        ])
        
        return feature_names
    
    def get_feature_importance(self, model, feature_names: Optional[List[str]] = None) -> Dict[str, float]:
        """Get feature importance from trained model.
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: List of feature names (uses default if None)
            
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if feature_names is None:
            feature_names = self.feature_names
        
        if hasattr(model, 'feature_importances_'):
            importance_scores = model.feature_importances_
        elif hasattr(model, 'coef_'):
            # For linear models, use absolute coefficients
            importance_scores = np.abs(model.coef_[0])
        else:
            logger.warning("Model does not have feature_importances_ or coef_ attribute")
            return {}
        
        # Create importance dictionary
        importance_dict = dict(zip(feature_names, importance_scores))
        
        # Sort by importance
        sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        return sorted_importance
    
    def explain_prediction(self, model, features: pd.DataFrame, session_idx: int) -> Dict[str, float]:
        """Explain prediction for a specific session.
        
        Args:
            model: Trained model
            features: Feature DataFrame
            session_idx: Index of session to explain
            
        Returns:
            Dictionary with feature contributions
        """
        if session_idx >= len(features):
            raise ValueError(f"Session index {session_idx} out of range")
        
        session_features = features.iloc[session_idx:session_idx+1]
        
        # Get prediction
        prediction = model.predict(session_features)[0]
        prediction_proba = model.predict_proba(session_features)[0]
        
        # Get feature importance
        feature_importance = self.get_feature_importance(model)
        
        # Calculate feature contributions (simplified)
        feature_contributions = {}
        for feature_name, importance in feature_importance.items():
            if feature_name in session_features.columns:
                feature_value = session_features[feature_name].iloc[0]
                contribution = importance * feature_value
                feature_contributions[feature_name] = contribution
        
        return {
            "prediction": prediction,
            "prediction_proba": prediction_proba,
            "feature_contributions": feature_contributions,
        }
