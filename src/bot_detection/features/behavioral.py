"""Behavioral feature extraction for bot detection."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BehavioralFeatures:
    """Extract behavioral features from user session data.
    
    Analyzes user interaction patterns to identify bot-like behavior.
    """
    
    def __init__(self):
        """Initialize behavioral feature extractor."""
        self.feature_names = [
            "clicks_per_second",
            "mouse_movement_entropy",
            "scroll_velocity_variance",
            "typing_rhythm_consistency",
            "click_accuracy",
            "session_efficiency",
            "navigation_pattern_score",
            "interaction_diversity",
            "response_time_consistency",
            "behavioral_anomaly_score",
        ]
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract behavioral features from session data.
        
        Args:
            df: DataFrame containing session data
            
        Returns:
            DataFrame with extracted behavioral features
        """
        logger.info("Extracting behavioral features")
        
        features = pd.DataFrame(index=df.index)
        
        # Basic behavioral features
        features["clicks_per_second"] = self._calculate_clicks_per_second(df)
        features["mouse_movement_entropy"] = self._calculate_mouse_entropy(df)
        features["scroll_velocity_variance"] = self._calculate_scroll_variance(df)
        features["typing_rhythm_consistency"] = self._calculate_typing_consistency(df)
        features["click_accuracy"] = df.get("click_accuracy", 0.5)
        features["session_efficiency"] = self._calculate_session_efficiency(df)
        features["navigation_pattern_score"] = self._calculate_navigation_score(df)
        features["interaction_diversity"] = self._calculate_interaction_diversity(df)
        features["response_time_consistency"] = self._calculate_response_consistency(df)
        features["behavioral_anomaly_score"] = self._calculate_anomaly_score(df)
        
        logger.info(f"Extracted {len(features.columns)} behavioral features")
        return features
    
    def _calculate_clicks_per_second(self, df: pd.DataFrame) -> pd.Series:
        """Calculate clicks per second rate.
        
        Args:
            df: Session data
            
        Returns:
            Clicks per second for each session
        """
        if "clicks_per_second" in df.columns:
            return df["clicks_per_second"]
        
        # Calculate from total clicks and duration
        total_clicks = df.get("total_clicks", 0)
        duration = df.get("duration", 1)
        return total_clicks / duration
    
    def _calculate_mouse_entropy(self, df: pd.DataFrame) -> pd.Series:
        """Calculate mouse movement entropy.
        
        Args:
            df: Session data
            
        Returns:
            Mouse movement entropy for each session
        """
        if "mouse_trajectory" not in df.columns:
            # Use mouse_movements as proxy
            movements = df.get("mouse_movements", 0)
            # Higher movements = higher entropy (more random)
            return np.log1p(movements) / 10.0
        
        entropy_scores = []
        for trajectory in df["mouse_trajectory"]:
            if isinstance(trajectory, list) and len(trajectory) > 1:
                # Calculate entropy from trajectory points
                x_coords = [point[0] for point in trajectory]
                y_coords = [point[1] for point in trajectory]
                
                # Calculate direction changes
                directions = []
                for i in range(1, len(trajectory)):
                    dx = x_coords[i] - x_coords[i-1]
                    dy = y_coords[i] - y_coords[i-1]
                    direction = np.arctan2(dy, dx)
                    directions.append(direction)
                
                # Calculate entropy of directions
                if len(directions) > 1:
                    hist, _ = np.histogram(directions, bins=8)
                    hist = hist / hist.sum()
                    entropy = -np.sum(hist * np.log(hist + 1e-10))
                    entropy_scores.append(entropy)
                else:
                    entropy_scores.append(0.0)
            else:
                entropy_scores.append(0.0)
        
        return pd.Series(entropy_scores, index=df.index)
    
    def _calculate_scroll_variance(self, df: pd.DataFrame) -> pd.Series:
        """Calculate scroll velocity variance.
        
        Args:
            df: Session data
            
        Returns:
            Scroll velocity variance for each session
        """
        if "scroll_pattern" not in df.columns:
            # Use scroll_events as proxy
            events = df.get("scroll_events", 0)
            return np.log1p(events) / 5.0
        
        variance_scores = []
        for pattern in df["scroll_pattern"]:
            if isinstance(pattern, list) and len(pattern) > 1:
                # Calculate velocity from scroll positions
                velocities = np.diff(pattern)
                variance = np.var(velocities) if len(velocities) > 0 else 0.0
                variance_scores.append(variance)
            else:
                variance_scores.append(0.0)
        
        return pd.Series(variance_scores, index=df.index)
    
    def _calculate_typing_consistency(self, df: pd.DataFrame) -> pd.Series:
        """Calculate typing rhythm consistency.
        
        Args:
            df: Session data
            
        Returns:
            Typing consistency score for each session
        """
        if "keystroke_intervals" not in df.columns:
            # Use typing_speed as proxy
            speed = df.get("typing_speed", 50)
            # More consistent typing = lower variance in speed
            return 1.0 / (1.0 + speed / 100.0)
        
        consistency_scores = []
        for intervals in df["keystroke_intervals"]:
            if isinstance(intervals, list) and len(intervals) > 1:
                # Calculate coefficient of variation
                mean_interval = np.mean(intervals)
                std_interval = np.std(intervals)
                cv = std_interval / (mean_interval + 1e-10)
                consistency = 1.0 / (1.0 + cv)
                consistency_scores.append(consistency)
            else:
                consistency_scores.append(0.5)
        
        return pd.Series(consistency_scores, index=df.index)
    
    def _calculate_session_efficiency(self, df: pd.DataFrame) -> pd.Series:
        """Calculate session efficiency score.
        
        Args:
            df: Session data
            
        Returns:
            Session efficiency for each session
        """
        # Efficiency = actions per unit time
        total_actions = (
            df.get("total_clicks", 0) +
            df.get("mouse_movements", 0) +
            df.get("scroll_events", 0)
        )
        duration = df.get("duration", 1)
        efficiency = total_actions / duration
        return efficiency
    
    def _calculate_navigation_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate navigation pattern score.
        
        Args:
            df: Session data
            
        Returns:
            Navigation pattern score for each session
        """
        # Bots typically have shallow navigation
        depth = df.get("navigation_depth", 1)
        pages = df.get("pages_visited", 1)
        
        # Normalize and combine
        depth_score = depth / 10.0  # Max depth of 10
        page_score = pages / 20.0   # Max pages of 20
        
        return (depth_score + page_score) / 2.0
    
    def _calculate_interaction_diversity(self, df: pd.DataFrame) -> pd.Series:
        """Calculate interaction diversity score.
        
        Args:
            df: Session data
            
        Returns:
            Interaction diversity for each session
        """
        # Count different types of interactions
        has_clicks = (df.get("total_clicks", 0) > 0).astype(int)
        has_mouse = (df.get("mouse_movements", 0) > 0).astype(int)
        has_scroll = (df.get("scroll_events", 0) > 0).astype(int)
        has_typing = (df.get("typing_speed", 0) > 0).astype(int)
        
        diversity = has_clicks + has_mouse + has_scroll + has_typing
        return diversity / 4.0  # Normalize to 0-1
    
    def _calculate_response_consistency(self, df: pd.DataFrame) -> pd.Series:
        """Calculate response time consistency.
        
        Args:
            df: Session data
            
        Returns:
            Response consistency score for each session
        """
        # Use page dwell time as proxy for response consistency
        dwell_time = df.get("page_dwell_time", 30)
        
        # More consistent = lower variance in dwell times
        # Assume some variance based on session characteristics
        base_variance = 10.0
        consistency = 1.0 / (1.0 + base_variance / dwell_time)
        return consistency
    
    def _calculate_anomaly_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate overall behavioral anomaly score.
        
        Args:
            df: Session data
            
        Returns:
            Anomaly score for each session
        """
        # Combine multiple behavioral indicators
        clicks_per_sec = self._calculate_clicks_per_second(df)
        duration = df.get("duration", 1)
        mouse_movements = df.get("mouse_movements", 0)
        
        # Anomaly indicators
        high_click_rate = (clicks_per_sec > 5.0).astype(int)
        short_duration = (duration < 30).astype(int)
        low_mouse_movement = (mouse_movements < 10).astype(int)
        
        # Combine anomaly indicators
        anomaly_score = (high_click_rate + short_duration + low_mouse_movement) / 3.0
        return anomaly_score
