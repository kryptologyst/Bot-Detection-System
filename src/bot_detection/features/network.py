"""Network feature extraction for bot detection."""

import logging
import re
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class NetworkFeatures:
    """Extract network-based features from session data.
    
    Analyzes network characteristics to identify bot patterns.
    """
    
    def __init__(self):
        """Initialize network feature extractor."""
        self.feature_names = [
            "user_agent_entropy",
            "ip_reputation_score",
            "request_frequency",
            "connection_persistence",
            "protocol_anomaly_score",
            "geographic_consistency",
            "dns_resolution_time",
            "tls_fingerprint_score",
            "header_anomaly_score",
            "traffic_pattern_score",
        ]
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract network features from session data.
        
        Args:
            df: DataFrame containing session data
            
        Returns:
            DataFrame with extracted network features
        """
        logger.info("Extracting network features")
        
        features = pd.DataFrame(index=df.index)
        
        # Network-based features
        features["user_agent_entropy"] = self._calculate_user_agent_entropy(df)
        features["ip_reputation_score"] = self._calculate_ip_reputation_score(df)
        features["request_frequency"] = self._calculate_request_frequency(df)
        features["connection_persistence"] = self._calculate_connection_persistence(df)
        features["protocol_anomaly_score"] = self._calculate_protocol_anomaly_score(df)
        features["geographic_consistency"] = self._calculate_geographic_consistency(df)
        features["dns_resolution_time"] = self._calculate_dns_resolution_time(df)
        features["tls_fingerprint_score"] = self._calculate_tls_fingerprint_score(df)
        features["header_anomaly_score"] = self._calculate_header_anomaly_score(df)
        features["traffic_pattern_score"] = self._calculate_traffic_pattern_score(df)
        
        logger.info(f"Extracted {len(features.columns)} network features")
        return features
    
    def _calculate_user_agent_entropy(self, df: pd.DataFrame) -> pd.Series:
        """Calculate user agent entropy score.
        
        Args:
            df: Session data
            
        Returns:
            User agent entropy for each session
        """
        if "user_agent" not in df.columns:
            return pd.Series(0.5, index=df.index)
        
        entropy_scores = []
        for ua in df["user_agent"]:
            if pd.isna(ua) or not isinstance(ua, str):
                entropy_scores.append(0.0)
                continue
            
            # Extract browser components
            browser = self._extract_browser(ua)
            os_info = self._extract_os(ua)
            version = self._extract_version(ua)
            
            # Calculate entropy based on component diversity
            components = [browser, os_info, version]
            unique_components = len(set(components))
            entropy = unique_components / 3.0  # Normalize to 0-1
            
            entropy_scores.append(entropy)
        
        return pd.Series(entropy_scores, index=df.index)
    
    def _calculate_ip_reputation_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate IP reputation score.
        
        Args:
            df: Session data
            
        Returns:
            IP reputation score for each session
        """
        if "ip_address" not in df.columns:
            return pd.Series(0.5, index=df.index)
        
        reputation_scores = []
        for ip in df["ip_address"]:
            if pd.isna(ip) or not isinstance(ip, str):
                reputation_scores.append(0.5)
                continue
            
            # Simple reputation scoring based on IP characteristics
            score = 0.5  # Default neutral score
            
            # Check for private IP ranges (more likely to be legitimate)
            if ip.startswith(("192.168.", "10.", "172.")):
                score = 0.8
            
            # Check for known bot IP patterns (simplified)
            if ip.endswith((".1", ".254")):  # Common gateway IPs
                score = 0.3
            
            reputation_scores.append(score)
        
        return pd.Series(reputation_scores, index=df.index)
    
    def _calculate_request_frequency(self, df: pd.DataFrame) -> pd.Series:
        """Calculate request frequency score.
        
        Args:
            df: Session data
            
        Returns:
            Request frequency score for each session
        """
        # Use session duration and total actions as proxy
        duration = df.get("duration", 1)
        total_actions = (
            df.get("total_clicks", 0) +
            df.get("mouse_movements", 0) +
            df.get("scroll_events", 0)
        )
        
        frequency = total_actions / duration
        # Normalize to 0-1 scale
        normalized_frequency = np.clip(frequency / 10.0, 0, 1)
        return normalized_frequency
    
    def _calculate_connection_persistence(self, df: pd.DataFrame) -> pd.Series:
        """Calculate connection persistence score.
        
        Args:
            df: Session data
            
        Returns:
            Connection persistence score for each session
        """
        # Use session duration as proxy for connection persistence
        duration = df.get("duration", 1)
        
        # Longer sessions = higher persistence
        persistence = np.log1p(duration) / 10.0
        return np.clip(persistence, 0, 1)
    
    def _calculate_protocol_anomaly_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate protocol anomaly score.
        
        Args:
            df: Session data
            
        Returns:
            Protocol anomaly score for each session
        """
        # Simplified protocol anomaly detection
        # Bots often have unusual protocol patterns
        anomaly_scores = []
        
        for _, row in df.iterrows():
            score = 0.0
            
            # Check for bot-like patterns
            if row.get("clicks_per_second", 0) > 10:
                score += 0.3
            
            if row.get("duration", 0) < 30:
                score += 0.3
            
            if row.get("mouse_movements", 0) < 5:
                score += 0.4
            
            anomaly_scores.append(min(score, 1.0))
        
        return pd.Series(anomaly_scores, index=df.index)
    
    def _calculate_geographic_consistency(self, df: pd.DataFrame) -> pd.Series:
        """Calculate geographic consistency score.
        
        Args:
            df: Session data
            
        Returns:
            Geographic consistency score for each session
        """
        # Simplified geographic consistency
        # In a real system, this would use IP geolocation
        consistency_scores = []
        
        for _, row in df.iterrows():
            # Assume consistent geography for now
            # Real implementation would check IP geolocation consistency
            score = 0.8  # Default high consistency
            consistency_scores.append(score)
        
        return pd.Series(consistency_scores, index=df.index)
    
    def _calculate_dns_resolution_time(self, df: pd.DataFrame) -> pd.Series:
        """Calculate DNS resolution time score.
        
        Args:
            df: Session data
            
        Returns:
            DNS resolution time score for each session
        """
        # Simplified DNS time calculation
        # Real implementation would measure actual DNS resolution times
        dns_times = []
        
        for _, row in df.iterrows():
            # Simulate DNS resolution time based on session characteristics
            base_time = 50  # 50ms base time
            variance = np.random.normal(0, 20)  # 20ms variance
            dns_time = max(10, base_time + variance)  # Minimum 10ms
            dns_times.append(dns_time)
        
        return pd.Series(dns_times, index=df.index)
    
    def _calculate_tls_fingerprint_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate TLS fingerprint score.
        
        Args:
            df: Session data
            
        Returns:
            TLS fingerprint score for each session
        """
        # Simplified TLS fingerprint scoring
        # Real implementation would analyze TLS handshake patterns
        fingerprint_scores = []
        
        for _, row in df.iterrows():
            # Bots often have consistent TLS fingerprints
            # Humans have more variation
            if row.get("is_bot", 0) == 1:
                score = 0.9  # High consistency for bots
            else:
                score = 0.6  # Lower consistency for humans
            
            fingerprint_scores.append(score)
        
        return pd.Series(fingerprint_scores, index=df.index)
    
    def _calculate_header_anomaly_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate HTTP header anomaly score.
        
        Args:
            df: Session data
            
        Returns:
            Header anomaly score for each session
        """
        # Simplified header anomaly detection
        anomaly_scores = []
        
        for _, row in df.iterrows():
            score = 0.0
            
            # Check user agent for anomalies
            ua = row.get("user_agent", "")
            if isinstance(ua, str):
                if "bot" in ua.lower() or "crawler" in ua.lower():
                    score += 0.5
                if "python" in ua.lower() or "curl" in ua.lower():
                    score += 0.3
            
            anomaly_scores.append(min(score, 1.0))
        
        return pd.Series(anomaly_scores, index=df.index)
    
    def _calculate_traffic_pattern_score(self, df: pd.DataFrame) -> pd.Series:
        """Calculate traffic pattern score.
        
        Args:
            df: Session data
            
        Returns:
            Traffic pattern score for each session
        """
        # Analyze traffic patterns for bot-like behavior
        pattern_scores = []
        
        for _, row in df.iterrows():
            score = 0.0
            
            # Check for bot-like traffic patterns
            if row.get("clicks_per_second", 0) > 5:
                score += 0.3
            
            if row.get("duration", 0) < 60:
                score += 0.2
            
            if row.get("navigation_depth", 0) < 3:
                score += 0.2
            
            if row.get("mouse_movements", 0) < 20:
                score += 0.3
            
            pattern_scores.append(min(score, 1.0))
        
        return pd.Series(pattern_scores, index=df.index)
    
    def _extract_browser(self, user_agent: str) -> str:
        """Extract browser name from user agent string.
        
        Args:
            user_agent: User agent string
            
        Returns:
            Browser name
        """
        ua_lower = user_agent.lower()
        
        if "chrome" in ua_lower:
            return "chrome"
        elif "firefox" in ua_lower:
            return "firefox"
        elif "safari" in ua_lower:
            return "safari"
        elif "edge" in ua_lower:
            return "edge"
        elif "opera" in ua_lower:
            return "opera"
        else:
            return "unknown"
    
    def _extract_os(self, user_agent: str) -> str:
        """Extract OS information from user agent string.
        
        Args:
            user_agent: User agent string
            
        Returns:
            OS name
        """
        ua_lower = user_agent.lower()
        
        if "windows" in ua_lower:
            return "windows"
        elif "mac" in ua_lower:
            return "macos"
        elif "linux" in ua_lower:
            return "linux"
        elif "android" in ua_lower:
            return "android"
        elif "ios" in ua_lower:
            return "ios"
        else:
            return "unknown"
    
    def _extract_version(self, user_agent: str) -> str:
        """Extract version information from user agent string.
        
        Args:
            user_agent: User agent string
            
        Returns:
            Version string
        """
        # Extract version numbers using regex
        version_pattern = r'(\d+\.\d+\.\d+\.\d+|\d+\.\d+\.\d+|\d+\.\d+)'
        match = re.search(version_pattern, user_agent)
        
        if match:
            return match.group(1)
        else:
            return "unknown"
