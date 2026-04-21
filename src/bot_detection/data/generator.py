"""Synthetic session data generator for bot detection research."""

import logging
import random
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class SessionDataGenerator:
    """Generate synthetic session data for bot detection research.
    
    Creates realistic user sessions with behavioral patterns that distinguish
    between human users and automated bots.
    """
    
    def __init__(self, seed: int = 42):
        """Initialize the data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
        # Human behavioral parameters
        self.human_params = {
            "clicks_per_second": (0.1, 2.0),
            "session_duration": (60, 1800),  # 1-30 minutes
            "mouse_movements": (50, 500),
            "scroll_events": (10, 100),
            "typing_speed": (20, 80),  # WPM
            "page_dwell_time": (5, 120),  # seconds
            "navigation_depth": (2, 8),
            "click_accuracy": (0.7, 0.95),
            "session_gap": (300, 86400),  # 5 min to 24 hours
        }
        
        # Bot behavioral parameters
        self.bot_params = {
            "clicks_per_second": (5.0, 20.0),
            "session_duration": (5, 300),  # 5 seconds to 5 minutes
            "mouse_movements": (0, 20),
            "scroll_events": (0, 10),
            "typing_speed": (100, 500),  # WPM (unrealistic)
            "page_dwell_time": (1, 10),  # seconds
            "navigation_depth": (1, 3),
            "click_accuracy": (0.95, 1.0),
            "session_gap": (1, 3600),  # 1 second to 1 hour
        }
        
        # User agent strings
        self.human_user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/14.1.1 Safari/605.1.15",
        ]
        
        self.bot_user_agents = [
            "python-requests/2.25.1",
            "curl/7.68.0",
            "Go-http-client/1.1",
            "Java/1.8.0_291",
            "PostmanRuntime/7.28.0",
            "BotDetector/1.0",
        ]
        
        # IP address ranges (simplified)
        self.ip_ranges = [
            "192.168.1.0/24",
            "10.0.0.0/8", 
            "172.16.0.0/12",
            "203.0.113.0/24",  # Example public range
        ]
    
    def generate_human_session(self, session_id: int) -> Dict[str, any]:
        """Generate a realistic human user session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            Dictionary containing session data
        """
        # Generate session start time
        start_time = datetime.now() - timedelta(
            seconds=random.randint(0, 86400)  # Within last 24 hours
        )
        
        # Generate session duration
        duration = random.uniform(*self.human_params["session_duration"])
        end_time = start_time + timedelta(seconds=duration)
        
        # Generate behavioral features
        clicks_per_second = random.uniform(*self.human_params["clicks_per_second"])
        total_clicks = int(clicks_per_second * duration)
        
        mouse_movements = random.randint(*self.human_params["mouse_movements"])
        scroll_events = random.randint(*self.human_params["scroll_events"])
        typing_speed = random.uniform(*self.human_params["typing_speed"])
        page_dwell_time = random.uniform(*self.human_params["page_dwell_time"])
        navigation_depth = random.randint(*self.human_params["navigation_depth"])
        click_accuracy = random.uniform(*self.human_params["click_accuracy"])
        
        # Generate network features
        user_agent = random.choice(self.human_user_agents)
        ip_address = self._generate_ip_address()
        
        # Generate additional behavioral features
        keystroke_intervals = self._generate_keystroke_intervals("human")
        mouse_trajectory = self._generate_mouse_trajectory("human")
        scroll_pattern = self._generate_scroll_pattern("human")
        
        return {
            "session_id": session_id,
            "timestamp": start_time,
            "end_time": end_time,
            "duration": duration,
            "clicks_per_second": clicks_per_second,
            "total_clicks": total_clicks,
            "mouse_movements": mouse_movements,
            "scroll_events": scroll_events,
            "typing_speed": typing_speed,
            "page_dwell_time": page_dwell_time,
            "navigation_depth": navigation_depth,
            "click_accuracy": click_accuracy,
            "user_agent": user_agent,
            "ip_address": ip_address,
            "keystroke_intervals": keystroke_intervals,
            "mouse_trajectory": mouse_trajectory,
            "scroll_pattern": scroll_pattern,
            "is_bot": 0,
        }
    
    def generate_bot_session(self, session_id: int) -> Dict[str, any]:
        """Generate a bot session with automated behavior patterns.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            Dictionary containing session data
        """
        # Generate session start time
        start_time = datetime.now() - timedelta(
            seconds=random.randint(0, 86400)  # Within last 24 hours
        )
        
        # Generate session duration (typically shorter for bots)
        duration = random.uniform(*self.bot_params["session_duration"])
        end_time = start_time + timedelta(seconds=duration)
        
        # Generate behavioral features
        clicks_per_second = random.uniform(*self.bot_params["clicks_per_second"])
        total_clicks = int(clicks_per_second * duration)
        
        mouse_movements = random.randint(*self.bot_params["mouse_movements"])
        scroll_events = random.randint(*self.bot_params["scroll_events"])
        typing_speed = random.uniform(*self.bot_params["typing_speed"])
        page_dwell_time = random.uniform(*self.bot_params["page_dwell_time"])
        navigation_depth = random.randint(*self.bot_params["navigation_depth"])
        click_accuracy = random.uniform(*self.bot_params["click_accuracy"])
        
        # Generate network features
        user_agent = random.choice(self.bot_user_agents)
        ip_address = self._generate_ip_address()
        
        # Generate additional behavioral features
        keystroke_intervals = self._generate_keystroke_intervals("bot")
        mouse_trajectory = self._generate_mouse_trajectory("bot")
        scroll_pattern = self._generate_scroll_pattern("bot")
        
        return {
            "session_id": session_id,
            "timestamp": start_time,
            "end_time": end_time,
            "duration": duration,
            "clicks_per_second": clicks_per_second,
            "total_clicks": total_clicks,
            "mouse_movements": mouse_movements,
            "scroll_events": scroll_events,
            "typing_speed": typing_speed,
            "page_dwell_time": page_dwell_time,
            "navigation_depth": navigation_depth,
            "click_accuracy": click_accuracy,
            "user_agent": user_agent,
            "ip_address": ip_address,
            "keystroke_intervals": keystroke_intervals,
            "mouse_trajectory": mouse_trajectory,
            "scroll_pattern": scroll_pattern,
            "is_bot": 1,
        }
    
    def generate_dataset(
        self,
        n_sessions: int = 1000,
        bot_ratio: float = 0.3
    ) -> pd.DataFrame:
        """Generate a complete dataset with mixed human and bot sessions.
        
        Args:
            n_sessions: Total number of sessions to generate
            bot_ratio: Ratio of bot sessions (0.0 to 1.0)
            
        Returns:
            DataFrame containing session data
        """
        logger.info(f"Generating dataset with {n_sessions} sessions (bot ratio: {bot_ratio})")
        
        n_bot_sessions = int(n_sessions * bot_ratio)
        n_human_sessions = n_sessions - n_bot_sessions
        
        sessions = []
        
        # Generate human sessions
        for i in range(n_human_sessions):
            session = self.generate_human_session(i)
            sessions.append(session)
        
        # Generate bot sessions
        for i in range(n_human_sessions, n_sessions):
            session = self.generate_bot_session(i)
            sessions.append(session)
        
        # Shuffle sessions
        random.shuffle(sessions)
        
        # Convert to DataFrame
        df = pd.DataFrame(sessions)
        
        logger.info(f"Generated {len(df)} sessions: {n_human_sessions} human, {n_bot_sessions} bot")
        
        return df
    
    def _generate_ip_address(self) -> str:
        """Generate a random IP address from predefined ranges.
        
        Returns:
            Random IP address string
        """
        # Simplified IP generation
        return f"192.168.{random.randint(1, 254)}.{random.randint(1, 254)}"
    
    def _generate_keystroke_intervals(self, user_type: str) -> List[float]:
        """Generate keystroke timing intervals.
        
        Args:
            user_type: "human" or "bot"
            
        Returns:
            List of keystroke intervals in milliseconds
        """
        if user_type == "human":
            # Human typing has natural variation
            intervals = np.random.normal(200, 50, 20)  # 200ms ± 50ms
        else:
            # Bot typing is more consistent
            intervals = np.random.normal(100, 10, 20)  # 100ms ± 10ms
        
        return [max(50, interval) for interval in intervals]  # Minimum 50ms
    
    def _generate_mouse_trajectory(self, user_type: str) -> List[Tuple[float, float]]:
        """Generate mouse movement trajectory.
        
        Args:
            user_type: "human" or "bot"
            
        Returns:
            List of (x, y) coordinates
        """
        if user_type == "human":
            # Human mouse movements are curved and natural
            n_points = random.randint(10, 50)
            x = np.linspace(0, 1000, n_points)
            y = x + np.random.normal(0, 50, n_points)  # Add natural variation
        else:
            # Bot mouse movements are straight and direct
            n_points = random.randint(2, 10)
            x = np.linspace(0, 1000, n_points)
            y = x + np.random.normal(0, 5, n_points)  # Minimal variation
        
        return list(zip(x, y))
    
    def _generate_scroll_pattern(self, user_type: str) -> List[float]:
        """Generate scroll behavior pattern.
        
        Args:
            user_type: "human" or "bot"
            
        Returns:
            List of scroll positions
        """
        if user_type == "human":
            # Human scrolling is gradual and varied
            positions = np.cumsum(np.random.normal(50, 20, 20))
        else:
            # Bot scrolling is rapid and consistent
            positions = np.cumsum(np.random.normal(200, 10, 10))
        
        return [max(0, pos) for pos in positions]
