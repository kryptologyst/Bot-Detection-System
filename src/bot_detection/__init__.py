"""Bot Detection System - Advanced behavioral analysis for bot identification.

This package provides comprehensive bot detection capabilities using behavioral
analysis, graph clustering, and machine learning techniques. Designed for
research and educational purposes with defensive focus.
"""

__version__ = "1.0.0"
__author__ = "Security Research Team"

from .models import BotDetector
from .features import FeatureExtractor, BehavioralFeatures, NetworkFeatures
from .data import DataLoader, SessionDataGenerator
from .eval import Evaluator, MetricsCalculator
from .utils import setup_logging, set_deterministic_seed

__all__ = [
    "BotDetector",
    "FeatureExtractor",
    "BehavioralFeatures",
    "NetworkFeatures",
    "DataLoader",
    "SessionDataGenerator",
    "Evaluator",
    "MetricsCalculator",
    "setup_logging",
    "set_deterministic_seed",
]
