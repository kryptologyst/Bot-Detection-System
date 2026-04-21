"""Deterministic seeding utilities for reproducible results."""

import os
import random
from typing import Optional

import numpy as np
import torch


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic seeds for all random number generators.
    
    Args:
        seed: Random seed value for reproducibility
    """
    # Set Python random seed
    random.seed(seed)
    
    # Set NumPy random seed
    np.random.seed(seed)
    
    # Set PyTorch random seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Set environment variable for PyTorch
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    # Configure PyTorch for deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set scikit-learn random state
    os.environ["SKLEARN_SEED"] = str(seed)
