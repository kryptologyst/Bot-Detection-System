"""Device management utilities for PyTorch models."""

import logging
from typing import Literal

import torch

logger = logging.getLogger(__name__)

DeviceType = Literal["cuda", "mps", "cpu"]


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Get the best available device for PyTorch operations.
    
    Args:
        prefer_cuda: Whether to prefer CUDA if available
        
    Returns:
        PyTorch device object
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS device (Apple Silicon)")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device")
    
    return device


def get_device_type(device: torch.device) -> DeviceType:
    """Get device type string from PyTorch device.
    
    Args:
        device: PyTorch device object
        
    Returns:
        Device type string
    """
    if device.type == "cuda":
        return "cuda"
    elif device.type == "mps":
        return "mps"
    else:
        return "cpu"
