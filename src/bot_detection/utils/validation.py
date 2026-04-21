"""Input validation and output sanitization utilities."""

import hashlib
import ipaddress
import re
from typing import Any, Dict, List, Optional, Union

import pandas as pd


def validate_inputs(data: Union[pd.DataFrame, Dict[str, Any]]) -> bool:
    """Validate input data for bot detection.
    
    Args:
        data: Input data to validate
        
    Returns:
        True if validation passes, raises ValueError otherwise
    """
    if isinstance(data, pd.DataFrame):
        # Check required columns
        required_columns = ["session_id", "timestamp"]
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Check for empty dataframe
        if data.empty:
            raise ValueError("Input dataframe is empty")
        
        # Check for null values in critical columns
        critical_columns = ["session_id", "timestamp"]
        for col in critical_columns:
            if col in data.columns and data[col].isnull().any():
                raise ValueError(f"Null values found in critical column: {col}")
    
    elif isinstance(data, dict):
        # Validate dictionary input
        if not data:
            raise ValueError("Input dictionary is empty")
        
        required_keys = ["session_id", "timestamp"]
        missing_keys = [key for key in required_keys if key not in data]
        if missing_keys:
            raise ValueError(f"Missing required keys: {missing_keys}")
    
    return True


def sanitize_outputs(
    results: Dict[str, Any],
    redact_sensitive: bool = True
) -> Dict[str, Any]:
    """Sanitize output data to prevent PII leakage.
    
    Args:
        results: Results dictionary to sanitize
        redact_sensitive: Whether to redact sensitive information
        
    Returns:
        Sanitized results dictionary
    """
    if not redact_sensitive:
        return results
    
    sanitized = results.copy()
    
    # Redact IP addresses
    if "ip_address" in sanitized:
        sanitized["ip_address"] = hash_ip(sanitized["ip_address"])
    
    # Redact user agents (keep only browser type)
    if "user_agent" in sanitized:
        sanitized["user_agent"] = extract_browser_type(sanitized["user_agent"])
    
    # Redact email addresses
    if "email" in sanitized:
        sanitized["email"] = hash_email(sanitized["email"])
    
    # Redact usernames
    if "username" in sanitized:
        sanitized["username"] = hash_username(sanitized["username"])
    
    return sanitized


def hash_ip(ip_address: str) -> str:
    """Hash IP address for privacy protection.
    
    Args:
        ip_address: IP address to hash
        
    Returns:
        Hashed IP address
    """
    try:
        # Validate IP address
        ipaddress.ip_address(ip_address)
        # Create hash
        hash_obj = hashlib.sha256(ip_address.encode())
        return f"ip_{hash_obj.hexdigest()[:8]}"
    except ValueError:
        return "invalid_ip"


def hash_email(email: str) -> str:
    """Hash email address for privacy protection.
    
    Args:
        email: Email address to hash
        
    Returns:
        Hashed email address
    """
    if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
        return "invalid_email"
    
    hash_obj = hashlib.sha256(email.encode())
    return f"email_{hash_obj.hexdigest()[:8]}"


def hash_username(username: str) -> str:
    """Hash username for privacy protection.
    
    Args:
        username: Username to hash
        
    Returns:
        Hashed username
    """
    hash_obj = hashlib.sha256(username.encode())
    return f"user_{hash_obj.hexdigest()[:8]}"


def extract_browser_type(user_agent: str) -> str:
    """Extract browser type from user agent string.
    
    Args:
        user_agent: User agent string
        
    Returns:
        Browser type (Chrome, Firefox, Safari, etc.)
    """
    user_agent_lower = user_agent.lower()
    
    if "chrome" in user_agent_lower:
        return "Chrome"
    elif "firefox" in user_agent_lower:
        return "Firefox"
    elif "safari" in user_agent_lower:
        return "Safari"
    elif "edge" in user_agent_lower:
        return "Edge"
    elif "opera" in user_agent_lower:
        return "Opera"
    else:
        return "Unknown"
