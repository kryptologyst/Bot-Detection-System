"""Data loading utilities for bot detection system."""

import logging
from pathlib import Path
from typing import Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """Data loader for bot detection datasets.
    
    Handles loading of session data from various formats and sources.
    """
    
    def __init__(self, data_dir: str = "data"):
        """Initialize the data loader.
        
        Args:
            data_dir: Directory containing data files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
    
    def load_from_file(
        self,
        file_path: Union[str, Path],
        file_format: Optional[str] = None
    ) -> pd.DataFrame:
        """Load data from a file.
        
        Args:
            file_path: Path to the data file
            file_format: File format (csv, parquet, json). Auto-detected if None
            
        Returns:
            Loaded DataFrame
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        # Auto-detect format if not specified
        if file_format is None:
            file_format = file_path.suffix.lower().lstrip('.')
        
        logger.info(f"Loading data from {file_path} (format: {file_format})")
        
        try:
            if file_format == "csv":
                df = pd.read_csv(file_path)
            elif file_format == "parquet":
                df = pd.read_parquet(file_path)
            elif file_format == "json":
                df = pd.read_json(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            logger.info(f"Loaded {len(df)} records from {file_path}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {e}")
            raise
    
    def save_to_file(
        self,
        df: pd.DataFrame,
        file_path: Union[str, Path],
        file_format: Optional[str] = None
    ) -> None:
        """Save DataFrame to a file.
        
        Args:
            df: DataFrame to save
            file_path: Output file path
            file_format: File format (csv, parquet, json). Auto-detected if None
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Auto-detect format if not specified
        if file_format is None:
            file_format = file_path.suffix.lower().lstrip('.')
        
        logger.info(f"Saving data to {file_path} (format: {file_format})")
        
        try:
            if file_format == "csv":
                df.to_csv(file_path, index=False)
            elif file_format == "parquet":
                df.to_parquet(file_path, index=False)
            elif file_format == "json":
                df.to_json(file_path, orient="records", indent=2)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            logger.info(f"Saved {len(df)} records to {file_path}")
            
        except Exception as e:
            logger.error(f"Error saving data to {file_path}: {e}")
            raise
    
    def load_synthetic_data(self, n_sessions: int = 1000) -> pd.DataFrame:
        """Load or generate synthetic data for testing.
        
        Args:
            n_sessions: Number of sessions to generate
            
        Returns:
            Generated DataFrame
        """
        from .generator import SessionDataGenerator
        
        # Check if synthetic data already exists
        synthetic_file = self.data_dir / "synthetic_sessions.parquet"
        
        if synthetic_file.exists():
            logger.info("Loading existing synthetic data")
            return self.load_from_file(synthetic_file)
        
        # Generate new synthetic data
        logger.info(f"Generating {n_sessions} synthetic sessions")
        generator = SessionDataGenerator()
        df = generator.generate_dataset(n_sessions=n_sessions)
        
        # Save for future use
        self.save_to_file(df, synthetic_file)
        
        return df
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """Validate loaded data for bot detection.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if validation passes, raises ValueError otherwise
        """
        # Check required columns
        required_columns = ["session_id", "timestamp"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Check for empty dataframe
        if df.empty:
            raise ValueError("DataFrame is empty")
        
        # Check for null values in critical columns
        critical_columns = ["session_id", "timestamp"]
        for col in critical_columns:
            if col in df.columns and df[col].isnull().any():
                raise ValueError(f"Null values found in critical column: {col}")
        
        # Check data types
        if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
            logger.warning("Timestamp column is not datetime type, attempting conversion")
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        
        logger.info(f"Data validation passed: {len(df)} records")
        return True
