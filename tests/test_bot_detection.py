"""Tests for bot detection system."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from bot_detection import (
    BotDetector, FeatureExtractor, DataLoader, SessionDataGenerator,
    Evaluator, setup_logging, set_deterministic_seed
)


class TestBotDetection:
    """Test cases for bot detection system."""
    
    def setup_method(self):
        """Set up test fixtures."""
        set_deterministic_seed(42)
        self.generator = SessionDataGenerator(seed=42)
        self.feature_extractor = FeatureExtractor()
        self.data_loader = DataLoader()
    
    def test_data_generation(self):
        """Test synthetic data generation."""
        # Generate small dataset
        df = self.generator.generate_dataset(n_sessions=100, bot_ratio=0.3)
        
        # Check basic structure
        assert len(df) == 100
        assert "session_id" in df.columns
        assert "is_bot" in df.columns
        assert "timestamp" in df.columns
        
        # Check bot ratio
        bot_ratio = df["is_bot"].mean()
        assert 0.2 <= bot_ratio <= 0.4  # Allow some variance
        
        # Check data types
        assert df["session_id"].dtype == "int64"
        assert df["is_bot"].dtype == "int64"
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    
    def test_feature_extraction(self):
        """Test feature extraction."""
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=50, bot_ratio=0.3)
        
        # Extract features
        features = self.feature_extractor.extract_features(df)
        
        # Check feature matrix
        assert len(features) == len(df)
        assert len(features.columns) > 10  # Should have many features
        
        # Check for missing values
        assert not features.isnull().any().any()
        
        # Check feature ranges (should be normalized)
        for col in features.columns:
            if features[col].dtype in ['float64', 'int64']:
                assert features[col].min() >= 0
                assert features[col].max() <= 1
    
    def test_model_training(self):
        """Test model training."""
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=200, bot_ratio=0.3)
        
        # Extract features
        features = self.feature_extractor.extract_features(df)
        labels = df["is_bot"]
        
        # Train model
        model = BotDetector(model_type="rf", random_state=42)
        metrics = model.train(features, labels, validation_split=True)
        
        # Check training completed
        assert model.is_trained
        assert "rf_accuracy" in metrics
        assert metrics["rf_accuracy"] > 0.5  # Should be better than random
    
    def test_model_prediction(self):
        """Test model prediction."""
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=100, bot_ratio=0.3)
        
        # Extract features
        features = self.feature_extractor.extract_features(df)
        labels = df["is_bot"]
        
        # Train model
        model = BotDetector(model_type="rf", random_state=42)
        model.train(features, labels, validation_split=False)
        
        # Make predictions
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)
        
        # Check predictions
        assert len(predictions) == len(features)
        assert all(pred in [0, 1] for pred in predictions)
        
        # Check probabilities
        assert probabilities.shape == (len(features), 2)
        assert np.allclose(probabilities.sum(axis=1), 1.0)  # Should sum to 1
    
    def test_evaluation(self):
        """Test model evaluation."""
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=150, bot_ratio=0.3)
        
        # Extract features
        features = self.feature_extractor.extract_features(df)
        labels = df["is_bot"]
        session_ids = df["session_id"]
        
        # Train model
        model = BotDetector(model_type="rf", random_state=42)
        model.train(features, labels, validation_split=False)
        
        # Evaluate model
        evaluator = Evaluator(random_state=42)
        results = evaluator.evaluate_model(model, features, labels, session_ids)
        
        # Check evaluation results
        assert "metrics" in results
        assert "report" in results
        assert "predictions" in results
        
        # Check metrics
        metrics = results["metrics"]
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert 0 <= metrics["accuracy"] <= 1
    
    def test_feature_importance(self):
        """Test feature importance calculation."""
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=100, bot_ratio=0.3)
        
        # Extract features
        features = self.feature_extractor.extract_features(df)
        labels = df["is_bot"]
        
        # Train model
        model = BotDetector(model_type="rf", random_state=42)
        model.train(features, labels, validation_split=False)
        
        # Get feature importance
        importance = model.get_feature_importance()
        
        # Check importance
        assert len(importance) > 0
        assert all(imp >= 0 for imp in importance.values())
        assert all(imp <= 1 for imp in importance.values())
    
    def test_data_validation(self):
        """Test data validation."""
        # Test valid data
        df = self.generator.generate_dataset(n_sessions=50, bot_ratio=0.3)
        assert self.data_loader.validate_data(df)
        
        # Test invalid data (missing columns)
        invalid_df = df.drop(columns=["session_id"])
        with pytest.raises(ValueError):
            self.data_loader.validate_data(invalid_df)
        
        # Test empty data
        empty_df = pd.DataFrame()
        with pytest.raises(ValueError):
            self.data_loader.validate_data(empty_df)
    
    def test_ensemble_model(self):
        """Test ensemble model."""
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=200, bot_ratio=0.3)
        
        # Extract features
        features = self.feature_extractor.extract_features(df)
        labels = df["is_bot"]
        
        # Train ensemble model
        model = BotDetector(model_type="ensemble", random_state=42)
        metrics = model.train(features, labels, validation_split=True)
        
        # Check ensemble training
        assert model.is_trained
        assert "ensemble_accuracy" in metrics
        assert len(model.models) == 3  # Should have 3 models
        
        # Make predictions
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)
        
        # Check predictions
        assert len(predictions) == len(features)
        assert probabilities.shape == (len(features), 2)
    
    def test_deterministic_seeding(self):
        """Test deterministic seeding."""
        # Generate data with same seed
        df1 = self.generator.generate_dataset(n_sessions=50, bot_ratio=0.3)
        df2 = self.generator.generate_dataset(n_sessions=50, bot_ratio=0.3)
        
        # Should be identical
        pd.testing.assert_frame_equal(df1, df2)
    
    def test_model_save_load(self):
        """Test model saving and loading."""
        import tempfile
        import os
        
        # Generate test data
        df = self.generator.generate_dataset(n_sessions=100, bot_ratio=0.3)
        features = self.feature_extractor.extract_features(df)
        labels = df["is_bot"]
        
        # Train model
        model = BotDetector(model_type="rf", random_state=42)
        model.train(features, labels, validation_split=False)
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            model_path = tmp.name
        
        try:
            model.save_model(model_path)
            assert os.path.exists(model_path)
            
            # Load model
            loaded_model = BotDetector()
            loaded_model.load_model(model_path)
            
            # Check loaded model
            assert loaded_model.is_trained
            assert loaded_model.model_type == model.model_type
            
            # Test predictions are same
            original_pred = model.predict(features)
            loaded_pred = loaded_model.predict(features)
            np.testing.assert_array_equal(original_pred, loaded_pred)
            
        finally:
            # Clean up
            if os.path.exists(model_path):
                os.unlink(model_path)


if __name__ == "__main__":
    pytest.main([__file__])
