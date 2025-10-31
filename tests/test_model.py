import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
import sys
import os

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import src.data_preprocessing
import src.feature_engineering
import src.model_training
import src.model_evaluation

DataPreprocessor = src.data_preprocessing.DataPreprocessor
FeatureEngineer = src.feature_engineering.FeatureEngineer
ModelTrainer = src.model_training.ModelTrainer
ModelEvaluator = src.model_evaluation.ModelEvaluator

@pytest.fixture
def sample_data():
    """Create sample housing data for testing"""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'square_feet': np.random.randint(1000, 5000, n_samples),
        'bedrooms': np.random.randint(1, 6, n_samples),
        'bathrooms': np.random.uniform(1, 4, n_samples),
        'age': np.random.randint(0, 50, n_samples),
        'lot_size': np.random.randint(2000, 10000, n_samples),
        'location': np.random.choice(['urban', 'suburban', 'rural'], n_samples),
        'property_type': np.random.choice(['single_family', 'condo', 'townhouse'], n_samples),
        'condition': np.random.choice(['excellent', 'good', 'fair', 'poor'], n_samples),
        'price': np.random.randint(100000, 800000, n_samples)
    }
    
    return pd.DataFrame(data)

def test_data_preprocessor_initialization():
    """Test DataPreprocessor initialization"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    assert preprocessor is not None
    assert hasattr(preprocessor, 'config')
    assert hasattr(preprocessor, 'scaler')

def test_handle_missing_values(sample_data):
    """Test missing value handling"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    
    # Add some missing values
    df_missing = sample_data.copy()
    df_missing.loc[0:5, 'square_feet'] = np.nan
    
    df_clean = preprocessor.handle_missing_values(df_missing)
    
    assert df_clean['square_feet'].isna().sum() == 0

def test_encode_categorical(sample_data):
    """Test categorical encoding"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    df_encoded = preprocessor.encode_categorical(sample_data, fit=True)
    
    # Check if categorical columns are numeric
    assert df_encoded['location'].dtype in [np.int32, np.int64]
    assert df_encoded['property_type'].dtype in [np.int32, np.int64]

def test_feature_engineer():
    """Test feature engineering"""
    engineer = FeatureEngineer()
    
    data = {
        'square_feet': [2000, 3000],
        'bedrooms': [3, 4],
        'bathrooms': [2, 3],
        'age': [10, 5],
        'lot_size': [5000, 6000],
        'price': [300000, 450000]
    }
    df = pd.DataFrame(data)
    
    df_featured = engineer.engineer_features(df)
    
    # Check if new features are created
    assert 'total_rooms' in df_featured.columns
    assert 'building_to_lot_ratio' in df_featured.columns

def test_model_training(sample_data):
    """Test model training"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    df_processed = preprocessor.preprocess(sample_data)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_processed)
    X_train_scaled = preprocessor.scale_features(X_train, fit=True)
    
    trainer = ModelTrainer()
    model = trainer.train(X_train_scaled, y_train)
    
    assert model is not None
    assert hasattr(model, 'predict')

def test_model_prediction(sample_data):
    """Test model prediction"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    df_processed = preprocessor.preprocess(sample_data)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_processed)
    X_train_scaled = preprocessor.scale_features(X_train, fit=True)
    X_test_scaled = preprocessor.scale_features(X_test, fit=False)
    
    trainer = ModelTrainer()
    model = trainer.train(X_train_scaled, y_train)
    
    predictions = model.predict(X_test_scaled)
    
    assert len(predictions) == len(y_test)
    assert all(predictions > 0)  # House prices should be positive

def test_model_evaluation(sample_data):
    """Test model evaluation"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    df_processed = preprocessor.preprocess(sample_data)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_processed)
    X_train_scaled = preprocessor.scale_features(X_train, fit=True)
    X_test_scaled = preprocessor.scale_features(X_test, fit=False)
    
    trainer = ModelTrainer()
    model = trainer.train(X_train_scaled, y_train)
    
    evaluator = ModelEvaluator()
    metrics, predictions = evaluator.evaluate(model, X_test_scaled, y_test)
    
    assert 'rmse' in metrics
    assert 'mae' in metrics
    assert 'r2_score' in metrics
    assert metrics['r2_score'] >= -1 and metrics['r2_score'] <= 1

def test_data_split_ratio(sample_data):
    """Test train-test split ratio"""
    config_path = 'c:/Users/barna/Downloads/house-price-mlops/config/config.yaml'
    preprocessor = DataPreprocessor(config_path=config_path)
    df_processed = preprocessor.preprocess(sample_data)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_processed)
    
    total_samples = len(sample_data)
    test_samples = len(X_test)
    
    # Check if test size is approximately 20% (from config)
    assert abs(test_samples / total_samples - 0.2) < 0.05

if __name__ == "__main__":
    pytest.main([__file__, "-v"])