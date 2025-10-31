import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

# Import directly from the module
import src.data_preprocessing

def test_data_preprocessor_initialization():
    """Test DataPreprocessor initialization"""
    config_path = os.path.join(parent_dir, 'config', 'config.yaml')
    preprocessor = src.data_preprocessing.DataPreprocessor(config_path=config_path)
    assert preprocessor is not None
    assert hasattr(preprocessor, 'config')
    assert hasattr(preprocessor, 'scaler')

if __name__ == "__main__":
    pytest.main([__file__, "-v"])