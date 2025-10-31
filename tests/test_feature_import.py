import pytest
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

def test_feature_engineer_import():
    """Test that we can import FeatureEngineer class"""
    import src.feature_engineering
    print("Module dict:", src.feature_engineering.__dict__)
    assert hasattr(src.feature_engineering, 'FeatureEngineer'), "FeatureEngineer class not found in module"
    
if __name__ == "__main__":
    pytest.main([__file__, "-v"])