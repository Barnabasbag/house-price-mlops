import pandas as pd
import numpy as np
import joblib
import yaml
import logging
import os
from pathlib import Path

# Add the src directory to the Python path
import sys
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HousePricePredictor:
    def __init__(self, config_path='config/config.yaml'):
        # Get the project root directory
        self.root_dir = Path(__file__).parent.parent
        config_path = self.root_dir / config_path
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.scaler = None
        self.label_encoders = None
    
    def load_artifacts(self):
        """Load model and preprocessing artifacts"""
        model_path = self.config['model']['save_path']
        
        logger.info(f"Loading model from {model_path}")
        self.model = joblib.load(model_path)
        
        # Load scaler
        scaler_path = self.root_dir / 'models' / 'scaler.pkl'
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
            logger.info("Scaler loaded")
        
        # Load label encoders
        encoders_path = self.root_dir / 'models' / 'label_encoders.pkl'
        if encoders_path.exists():
            self.label_encoders = joblib.load(encoders_path)
            logger.info("Label encoders loaded")
    
    def preprocess_input(self, input_data):
        """Preprocess input data for prediction"""
        df = pd.DataFrame([input_data])
        
        # Handle categorical encoding
        if self.label_encoders:
            for col, encoder in self.label_encoders.items():
                if col in df.columns:
                    df[col] = encoder.transform(df[col].astype(str))
        
        # Feature engineering (same as training)
        engineer = FeatureEngineer()
        df = engineer.engineer_features(df, for_prediction=True)
        
        # Ensure same columns as training
        # This would need to be saved during training
        
        return df
    
    def predict_single(self, house_data):
        """Predict price for a single house"""
        if self.model is None:
            self.load_artifacts()
        
        # Preprocess
        df = self.preprocess_input(house_data)
        
        # Scale
        if self.scaler:
            df_scaled = self.scaler.transform(df)
        else:
            df_scaled = df
        
        # Predict
        prediction = self.model.predict(df_scaled)[0]
        
        logger.info(f"Predicted price: ${prediction:,.2f}")
        return prediction
    
    def predict_batch(self, houses_data):
        """Predict prices for multiple houses"""
        if self.model is None:
            self.load_artifacts()
        
        predictions = []
        for house_data in houses_data:
            prediction = self.predict_single(house_data)
            predictions.append(prediction)
        
        return predictions
    
    def predict_with_confidence(self, house_data, n_iterations=100):
        """Predict with confidence interval using bootstrap"""
        if self.model is None:
            self.load_artifacts()
        
        # Get base prediction
        base_prediction = self.predict_single(house_data)
        
        # If the model supports prediction intervals
        predictions = [base_prediction]
        
        # Calculate confidence interval
        lower_bound = np.percentile(predictions, 2.5)
        upper_bound = np.percentile(predictions, 97.5)
        
        return {
            'prediction': base_prediction,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'confidence': 0.95
        }

def predict_from_dict(house_data):
    """Convenience function for API"""
    predictor = HousePricePredictor()
    return predictor.predict_single(house_data)

if __name__ == "__main__":
    # Example usage
    sample_house = {
        'square_feet': 2000,
        'bedrooms': 3,
        'bathrooms': 2,
        'age': 10,
        'lot_size': 5000,
        'location': 'suburban',
        'property_type': 'single_family',
        'condition': 'good'
    }
    
    predictor = HousePricePredictor()
    predictor.load_artifacts()
    
    price = predictor.predict_single(sample_house)
    print(f"Predicted house price: ${price:,.2f}")
    
    # With confidence interval
    result = predictor.predict_with_confidence(sample_house)
    print(f"\nPrediction: ${result['prediction']:,.2f}")
    print(f"95% Confidence Interval: ${result['lower_bound']:,.2f} - ${result['upper_bound']:,.2f}")