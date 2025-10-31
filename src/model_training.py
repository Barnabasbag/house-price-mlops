import pandas as pd
import numpy as np
import yaml
import joblib
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, config_path='config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
    
    def get_model(self):
        """Initialize model based on config"""
        model_type = self.config['model']['type']
        params = self.config['model']['params'].copy()

        # Filter parameters based on model type
        if model_type in ['random_forest', 'gradient_boosting']:
            # Remove XGBoost/LightGBM specific params
            params.pop('learning_rate', None)
            
            # Common params for tree-based models
            allowed_params = {
                'n_estimators', 'max_depth', 'random_state',
                'min_samples_split', 'min_samples_leaf'
            }
            params = {k: v for k, v in params.items() if k in allowed_params}
        
        models = {
            'xgboost': XGBRegressor(**params),
            'lightgbm': LGBMRegressor(**params),
            'random_forest': RandomForestRegressor(**params),
            'gradient_boosting': GradientBoostingRegressor(**params),
            'ridge': Ridge(alpha=params.get('alpha', 1.0)),
            'lasso': Lasso(alpha=params.get('alpha', 1.0))
        }
        
        if model_type not in models:
            raise ValueError(f"Model type {model_type} not supported")
        
        logger.info(f"Initialized {model_type} model")
        return models[model_type]
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train the model"""
        logger.info("Starting model training")
        
        # Get model
        self.model = self.get_model()
        
        # Train model
        if X_val is not None and y_val is not None:
            # Some models support early stopping with validation set
            if isinstance(self.model, (XGBRegressor, LGBMRegressor)):
                self.model.fit(
                    X_train, y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
            else:
                self.model.fit(X_train, y_train)
        else:
            self.model.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(
            self.model, X_train, y_train, 
            cv=5, scoring='neg_mean_squared_error'
        )
        cv_rmse = np.sqrt(-cv_scores.mean())
        
        logger.info(f"Cross-validation RMSE: {cv_rmse:.2f}")
        logger.info("Model training completed")
        
        return self.model
    
    def save_model(self, path=None):
        """Save trained model"""
        if path is None:
            path = self.config['model']['save_path']
        
        logger.info(f"Saving model to {path}")
        joblib.dump(self.model, path)
    
    def load_model(self, path=None):
        """Load trained model"""
        if path is None:
            path = self.config['model']['save_path']
        
        logger.info(f"Loading model from {path}")
        self.model = joblib.load(path)
        return self.model
    
    def get_feature_importance(self, feature_names):
        """Get feature importance"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            logger.info("Top 10 important features:")
            logger.info(f"\n{importance.head(10)}")
            
            return importance
        else:
            logger.warning("Model doesn't support feature importance")
            return None

if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data()
    df_processed = preprocessor.preprocess(df)
    
    # Engineer features
    engineer = FeatureEngineer()
    df_featured = engineer.engineer_features(df_processed)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_featured)
    
    # Scale features
    X_train_scaled = preprocessor.scale_features(X_train, fit=True)
    X_test_scaled = preprocessor.scale_features(X_test, fit=False)
    
    # Train model
    trainer = ModelTrainer()
    model = trainer.train(X_train_scaled, y_train)
    
    # Save model
    trainer.save_model()
    
    # Get feature importance
    trainer.get_feature_importance(X_train.columns)