import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import os

class DataPreprocessor:
    def __init__(self, config_path=None):
        if config_path is None:
            config_path = 'config/config.yaml'
        
        # Handle relative paths
        if os.path.isabs(config_path):
            abs_config_path = config_path
        else:
            # Get the repository root directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            root_dir = os.path.dirname(script_dir)
            abs_config_path = os.path.abspath(os.path.join(root_dir, config_path))
        
        logger.info(f"Loading config from {abs_config_path}")
        if not os.path.exists(abs_config_path):
            raise FileNotFoundError(f"Config file not found at: {abs_config_path} (resolved from {config_path})")
        
        with open(abs_config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        if not self.config:
            raise ValueError(f"Config file {abs_config_path} is empty or malformed")
        
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, path=None):
        """Load raw data"""
        if path is None:
            path = self.config['data']['raw_path']
        
        logger.info(f"Loading data from {path}")
        df = pd.read_csv(path)
        logger.info(f"Data loaded with shape: {df.shape}")
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values"""
        logger.info("Handling missing values")
        
        # Fill numerical columns with median
        numerical_cols = self.config['features']['numerical']
        for col in numerical_cols:
            if col in df.columns:
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill categorical columns with mode
        categorical_cols = self.config['features']['categorical']
        for col in categorical_cols:
            if col in df.columns:
                df[col].fillna(df[col].mode()[0], inplace=True)
        
        return df
    
    def remove_outliers(self, df, columns=None):
        """Remove outliers using IQR method"""
        logger.info("Removing outliers")
        
        if columns is None:
            columns = self.config['features']['numerical']
        
        df_clean = df.copy()
        for col in columns:
            if col in df_clean.columns:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df_clean = df_clean[(df_clean[col] >= lower_bound) & 
                                   (df_clean[col] <= upper_bound)]
        
        logger.info(f"Shape after outlier removal: {df_clean.shape}")
        return df_clean
    
    def encode_categorical(self, df, fit=True):
        """Encode categorical variables"""
        logger.info("Encoding categorical variables")
        
        categorical_cols = self.config['features']['categorical']
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df_encoded[col] = self.label_encoders[col].fit_transform(
                        df_encoded[col].astype(str)
                    )
                else:
                    df_encoded[col] = self.label_encoders[col].transform(
                        df_encoded[col].astype(str)
                    )
        
        return df_encoded
    
    def scale_features(self, X, fit=True):
        """Scale numerical features"""
        logger.info("Scaling features")
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def split_data(self, df):
        """Split data into train and test sets"""
        logger.info("Splitting data")
        
        target = self.config['features']['target']
        test_size = self.config['data']['test_size']
        random_state = self.config['data']['random_state']
        
        X = df.drop(columns=[target])
        y = df[target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        logger.info(f"Train set size: {X_train.shape[0]}")
        logger.info(f"Test set size: {X_test.shape[0]}")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess(self, df, fit=True):
        """Complete preprocessing pipeline"""
        logger.info("Starting preprocessing pipeline")
        
        df = self.handle_missing_values(df)
        df = self.remove_outliers(df)
        df = self.encode_categorical(df, fit=fit)
        
        return df
    
    def save_artifacts(self):
        """Save scaler and label encoders"""
        import joblib
        
        logger.info("Saving preprocessing artifacts")
        joblib.dump(self.scaler, 'models/scaler.pkl')
        joblib.dump(self.label_encoders, 'models/label_encoders.pkl')
        logger.info("Saved preprocessing artifacts")
    
    def save_processed_data(self, df, path=None):
        """Save processed data"""
        if path is None:
            path = self.config['data']['processed_path']
        
        logger.info(f"Saving processed data to {path}")
        df.to_csv(path, index=False)

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    df = preprocessor.load_data()
    df_processed = preprocessor.preprocess(df)
    
    # Save artifacts
    preprocessor.save_artifacts()
    
    # Save processed data
    preprocessor.save_processed_data(df_processed)