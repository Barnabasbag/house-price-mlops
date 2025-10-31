import pandas as pd
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent

__all__ = ['FeatureEngineer']

class FeatureEngineer:
    def __init__(self):
        pass
    
    def create_price_per_sqft(self, df):
        """Create price per square foot feature"""
        if 'square_feet' in df.columns and 'price' in df.columns:
            df['price_per_sqft'] = df['price'] / df['square_feet']
            logger.info("Created price_per_sqft feature")
        return df
    
    def create_room_ratios(self, df):
        """Create bedroom and bathroom ratio features"""
        if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
            df['bed_bath_ratio'] = df['bedrooms'] / (df['bathrooms'] + 1)
            logger.info("Created bed_bath_ratio feature")
        
        if 'square_feet' in df.columns and 'bedrooms' in df.columns:
            df['sqft_per_bedroom'] = df['square_feet'] / (df['bedrooms'] + 1)
            logger.info("Created sqft_per_bedroom feature")
        
        return df
    
    def create_age_bins(self, df):
        """Create age category bins"""
        if 'age' in df.columns:
            df['age_category'] = pd.cut(
                df['age'], 
                bins=[0, 5, 15, 30, 100], 
                labels=['new', 'recent', 'moderate', 'old']
            )
            logger.info("Created age_category feature")
        return df
    
    def create_total_rooms(self, df):
        """Create total rooms feature"""
        if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
            df['total_rooms'] = df['bedrooms'] + df['bathrooms']
            logger.info("Created total_rooms feature")
        return df
    
    def create_lot_ratio(self, df):
        """Create building to lot ratio"""
        if 'square_feet' in df.columns and 'lot_size' in df.columns:
            df['building_to_lot_ratio'] = df['square_feet'] / (df['lot_size'] + 1)
            logger.info("Created building_to_lot_ratio feature")
        return df
    
    def create_polynomial_features(self, df, columns, degree=2):
        """Create polynomial features for specified columns"""
        for col in columns:
            if col in df.columns:
                df[f'{col}_squared'] = df[col] ** degree
                logger.info(f"Created {col}_squared feature")
        return df
    
    def create_interaction_features(self, df):
        """Create interaction features"""
        if 'square_feet' in df.columns and 'age' in df.columns:
            df['sqft_age_interaction'] = df['square_feet'] * df['age']
            logger.info("Created sqft_age_interaction feature")
        
        if 'bedrooms' in df.columns and 'square_feet' in df.columns:
            df['bedroom_sqft_interaction'] = df['bedrooms'] * df['square_feet']
            logger.info("Created bedroom_sqft_interaction feature")
        
        return df
    
    def engineer_features(self, df, for_prediction=False):
        """Apply all feature engineering steps"""
        logger.info("Starting feature engineering")
        
        if not for_prediction:
            df = self.create_price_per_sqft(df)
        
        df = self.create_room_ratios(df)
        df = self.create_total_rooms(df)
        df = self.create_lot_ratio(df)
        df = self.create_interaction_features(df)
        
        # Polynomial features for key columns
        poly_cols = ['square_feet', 'age']
        df = self.create_polynomial_features(df, poly_cols)
        
        logger.info("Feature engineering completed")
        return df

if __name__ == "__main__":
    # Example usage
    engineer = FeatureEngineer()
    
    # Load processed data
    df = pd.read_csv('data/processed/housing_processed.csv')
    
    # Engineer features
    df_engineered = engineer.engineer_features(df)
    
    # Save
    df_engineered.to_csv('data/processed/housing_featured.csv', index=False)
    print(f"Engineered features. Shape: {df_engineered.shape}")