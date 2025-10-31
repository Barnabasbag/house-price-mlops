from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from pathlib import Path
import sys
import os

# Get project root and add to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import HousePricePredictor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting house prices using ML",
    version="1.0.0"
)

# Initialize predictor
predictor = HousePricePredictor()

# Pydantic models for request/response
class HouseFeatures(BaseModel):
    square_feet: float = Field(..., description="Square footage of the house", gt=0)
    bedrooms: int = Field(..., description="Number of bedrooms", ge=1)
    bathrooms: float = Field(..., description="Number of bathrooms", gt=0)
    age: int = Field(..., description="Age of the house in years", ge=0)
    lot_size: float = Field(..., description="Lot size in square feet", gt=0)
    location: str = Field(..., description="Location category")
    property_type: str = Field(..., description="Type of property")
    condition: str = Field(..., description="Condition of the property")
    
    class Config:
        schema_extra = {
            "example": {
                "square_feet": 2000,
                "bedrooms": 3,
                "bathrooms": 2.0,
                "age": 10,
                "lot_size": 5000,
                "location": "suburban",
                "property_type": "single_family",
                "condition": "good"
            }
        }

class PredictionResponse(BaseModel):
    predicted_price: float
    currency: str = "USD"
    model_version: str = "1.0.0"

class BatchPredictionRequest(BaseModel):
    houses: List[HouseFeatures]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        predictor.load_artifacts()
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {e}")

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "House Price Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/batch-predict",
            "health": "/health"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(house: HouseFeatures):
    """
    Predict house price for a single house
    """
    try:
        # Convert to dict
        house_dict = house.dict()
        
        # Make prediction
        predicted_price = predictor.predict_single(house_dict)
        
        return PredictionResponse(
            predicted_price=float(predicted_price),
            currency="USD",
            model_version="1.0.0"
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/batch-predict", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """
    Predict house prices for multiple houses
    """
    try:
        houses_data = [house.dict() for house in request.houses]
        predictions = predictor.predict_batch(houses_data)
        
        response = BatchPredictionResponse(
            predictions=[
                PredictionResponse(
                    predicted_price=float(pred),
                    currency="USD",
                    model_version="1.0.0"
                )
                for pred in predictions
            ]
        )
        
        return response
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.post("/predict-with-confidence")
async def predict_with_confidence(house: HouseFeatures):
    """
    Predict house price with confidence interval
    """
    try:
        house_dict = house.dict()
        result = predictor.predict_with_confidence(house_dict)
        
        return {
            "predicted_price": float(result['prediction']),
            "lower_bound": float(result['lower_bound']),
            "upper_bound": float(result['upper_bound']),
            "confidence_level": result['confidence'],
            "currency": "USD"
        }
    
    except Exception as e:
        logger.error(f"Confidence prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)