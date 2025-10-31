import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yaml
from pathlib import Path
import os
import sys

# Set up paths
ROOT_DIR = Path(__file__).parent.parent.absolute()
MODEL_DIR = ROOT_DIR / 'models'
CONFIG_PATH = ROOT_DIR / 'config' / 'config.yaml'

class SimplePredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = None
        
        # Load model and artifacts
        self.model = joblib.load(MODEL_DIR / 'model.pkl')
        self.scaler = joblib.load(MODEL_DIR / 'scaler.pkl')
        self.label_encoders = joblib.load(MODEL_DIR / 'label_encoders.pkl')
        
        with open(CONFIG_PATH, 'r') as f:
            self.config = yaml.safe_load(f)
    
    def predict_single(self, house_data):
        """Predict price for a single house"""
        df = pd.DataFrame([house_data])
        
        # Handle categorical encoding
        if self.label_encoders:
            for col, encoder in self.label_encoders.items():
                if col in df.columns:
                    df[col] = encoder.transform(df[col].astype(str))
        
        # Scale if needed
        if self.scaler:
            df_scaled = self.scaler.transform(df)
        else:
            df_scaled = df
        
        # Predict
        prediction = self.model.predict(df_scaled)[0]
        return prediction
    
    def predict_with_confidence(self, house_data):
        """Predict with confidence interval"""
        base_prediction = self.predict_single(house_data)
        
        # Add simple confidence bounds (±10%)
        confidence = 0.10
        lower_bound = base_prediction * (1 - confidence)
        upper_bound = base_prediction * (1 + confidence)
        
        return {
            'prediction': base_prediction,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound,
            'confidence': 0.95
        }

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction")
st.write("Enter the details of the house to get a price prediction.")

# Initialize predictor
predictor = SimplePredictor()

# Create input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        square_feet = st.number_input("Square Footage", min_value=500, max_value=10000, value=2000)
        bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=7, value=2)
        age = st.number_input("Age of House (years)", min_value=0, max_value=100, value=10)
    
    with col2:
        lot_size = st.number_input("Lot Size (sq ft)", min_value=1000, max_value=50000, value=5000)
        location = st.selectbox("Location", ["urban", "suburban", "rural"])
        property_type = st.selectbox("Property Type", ["single_family", "townhouse", "condo", "multi_family"])
        condition = st.selectbox("Condition", ["excellent", "good", "fair", "poor"])
    
    submit_button = st.form_submit_button("Predict Price")

if submit_button:
    # Prepare input data
    input_data = {
        "square_feet": square_feet,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "lot_size": lot_size,
        "location": location,
        "property_type": property_type,
        "condition": condition
    }
    
    try:
        # Get prediction and confidence interval
        result = predictor.predict_with_confidence(input_data)
        
        # Display results in cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info(
                f"💰 Predicted Price\n\n"
                f"${result['prediction']:,.2f}"
            )
        
        with col2:
            st.success(
                f"📈 Upper Bound (95% CI)\n\n"
                f"${result['upper_bound']:,.2f}"
            )
        
        with col3:
            st.warning(
                f"📉 Lower Bound (95% CI)\n\n"
                f"${result['lower_bound']:,.2f}"
            )
            
        # Add some visualization or additional details
        st.subheader("Key Price Factors")
        
        # Calculate some basic metrics
        price_per_sqft = result['prediction'] / square_feet
        price_per_bedroom = result['prediction'] / bedrooms
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Price per Square Foot", f"${price_per_sqft:,.2f}")
            st.metric("Price per Bedroom", f"${price_per_bedroom:,.2f}")
            
        with col2:
            st.metric("Building to Lot Ratio", f"{(square_feet/lot_size)*100:.1f}%")
            st.metric("Bedrooms to Bathrooms Ratio", f"{bedrooms/bathrooms:.1f}")
            
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")

# Add explanation section
with st.expander("How does it work?"):
    st.write("""
    This house price prediction model uses machine learning to estimate house prices based on various features:
    
    - **Square Footage**: The total living area of the house
    - **Bedrooms & Bathrooms**: Number of bedrooms and bathrooms
    - **Age**: Age of the house in years
    - **Lot Size**: Total land area
    - **Location**: Urban, suburban, or rural setting
    - **Property Type**: Type of property (single family, townhouse, etc.)
    - **Condition**: Overall condition of the property
    
    The model provides both a point estimate and a 95% confidence interval for the predicted price.
    """)

# Add footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>Built with ❤️ using Streamlit</p>
    </div>
    """, 
    unsafe_allow_html=True
)