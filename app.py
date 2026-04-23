import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load the saved Random Forest model
@st.cache_resource
def load_model():
    return joblib.load('rf_rain_model.pkl')

model = load_model()

# Page config
st.set_page_config(page_title="Rain Prediction App", page_icon="🌧️", layout="centered")

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        padding: 10px 24px;
        font-size: 16px;
        border: none;
        width: 100%;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .header-box {
        background-color: #1e3d59;
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-box-rain {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin-top: 20px;
        border: 1px solid #bee5eb;
    }
    .prediction-box-clear {
        background-color: #d4edda;
        color: #155724;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 24px;
        font-weight: bold;
        margin-top: 20px;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)

# App Header
st.markdown("<div class='header-box'><h1>🌧️ Rain Prediction System</h1><p>Using Ensemble Learning (Random Forest)</p></div>", unsafe_allow_html=True)

st.write("""
This application predicts whether it will rain based on weather features like precipitation, temperature, and wind.
Adjust the parameters below to see the prediction!
""")

# Input form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        temp_max = st.number_input("Maximum Temperature (°C)", min_value=-20.0, max_value=60.0, value=15.0, step=0.1)
        temp_min = st.number_input("Minimum Temperature (°C)", min_value=-30.0, max_value=40.0, value=8.0, step=0.1)
    
    with col2:
        precipitation = st.number_input("Precipitation (mm)", min_value=0.0, max_value=200.0, value=0.0, step=0.1)
        wind = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=5.0, step=0.1)
    
    submit_button = st.form_submit_button(label="Predict Rain")

# Prediction Logic
if submit_button:
    # Validate inputs
    if temp_min > temp_max:
        st.error("Minimum temperature cannot be greater than maximum temperature!")
    else:
        # Create input array (order must match training: ['precipitation', 'temp_max', 'temp_min', 'wind'])
        input_data = np.array([[precipitation, temp_max, temp_min, wind]])
        
        # Predict
        with st.spinner('Analyzing weather patterns...'):
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0]
        
        # Display Result
        if prediction == 1:
            prob_rain = probability[1] * 100
            st.markdown(f"<div class='prediction-box-rain'>🌧️ It is likely to RAIN! <br><span style='font-size: 16px; font-weight: normal;'>Confidence: {prob_rain:.1f}%</span></div>", unsafe_allow_html=True)
            st.balloons()
        else:
            prob_clear = probability[0] * 100
            st.markdown(f"<div class='prediction-box-clear'>☀️ It is likely to be CLEAR! <br><span style='font-size: 16px; font-weight: normal;'>Confidence: {prob_clear:.1f}%</span></div>", unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>Developed for Ensemble Learning Assignment</p>", unsafe_allow_html=True)
