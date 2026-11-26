import streamlit as st
import pandas as pd
import  joblib
from pathlib import Path 

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "salary_model.pkl"

# App title 
st.title('Salary_predicter')

# subtitle
st.write('Enter your years of experiance to predict the salary : ')

# Experiance entering system 

experiance = st.number_input(
    "Enter years of experiance: ",
    min_value=0.0,
    max_value=50.0,
    value=1.0,
    step= 1.0
)


st.write("Experiance Entered: ",experiance)

# Loading the model 

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model

model = load_model()

if st.button("Predict salary"):
    new_data = pd.DataFrame({
    "YearsExperience": [experiance]
    })
    prediction = model.predict(new_data)

    st.success(f"Predicted Salary:  ₹{prediction[0]:,.2f}")