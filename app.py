"""Streamlit user interface for the Salary Predictor."""
import streamlit as st
import pandas as pd

from src.config import MODEL_PATH, METRICS_PATH, FEATURE_NAME
from src.modeling import load_model, predict_salary
from src.data import load_dataset

st.set_page_config(page_title="Salary Predictor", page_icon="📈", layout="centered")
st.title("Salary Predictor")
st.write("Estimate salary from years of experience using a Linear Regression model.")
st.caption("Predictions use the units and currency conventions of the supplied dataset; currency is not specified.")

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

@st.cache_data
def get_data():
    return load_dataset()

try:
    model = get_model()
    data = get_data()
except Exception as exc:
    st.error(f"Could not load the model or dataset: {exc}")
    st.info("Run `python train.py` from the project root, then restart the app.")
    st.stop()

min_years = float(data[FEATURE_NAME].min())
max_years = float(data[FEATURE_NAME].max())
years = st.number_input(
    "Years of experience",
    min_value=0.0,
    max_value=50.0,
    value=min(max(1.0, min_years), max_years),
    step=0.5
)

if years < min_years or years > max_years:
    st.warning(
        f"This is outside the training-data range ({min_years:g}–{max_years:g} years). "
        "The result is an extrapolation and may be less reliable."
    )

if st.button("Predict salary", type="primary"):
    try:
        prediction = predict_salary(model, years)
        st.metric("Predicted salary (dataset units)", f"{prediction:,.2f}")
        st.caption("This is a model estimate, not a guaranteed or market-verified salary.")
    except ValueError as exc:
        st.error(str(exc))

with st.expander("Explore the supplied dataset"):
    st.dataframe(data, use_container_width=True)
    st.line_chart(data.set_index(FEATURE_NAME)["Salary"])
