
import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# Load the trained model
model_bundle = joblib.load(Path(__file__).with_name("banknote_model.pkl"))
model = model_bundle["model"]
scaler = model_bundle["scaler"]

st.title("Banknote Authentication")
st.write("Check whether a banknote is Genuine or Forged")

variance = st.number_input("Enter Variance")
skewness = st.number_input("Enter Skewness")
curtosis = st.number_input("Enter Curtosis")
entropy = st.number_input("Enter Entropy")

if st.button("Predict"):

    input_data = np.array([[variance, skewness, curtosis, entropy]])
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    if prediction[0] == 0:
        st.success("Genuine Banknote")
    else:
        st.error("Forged Banknote")
