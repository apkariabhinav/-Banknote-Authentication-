
import streamlit as st
import numpy as np
import joblib

# Load the trained model
model = joblib.load("banknote_model.pkl")

st.title("Banknote Authentication")
st.write("Check whether a banknote is Genuine or Forged")

variance = st.number_input("Enter Variance")
skewness = st.number_input("Enter Skewness")
curtosis = st.number_input("Enter Curtosis")
entropy = st.number_input("Enter Entropy")

if st.button("Predict"):

    input_data = np.array([[variance, skewness, curtosis, entropy]])

    prediction = model.predict(input_data)

    if prediction[0] == 0:
        st.success("Genuine Banknote")
    else:
        st.error("Forged Banknote")
