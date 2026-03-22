import streamlit as st
import pandas as pd
import joblib

model = joblib.load('best_model.pkl')
scaler = joblib.load('scaler.pkl')
le = joblib.load('label_encoder.pkl')
feature_names = joblib.load('feature_names.pkl')

st.title("Rice Variety Classification")

input_data = {}

for col in feature_names:
    input_data[col] = st.number_input(col, value=0.0)

if st.button("Predict"):
    df_input = pd.DataFrame([input_data])
    scaled_input = scaler.transform(df_input)
    prediction = model.predict(scaled_input)
    predicted_class = le.inverse_transform(prediction)
    
    st.success(f"Predicted Class: {predicted_class[0]}")