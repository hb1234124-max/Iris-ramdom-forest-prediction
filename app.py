import streamlit as st
import numpy as np
import joblib

# Load the trained model
model = joblib.load("random_forest_iris_model.joblib")

# Iris class labels
class_names = ["Setosa", "Versicolor", "Virginica"]

st.set_page_config(page_title="Iris Flower Prediction", layout="centered")

st.title("🌸 Iris Flower Prediction App")
st.write("Enter the flower measurements to predict the Iris species.")

# Input fields
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, value=5.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, value=1.4)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, value=0.2)

# Prediction button
if st.button("Predict"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    predicted_class = class_names[prediction]

    st.success(f"🌼 Predicted Iris Species: **{predicted_class}**")
