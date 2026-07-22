import os
import gradio as gr
import joblib
import numpy as np

# Load the trained model
model = joblib.load("diabetes_knn_model.pkl")


# Prediction Function
def predict_diabetes(
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree_function,
    age
):

    # Create input array
    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree_function,
        age
    ]])

    # Prediction
    prediction = model.predict(input_data)[0]

    # Result
    if prediction == 1:
        return "The Patient has Diabetic"
    else:
        return "The Patient has no Diabetic"


# Gradio Interface
diabetes_app = gr.Interface(
    fn=predict_diabetes,

    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Blood Pressure"),
        gr.Number(label="Skin Thickness"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Diabetes Pedigree Function"),
        gr.Number(label="Age"),
    ],

    outputs=gr.Textbox(label="Prediction Result"),

    title="🩺 Diabetes Prediction System",

    description="""
Predict whether a patient has diabetes using a Machine Learning (KNN) model.

Enter the patient's medical information and click Submit.
"""
)


diabetes_app.launch(
    server_name="0.0.0.0",
    server_port=7860
)