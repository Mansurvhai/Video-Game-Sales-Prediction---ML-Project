import gradio as gr
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Feature columns used during training
feature_columns = [
    'Year', 'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales'
]

def predict_sales(year, na, eu, jp, other):
    input_df = pd.DataFrame([[
        year, na, eu, jp, other
    ]], columns=feature_columns)

    prediction = model.predict(input_df)[0]
    return f"Predicted Global Sales: {prediction:.2f} million units"

interface = gr.Interface(
    fn=predict_sales,
    inputs=[
        gr.Number(label="Release Year"),
        gr.Number(label="NA Sales"),
        gr.Number(label="EU Sales"),
        gr.Number(label="JP Sales"),
        gr.Number(label="Other Sales")
    ],
    outputs="text",
    title="Video Game Global Sales Predictor",
    description="Predict global video game sales using regional sales data."
)

interface.launch()
