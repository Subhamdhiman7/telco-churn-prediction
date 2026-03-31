import gradio as gr
import pickle
import numpy as np

# Load model
model = pickle.load(open("churn_model.pkl", "rb"))

# Prediction function
def predict_churn(tenure, monthly, total, services, avg_value, cltv):
    data = np.array([[tenure, monthly, total, services, avg_value, cltv]])
    pred = model.predict(data)

    if pred[0] == 1:
        return "⚠️ High Risk: Customer will churn"
    else:
        return "✅ Low Risk: Customer will stay"

# Gradio interface
app = gr.Interface(
    fn=predict_churn,
    inputs=[
        gr.Number(label="Tenure Months"),
        gr.Number(label="Monthly Charges"),
        gr.Number(label="Total Charges"),
        gr.Number(label="Service Count"),
        gr.Number(label="Avg Monthly Value"),
        gr.Number(label="CLTV")
    ],
    outputs="text",
    title="📊 Telecom Churn Prediction",
    description="Enter customer details to predict churn"
)

app.launch()