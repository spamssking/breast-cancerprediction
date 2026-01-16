from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "breast_cancer_model.pkl")

with open(MODEL_PATH, "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["radius_mean"]),
            float(request.form["texture_mean"]),
            float(request.form["perimeter_mean"]),
            float(request.form["area_mean"]),
            float(request.form["smoothness_mean"])
        ]

        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)

        result = "Benign" if prediction[0] == 1 else "Malignant"

        return render_template(
            "index.html",
            prediction_text=f"Prediction Result: {result}"
        )

    except:
        return render_template(
            "index.html",
            prediction_text="Error: Please enter valid values."
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
