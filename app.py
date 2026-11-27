from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("fraud_new_detection_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([data["features"]])

    probability = model.predict_proba(features)[0][1]

    prediction = int(probability >= 0.5)

    return jsonify({
        "prediction": prediction,
        "fraud_probability": round(float(probability) * 100, 2),
        "status": "Fraudulent" if prediction == 1 else "Legitimate"
    })

if __name__ == "__main__":
    app.run(debug=True)