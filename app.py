from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("churn_model.pkl")

# Home page (frontend form)
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# Handle form submission
@app.route("/predict_form", methods=["POST"])
def predict_form():
    data = request.form.to_dict()

    # Convert numeric fields
    for key in ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]:
        data[key] = float(data[key])

    # Make prediction
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return render_template("index.html", prediction=int(prediction), probability=round(probability, 3))

# API endpoint (Postman / curl)
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    return jsonify({
        "churn_prediction": int(prediction),
        "churn_probability": float(probability)
    })

if __name__ == "__main__":
    app.run(debug=True)
