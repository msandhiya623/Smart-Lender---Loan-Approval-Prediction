import joblib, pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
model = joblib.load("model.pkl")

FIELDS = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
          "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
          "Loan_Amount_Term", "Credit_History", "Property_Area"]
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    try:
        row = {f: data[f] for f in FIELDS}
        for f in NUMERIC:
            row[f] = float(row[f])
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Please fill in every field with valid values."), 400
    X = pd.DataFrame([row])
    prob = float(model.predict_proba(X)[0][1])
    return jsonify(approved=prob >= 0.5, probability=round(prob * 100, 1))

if __name__ == "__main__":
    app.run(debug=True)
