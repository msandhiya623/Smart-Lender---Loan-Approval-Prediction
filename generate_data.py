"""Creates a SAMPLE loan dataset (loan_data.csv) so the project runs out of the box.
For your real project, replace loan_data.csv with the Kaggle "Loan Prediction" dataset
(same column names) and just re-run train_model.py."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n = 800
df = pd.DataFrame({
    "Gender": rng.choice(["Male", "Female"], n, p=[0.8, 0.2]),
    "Married": rng.choice(["Yes", "No"], n, p=[0.65, 0.35]),
    "Dependents": rng.choice(["0", "1", "2", "3+"], n, p=[0.57, 0.17, 0.16, 0.10]),
    "Education": rng.choice(["Graduate", "Not Graduate"], n, p=[0.78, 0.22]),
    "Self_Employed": rng.choice(["Yes", "No"], n, p=[0.14, 0.86]),
    "ApplicantIncome": rng.lognormal(8.5, 0.5, n).round(0),
    "CoapplicantIncome": (rng.lognormal(7.5, 0.9, n) * rng.choice([0, 1], n, p=[0.4, 0.6])).round(0),
    "LoanAmount": rng.normal(145, 60, n).clip(20, 500).round(0),
    "Loan_Amount_Term": rng.choice([120, 180, 240, 360], n, p=[0.03, 0.07, 0.05, 0.85]),
    "Credit_History": rng.choice([1, 0], n, p=[0.84, 0.16]),
    "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], n),
})
total = df.ApplicantIncome + df.CoapplicantIncome
score = (3.0 * df.Credit_History
         + 1.2 * (total / (df.LoanAmount * 1000 / df.Loan_Amount_Term * 12 + 1) > 0.9)
         + 0.4 * (df.Education == "Graduate")
         + 0.3 * (df.Property_Area == "Semiurban")
         + 0.2 * (df.Married == "Yes")
         + rng.normal(0, 0.6, n))
df["Loan_Status"] = np.where(score > 2.2, "Y", "N")
df.to_csv("loan_data.csv", index=False)
print("Saved loan_data.csv", df.shape, df.Loan_Status.value_counts().to_dict())
