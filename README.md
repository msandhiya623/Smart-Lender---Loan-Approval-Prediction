# Smart Lender – Loan Approval Prediction

A machine learning web app that predicts whether a loan application is likely to be approved.

- **Model:** Random Forest classifier (scikit-learn) with one-hot encoding
- **Backend:** Python Flask (`/predict` API)
- **Frontend:** HTML, CSS, JavaScript

## Features used
Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome,
LoanAmount, Loan_Amount_Term, Credit_History, Property_Area

## Project structure
```
generate_data.py   # creates a sample dataset (loan_data.csv)
train_model.py     # trains the model and saves model.pkl
app.py             # Flask app
templates/index.html
requirements.txt
```

## How to run
```
pip install -r requirements.txt
python generate_data.py     # skip if you use your own loan_data.csv
python train_model.py
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## Note on data
`loan_data.csv` is a generated sample dataset for demonstration. To use real data, replace it with the
Kaggle "Loan Prediction" dataset (same column names) and run `train_model.py` again.
