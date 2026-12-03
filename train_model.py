import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("loan_data.csv").dropna()
X = df.drop(columns=["Loan_Status"])
y = (df["Loan_Status"] == "Y").astype(int)

cat = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)], remainder="passthrough")
model = Pipeline([("prep", pre), ("rf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42))])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(X_tr, y_tr)
pred = model.predict(X_te)
print("Accuracy:", round(accuracy_score(y_te, pred), 3))
print(classification_report(y_te, pred, target_names=["Rejected", "Approved"]))
joblib.dump(model, "model.pkl")
print("Saved model.pkl")
