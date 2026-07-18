"""
Sample Loan Approval Dataset Generator
----------------------------------------
Ye script ek sample dataset banata hai jo Kaggle ke popular
"Loan Prediction Dataset" jaisa structure follow karta hai.

NOTE: Agar tumhe real dataset chahiye, Kaggle pe search karo:
"Loan Prediction Dataset" (by user: Debdatta Chatterjee / Analytics Vidhya)
aur usse data/loan_data.csv mein rakh do — baaki code same rahega.
"""

import pandas as pd
import numpy as np

np.random.seed(42)

n = 600  # number of applicants

data = {
    "Loan_ID": [f"LP{1000+i}" for i in range(n)],
    "Gender": np.random.choice(["Male", "Female"], n, p=[0.8, 0.2]),
    "Married": np.random.choice(["Yes", "No"], n, p=[0.65, 0.35]),
    "Dependents": np.random.choice(["0", "1", "2", "3+"], n, p=[0.55, 0.2, 0.15, 0.1]),
    "Education": np.random.choice(["Graduate", "Not Graduate"], n, p=[0.78, 0.22]),
    "Self_Employed": np.random.choice(["Yes", "No"], n, p=[0.15, 0.85]),
    "ApplicantIncome": np.random.randint(1500, 20000, n),
    "CoapplicantIncome": np.random.randint(0, 8000, n),
    "LoanAmount": np.random.randint(50, 600, n),          # in thousands
    "Loan_Amount_Term": np.random.choice([360, 180, 240, 120, 300], n, p=[0.7, 0.1, 0.08, 0.07, 0.05]),
    "Credit_History": np.random.choice([1.0, 0.0], n, p=[0.85, 0.15]),
    "Property_Area": np.random.choice(["Urban", "Semiurban", "Rural"], n, p=[0.38, 0.38, 0.24]),
}

df = pd.DataFrame(data)

# Introduce some missing values (real datasets are messy)
for col in ["Gender", "Married", "Dependents", "Self_Employed", "LoanAmount",
            "Loan_Amount_Term", "Credit_History"]:
    idx = np.random.choice(df.index, size=int(0.03 * n), replace=False)
    df.loc[idx, col] = np.nan

# Simple rule-based target so the model has real signal to learn
def decide_loan_status(row):
    score = 0
    if row["Credit_History"] == 1.0:
        score += 3
    if row["Education"] == "Graduate":
        score += 1
    total_income = (row["ApplicantIncome"] or 0) + (row["CoapplicantIncome"] or 0)
    if total_income > 5000:
        score += 2
    if pd.notna(row["LoanAmount"]) and row["LoanAmount"] < 200:
        score += 1
    if row["Property_Area"] == "Semiurban":
        score += 1
    noise = np.random.normal(0, 1.6)
    return "Y" if (score + noise) > 4.3 else "N"

df["Loan_Status"] = df.apply(decide_loan_status, axis=1)

df.to_csv("/home/claude/loan-approval-prediction/data/loan_data.csv", index=False)
print("Dataset saved:", df.shape)
print(df["Loan_Status"].value_counts())
