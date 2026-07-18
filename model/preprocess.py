"""
Data Preprocessing Module
---------------------------
Ye file raw loan data ko clean karke ML-ready banati hai:
1. Missing values fill karna
2. Categorical columns ko numbers mein convert karna (encoding)
3. Extra/unused columns hatana
"""

import pandas as pd


def load_and_clean_data(path="/home/claude/loan-approval-prediction/data/loan_data.csv"):
    df = pd.read_csv(path)

    # 1. Missing values fill karo
    # Categorical columns -> mode (sabse zyada aane wali value) se fill
    for col in ["Gender", "Married", "Dependents", "Self_Employed"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Numeric columns -> median se fill (outliers se safe rehta hai)
    for col in ["LoanAmount", "Loan_Amount_Term", "Credit_History"]:
        df[col] = df[col].fillna(df[col].median())

    # 2. Loan_ID kaam ka nahi hai prediction ke liye, hatao
    df = df.drop(columns=["Loan_ID"])

    # 3. Dependents column mein "3+" hai, use number bana do
    df["Dependents"] = df["Dependents"].replace("3+", "3").astype(int)

    # 4. Categorical -> numeric encoding
    df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
    df["Married"] = df["Married"].map({"Yes": 1, "No": 0})
    df["Education"] = df["Education"].map({"Graduate": 1, "Not Graduate": 0})
    df["Self_Employed"] = df["Self_Employed"].map({"Yes": 1, "No": 0})
    df["Property_Area"] = df["Property_Area"].map({"Urban": 2, "Semiurban": 1, "Rural": 0})

    # 5. Target column encode karo
    df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

    # 6. Feature engineering: total income ek useful naya feature hai
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

    return df


if __name__ == "__main__":
    cleaned = load_and_clean_data()
    print("Cleaned data shape:", cleaned.shape)
    print(cleaned.head())
    print("\nMissing values left:\n", cleaned.isnull().sum())
