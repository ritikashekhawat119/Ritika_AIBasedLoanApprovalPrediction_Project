"""
Model Training Module
-----------------------
Ye script:
1. Cleaned data leta hai preprocess.py se
2. Train-test split karta hai
3. Random Forest Classifier train karta hai
4. Model ko evaluate karta hai (accuracy, precision, recall, confusion matrix)
5. Trained model + feature list ko .pkl file mein save karta hai
"""

import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

from preprocess import load_and_clean_data

# 1. Data load karo
df = load_and_clean_data()

FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area", "TotalIncome"
]
TARGET = "Loan_Status"

X = df[FEATURES]
y = df[TARGET]

# 2. Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Model train karo
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42,
    class_weight="balanced"   # kyunki dataset thoda imbalanced hai
)
model.fit(X_train, y_train)

# 4. Evaluate karo
y_pred = model.predict(X_test)

print("===== MODEL EVALUATION =====")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall   : {recall_score(y_test, y_pred):.3f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.3f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"]))

# Feature importance (report/documentation ke liye useful)
importances = sorted(
    zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]
)
print("\nFeature Importance:")
for feat, score in importances:
    print(f"  {feat:20s}: {score:.3f}")

# 5. Model save karo
joblib.dump({"model": model, "features": FEATURES},
            "/home/claude/loan-approval-prediction/model/loan_model.pkl")
print("\nModel saved to model/loan_model.pkl")
