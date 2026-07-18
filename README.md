# AI-Based Loan Approval Prediction System

**Intern:** Ritika Kanwar
**Domain:** AI Engineer
**Assigned by:** CountryEdu Private Limited (Internship Project)

## Project Overview
An AI-powered web application that predicts loan approval eligibility for applicants
using a machine learning model trained on financial and demographic data. Includes
applicant and admin modules, a REST API, and a SQLite-backed dashboard.

## Tech Stack
- **AI/ML:** Python, scikit-learn (Random Forest Classifier)
- **Backend:** Flask
- **Database:** SQLite
- **Frontend:** HTML, CSS, Jinja2 templates
- **Deployment:** Render / PythonAnywhere (free tier)

## Project Structure
```
loan-approval-prediction/
├── data/
│   ├── generate_dataset.py     # sample dataset generator
│   └── loan_data.csv           # dataset (600 records)
├── model/
│   ├── preprocess.py           # data cleaning & feature engineering
│   ├── train_model.py          # model training & evaluation
│   └── loan_model.pkl          # trained model (generated)
├── app/
│   ├── app.py                  # Flask application
│   ├── templates/              # HTML pages
│   ├── static/style.css        # styling
│   └── applicants.db           # SQLite DB (generated at runtime)
└── README.md
```

## How to Run Locally
```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn flask joblib

# 2. Generate dataset
python data/generate_dataset.py

# 3. Train the model
cd model
python train_model.py
cd ..

# 4. Run the Flask app
cd app
python app.py
```
Visit `http://localhost:5000` in your browser.

## AI Model Documentation
- **Algorithm:** Random Forest Classifier (200 trees, max_depth=6, class_weight="balanced")
- **Features used:** Gender, Married, Dependents, Education, Self_Employed,
  ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History,
  Property_Area, TotalIncome (engineered feature)
- **Target:** Loan_Status (Approved / Rejected)
- **Performance:**
  - Accuracy: 81.7%
  - Precision: 85.9%
  - Recall: 91.4%
  - F1 Score: 88.5%
- **Most important feature:** Credit_History (23%), followed by TotalIncome and LoanAmount

## Dataset Description
600 synthetic loan applicant records (based on the structure of the popular Kaggle
"Loan Prediction Dataset"), including demographic details, income, loan amount, credit
history, and property area, with a `Loan_Status` target column.
> Note: For submission, this sample dataset can be swapped with the real Kaggle
> "Loan Prediction Dataset" by placing it at `data/loan_data.csv` with the same column names.

## API Documentation
### POST `/api/predict`
Request body (JSON):
```json
{
  "gender": "Male", "married": "Yes", "dependents": "0",
  "education": "Graduate", "self_employed": "No",
  "applicant_income": 6000, "coapplicant_income": 2000,
  "loan_amount": 150, "loan_term": 360,
  "credit_history": 1, "property_area": "Urban"
}
```
Response:
```json
{
  "prediction": "Approved",
  "approval_probability": 73.1,
  "risk_level": "Low"
}
```

## Modules
- **Applicant Module:** Register, Login, Submit Loan Application, View Prediction, Loan History
- **Admin Module:** Login, view all applicants and predictions
- **AI Module:** Preprocessing, training, prediction, evaluation
- **Database Module:** SQLite (users, applications tables)
- **API Module:** REST endpoint for prediction
- **Frontend Module:** Dashboard, application form, results page

## Author
Ritika Kanwar
