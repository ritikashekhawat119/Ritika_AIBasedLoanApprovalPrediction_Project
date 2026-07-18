"""
Flask Backend - AI-Based Loan Approval Prediction System
------------------------------------------------------------
Modules covered:
 - Authentication (simple session-based login/register)
 - Applicant: submit loan application -> get AI prediction
 - Admin: view all applicants & predictions
 - Database: SQLite (applicants.db)
 - REST API: /api/predict
"""

import os
import sqlite3
import joblib
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, jsonify

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "applicants.db")
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "loan_model.pkl")

app = Flask(__name__)
app.secret_key = "change-this-secret-key-in-production"

# ---------- Load trained ML model ----------
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = bundle["features"]


# ---------- Database setup ----------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    role TEXT DEFAULT 'applicant')""")
    c.execute("""CREATE TABLE IF NOT EXISTS applications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    gender TEXT, married TEXT, dependents TEXT, education TEXT,
                    self_employed TEXT, applicant_income REAL, coapplicant_income REAL,
                    loan_amount REAL, loan_term REAL, credit_history REAL, property_area TEXT,
                    prediction TEXT, risk_score REAL, created_at TEXT)""")
    conn.commit()
    conn.close()


init_db()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ---------- Auth routes ----------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = get_db()
        try:
            conn.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                         (username, password))
            conn.commit()
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            return render_template("register.html", error="Username already exists")
        finally:
            conn.close()
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE username=? AND password=?",
                            (username, password)).fetchone()
        conn.close()
        if user:
            session["username"] = username
            session["role"] = user["role"]
            return redirect(url_for("dashboard"))
        return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- Applicant routes ----------
@app.route("/")
def home():
    if "username" not in session:
        return redirect(url_for("login"))
    return redirect(url_for("dashboard"))


@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))
    conn = get_db()
    history = conn.execute(
        "SELECT * FROM applications WHERE username=? ORDER BY created_at DESC",
        (session["username"],)
    ).fetchall()
    conn.close()
    return render_template("dashboard.html", history=history, username=session["username"])


@app.route("/apply", methods=["GET", "POST"])
def apply():
    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        form = request.form
        result = run_prediction(form)

        conn = get_db()
        conn.execute("""INSERT INTO applications
            (username, gender, married, dependents, education, self_employed,
             applicant_income, coapplicant_income, loan_amount, loan_term,
             credit_history, property_area, prediction, risk_score, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (session["username"], form["gender"], form["married"], form["dependents"],
             form["education"], form["self_employed"], float(form["applicant_income"]),
             float(form["coapplicant_income"]), float(form["loan_amount"]),
             float(form["loan_term"]), float(form["credit_history"]), form["property_area"],
             result["prediction"], result["approval_probability"],
             datetime.now().strftime("%Y-%m-%d %H:%M")))
        conn.commit()
        conn.close()
        return render_template("result.html", result=result)

    return render_template("apply.html")


def run_prediction(form):
    """Common prediction logic used by both web form and REST API."""
    gender = 1 if form["gender"] == "Male" else 0
    married = 1 if form["married"] == "Yes" else 0
    education = 1 if form["education"] == "Graduate" else 0
    self_employed = 1 if form["self_employed"] == "Yes" else 0
    dependents = 3 if form["dependents"] == "3+" else int(form["dependents"])
    property_map = {"Urban": 2, "Semiurban": 1, "Rural": 0}
    property_area = property_map[form["property_area"]]

    applicant_income = float(form["applicant_income"])
    coapplicant_income = float(form["coapplicant_income"])
    loan_amount = float(form["loan_amount"])
    loan_term = float(form["loan_term"])
    credit_history = float(form["credit_history"])
    total_income = applicant_income + coapplicant_income

    row = pd.DataFrame([{
        "Gender": gender, "Married": married, "Dependents": dependents,
        "Education": education, "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history, "Property_Area": property_area,
        "TotalIncome": total_income
    }])[FEATURES]

    proba = model.predict_proba(row)[0]
    prediction = model.predict(row)[0]

    return {
        "prediction": "Approved" if prediction == 1 else "Rejected",
        "approval_probability": round(float(proba[1]) * 100, 1),
        "risk_level": "Low" if proba[1] > 0.7 else ("Medium" if proba[1] > 0.4 else "High")
    }


# ---------- Admin routes ----------
@app.route("/admin")
def admin_dashboard():
    if session.get("role") != "admin":
        return redirect(url_for("login"))
    conn = get_db()
    applications = conn.execute("SELECT * FROM applications ORDER BY created_at DESC").fetchall()
    conn.close()
    return render_template("admin.html", applications=applications)


# ---------- REST API ----------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API for loan prediction.
    Example JSON body:
    {
      "gender": "Male", "married": "Yes", "dependents": "0",
      "education": "Graduate", "self_employed": "No",
      "applicant_income": 5000, "coapplicant_income": 2000,
      "loan_amount": 150, "loan_term": 360,
      "credit_history": 1, "property_area": "Urban"
    }
    """
    data = request.get_json()
    result = run_prediction(data)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
