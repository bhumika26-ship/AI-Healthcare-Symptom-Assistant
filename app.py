
import os
import sqlite3
import pickle
from datetime import datetime
from functools import wraps

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)

from werkzeug.security import generate_password_hash, check_password_hash


app = Flask(__name__)

# Use an environment secret key in production
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "local-development-key-change-before-deployment"
)


# Load trained ML model
with open("symptom_model.pkl", "rb") as file:
    model = pickle.load(file)


# Symptoms used by ML model
SYMPTOMS = [
    "fever",
    "cough",
    "cold",
    "headache",
    "fatigue",
    "body_pain",
    "sore_throat",
    "nausea",
    "vomiting",
    "stomach_pain",
    "dizziness",
    "weakness"
]


# Emergency symptoms
EMERGENCY_SYMPTOMS = [
    "chest_pain",
    "shortness_of_breath"
]


# Health advice
HEALTH_ADVICE = {
    "Flu": [
        "Get plenty of rest and sleep.",
        "Drink enough water.",
        "Monitor your temperature.",
        "Eat nutritious food.",
        "Consult a doctor if symptoms persist."
    ],

    "Common Cold": [
        "Get adequate rest.",
        "Drink warm fluids.",
        "Stay hydrated.",
        "Maintain a healthy diet.",
        "Consult a doctor if symptoms worsen."
    ],

    "Migraine": [
        "Rest in a quiet environment.",
        "Drink enough water.",
        "Avoid headache triggers.",
        "Maintain regular sleep.",
        "Consult a doctor for severe headaches."
    ],

    "Throat Infection": [
        "Drink plenty of fluids.",
        "Try warm liquids for comfort.",
        "Get adequate rest.",
        "Avoid throat irritants.",
        "Consult a doctor if symptoms persist."
    ],

    "Gastrointestinal Infection": [
        "Drink enough fluids.",
        "Eat light food.",
        "Get adequate rest.",
        "Monitor vomiting and stomach pain.",
        "Seek medical advice if symptoms worsen."
    ]
}


# Database connection
def get_db():
    conn = sqlite3.connect("healthcare.db")
    conn.row_factory = sqlite3.Row
    return conn


# Initialize database
def init_db():
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symptoms TEXT,
            prediction TEXT,
            confidence TEXT,
            date_time TEXT
        )
    """)

    # Add user_id to existing history table if needed
    cursor.execute("PRAGMA table_info(history)")
    columns = [column["name"] for column in cursor.fetchall()]

    if "user_id" not in columns:
        cursor.execute(
            "ALTER TABLE history ADD COLUMN user_id INTEGER"
        )

    conn.commit()
    conn.close()


init_db()


# Login required decorator
def login_required(route_function):
    @wraps(route_function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to continue.", "warning")
            return redirect(url_for("login"))

        return route_function(*args, **kwargs)

    return wrapper


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Signup page
@app.route("/signup", methods=["GET", "POST"])
def signup():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("Please fill in all required fields.", "danger")
            return render_template("signup.html")

        if len(password) < 8:
            flash("Password must contain at least 8 characters.", "danger")
            return render_template("signup.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("signup.html")

        hashed_password = generate_password_hash(password)

        conn = get_db()

        try:
            conn.execute("""
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
            """, (name, email, hashed_password))

            conn.commit()

            flash("Account created successfully. Please login.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("This email is already registered.", "danger")

        finally:
            conn.close()

    return render_template("signup.html")


# Login page
@app.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("home"))

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()

        user = conn.execute("""
            SELECT * FROM users WHERE email = ?
        """, (email,)).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            flash("Welcome back!", "success")
            return redirect(url_for("home"))

        flash("Invalid email or password.", "danger")

    return render_template("login.html")


# Logout
@app.route("/logout")
@login_required
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("login"))


# Prediction page
@app.route("/predict", methods=["POST"])
@login_required
def predict():

    selected_symptoms = request.form.getlist("symptoms")

    # Keep only supported symptoms
    allowed_symptoms = SYMPTOMS + EMERGENCY_SYMPTOMS

    selected_symptoms = [
        symptom for symptom in selected_symptoms
        if symptom in allowed_symptoms
    ]

    if not selected_symptoms:
        return render_template(
            "result.html",
            prediction="No Symptoms Selected",
            confidence="N/A",
            symptoms="None",
            advice=[
                "Please select at least one symptom.",
                "Try again after selecting symptoms."
            ],
            emergency=False
        )

    # Emergency check
    emergency = any(
        symptom in selected_symptoms
        for symptom in EMERGENCY_SYMPTOMS
    )

    if emergency:
        return render_template(
            "result.html",
            prediction="Emergency Warning",
            confidence="N/A",
            symptoms=", ".join(selected_symptoms),
            advice=[
                "Seek emergency medical care immediately."
            ],
            emergency=True
        )

    # Convert symptoms into ML input
    input_data = [
        1 if symptom in selected_symptoms else 0
        for symptom in SYMPTOMS
    ]

    # Predict disease
    prediction = model.predict([input_data])[0]

    # Calculate confidence
    try:
        probabilities = model.predict_proba([input_data])
        confidence = round(max(probabilities[0]) * 100, 1)
    except Exception:
        confidence = "N/A"

    # Get health advice
    advice = HEALTH_ADVICE.get(
        str(prediction),
        [
            "Get adequate rest.",
            "Drink enough water.",
            "Monitor your symptoms.",
            "Maintain a healthy diet.",
            "Consult a healthcare professional."
        ]
    )

    symptoms_text = ", ".join(selected_symptoms)

    date_time = datetime.now().strftime(
        "%d-%m-%Y %I:%M %p"
    )

    # Save history for logged-in user
    conn = get_db()

    conn.execute("""
        INSERT INTO history
        (symptoms, prediction, confidence, date_time, user_id)
        VALUES (?, ?, ?, ?, ?)
    """, (
        symptoms_text,
        str(prediction),
        str(confidence),
        date_time,
        session["user_id"]
    ))

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        prediction=prediction,
        confidence=confidence,
        symptoms=symptoms_text,
        advice=advice,
        emergency=False
    )


# User-specific history page
@app.route("/history")
@login_required
def history():

    conn = get_db()

    rows = conn.execute("""
        SELECT * FROM history
        WHERE user_id = ?
        ORDER BY id DESC
    """, (session["user_id"],)).fetchall()

    conn.close()

    return render_template(
        "history.html",
        history=rows
    )


# Run Flask application
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=False
    )
