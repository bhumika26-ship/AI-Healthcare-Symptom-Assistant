
import os
import sqlite3
import pickle
import numpy as np
import datetime

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY", "change-this-secret-key-before-deployment"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get(
    "DATABASE_PATH",
    os.path.join(BASE_DIR, "healthcare.db")
)
MODEL_PATH = os.path.join(BASE_DIR, "symptom_model.pkl")

SYMPTOMS = [
    "fever", "cough", "cold", "headache",
    "fatigue", "body_pain", "sore_throat",
    "nausea", "vomiting", "stomach_pain",
    "dizziness", "weakness"
]

SYMPTOM_LABELS = {
    "fever": "Fever",
    "cough": "Cough",
    "cold": "Cold",
    "headache": "Headache",
    "fatigue": "Fatigue",
    "body_pain": "Body Pain",
    "sore_throat": "Sore Throat",
    "nausea": "Nausea",
    "vomiting": "Vomiting",
    "stomach_pain": "Stomach Pain",
    "dizziness": "Dizziness",
    "weakness": "Weakness"
}

# Load Machine Learning Model
with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


# DATABASE CONNECTION
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# DATABASE INITIALIZATION
def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symptoms TEXT,
            prediction TEXT,
            confidence TEXT,
            date_time TEXT,
            user_id INTEGER
        )
    """)

    # Add missing columns safely for older databases
    columns = [
        row["name"]
        for row in conn.execute("PRAGMA table_info(history)").fetchall()
    ]

    if "confidence" not in columns:
        conn.execute("ALTER TABLE history ADD COLUMN confidence TEXT")

    if "date_time" not in columns:
        conn.execute("ALTER TABLE history ADD COLUMN date_time TEXT")

    if "user_id" not in columns:
        conn.execute("ALTER TABLE history ADD COLUMN user_id INTEGER")

    conn.commit()
    conn.close()


init_db()


# LOGIN REQUIRED
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first.", "error")
            return redirect(url_for("login"))
        return func(*args, **kwargs)
    return wrapper


# HOME PAGE
@app.route("/")
@login_required
def home():
    return render_template(
        "index.html",
        name=session.get("name"),
        symptoms=SYMPTOM_LABELS
    )


# REGISTER PAGE
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or len(password) < 8:
            flash(
                "Enter valid details. Password must be at least 8 characters.",
                "error"
            )
            return render_template("register.html")

        conn = get_db()

        try:
            conn.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (
                    name,
                    email,
                    generate_password_hash(password)
                )
            )

            conn.commit()

            flash("Account created successfully! Please login.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Email already registered.", "error")

        finally:
            conn.close()

    return render_template("register.html")


# LOGIN PAGE
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()

        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session.clear()
            session["user_id"] = user["id"]
            session["name"] = user["name"]

            return redirect(url_for("home"))

        flash("Invalid email or password.", "error")

    return render_template("login.html")


# SYMPTOM PREDICTION
@app.route("/predict", methods=["POST"])
@login_required
def predict():

    selected = request.form.getlist("symptoms")

    if not selected:
        flash("Please select at least one symptom.", "error")
        return redirect(url_for("home"))

    if any(item not in SYMPTOMS for item in selected):
        flash("Invalid symptom selection.", "error")
        return redirect(url_for("home"))

    input_data = np.array([
        1 if symptom in selected else 0
        for symptom in SYMPTOMS
    ]).reshape(1, -1)

    prediction = str(model.predict(input_data)[0])

    selected_labels = [
        SYMPTOM_LABELS[item] for item in selected
    ]

    current_time = datetime.datetime.now().strftime(
        "%d-%m-%Y %I:%M %p"
    )

    # Save history using existing database columns
    conn = get_db()

    conn.execute(
        """
        INSERT INTO history
        (symptoms, prediction, confidence, date_time, user_id)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            ", ".join(selected_labels),
            prediction,
            None,
            current_time,
            session["user_id"]
        )
    )

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        prediction=prediction,
        selected=selected_labels
    )


# PREDICTION HISTORY
@app.route("/history")
@login_required
def history():

    conn = get_db()

    records = conn.execute(
        """
        SELECT id, symptoms, prediction, confidence, date_time
        FROM history
        WHERE user_id = ?
        ORDER BY id DESC
        """,
        (session["user_id"],)
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )


# LOGOUT
@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("login"))


# RUN APPLICATION
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5001))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
