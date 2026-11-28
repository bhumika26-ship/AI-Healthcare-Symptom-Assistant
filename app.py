import os
from flask import Flask, render_template, request
import pickle
import sqlite3
from datetime import datetime

app = Flask(__name__)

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

# Initialize database
def init_db():
    conn = sqlite3.connect("healthcare.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symptoms TEXT,
            prediction TEXT,
            confidence TEXT,
            date_time TEXT
        )
    """)

    conn.commit()
    conn.close()


init_db()


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction page
@app.route("/predict", methods=["POST"])
def predict():

    selected_symptoms = request.form.getlist("symptoms")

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

    # Emergency symptoms
    emergency_symptoms = [
        "chest_pain",
        "shortness_of_breath"
    ]

    emergency = any(
        symptom in selected_symptoms
        for symptom in emergency_symptoms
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

    # Save history
    conn = sqlite3.connect("healthcare.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO history
        (symptoms, prediction, confidence, date_time)
        VALUES (?, ?, ?, ?)
    """, (
        symptoms_text,
        str(prediction),
        str(confidence),
        date_time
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


# History page
@app.route("/history")
def history():

    conn = sqlite3.connect("healthcare.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM history ORDER BY id DESC"
    )

    rows = cursor.fetchall()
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
