from flask import Flask, render_template, request, redirect
import pickle
import sqlite3
from datetime import datetime

app = Flask(__name__)

# Load trained ML model
with open("symptom_model.pkl", "rb") as file:
    model = pickle.load(file)


# Symptoms used by the ML model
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


# Disease-specific educational health advice
HEALTH_ADVICE = {

    "Flu": [
        "Get plenty of rest and sleep.",
        "Drink enough water and stay hydrated.",
        "Monitor your temperature and symptoms.",
        "Eat light and nutritious food.",
        "If symptoms become severe or persistent, consult a healthcare professional."
    ],

    "Common Cold": [
        "Get adequate rest and sleep.",
        "Drink warm fluids and stay hydrated.",
        "Keep yourself comfortable and avoid excessive exertion.",
        "Maintain a healthy and balanced diet.",
        "Consult a healthcare professional if symptoms become severe or persistent."
    ],

    "Migraine": [
        "Rest in a quiet and comfortable environment.",
        "Stay hydrated by drinking enough water.",
        "Avoid known triggers if they worsen your symptoms.",
        "Maintain regular sleep and meal schedules.",
        "Seek professional medical advice if headaches are severe, unusual, or persistent."
    ],

    "Throat Infection": [
        "Drink plenty of fluids to stay hydrated.",
        "Warm liquids may help keep the throat comfortable.",
        "Get adequate rest and sleep.",
        "Avoid activities that make your throat discomfort worse.",
        "Consult a healthcare professional if symptoms are severe or persistent."
    ],

    "Gastrointestinal Infection": [
        "Drink enough fluids to help prevent dehydration.",
        "Eat light and easily tolerated foods.",
        "Get adequate rest.",
        "Monitor symptoms such as vomiting or stomach pain.",
        "Seek medical advice if symptoms are severe or signs of dehydration occur."
    ]
}


# Initialize SQLite database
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


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    selected_symptoms = request.form.getlist("symptoms")


    # No symptoms selected
    if not selected_symptoms:

        return render_template(
            "result.html",
            prediction="No Symptoms Selected",
            confidence="N/A",
            symptoms="None",
            advice=[
                "Please select at least one symptom.",
                "Then try checking your symptoms again."
            ],
            emergency=False
        )


    # Emergency symptoms
    emergency_symptoms = [
        "chest_pain",
        "shortness_of_breath"
    ]


    # Check emergency symptoms
    emergency = any(
        symptom in selected_symptoms
        for symptom in emergency_symptoms
    )


    # Emergency warning
    if emergency:

        symptoms_text = ", ".join(selected_symptoms)

        return render_template(
            "result.html",
            prediction="Emergency Warning",
            confidence="N/A",
            symptoms=symptoms_text,
            advice=[],
            emergency=True
        )


    # Convert selected symptoms into ML input
    input_data = []

    for symptom in SYMPTOMS:

        if symptom in selected_symptoms:
            input_data.append(1)

        else:
            input_data.append(0)


    # Make prediction
    prediction = model.predict([input_data])[0]


    # Calculate confidence
    try:

        probabilities = model.predict_proba([input_data])

        confidence = max(probabilities[0]) * 100

        confidence = round(confidence, 1)

    except Exception:

        confidence = "N/A"


    # Get disease-specific advice
    advice = HEALTH_ADVICE.get(
        str(prediction),
        [
            "Get adequate rest and sleep.",
            "Drink enough water and stay hydrated.",
            "Monitor your symptoms regularly.",
            "Maintain a healthy and balanced diet.",
            "Consult a healthcare professional if symptoms become severe or persistent."
        ]
    )


    # Convert symptoms to text
    symptoms_text = ", ".join(selected_symptoms)


    # Current date and time
    date_time = datetime.now().strftime(
        "%d-%m-%Y %I:%M %p"
    )


    # Save prediction to database
    conn = sqlite3.connect("healthcare.db")

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO history
        (symptoms, prediction, confidence, date_time)
        VALUES (?, ?, ?, ?)
    """, (
        symptoms_text,
        prediction,
        confidence,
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
        emergency=emergency
    )


# History page
@app.route("/history")
def history():

    conn = sqlite3.connect("healthcare.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM history ORDER BY date_time DESC")
    rows = cursor.fetchall()

    conn.close()

    return render_template("history.html", history=rows)