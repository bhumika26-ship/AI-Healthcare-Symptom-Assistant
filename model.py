import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# Load dataset
data = pd.read_csv("symptoms.csv")

# Input and output
X = data["symptoms"]
y = data["disease"]


# Convert symptoms into numerical features
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)


# Train Machine Learning model
model = LogisticRegression()

model.fit(X_vectorized, y)


def predict_disease(symptoms):
    symptoms_vectorized = vectorizer.transform([symptoms])

    prediction = model.predict(symptoms_vectorized)

    return prediction[0]


def get_health_advice(disease):

    advice = {
        "Flu": "Take adequate rest, drink plenty of fluids, and monitor your symptoms.",
        "Common Cold": "Stay hydrated, take proper rest, and keep yourself warm.",
        "Migraine": "Rest in a quiet environment, stay hydrated, and avoid bright light.",
        "Food Poisoning": "Drink plenty of fluids and stay hydrated. Seek medical help if symptoms are severe.",
        "Allergy": "Avoid possible allergens and monitor your symptoms."
    }

    return advice.get(
        disease,
        "Please consult a healthcare professional for proper guidance."
    )