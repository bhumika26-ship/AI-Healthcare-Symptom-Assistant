import pandas as pd
import pickle

from sklearn.ensemble import RandomForestClassifier


# ==========================================
# Symptoms
# ==========================================

symptoms = [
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


# ==========================================
# Training Data
# ==========================================

data = [

    # Flu
    [1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, "Flu"],
    [1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, "Flu"],
    [1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, "Flu"],
    [1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, "Flu"],
    [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, "Flu"],

    # Common Cold
    [0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, "Common Cold"],
    [0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, "Common Cold"],
    [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, "Common Cold"],
    [0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, "Common Cold"],
    [0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, "Common Cold"],

    # Migraine
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, "Migraine"],
    [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, "Migraine"],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, "Migraine"],
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, "Migraine"],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, "Migraine"],

    # Throat Infection
    [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, "Throat Infection"],
    [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, "Throat Infection"],
    [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, "Throat Infection"],
    [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, "Throat Infection"],
    [1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, "Throat Infection"],

    # Gastrointestinal Infection
    [1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, "Gastrointestinal Infection"],
    [0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, "Gastrointestinal Infection"],
    [1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, "Gastrointestinal Infection"],
    [0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, "Gastrointestinal Infection"],
    [1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, "Gastrointestinal Infection"]
]


# ==========================================
# Create DataFrame
# ==========================================

columns = symptoms + ["condition"]

df = pd.DataFrame(data, columns=columns)


# ==========================================
# Separate Features and Target
# ==========================================

X = df[symptoms]

y = df["condition"]


# ==========================================
# Create Random Forest Model
# ==========================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# ==========================================
# Train Model
# ==========================================

model.fit(X, y)


# ==========================================
# Save Model
# ==========================================

with open("symptom_model.pkl", "wb") as file:

    pickle.dump(model, file)


print("====================================")
print("Model trained successfully!")
print("====================================")
print("Total training records:", len(df))
print("Symptoms:", len(symptoms))
print("Diseases:", y.nunique())
print("Model: Random Forest")
print("Saved as: symptom_model.pkl")
print("====================================")