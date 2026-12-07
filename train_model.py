"""
Train an educational symptom-classification model on synthetic data.
The generated examples are fictional and are NOT clinical/medical data.
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).parent
RANDOM_SEED = 42

SYMPTOMS = [
    "fever", "cough", "sore_throat", "runny_nose", "sneezing",
    "headache", "body_pain", "fatigue", "nausea", "vomiting",
    "diarrhea", "stomach_pain", "itchy_eyes", "skin_rash",
    "burning_urination", "frequent_urination", "light_sensitivity"
]

# These symptom patterns are invented solely to demonstrate classification.
PATTERNS = {
    "Common Cold": ["cough", "sore_throat", "runny_nose", "sneezing", "fatigue"],
    "Flu-like Illness": ["fever", "cough", "body_pain", "headache", "fatigue"],
    "Allergy-like Pattern": ["sneezing", "runny_nose", "itchy_eyes", "skin_rash"],
    "Migraine-like Pattern": ["headache", "nausea", "light_sensitivity", "fatigue"],
    "Stomach Infection-like Pattern": ["nausea", "vomiting", "diarrhea", "stomach_pain", "fever"],
    "Urinary Symptom Pattern": ["burning_urination", "frequent_urination", "stomach_pain", "fever"],
}

DESCRIPTIONS = {
    "Common Cold": "Synthetic classroom label associated with cold-like symptom features.",
    "Flu-like Illness": "Synthetic classroom label associated with flu-like symptom features.",
    "Allergy-like Pattern": "Synthetic classroom label associated with allergy-like symptom features.",
    "Migraine-like Pattern": "Synthetic classroom label associated with headache-related features.",
    "Stomach Infection-like Pattern": "Synthetic classroom label associated with digestive symptom features.",
    "Urinary Symptom Pattern": "Synthetic classroom label associated with urinary symptom features.",
}

def make_dataset(samples_per_class=180):
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for label, core_symptoms in PATTERNS.items():
        core_indices = [SYMPTOMS.index(s) for s in core_symptoms]
        for _ in range(samples_per_class):
            row = np.zeros(len(SYMPTOMS), dtype=int)
            # Core features are likely, but not guaranteed, to appear.
            for idx in core_indices:
                row[idx] = int(rng.random() < 0.82)
            # Other features may appear as random noise.
            for idx in range(len(SYMPTOMS)):
                if idx not in core_indices:
                    row[idx] = int(rng.random() < 0.07)
            rows.append(list(row) + [label])

    columns = SYMPTOMS + ["label"]
    df = pd.DataFrame(rows, columns=columns)
    return df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

def main():
    df = make_dataset()
    df.to_csv(BASE_DIR / "synthetic_symptom_dataset.csv", index=False)

    X = df[SYMPTOMS]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=160,
        random_state=RANDOM_SEED,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Educational synthetic-data model")
    print(f"Test accuracy on synthetic holdout data: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, zero_division=0))

    bundle = {
        "model": model,
        "symptoms": SYMPTOMS,
        "descriptions": DESCRIPTIONS,
    }
    with open(BASE_DIR / "disease_model.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print("Saved disease_model.pkl and synthetic_symptom_dataset.csv")

if __name__ == "__main__":
    main()
