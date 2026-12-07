import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "disease_model.pkl"
SYMPTOMS_PATH = BASE_DIR / "symptoms.txt"

st.set_page_config(page_title="Disease Prediction System", page_icon="🩺", layout="centered")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run: python train_model.py")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    return bundle

bundle = load_model()
model = bundle["model"]
symptoms = bundle["symptoms"]
disease_descriptions = bundle["descriptions"]

st.title("🩺 Disease Prediction System")
st.caption("An educational machine-learning mini project")
st.write(
    "Select symptoms from the list below. The model will return demonstration "
    "predictions based on a **synthetic sample dataset**."
)

st.warning(
    "Educational demo only — this application is NOT a medical diagnostic tool. "
    "Its dataset and predictions are synthetic and have not been clinically validated. "
    "Do not use the results to make healthcare decisions."
)

selected = st.multiselect(
    "Select the symptoms you want to test:",
    options=symptoms,
    help="You can select more than one symptom."
)

if st.button("Predict", type="primary", use_container_width=True):
    if not selected:
        st.info("Please select at least one symptom.")
    else:
        row = pd.DataFrame(
            [[1 if symptom in selected else 0 for symptom in symptoms]],
            columns=symptoms
        )
        probabilities = model.predict_proba(row)[0]
        classes = model.classes_
        ranked = sorted(zip(classes, probabilities), key=lambda x: x[1], reverse=True)[:3]

        st.subheader("Demonstration model output")
        for disease, score in ranked:
            st.write(f"**{disease}**")
            st.progress(float(score))
            st.caption(f"Model score: {score * 100:.1f}% — not a real-world disease probability.")
            st.write(disease_descriptions.get(disease, ""))

        st.info(
            "These scores only describe how this model ranked labels in its synthetic "
            "training data. They do not estimate your actual chance of having a disease."
        )

st.divider()
st.subheader("About this project")
st.write(
    "This project demonstrates a basic supervised-learning classification workflow: "
    "symptom feature selection, model training, and prediction through a Streamlit interface."
)
st.caption("For learning and classroom demonstration only. Consult a qualified healthcare professional for health concerns.")
