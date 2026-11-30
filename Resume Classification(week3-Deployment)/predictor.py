import os
import joblib
import numpy as np
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_file(filename: str) -> str:
    """Locate .pkl files in predictor.py's folder, the root folder, or models/ subfolder."""
    candidate_paths = [
        os.path.join(BASE_DIR, filename),
        filename,
        os.path.join(BASE_DIR, "models", filename),
        os.path.join("models", filename),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not find '{filename}' in '{BASE_DIR}', root, or models/ folder."
    )


@st.cache_resource
def load_artifacts():
    """Load and cache the trained pipeline and label encoder once per session."""
    pipeline = joblib.load(_find_file("resume_classifier_pipeline.pkl"))
    label_encoder = joblib.load(_find_file("label_encoder.pkl"))
    return pipeline, label_encoder


def predict_resume(cleaned_text: str):
    """Return predicted role, confidence %, and probability dictionary for all 4 roles."""
    if not cleaned_text or not cleaned_text.strip():
        return "Unknown", 0.0, {}

    pipeline, le = load_artifacts()
    probs = pipeline.predict_proba([cleaned_text])[0]
    pred_idx = int(np.argmax(probs))

    predicted_role = le.inverse_transform([pred_idx])[0]
    confidence = round(float(probs[pred_idx]) * 100, 2)
    all_probs = {
        role: round(float(p) * 100, 2)
        for role, p in zip(le.classes_, probs)
    }

    return predicted_role, confidence, all_probs