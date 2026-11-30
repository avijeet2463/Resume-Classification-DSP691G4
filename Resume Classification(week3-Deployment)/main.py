import io
import os
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from parser import extract_text
from preprocess import clean_text

app = FastAPI(title="Resume Classifier — DSP691")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load ML artifacts once at server startup
pipeline = joblib.load(os.path.join(BASE_DIR, "resume_classifier_pipeline.pkl"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

# Serve static frontend files
STATIC_DIR = os.path.join(BASE_DIR, "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class FileAdapter:
    """Adapts FastAPI UploadFile to match parser.extract_text()."""
    def __init__(self, name: str, raw_bytes: bytes):
        self.name = name
        self._stream = io.BytesIO(raw_bytes)

    def read(self):
        return self._stream.read()

    def seek(self, pos):
        self._stream.seek(pos)


def get_top_keywords(cleaned_text: str, predicted_role: str, top_k: int = 8):
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    role_idx = list(label_encoder.classes_).index(predicted_role)

    vec = tfidf.transform([cleaned_text])
    present_idx = vec.nonzero()[1]
    if len(present_idx) == 0:
        return []

    vals = np.asarray(vec[0, present_idx].todense()).ravel()
    contributions = vals * clf.coef_[role_idx, present_idx]
    top_order = np.argsort(contributions)[::-1][:top_k]
    return [str(feature_names[present_idx[i]]) for i in top_order if contributions[i] > 0]


@app.get("/")
def serve_home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/api/predict")
async def predict_resumes(files: list[UploadFile] = File(...)):
    results = []

    for f in files:
        raw_bytes = await f.read()
        raw_text, error = extract_text(FileAdapter(f.filename, raw_bytes))

        if error:
            results.append({"filename": f.filename, "error": error})
            continue

        cleaned = clean_text(raw_text)
        if not cleaned.strip():
            results.append({"filename": f.filename, "error": "No valid text left after cleaning."})
            continue

        probs = pipeline.predict_proba([cleaned])[0]
        pred_idx = int(np.argmax(probs))
        role = label_encoder.inverse_transform([pred_idx])[0]
        confidence = round(float(probs[pred_idx]) * 100, 2)

        all_probs = {
            cls: round(float(p) * 100, 2)
            for cls, p in zip(label_encoder.classes_, probs)
        }
        keywords = get_top_keywords(cleaned, role, top_k=8)

        results.append({
            "filename": f.filename,
            "role": role,
            "confidence": confidence,
            "probabilities": all_probs,
            "keywords": keywords,
            "error": None,
        })

    return {"results": results}