import numpy as np
import pandas as pd
from predictor import load_artifacts

def get_top_matched_keywords(cleaned_text, predicted_role, top_k=8):
    """Find the top keywords in this resume that pushed the model toward the predicted role."""
    pipeline, le = load_artifacts()
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    feature_names = np.array(tfidf.get_feature_names_out())
    role_idx = list(le.classes_).index(predicted_role)

    vec = tfidf.transform([cleaned_text])
    present_idx = vec.nonzero()[1]

    if len(present_idx) == 0:
        return []

    vals = np.asarray(vec[0, present_idx].todense()).ravel()
    contributions = vals * clf.coef_[role_idx, present_idx]

    top_order = np.argsort(contributions)[::-1][:top_k]
    return [feature_names[present_idx[i]] for i in top_order if contributions[i] > 0]

def build_batch_csv(results_list):
    """Convert batch prediction results into a downloadable UTF-8 CSV byte string."""
    df = pd.DataFrame(results_list)
    return df.to_csv(index=False).encode("utf-8")