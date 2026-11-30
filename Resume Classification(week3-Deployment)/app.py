import pandas as pd
import streamlit as st
from parser import extract_text
from preprocess import clean_text
from predictor import predict_resume
from insights import get_top_matched_keywords, build_batch_csv

st.set_page_config(page_title="Resume Classifier — DSP691", page_icon="📄", layout="wide")

# Sidebar Instructions
with st.sidebar:
    st.title("📄 Resume Classifier")
    st.markdown("**Project 691 — Group 4**")
    st.write("Upload one or more `.pdf` or `.docx` resumes to classify them into:")
    st.markdown("- React Developer\n- SQL Developer\n- Workday\n- Peoplesoft Resume")
    st.info("Model: Tuned Logistic Regression + TF-IDF (Unigrams & Bigrams)")

st.title("Automated Resume Classification")
st.write("Upload resumes below to predict the job role, confidence score, and key matching skills.")

uploaded_files = st.file_uploader(
    "Upload Resume(s) (.pdf or .docx)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

if uploaded_files:
    batch_results = []

    for file in uploaded_files:
        raw_text, error = extract_text(file)

        if error:
            st.error(f"**{file.name}**: {error}")
            continue

        cleaned = clean_text(raw_text)
        role, conf, all_probs = predict_resume(cleaned)
        keywords = get_top_matched_keywords(cleaned, role, top_k=8)

        batch_results.append({
            "Filename": file.name,
            "Predicted Role": role,
            "Confidence (%)": conf,
            "Top Matched Keywords": ", ".join(keywords)
        })

        # Individual Resume Card
        with st.expander(f"📌 {file.name}  →  **{role}** ({conf}% confidence)", expanded=len(uploaded_files) == 1):
            col1, col2 = st.columns([1, 1.3])

            with col1:
                st.metric(label="Predicted Category", value=role, delta=f"{conf}% Confidence")
                if conf < 60:
                    st.warning("Low confidence — this resume may have hybrid skills. Manual review recommended.")
                st.markdown("**Top Matched Keywords:**")
                st.write(", ".join(f"`{kw}`" for kw in keywords) if keywords else "No strong keywords matched.")

            with col2:
                prob_df = pd.DataFrame({
                    "Role": list(all_probs.keys()),
                    "Confidence (%)": list(all_probs.values())
                }).set_index("Role")
                st.bar_chart(prob_df)

    # Batch Summary & CSV Download (Person 5 feature)
    if batch_results:
        st.divider()
        st.subheader("📊 Batch Classification Summary")
        summary_df = pd.DataFrame(batch_results)
        st.dataframe(summary_df, use_container_width=True)

        csv_bytes = build_batch_csv(batch_results)
        st.download_button(
            label="⬇️ Download Results as CSV",
            data=csv_bytes,
            file_name="resume_predictions.csv",
            mime="text/csv"
        )