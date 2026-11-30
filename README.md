# 📄 ResumeIQ — Automated NLP Resume Classifier

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7?logo=render&logoColor=black)

An end-to-end NLP & Machine Learning web application that automatically parses, cleans, and classifies `.pdf` and `.docx` resumes into four technical roles: **React Developer**, **SQL Developer**, **Workday**, and **PeopleSoft**.

🔗 **Live Web App:** [https://resume-classification-dsp691g4.onrender.com](https://resume-classification-dsp691g4.onrender.com)  
*(Note: Hosted on Render's free tier — initial load after 15 minutes of inactivity may take ~30–50 seconds to wake up.)*

---

## ✨ Key Features
- **Multi-Format Parsing:** Extracts text cleanly from `.pdf` (PyMuPDF) and `.docx` (python-docx) files with graceful error handling for corrupted or scanned files.
- **NLP Preprocessing Pipeline:** Lowercasing, URL/email/noise removal, NLTK stopword filtering, and WordNet lemmatization.
- **ML Classification & Telemetry:** Tuned TF-IDF + Logistic Regression pipeline outputting predicted role, confidence score, and full 4-class probability distribution.
- **Keyword Attribution:** Highlights the top matched domain keywords driving each prediction.
- **Batch Processing & CSV Export:** Upload multiple resumes at once, view batch KPI metrics, and download structured results as a `.csv` file.

---

## 📸 Screenshots

### Upload Interface
![Upload Interface](screenshots/home.png.jpg.png)

### Multi-File Batch Queue
![Batch Upload Queue](screenshots/results1.png.jpg.png)

### Batch KPI Summary & SQL Developer Prediction
![Batch KPI & SQL Result](screenshots/results2.png.jpg.png)

### Workday & React Developer Predictions
![Workday & React Results](screenshots/results3.png.jpg.png)

### PeopleSoft Prediction & Keyword Attribution
![PeopleSoft Result](screenshots/results4.png.jpg.png)

---

## 🗂️ Repository Structure
```text
Resume-Classification-DSP691G4/
├── Dataset/                                  # Raw & standardized resume dataset
├── Resume Classification(week1-EDA).ipynb    # Week 1: Text extraction & Exploratory Data Analysis
├── Resume Classification(week2-Model Building & Evaluation).ipynb  # Week 2: Model benchmarking & tuning
├── Resume Classification(week3-Deployment)/  # Week 3: Production FastAPI + Web Frontend
│   ├── main.py                               # FastAPI backend & /api/predict endpoint
│   ├── static/
│   │   └── index.html                        # Dark-mode SaaS frontend UI
│   ├── parser.py                             # PDF & DOCX text extraction module
│   ├── preprocess.py                         # NLTK text cleaning & lemmatization
│   ├── predictor.py                          # Model loader & inference helper
│   ├── insights.py                           # Keyword attribution & CSV export
│   ├── test_app.py                           # Automated edge-case & dependency tests
│   ├── resume_classifier_pipeline.pkl        # Trained TF-IDF + Logistic Regression pipeline
│   ├── label_encoder.pkl                     # Target role label encoder
│   └── requirements.txt                      # Deployment dependencies
├── screenshots/                              # App UI screenshots
└── README.md
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/avijeet2463/Resume-Classification-DSP691G4.git](https://github.com/avijeet2463/Resume-Classification-DSP691G4.git)
   cd "Resume-Classification-DSP691G4/Resume Classification(week3-Deployment)"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run automated tests (optional):**
   ```bash
   python test_app.py
   ```

4. **Start the local server:**
   ```bash
   uvicorn main:app --reload
   ```
   Open **`http://127.0.0.1:8000`** in your browser.

---

## 🛠️ Tech Stack
- **Backend:** FastAPI, Uvicorn, Python
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (ES6)
- **NLP & ML:** Scikit-Learn, NLTK, Pandas, NumPy, Joblib
- **Document Parsing:** PyMuPDF (`fitz`), `python-docx`
- **Deployment:** Render (Web Service)

---

## 👥 Project Team — DSP691 Group 4
- **Avijeet Mohapatra**
- **Pothuraju Akshayarani**
- **Paurnima Narayan Patil**
- **Safvan Yasim**
- **SIDHARTH K**
- **Sonal Dattatray Walunj**
- **Gangadhar V Gudimath**
