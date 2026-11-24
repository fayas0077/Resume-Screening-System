RESUMEIQ FRONTEND

Files:
- app.py: Streamlit frontend
- requirements.txt: Python dependencies

IMPORTANT:
Copy your existing resume_screening_model.joblib into this same folder.
The model is a TF-IDF + LinearSVC scikit-learn Pipeline trained with scikit-learn 1.6.1.
The requirements pin scikit-learn to 1.6.1 to match the saved model version.

Run locally:
1. Open a terminal in this folder.
2. Install dependencies:
   pip install -r requirements.txt
3. Start the app:
   streamlit run app.py
4. Open the local URL shown in the terminal (usually http://localhost:8501).

Notes:
- Supports text-based PDF and DOCX files.
- Scanned image-only PDFs need OCR; this frontend does not include OCR.
- LinearSVC does not expose predict_proba, so the app intentionally does not display a misleading confidence percentage.
- Treat predictions as decision support, not an automatic hiring decision.
