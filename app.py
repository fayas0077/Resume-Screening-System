import streamlit as st
import joblib
from pathlib import Path
import re
import html
import io
import numpy as np

# ==========================================================
# RESUMEIQ - PREMIUM AI RESUME SCREENING
# ==========================================================

st.set_page_config(
    page_title="ResumeIQ | AI Resume Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = Path(__file__).with_name("resume_screening_model.joblib")


# ==========================================================
# HTML RENDERING HELPER
# Strips leading whitespace and blank lines from every line so
# Markdown never mistakes indented HTML for a code block.
# ==========================================================

def render_html(content):
    cleaned = "\n".join(
        line.strip()
        for line in content.strip().splitlines()
        if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


# ==========================================================
# PREMIUM CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #101B35;
    --blue: #315CE8;
    --text: #17243B;
    --muted: #68768D;
    --border: #E5EAF2;
    --background: #F5F7FB;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--background);
    color: var(--text);
}

.block-container {
    max-width: 1240px;
    padding-top: 2rem;
    padding-bottom: 2.5rem;
}

#MainMenu, footer {
    visibility: hidden;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #101B35, #1B3264 55%, #315CE8);
    border-radius: 24px;
    padding: 43px 46px;
    margin-bottom: 30px;
    box-shadow: 0 15px 40px rgba(22,42,92,.12);
}

.hero::before {
    content: "";
    position: absolute;
    width: 310px;
    height: 310px;
    border-radius: 50%;
    background: rgba(255,255,255,.055);
    right: -65px;
    top: -150px;
}

.hero-content {
    position: relative;
    z-index: 2;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255,255,255,.12);
    color: #FFFFFF !important;
    border: 1px solid rgba(255,255,255,.16);
    padding: 8px 13px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 20px;
}

.live-dot {
    width: 7px;
    height: 7px;
    background: #4FE0AE;
    border-radius: 50%;
    display: inline-block;
}

.eyebrow {
    color: #B9CCFF !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 14px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 0 0 12px 0;
}

.hero p {
    color: #DCE6FF !important;
    font-size: 15px;
    line-height: 1.8;
    max-width: 630px;
    margin: 0;
}

/* SECTION HEADINGS */

.section-label {
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.7px;
    color: #71809A !important;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.card-heading {
    color: #17243B !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 21px;
    font-weight: 800;
    margin-bottom: 6px;
}

.card-description {
    color: #68768D !important;
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 20px;
}

/* CARDS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF2 !important;
    border-radius: 18px !important;
    box-shadow: 0 7px 25px rgba(23,36,59,.035);
}

/* UPLOAD AREA */

[data-testid="stFileUploader"] {
    background: #F8FAFF;
    border: 1.5px dashed #AFC3F5;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stFileUploader"]:hover {
    border-color: #315CE8;
    background: #F1F5FF;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #17243B !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
}

/* STREAMLIT UPLOAD BUTTON */

[data-testid="stFileUploader"] button {
    background: #315CE8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
}

[data-testid="stFileUploader"] button:hover {
    background: #244BCB !important;
    color: #FFFFFF !important;
}

/* MAIN BUTTON */

.stButton > button {
    width: 100%;
    min-height: 49px;
    background: linear-gradient(110deg, #315CE8, #244BCB) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 11px !important;
    font-size: 14px !important;
    font-weight: 800 !important;
    box-shadow: 0 6px 15px rgba(49,92,232,.20);
    transition: all .2s ease;
}

.stButton > button:hover {
    background: #193B9E !important;
    color: #FFFFFF !important;
    transform: translateY(-2px);
}

.stButton > button:disabled {
    background: #C9D2E5 !important;
    color: #FFFFFF !important;
    box-shadow: none;
}

/* WORKFLOW */

.step {
    display: flex;
    align-items: flex-start;
    gap: 13px;
    margin: 19px 0;
}

.step-number {
    min-width: 32px;
    height: 32px;
    border-radius: 10px;
    background: #EDF3FF;
    color: #315CE8 !important;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 12px;
    font-weight: 800;
}

.step-content strong {
    color: #17243B !important;
    font-size: 13px;
    font-weight: 800;
}

.step-content p {
    color: #68768D !important;
    font-size: 12px;
    line-height: 1.6;
    margin: 4px 0 0 0;
}

/* CATEGORY CHIPS */

.chip-container {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-top: 14px;
    padding-bottom: 8px;
}

.chip {
    background: #F0F4FC;
    color: #40577F !important;
    padding: 6px 10px;
    border-radius: 7px;
    font-size: 11px;
    font-weight: 700;
}

/* UPLOAD SUCCESS */

.upload-success {
    background: #EDF8F4;
    border: 1px solid #D0EDE1;
    border-radius: 10px;
    padding: 12px 14px;
    margin: 12px 0;
    color: #087D61 !important;
    font-size: 12px;
    font-weight: 700;
}

.upload-success span {
    color: #55796D !important;
    font-weight: 500;
}

/* RESULT CARD */

.result-card {
    background: linear-gradient(125deg, #EAF1FF, #F5F8FF);
    border: 1px solid #D4E1FF;
    border-radius: 19px;
    padding: 30px;
    margin: 15px 0 20px 0;
}

.result-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    color: #087D61 !important;
    background: #E0F6EF;
    border: 1px solid #C5EBDD;
    border-radius: 30px;
    padding: 7px 11px;
    font-size: 10px;
    font-weight: 800;
    margin-bottom: 20px;
}

.result-label {
    color: #50668F !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.6px;
    margin-bottom: 12px;
}

.result-category {
    color: #193D91 !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 37px;
    line-height: 1.2;
    font-weight: 800;
    margin-bottom: 10px;
    overflow-wrap: anywhere;
}

.result-description {
    color: #50617F !important;
    font-size: 14px;
    line-height: 1.7;
    margin: 0;
}

/* MODEL NOTE */

.model-note {
    background: #F7F9FC;
    border: 1px solid #E3E9F2;
    border-left: 4px solid #315CE8;
    border-radius: 10px;
    padding: 14px 17px;
    color: #53627B !important;
    font-size: 12px;
    line-height: 1.8;
}

.model-note strong {
    color: #233B68 !important;
}

/* TEXT AREA */

[data-testid="stTextArea"] textarea {
    background: #F8FAFD !important;
    color: #17243B !important;
    border: 1px solid #DCE4EF !important;
    border-radius: 10px !important;
    font-size: 13px !important;
}

/* EXPANDER */

[data-testid="stExpander"] {
    border: 1px solid #E3E9F2 !important;
    border-radius: 12px !important;
    background: #FFFFFF !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #243653 !important;
    font-weight: 700;
}

/* DARK-THEME FIXES */

[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
    background: #FFFFFF !important;
    color: #243653 !important;
    border-radius: 12px;
}

[data-testid="stExpander"] summary:hover {
    background: #F5F8FF !important;
}

[data-testid="stExpander"] summary svg {
    color: #243653 !important;
    fill: #243653 !important;
}

[data-testid="stTextArea"] textarea:disabled {
    color: #17243B !important;
    -webkit-text-fill-color: #17243B !important;
    opacity: 1 !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background: #EDF8F4 !important;
    border: 1px solid #D0EDE1 !important;
    color: #087D61 !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) * {
    color: #087D61 !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background: #FFF8EB !important;
    border: 1px solid #F5DFA9 !important;
    color: #8A5A00 !important;
}

[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) * {
    color: #8A5A00 !important;
}

/* FOOTER */

.footer {
    text-align: center;
    padding: 30px 10px 8px;
    margin-top: 30px;
    border-top: 1px solid #E3E9F1;
}

.footer-brand {
    color: #243653 !important;
    font-size: 15px;
    font-weight: 800;
}

.footer-text {
    color: #8490A4 !important;
    font-size: 11px;
    margin-top: 7px;
    line-height: 1.8;
}

/* RESPONSIVE */

@media(max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 2rem;
    }

    .hero {
        padding: 28px 23px;
        border-radius: 18px;
    }

    .hero h1 {
        font-size: 35px;
    }

    .hero p {
        font-size: 13px;
    }

    .result-card {
        padding: 22px;
    }

    .result-category {
        font-size: 29px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL LOADING
# ==========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place it in the same folder as app.py."
        )

    return joblib.load(MODEL_PATH)


# ==========================================================
# RESUME EXTRACTION & VALIDATION
# ==========================================================

def extract_text(uploaded_file):

    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".pdf"):

        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw))

            return "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        except Exception as exc:
            raise ValueError(
                f"Could not read PDF. Details: {exc}"
            )

    if name.endswith(".docx"):

        try:
            from docx import Document

            doc = Document(io.BytesIO(raw))

            paragraphs = [p.text for p in doc.paragraphs]
            table_cells = [
                cell.text
                for table in doc.tables
                for row in table.rows
                for cell in row.cells
            ]

            return "\n".join(paragraphs + table_cells)

        except Exception as exc:
            raise ValueError(
                f"Could not read DOCX. Details: {exc}"
            )

    raise ValueError(
        "Unsupported file type. Upload a PDF or DOCX resume."
    )


def clean_text(text):
    return re.sub(r"\s+", " ", text).strip()


RESUME_SECTIONS = {
    "experience", "education", "skills", "summary", "objective",
    "projects", "certifications", "employment", "work history",
    "qualifications", "internship", "profile"
}

CODE_INDICATORS = {
    "def ", "import ", "public static", "#include", "console.log",
    "return ", "class ", "function ", "select ", "from "
}


def is_likely_resume(text):
    lower_text = text.lower()
    section_hits = sum(1 for kw in RESUME_SECTIONS if kw in lower_text)
    code_hits = sum(1 for kw in CODE_INDICATORS if kw in lower_text)
    has_email = bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", lower_text))
    has_phone = bool(re.search(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b|\+\d{1,3}", lower_text))

    # Reject if it looks heavily like source code / coding assignment without resume structure
    if code_hits >= 3 and section_hits < 2:
        return False

    return section_hits >= 2 or (section_hits >= 1 and (has_email or has_phone))


# ==========================================================
# HERO SECTION
# ==========================================================

render_html("""
<div class="hero">
    <div class="hero-content">

        <div class="hero-badge">
            <span class="live-dot"></span>
            AI-POWERED RECRUITMENT INTELLIGENCE
        </div>

        <div class="eyebrow">
            SMARTER HIRING STARTS HERE
        </div>

        <h1>
            ResumeIQ<span style="color:#8EADFF">.</span>
        </h1>

        <p>
            Transform resumes into actionable insights.
            Upload a candidate profile and let machine learning
            identify its most relevant professional category.
        </p>

    </div>
</div>
""")


# ==========================================================
# MAIN DASHBOARD
# ==========================================================

left, right = st.columns(
    [1.08, 0.92],
    gap="large"
)


# ==========================================================
# LEFT - UPLOAD RESUME
# ==========================================================

with left:

    with st.container(border=True):

        render_html("""
        <div class="section-label">CANDIDATE ANALYSIS</div>

        <div class="card-heading">
            Upload your resume
        </div>

        <div class="card-description">
            Upload a candidate's resume to discover
            the most relevant job category using AI.
        </div>
        """)

        uploaded = st.file_uploader(
            "Choose resume file",
            type=["pdf", "docx"],
            help=(
                "Text-based PDFs work best. "
                "Scanned image-only PDFs may require OCR."
            )
        )

        if uploaded is not None:

            file_size = len(uploaded.getvalue()) / 1024

            safe_filename = html.escape(uploaded.name)

            render_html(f"""
            <div class="upload-success">
                ✓ Resume uploaded successfully
                <br>
                <span>{safe_filename} · {file_size:.1f} KB</span>
            </div>
            """)

        render_html("""
        <div style="
            color:#7A879B;
            font-size:11px;
            line-height:1.8;
            margin:12px 0;
        ">
            PDF and DOCX supported
            <br>
            Text-based PDFs recommended.
            Scanned PDFs may require OCR.
        </div>
        """)

        run = st.button(
            "✦  Analyze Resume",
            disabled=(uploaded is None),
            use_container_width=True
        )


# ==========================================================
# RIGHT - WORKFLOW
# ==========================================================

with right:

    with st.container(border=True):

        render_html("""
        <div class="section-label">SIMPLE WORKFLOW</div>

        <div class="card-heading">
            How ResumeIQ works
        </div>

        <div class="card-description">
            A machine-learning workflow designed
            to simplify the initial resume screening process.
        </div>

        <div class="step">
            <div class="step-number">01</div>
            <div class="step-content">
                <strong>Upload resume</strong>
                <p>Submit a candidate resume in PDF or DOCX format.</p>
            </div>
        </div>

        <div class="step">
            <div class="step-number">02</div>
            <div class="step-content">
                <strong>Extract information</strong>
                <p>Extract readable text from the uploaded document.</p>
            </div>
        </div>

        <div class="step">
            <div class="step-number">03</div>
            <div class="step-content">
                <strong>AI classification</strong>
                <p>Process the text using TF-IDF and LinearSVC.</p>
            </div>
        </div>

        <div class="step">
            <div class="step-number">04</div>
            <div class="step-content">
                <strong>Review prediction</strong>
                <p>Display the predicted professional category.</p>
            </div>
        </div>

        <div style="
            height:1px;
            background:#E8EDF4;
            margin:22px 0;
        "></div>

        <div class="section-label">MODEL COVERAGE</div>

        <div style="
            color:#243653;
            font-size:14px;
            font-weight:800;
        ">
            24 Professional Categories
        </div>

        <div class="chip-container">
            <span class="chip">IT</span>
            <span class="chip">HR</span>
            <span class="chip">Finance</span>
            <span class="chip">Engineering</span>
            <span class="chip">Healthcare</span>
            <span class="chip">Sales</span>
            <span class="chip">Teaching</span>
            <span class="chip">And more</span>
        </div>
        """)


# ==========================================================
# ANALYSIS AND RESULTS
# ==========================================================

if run and uploaded is not None:

    st.markdown("---")

    render_html("""
    <div class="section-label">AI ANALYSIS</div>
    <div class="card-heading">Screening results</div>
    <div class="card-description">
        Your resume has been submitted for machine-learning analysis.
    </div>
    """)

    with st.spinner(
        "Extracting resume information and running AI classification..."
    ):

        try:

            resume_text = clean_text(
                extract_text(uploaded)
            )

            if len(resume_text) < 30:

                st.error(
                    "Very little text could be extracted. "
                    "Please upload a text-based PDF or DOCX. "
                    "Scanned PDFs may require OCR."
                )

            elif not is_likely_resume(resume_text):

                st.warning(
                    "This document does not appear to be a valid resume. "
                    "It looks like a general document or coding file. "
                    "Please upload a candidate CV containing standard resume "
                    "sections (such as Experience, Education, Skills, or Contact Details)."
                )

            else:

                pipeline = load_model()
                scores = pipeline.decision_function([resume_text])[0]
                best_idx = int(np.argmax(scores))
                best_score = float(scores[best_idx])

                if best_score < -0.5:

                    st.warning(
                        "Low relevance to known job categories. "
                        "The uploaded file does not strongly match any of the "
                        "24 professional resume categories. Please verify that "
                        "you uploaded a valid resume."
                    )

                else:

                    prediction = pipeline.classes_[best_idx]

                    safe_prediction = html.escape(
                        str(prediction).replace("-", " ").title()
                    )

                    render_html(f"""
                    <div class="result-card">

                        <div class="result-status">
                            <span class="live-dot"
                                  style="background:#0D9872"></span>
                            ANALYSIS COMPLETED
                        </div>

                        <div class="result-label">
                            PREDICTED JOB CATEGORY
                        </div>

                        <div class="result-category">
                            {safe_prediction}
                        </div>

                        <p class="result-description">
                            This category was identified from the
                            extracted content of the uploaded resume.
                        </p>

                    </div>
                    """)

                    render_html("""
                    <div class="model-note">
                        <strong>About this prediction</strong>
                        <br>
                        ResumeIQ uses a trained TF-IDF and LinearSVC
                        machine-learning pipeline. LinearSVC does not
                        provide calibrated prediction probabilities.
                        Therefore, this result represents the predicted
                        category, not a percentage confidence score.
                    </div>
                    """)

                    st.markdown("")

                    with st.expander(
                        "View extracted resume text"
                    ):

                        st.text_area(
                            "Extracted content",
                            resume_text,
                            height=250,
                            disabled=True,
                            label_visibility="collapsed"
                        )

                    st.success(
                        "Resume screening completed successfully."
                    )

        except FileNotFoundError as exc:
            st.error(str(exc))

        except ValueError as exc:
            st.error(str(exc))

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


# ==========================================================
# FOOTER
# ==========================================================

render_html("""
<div class="footer">

    <div class="footer-brand">
        ResumeIQ<span style="color:#315CE8">.</span>
    </div>

    <div class="footer-text">
        AI-assisted resume screening platform
        <br>
        Built with Python · Streamlit · TF-IDF · LinearSVC
        <br><br>
        Always review model predictions before making
        recruitment decisions.
    </div>

</div>
""")