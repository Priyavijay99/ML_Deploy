import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
from textwrap import dedent

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🏥",
    layout="wide"
)

# --------------------------------------------------
# 2. Custom styling
# --------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp,
    .stApp input, .stApp textarea, .stApp button,
    .stApp select {
        font-family: 'Inter', Arial, sans-serif !important;
    }

    .stApp {
        background-color: #F0F6FC;
        color: #1E293B;
    }

    /* Streamlit widget labels: explicitly set dark, readable text */
    .stApp [data-testid="stWidgetLabel"] p,
    .stApp [data-testid="stWidgetLabel"] label,
    .stApp [data-testid="stWidgetLabel"] span,
    .stApp .stTextInput label,
    .stApp .stNumberInput label,
    .stApp .stSelectbox label,
    .stApp .stRadio label,
    .stApp [data-testid="stMarkdownContainer"] label,
    .stApp [data-testid="stMarkdownContainer"] p {
        color: #1E293B !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }

    /* Radio option labels */
    .stApp [data-testid="stRadio"] div[role="radiogroup"] label,
    .stApp [data-testid="stRadio"] div[role="radiogroup"] label p,
    .stApp [data-testid="stRadio"] div[role="radiogroup"] label span {
        color: #1E293B !important;
        opacity: 1 !important;
    }

    .main-title {
        background: linear-gradient(90deg, #075985, #0284C7);
        padding: 25px;
        border-radius: 15px;
        color: #FFFFFF !important;
        text-align: center;
        font-size: 32px;
        font-weight: 800;
    }

    .subtitle {
        text-align: center;
        color: #475569 !important;
        font-size: 17px;
        font-weight: 500;
        margin: 10px 0 25px 0;
    }

    .section-title {
        color: #075985 !important;
        font-size: 21px;
        font-weight: 700;
        padding-bottom: 10px;
    }

    .result-box {
        background-color: #FFFFFF;
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        border: 2px solid #0284C7;
        margin-top: 20px;
    }

    .result-box h2 {
        margin: 0 0 12px 0;
        font-size: 28px;
        font-weight: 800;
    }

    .result-box p {
        color: #475569 !important;
        font-size: 16px;
        margin: 0;
    }

    .footer {
        text-align: center;
        color: #64748B !important;
        padding: 20px;
        font-size: 13px;
    }

    div[data-testid="stForm"] {
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 22px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# 3. Load trained ML model
# --------------------------------------------------
@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "diab.pkl"

    if not model_path.exists():
        st.error(
            "Model file 'diab.pkl' was not found. "
            "Place it in the same folder as Diab_app.py."
        )
        st.stop()

    with model_path.open("rb") as model_file:
        return pickle.load(model_file)


model = load_model()

# --------------------------------------------------
# 4. Application heading
# --------------------------------------------------
st.markdown(
    """
    <div class="main-title">
        🏥 Diabetes Prediction System
    </div>
    <div class="subtitle">
        Enter Patient Details to Get a Machine Learning Prediction
    </div>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# 5. Patient information form
# --------------------------------------------------
st.markdown(
    '<div class="section-title">👤 Patient Information</div>',
    unsafe_allow_html=True
)

with st.form("diabetes_form"):
    patient_name = st.text_input(
        "Patient Name",
        placeholder="Enter patient name"
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📋 Medical Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"]
        )

        age = st.number_input(
            "Age",
            min_value=0.08,
            max_value=80.0,
            value=30.0,
            step=0.1
        )

        hypertension = st.radio(
            "Hypertension",
            ["No", "Yes"],
            horizontal=True
        )

        heart_disease = st.radio(
            "Heart Disease",
            ["No", "Yes"],
            horizontal=True
        )

    with col2:
        smoking_history = st.selectbox(
            "Smoking History",
            [
                "No Info",
                "current",
                "ever",
                "former",
                "never",
                "not current"
            ]
        )

        bmi = st.number_input(
            "BMI",
            min_value=10.01,
            max_value=95.69,
            value=25.0,
            step=0.1
        )

        hba1c = st.number_input(
            "HbA1c Level",
            min_value=3.5,
            max_value=9.0,
            value=5.5,
            step=0.1
        )

        blood_glucose = st.number_input(
            "Blood Glucose Level",
            min_value=80,
            max_value=300,
            value=140,
            step=1
        )

    st.markdown("---")

    submit = st.form_submit_button(
        "🔍 Predict Result",
        use_container_width=True
    )

# --------------------------------------------------
# 6. Preprocessing and prediction
# --------------------------------------------------
if submit:
    if not patient_name.strip():
        st.warning("Please enter the patient name.")
    else:
        gender_mapping = {
            "Female": 0,
            "Male": 1,
            "Other": 2
        }

        smoking_mapping = {
            "No Info": 0,
            "current": 1,
            "ever": 2,
            "former": 3,
            "never": 4,
            "not current": 5
        }

        input_data = pd.DataFrame([{
            "gender": gender_mapping[gender],
            "age": age,
            "hypertension": 1 if hypertension == "Yes" else 0,
            "heart_disease": 1 if heart_disease == "Yes" else 0,
            "smoking_history": smoking_mapping[smoking_history],
            "bmi": bmi,
            "HbA1c_level": hba1c,
            "blood_glucose_level": blood_glucose
        }])

        try:
            prediction = model.predict(input_data)

            st.markdown("---")
            st.subheader("📊 Prediction Report")
            st.write("**Patient Name:**", patient_name)

            if int(prediction[0]) == 1:
                result_title = "DIABETES"
                result_message = "The model predicted a positive result."
                result_color = "#DC2626"
            else:
                result_title = "NOT DIABETES"
                result_message = "The model predicted a negative result."
                result_color = "#16A34A"

            # dedent prevents indented HTML from being parsed as a code block.
            result_html = dedent(f"""
                <div class="result-box" style="border-color: {result_color};">
                    <h2 style="color: {result_color};">{result_title}</h2>
                    <p>{result_message}</p>
                </div>
            """)

            st.markdown(result_html, unsafe_allow_html=True)

            st.caption(
                "This is an educational machine-learning prediction, "
                "not a medical diagnosis. Consult a qualified healthcare "
                "professional for clinical assessment."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

# --------------------------------------------------
# 7. Footer
# --------------------------------------------------
st.markdown(
    """
    <div class="footer">
        Diabetes Prediction System | Powered by Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
