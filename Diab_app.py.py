
import streamlit as st
import pandas as pd
import pickle

# ---------------------------------------
# 1. Page configuration
# ---------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🏥",
    layout="wide"
)

# ---------------------------------------
# 2. Custom CSS for attractive GUI
# ---------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F0F6FC;
}

.main-title {
    background: linear-gradient(90deg, #075985, #0284C7);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
    font-size: 32px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #475569;
    font-size: 17px;
    margin-top: 10px;
    margin-bottom: 25px;
}

.section-title {
    color: #075985;
    font-size: 21px;
    font-weight: bold;
    padding-bottom: 10px;
}

.result-box {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    border: 2px solid #0284C7;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #64748B;
    padding: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------
# 3. Load trained ML model
# ---------------------------------------

@st.cache_resource
def load_model():
    with open("diab.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()


# ---------------------------------------
# 4. Application heading
# ---------------------------------------

st.markdown("""
<div class="main-title">
    🏥 Diabetes Prediction System
</div>

<div class="subtitle">
    Enter Patient Details to Get a Machine Learning Prediction
</div>
""", unsafe_allow_html=True)


# ---------------------------------------
# 5. Patient information form
# ---------------------------------------

st.markdown(
    '<div class="section-title">👤 Patient Information</div>',
    unsafe_allow_html=True
)

with st.form("diabetes_form"):

    # Patient name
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
            value=30.0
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
            value=25.0
        )

        hba1c = st.number_input(
            "HbA1c Level",
            min_value=3.5,
            max_value=9.0,
            value=5.5
        )

        blood_glucose = st.number_input(
            "Blood Glucose Level",
            min_value=80,
            max_value=300,
            value=140
        )

    st.markdown("---")

    submit = st.form_submit_button(
        "🔍 Predict Result",
        use_container_width=True
    )


# ---------------------------------------
# 6. Preprocessing and prediction
# ---------------------------------------

if submit:

    if not patient_name.strip():

        st.warning("Please enter the patient name.")

    else:

        # Gender mapping
        gender_mapping = {
            "Female": 0,
            "Male": 1,
            "Other": 2
        }

        # Smoking history mapping
        smoking_mapping = {
            "No Info": 0,
            "current": 1,
            "ever": 2,
            "former": 3,
            "never": 4,
            "not current": 5
        }

        # Yes / No mapping
        hypertension_value = (
            1 if hypertension == "Yes" else 0
        )

        heart_disease_value = (
            1 if heart_disease == "Yes" else 0
        )

        # Create input DataFrame
        input_data = pd.DataFrame([{

            "gender": gender_mapping[gender],

            "age": age,

            "hypertension": hypertension_value,

            "heart_disease": heart_disease_value,

            "smoking_history": smoking_mapping[
                smoking_history
            ],

            "bmi": bmi,

            "HbA1c_level": hba1c,

            "blood_glucose_level": blood_glucose

        }])

        # Predict using trained model
        prediction = model.predict(input_data)

        # ---------------------------------------
        # 7. Display final result
        # ---------------------------------------

        st.markdown("---")

        st.subheader("📊 Prediction Report")

        st.write("**Patient Name:**", patient_name)

        if int(prediction[0]) == 1:

            st.markdown("""
            <div class="result-box"
                 style="border-color:#DC2626;">

                <h2 style="color:#DC2626;">
                    DIABETES
                </h2>

                <p style="color:#475569;">
                    The model predicted a positive result.
                </p>

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-box"
                 style="border-color:#16A34A;">

                <h2 style="color:#16A34A;">
                    NOT DIABETES
                </h2>

                <p style="color:#475569;">
                    The model predicted a negative result.
                </p>

            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "This is an educational machine-learning prediction, "
            "not a medical diagnosis."
        )


# ---------------------------------------
# 8. Footer
# ---------------------------------------

st.markdown("""
<div class="footer">
    Diabetes Prediction System | Powered by Machine Learning
</div>
""", unsafe_allow_html=True)