
import streamlit as st
import pandas as pd
import joblib
import os
import requests
import os
import gdown
import joblib

MODEL_PATH = "diabetes_pipeline.pkl"
MODEL_ID = "16LbODyQNAWMRxOdQUHKABIapKFvj1Dh5"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100000000:
        url = f"https://drive.google.com/uc?id={MODEL_ID}"

        gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100000000:
        raise ValueError("Model download failed. Please check Google Drive access.")

    return joblib.load(MODEL_PATH)
st.set_page_config(
    page_title="GlucoLife AI",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 GlucoLife AI")
st.subheader("AI-Based Diabetes Management System")

st.write(
    "Monitor diabetes risk, get food recommendations "
    "and track daily progress."
)

MODEL_FILE = "diabetes_pipeline.pkl"
MODEL_ID = "1f0bfcCindAKlzM-5A0nHg8Y1ycsHZjpB"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        url = f"https://drive.google.com/uc?export=download&id={MODEL_ID}"

        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        with open(MODEL_FILE, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

        
    file_size = os.path.getsize(MODEL_FILE)
    with open(MODEL_FILE, "rb") as f:
        first_bytes = f.read(200)

    st.write("Downloaded file size:", file_size, "bytes")
    st.write("First 200 bytes:", repr(first_bytes))

    raise ValueError("Download diagnostic completed. Model not loaded yet.")

    with open(MODEL_FILE, "rb") as f:
        first_bytes = f.read(100)

    st.write("Downloaded file starts with:", repr(first_bytes))
    st.write("Downloaded file size:", os.path.getsize(MODEL_FILE))

    return joblib.load(MODEL_FILE)


st.sidebar.title("Navigation")


page = st.sidebar.radio(
    "Select Module",
    [
        "Home",
        "Diabetes Risk Prediction",
        "Food Recommendation",
        "Patient History",
        "Daily Progress"
    ]
)

if page == "Home":
    st.header("Welcome!")
    st.write("Your personal diabetes management dashboard.")

elif page == "Diabetes Risk Prediction":

    st.header("Diabetes Risk Prediction")

    try:
        pipeline = load_model()

        st.write("Enter patient details:")

        age = st.number_input("Age", 1, 100, 25)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])

        activity = st.number_input(
            "Physical Activity (minutes/week)", 0, 1000, 150
        )

        family_history = st.selectbox(
            "Family History of Diabetes", ["No", "Yes"]
        )

        hypertension = st.selectbox(
            "Hypertension History", ["No", "Yes"]
        )

        bmi = st.number_input("BMI", 10.0, 60.0, 22.5)

        post_meal = st.number_input(
            "Post-meal Glucose (mg/dL)", 40, 500, 120
        )

        hba1c = st.number_input("HbA1c (%)", 3.0, 20.0, 5.2)

        fasting = st.number_input(
            "Fasting Glucose (mg/dL)", 40, 500, 90
        )

        if st.button("Predict Diabetes Risk"):

            patient = pd.DataFrame([{
                "age": age,
                "gender": gender,
                "physical_activity_minutes_per_week": activity,
                "family_history_diabetes": 1 if family_history == "Yes" else 0,
                "hypertension_history": 1 if hypertension == "Yes" else 0,
                "bmi": bmi,
                "glucose_postprandial": post_meal,
                "hba1c": hba1c,
                "glucose_fasting": fasting
            }])

            prediction = pipeline.predict(patient)[0]
            probabilities = pipeline.predict_proba(patient)[0]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("Diabetes Detected")
            else:
                st.success("Diabetes Not Detected")

            st.write(
                f"Model probability for predicted class: "
                f"{max(probabilities) * 100:.2f}%"
            )

            st.warning(
                "This result is for educational demonstration only. "
                "It is not a medical diagnosis. Consult a healthcare professional."
            )

    except Exception as e:
        st.exception(e)

elif page == "Food Recommendation":
    st.header("AI Food Recommendation")
    st.info("Food recommendation module will be connected next.")

elif page == "Patient History":
    st.header("Patient History")
    st.info("Patient history module will be connected next.")

elif page == "Daily Progress":
    st.header("Daily Progress Dashboard")
    st.info("Daily progress module will be connected next.")
