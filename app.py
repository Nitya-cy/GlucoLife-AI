
import streamlit as st
import pandas as pd
import joblib
import os
import gdown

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

MODEL_PATH = "diabetes_pipeline.pkl"
MODEL_ID = "16LbODyQNAWMRxOdQUHKABIapKFvj1Dh5"


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 100000000:

        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)

        url = f"https://drive.google.com/uc?id={MODEL_ID}"

        downloaded_file = gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

        if downloaded_file is None:
            raise ValueError("Google Drive download failed.")

    if os.path.getsize(MODEL_PATH) < 100000000:
        raise ValueError("Downloaded file is incomplete. Check Google Drive sharing.")

    with open(MODEL_PATH, "rb") as file:
        first_bytes = file.read(20)

    if first_bytes.startswith(b"<!DOCTYPE") or first_bytes.startswith(b"<!doctype"):
        os.remove(MODEL_PATH)
        raise ValueError("Google Drive returned a login page instead of the model.")

    return joblib.load(MODEL_PATH)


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
        st.error(f"Could not load prediction model: {e}")


elif page == "Food Recommendation":
    st.header("🥗 AI Food Recommendation")

    food_df = pd.read_csv("food_final.csv")

    st.write("Find foods based on your dietary preferences.")

    food_type = st.selectbox(
        "Select Food Preference",
        ["All", "Vegetarian", "Non-Vegetarian"]
    )

    max_sugar = st.slider(
        "Maximum Sugar (g)",
        min_value=0.0,
        max_value=30.0,
        value=10.0
    )

    filtered_foods = food_df[
        food_df["Sugar"].notna() &
        (food_df["Sugar"] <= max_sugar)
    ]

    if food_type != "All":
        filtered_foods = filtered_foods[
            filtered_foods["Food_Type"] == food_type
        ]

    st.subheader("Recommended Foods")

    if not filtered_foods.empty:
        st.dataframe(
            filtered_foods[
                ["Food", "Category", "Food_Type", "Sugar",
                 "Calories", "Protein", "Fiber", "Carbs"]
            ],
            use_container_width=True
        )
        st.success(
            f"{len(filtered_foods)} food items match your filters."
        )
    else:
        st.warning("No foods match these filters.")


elif page == "Patient History":
    st.header("Patient History")
    st.info("Patient history module will be connected next.")

elif page == "Daily Progress":
    st.header("Daily Progress Dashboard")
    st.info("Daily progress module will be connected next.")
