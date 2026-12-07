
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
FOOD_FILE = "food_final.csv"

@st.cache_data
def load_food_data():
    df = pd.read_csv(FOOD_FILE)

    numeric_columns = [
        "Grams", "Calories", "Protein", "Fat",
        "Sat.Fat", "Fiber", "Carbs", "Sugar",
        "Calories_per100g", "Protein_per100g",
        "Fat_per100g", "Sat.Fat_per100g",
        "Fiber_per100g", "Carbs_per100g",
        "Sugar_per100g"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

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



# --------------------------------------------------
# FOOD RECOMMENDATION
# --------------------------------------------------


elif page == "Food Recommendation":

    st.header("🥗 AI Food Recommendation")

    try:
        food_df = load_food_data()

        st.write(
            "Get food suggestions based on food preference, "
            "food category and nutritional values."
        )

        # Food preference
        food_type = st.selectbox(
            "Food Preference",
            ["All", "Vegetarian", "Non-Vegetarian"]
        )

        # Food category
        categories = sorted(
            food_df["Category"].dropna().astype(str).unique().tolist()
        )

        meal_type = st.selectbox(
            "Select Food Category",
            ["All"] + categories
        )

        top_n = st.slider(
            "Number of Recommendations",
            3, 15, 10
        )

        filtered = food_df.copy()

        # Exclude foods whose type needs verification
        if "Food_Type" in filtered.columns:
            filtered = filtered[
                filtered["Food_Type"].isin(
                    ["Vegetarian", "Non-Vegetarian"]
                )
            ]

        # Apply food preference
        if food_type != "All":
            filtered = filtered[
                filtered["Food_Type"] == food_type
            ]

        # Apply category filter
        if meal_type != "All":
            filtered = filtered[
                filtered["Category"].astype(str) == meal_type
            ]

        # Check required columns
        required_columns = [
            "Food", "Category", "Food_Type",
            "Grams", "Calories", "Protein",
            "Fiber", "Carbs", "Sugar"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in filtered.columns
        ]

        if missing_columns:
            st.error(
                "Missing columns in food dataset: "
                + ", ".join(missing_columns)
            )

        else:
            filtered = filtered.copy()

            # Convert nutritional columns to numeric
            numeric_columns = [
                "Grams", "Calories", "Protein",
                "Fiber", "Carbs", "Sugar"
            ]

            for col in numeric_columns:
                filtered[col] = pd.to_numeric(
                    filtered[col], errors="coerce"
                )

            # Remove invalid serving weights
            filtered = filtered[
                filtered["Grams"].notna()
                & (filtered["Grams"] > 0)
                & filtered["Food"].notna()
            ].copy()

            # Calculate nutrients per 100 g
            for col in [
                "Calories", "Protein", "Fiber", "Carbs"
            ]:
                per100_col = col + "_per100g"

                if per100_col not in filtered.columns:
                    filtered[per100_col] = (
                        filtered[col] / filtered["Grams"] * 100
                    )

            # Sugar is already recorded per 100 g
            filtered["Sugar_per100g"] = filtered["Sugar"]

            # Nutritional ranking
            # Missing sugar is not treated as zero.
            filtered["Recommendation_Score"] = (
                filtered["Fiber_per100g"].fillna(0) * 2
                + filtered["Protein_per100g"].fillna(0)
                - filtered["Carbs_per100g"].fillna(0) * 0.15
            )

            # Basic nutritional filters
            filtered = filtered[
                (filtered["Carbs_per100g"] <= 30)
                & (filtered["Calories_per100g"] <= 400)
            ]

            if filtered.empty:
                st.warning(
                    "No matching foods found. "
                    "Try selecting another food category or preference."
                )

            else:
                recommendations = filtered.sort_values(
                    by="Recommendation_Score",
                    ascending=False
                ).head(top_n)

                st.subheader("Recommended Foods")

                display_columns = [
                    "Food",
                    "Category",
                    "Food_Type",
                    "Calories_per100g",
                    "Protein_per100g",
                    "Fiber_per100g",
                    "Carbs_per100g",
                    "Sugar_per100g"
                ]

                st.dataframe(
                    recommendations[display_columns].round(2),
                    use_container_width=True
                )

                st.caption(
                    "Nutritional values are estimated per 100 g. "
                    "Foods are ranked using a simple nutritional score, "
                    "not a medically validated algorithm. "
                    "Missing sugar information is unknown, not zero. "
                    "Check food ingredients and allergens before eating."
                )

    except FileNotFoundError:
        st.error(
            "food_final.csv not found. "
            "Make sure the file is present in the GitHub repository."
        )

    except Exception as e:
        st.error(f"Food recommendation error: {e}")



elif page == "Patient History":
    st.header("Patient History")
    st.info("Patient history module will be connected next.")

elif page == "Daily Progress":
    st.header("Daily Progress Dashboard")
    st.info("Daily progress module will be connected next.")
