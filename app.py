
import streamlit as st
import pandas as pd
import joblib
import os
import gdown
import sqlite3
import matplotlib.pyplot as plt
from datetime import datetime

# ==================================================
# PAGE CONFIGURATION
# ==================================================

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

# ==================================================
# FILE CONFIGURATION
# ==================================================

MODEL_PATH = "diabetes_pipeline.pkl"
MODEL_ID = "16LbODyQNAWMRxOdQUHKABIapKFvj1Dh5"
FOOD_FILE = "food_final.csv"
DB_FILE = "glucolife.db"


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

def init_database():

    conn = sqlite3.connect(DB_FILE)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS patient_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            bmi REAL,
            fasting_glucose REAL,
            post_meal_glucose REAL,
            hba1c REAL,
            prediction TEXT,
            confidence REAL,
            record_date TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_progress (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            record_date TEXT,
            fasting_glucose REAL NOT NULL,
            post_meal_glucose REAL,
            hba1c REAL NOT NULL,
            exercise_minutes INTEGER,
            food_details TEXT
        )
    """)

    conn.commit()
    conn.close()


init_database()


# ==================================================
# SAVE PATIENT HISTORY
# ==================================================

def save_patient_history(
    patient_id,
    age,
    gender,
    bmi,
    fasting,
    post_meal,
    hba1c,
    prediction,
    confidence
):

    conn = sqlite3.connect(DB_FILE)

    conn.execute("""
        INSERT INTO patient_history (
            patient_id,
            age,
            gender,
            bmi,
            fasting_glucose,
            post_meal_glucose,
            hba1c,
            prediction,
            confidence,
            record_date
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        patient_id,
        age,
        gender,
        bmi,
        fasting,
        post_meal,
        hba1c,
        prediction,
        confidence,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


# ==================================================
# FOOD DATA LOADER
# ==================================================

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
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    return df


# ==================================================
# MODEL LOADER
# ==================================================

@st.cache_resource
def load_model():

    if (
        not os.path.exists(MODEL_PATH)
        or os.path.getsize(MODEL_PATH) < 100000000
    ):

        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)

        url = f"https://drive.google.com/uc?id={MODEL_ID}"

        downloaded_file = gdown.download(
            url,
            MODEL_PATH,
            quiet=False
        )

        if downloaded_file is None:
            raise ValueError(
                "Google Drive download failed."
            )

    if os.path.getsize(MODEL_PATH) < 100000000:

        raise ValueError(
            "Downloaded model is incomplete. "
            "Check Google Drive sharing."
        )

    with open(MODEL_PATH, "rb") as file:
        first_bytes = file.read(20)

    if (
        first_bytes.startswith(b"<!DOCTYPE")
        or first_bytes.startswith(b"<!doctype")
    ):

        os.remove(MODEL_PATH)

        raise ValueError(
            "Google Drive returned a login page "
            "instead of the model."
        )

    return joblib.load(MODEL_PATH)


# ==================================================
# NAVIGATION
# ==================================================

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


# ==================================================
# HOME
# ==================================================

if page == "Home":

    st.header("Welcome!")

    st.write(
        "Your personal diabetes management dashboard."
    )

    st.info(
        "Use the navigation menu to explore "
        "the GlucoLife AI modules."
    )

    st.subheader("Available Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.write("🩺 Diabetes Risk Prediction")
        st.write("🥗 Food Recommendation")
        st.write("📋 Patient History")

    with col2:
        st.write("📊 Daily Progress")
        st.write("📈 Glucose Monitoring")


# ==================================================
# DIABETES RISK PREDICTION
# ==================================================

elif page == "Diabetes Risk Prediction":

    st.header("Diabetes Risk Prediction")

    try:

        pipeline = load_model()

        st.write("Enter patient details:")

        patient_id = st.text_input(
            "Patient ID",
            placeholder="Example: PAT001"
        )

        age = st.number_input(
            "Age",
            1,
            100,
            25
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        activity = st.number_input(
            "Physical Activity (minutes/week)",
            0,
            1000,
            150
        )

        family_history = st.selectbox(
            "Family History of Diabetes",
            ["No", "Yes"]
        )

        hypertension = st.selectbox(
            "Hypertension History",
            ["No", "Yes"]
        )

        bmi = st.number_input(
            "BMI",
            10.0,
            60.0,
            22.5
        )

        post_meal = st.number_input(
            "Post-meal Glucose (mg/dL)",
            40,
            500,
            120
        )

        hba1c = st.number_input(
            "HbA1c (%)",
            3.0,
            20.0,
            5.2
        )

        fasting = st.number_input(
            "Fasting Glucose (mg/dL)",
            40,
            500,
            90
        )

        if st.button("Predict Diabetes Risk"):

            if not patient_id.strip():

                st.warning(
                    "Please enter a Patient ID."
                )

            else:

                patient = pd.DataFrame([{
                    "age": age,
                    "gender": gender,
                    "physical_activity_minutes_per_week": activity,
                    "family_history_diabetes": (
                        1 if family_history == "Yes" else 0
                    ),
                    "hypertension_history": (
                        1 if hypertension == "Yes" else 0
                    ),
                    "bmi": bmi,
                    "glucose_postprandial": post_meal,
                    "hba1c": hba1c,
                    "glucose_fasting": fasting
                }])

                prediction = pipeline.predict(patient)[0]

                probabilities = pipeline.predict_proba(patient)[0]

                confidence = max(probabilities) * 100

                st.subheader("Prediction Result")

                if prediction == 1:

                    result = "Diabetes Detected"
                    st.error(result)

                else:

                    result = "Diabetes Not Detected"
                    st.success(result)

                st.write(
                    f"Model probability for predicted class: "
                    f"{confidence:.2f}%"
                )

                save_patient_history(
                    patient_id.strip(),
                    age,
                    gender,
                    bmi,
                    fasting,
                    post_meal,
                    hba1c,
                    result,
                    confidence
                )

                st.success(
                    "Patient prediction saved successfully!"
                )

                st.warning(
                    "This result is for educational demonstration only. "
                    "It is not a medical diagnosis. "
                    "Consult a healthcare professional."
                )

    except Exception as e:

        st.error(
            f"Could not load prediction model: {e}"
        )


# ==================================================
# FOOD RECOMMENDATION
# ==================================================

elif page == "Food Recommendation":

    st.header("🥗 AI Food Recommendation")

    try:

        food_df = load_food_data()

        st.write(
            "Get food recommendations based on "
            "your meal and food preference."
        )

        meal_categories = {

            "Breakfast": [
                "Dairy products",
                "Breads cereals fastfoodgrains",
                "Fruits A-F",
                "Fruits G-P",
                "Fruits R-Z",
                "Seeds and Nuts"
            ],

            "Lunch": [
                "Vegetables A-E",
                "Vegetables F-P",
                "Vegetables R-Z",
                "Meat Poultry",
                "Fish Seafood",
                "Breads cereals fastfoodgrains"
            ],

            "Dinner": [
                "Vegetables A-E",
                "Vegetables F-P",
                "Vegetables R-Z",
                "Meat Poultry",
                "Fish Seafood",
                "Soups"
            ],

            "Snacks": [
                "Fruits A-F",
                "Fruits G-P",
                "Fruits R-Z",
                "Dairy products",
                "Seeds and Nuts"
            ]
        }

        food_type = st.selectbox(
            "Select Food Preference",
            ["All", "Vegetarian", "Non-Vegetarian"]
        )

        meal_type = st.selectbox(
            "Select Meal",
            ["All", "Breakfast", "Lunch", "Dinner", "Snacks"]
        )

        top_n = st.slider(
            "Number of Recommendations",
            3,
            15,
            5
        )

        recommendation_df = food_df.copy()

        if "Food_Type" in recommendation_df.columns:

            recommendation_df = recommendation_df[
                recommendation_df["Food_Type"].isin(
                    ["Vegetarian", "Non-Vegetarian"]
                )
            ]

        if food_type != "All":

            recommendation_df = recommendation_df[
                recommendation_df["Food_Type"] == food_type
            ]

        def recommend_by_meal(meal, top_n=5):

            result = recommendation_df.copy()

            if meal != "All":

                categories = meal_categories[meal]

                result = result[
                    result["Category"].isin(categories)
                ]

            result = result[
                (result["Carbs_per100g"] <= 30)
                & (result["Calories_per100g"] <= 400)
            ]

            result = result.sort_values(
                by=["Carbs_per100g", "Fiber_per100g"],
                ascending=[True, False],
                na_position="last"
            )

            display_columns = [
                "Food",
                "Category",
                "Calories_per100g",
                "Carbs_per100g",
                "Fiber_per100g",
                "Protein_per100g",
                "Sugar_per100g"
            ]

            return result[display_columns].head(top_n)

        recommendations = recommend_by_meal(
            meal_type,
            top_n
        )

        st.subheader(
            f"Recommended Foods for {meal_type}"
        )

        if recommendations.empty:

            st.warning(
                "No matching foods found. "
                "Try another meal or food preference."
            )

        else:

            st.dataframe(
                recommendations.round(2),
                use_container_width=True
            )

        st.caption(
            "Nutritional values are shown per 100 g. "
            "Recommendations use carbohydrate and fibre ranking "
            "with basic calorie and carbohydrate filters. "
            "Missing sugar values are unknown, not zero. "
            "This is an educational recommendation system, "
            "not medical advice."
        )

    except Exception as e:

        st.error(
            f"Food recommendation error: {e}"
        )


# ==================================================
# PATIENT HISTORY
# ==================================================

elif page == "Patient History":

    st.header("📋 Patient History")

    st.write(
        "Search and view previously saved prediction records."
    )

    conn = sqlite3.connect(DB_FILE)

    history_df = pd.read_sql_query(
        """
        SELECT * FROM patient_history
        ORDER BY id DESC
        """,
        conn
    )

    conn.close()

    if history_df.empty:

        st.info(
            "No patient history records found. "
            "Make a prediction first."
        )

    else:

        patient_ids = sorted(
            history_df["patient_id"]
            .dropna()
            .unique()
            .tolist()
        )

        selected_id = st.selectbox(
            "Search Patient ID",
            patient_ids
        )

        patient_records = history_df[
            history_df["patient_id"] == selected_id
        ]

        st.subheader(
            f"Records for Patient ID: {selected_id}"
        )

        st.dataframe(
            patient_records.drop(columns=["id"]),
            use_container_width=True
        )

        st.metric(
            "Total Prediction Records",
            len(patient_records)
        )

        st.caption(
            "These records show previously saved model predictions. "
            "They are not confirmed medical diagnoses."
        )


# ==================================================
# DAILY PROGRESS
# ==================================================

elif page == "Daily Progress":

    st.header("📊 Daily Progress Dashboard")

    st.write(
        "Record daily glucose readings, exercise "
        "and food details to monitor progress."
    )

    # ----------------------------------------------
    # DAILY PROGRESS FORM
    # ----------------------------------------------

    with st.form("daily_progress_form"):

        patient_id = st.text_input(
            "Patient ID",
            placeholder="Enter your Patient ID"
        )

        fasting = st.number_input(
            "Fasting Glucose (mg/dL)",
            min_value=40.0,
            max_value=500.0,
            value=90.0
        )

        has_post_meal = st.checkbox(
            "Add post-meal glucose reading"
        )

        post_meal = None

        if has_post_meal:

            post_meal = st.number_input(
                "Post-meal Glucose (mg/dL)",
                min_value=40.0,
                max_value=500.0,
                value=120.0
            )

        hba1c = st.number_input(
            "HbA1c (%)",
            min_value=3.0,
            max_value=20.0,
            value=5.2
        )

        exercise = st.number_input(
            "Exercise Duration (minutes)",
            min_value=0,
            max_value=600,
            value=30
        )

        food_details = st.text_area(
            "Food Details",
            placeholder=(
                "Example: Breakfast - Idli, "
                "Lunch - Rice and vegetables"
            )
        )

        submitted = st.form_submit_button(
            "Save Daily Progress"
        )

    # ----------------------------------------------
    # SAVE DAILY PROGRESS
    # ----------------------------------------------

    if submitted:

        if not patient_id.strip():

            st.warning(
                "Please enter your Patient ID."
            )

        else:

            conn = sqlite3.connect(DB_FILE)

            conn.execute("""
                INSERT INTO daily_progress (
                    patient_id,
                    record_date,
                    fasting_glucose,
                    post_meal_glucose,
                    hba1c,
                    exercise_minutes,
                    food_details
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                patient_id.strip(),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                fasting,
                post_meal,
                hba1c,
                exercise,
                food_details
            ))

            conn.commit()
            conn.close()

            st.success(
                "Daily progress saved successfully!"
            )

    st.divider()

    # ----------------------------------------------
    # VIEW DAILY RECORDS
    # ----------------------------------------------

    st.subheader("Your Daily Records")

    search_id = st.text_input(
        "Enter Patient ID to view progress",
        key="progress_search"
    )

    if search_id.strip():

        conn = sqlite3.connect(DB_FILE)

        progress_df = pd.read_sql_query(
            """
            SELECT record_date,
                   fasting_glucose,
                   post_meal_glucose,
                   hba1c,
                   exercise_minutes,
                   food_details
            FROM daily_progress
            WHERE patient_id = ?
            ORDER BY record_date
            """,
            conn,
            params=(search_id.strip(),)
        )

        conn.close()

        if progress_df.empty:

            st.info(
                "No daily progress records found "
                "for this Patient ID."
            )

        else:

            st.dataframe(
                progress_df,
                use_container_width=True
            )

            st.metric(
                "Total Daily Records",
                len(progress_df)
            )

            # --------------------------------------
            # GLUCOSE PROGRESS CHART
            # --------------------------------------

            st.subheader("Glucose Progress Chart")

            progress_df["record_date"] = pd.to_datetime(
                progress_df["record_date"]
            )

            chart_df = progress_df.set_index(
                "record_date"
            )[
                [
                    "fasting_glucose",
                    "post_meal_glucose"
                ]
            ]

            chart_df = chart_df.rename(columns={
                "fasting_glucose": "Fasting Glucose",
                "post_meal_glucose": "Post-meal Glucose"
            })

            fig, ax = plt.subplots(figsize=(10, 5))

            ax.plot(
                chart_df.index,
                chart_df["Fasting Glucose"],
                marker="o",
                label="Fasting Glucose"
            )

            ax.plot(
                chart_df.index,
                chart_df["Post-meal Glucose"],
                marker="o",
                label="Post-meal Glucose"
            )

            ax.set_xlabel("Record Date")
            ax.set_ylabel("Glucose (mg/dL)")
            ax.set_title("Daily Glucose Monitoring")
            ax.legend()
            ax.grid(True)

            plt.xticks(rotation=45)
            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            st.caption(
                "This dashboard displays recorded measurements "
                "for monitoring purposes. It does not provide "
                "a medical diagnosis."
            )
