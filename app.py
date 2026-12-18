import os
import sqlite3
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib
import gdown
import matplotlib.pyplot as plt

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DiaCare 360",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 DiaCare 360")
st.subheader("AI-Based Diabetes Management System")

st.write(
    "Monitor diabetes risk, get food recommendations "
    "and track daily progress."
)

# =====================================================
# FILE CONFIGURATION
# =====================================================

MODEL_PATH = "diabetes_pipeline.pkl"
MODEL_ID = "16LbODyQNAWMRxOdQUHKABIapKFvj1Dh5"
FOOD_FILE = "food_final.csv"
DB_FILE = "glucolife.db"

# =====================================================
# DATABASE INITIALIZATION
# =====================================================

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

# =====================================================
# SAVE PATIENT HISTORY
# =====================================================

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


# =====================================================
# FOOD DATA LOADER
# =====================================================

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


# =====================================================
# MODEL LOADER
# =====================================================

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
            raise ValueError("Google Drive download failed.")

    if os.path.getsize(MODEL_PATH) < 100000000:

        raise ValueError("Downloaded model is incomplete.")

    with open(MODEL_PATH, "rb") as file:
        first_bytes = file.read(20)

    if first_bytes.startswith((b"<!DOCTYPE", b"<!doctype")):

        os.remove(MODEL_PATH)

        raise ValueError(
            "Google Drive returned a login page instead of the model."
        )

    return joblib.load(MODEL_PATH)


# =====================================================
# NAVIGATION
# =====================================================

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


# =====================================================
# HOME
# =====================================================

if page == "Home":

    st.header("Welcome!")

    st.write(
        "Your personal diabetes management dashboard."
    )

    st.info(
        "Use the navigation menu to explore "
        "the DiaCare 360 modules."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("🩺 Diabetes Risk Prediction")
        st.write("🥗 Food Recommendation")
        st.write("📋 Patient History")

    with col2:
        st.write("📊 Daily Progress")
        st.write("📈 Glucose Monitoring")


# =====================================================
# DIABETES RISK PREDICTION
# =====================================================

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
            "Age", 1, 100, 25
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        activity = st.number_input(
            "Physical Activity (minutes/week)",
            0, 1000, 150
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
            "BMI", 10.0, 60.0, 22.5
        )

        post_meal = st.number_input(
            "Post-meal Glucose (mg/dL)",
            40, 500, 120
        )

        hba1c_input = st.text_input("HbA1c (%)", placeholder="Enter if available")
        hba1c = float(hba1c_input) if hba1c_input.strip() else None
        )

        fasting = st.number_input(
            "Fasting Glucose (mg/dL)",
            40, 500, 90
        )

        if st.button("Predict Diabetes Risk"):

            if not patient_id.strip():

                st.warning("Please enter a Patient ID.")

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

                confidence = float(
                    probabilities[int(prediction)] * 100
                )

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

# =====================================================
# FOOD RECOMMENDATION
# =====================================================

elif page == "Food Recommendation":

    st.header("🥗 AI Food Recommendation")

    try:

        import re

        food_df = load_food_data()

        required_columns = [
            "Food", "Category", "Food_Type",
            "Calories_per100g", "Carbs_per100g",
            "Fiber_per100g", "Protein_per100g"
        ]

        missing_columns = [
            col for col in required_columns if col not in food_df.columns
        ]

        if missing_columns:
            st.error("Missing CSV columns: " + ", ".join(missing_columns))
            st.stop()

        st.write(
            "Choose a meal and food preference. Foods are selected only "
            "from the food_final.csv dataset."
        )

        food_preference = st.selectbox(
            "Select Food Preference",
            ["All", "Vegetarian", "Non-Vegetarian"]
        )

        meal_type = st.selectbox(
            "Select Meal",
            ["Breakfast", "Lunch", "Dinner"]
        )

        top_n = st.slider("Number of foods per group", 1, 10, 4)

        portion_size = st.number_input(
            "Portion Size for Nutrition Estimate (grams)",
            min_value=1,
            max_value=1000,
            value=100,
            step=5
        )

        def normalize_text(value):
            return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()

        def classify_food_group(row):
            category = normalize_text(row.get("Category", ""))
            food = normalize_text(row.get("Food", ""))

            # Soups are classified first so ingredients mentioned in their
            # names (beans, peas, vegetables) do not override the soup group.
            if "soup" in food or "broth" in food or "soup" in category:
                return "Soups"

            # Sprouts are vegetables, not a pulse/protein serving.
            if "sprout" in food:
                return "Vegetables"

            # Animal protein and eggs.
            if any(term in category for term in ["meat poultry", "fish seafood"]):
                return "Protein"
            if re.search(r"\b(egg|eggs)\b", food):
                return "Protein"

            # Plant protein sources. Keep ordinary beans/sprouts in vegetable
            # categories unless they are clearly named as pulses/soy products.
            plant_protein_terms = [
                "lentil", "split pea", "split peas", "chickpea", "chick peas",
                "garbanzo", "soybean", "soybeans", "tofu", "tempeh",
                "kidney bean", "red kidney", "navy bean", "black bean",
                "pinto bean", "lima dry", "dry bean", "peanut"
            ]
            if any(term in food for term in plant_protein_terms):
                return "Protein"

            # Category-based groups.
            if any(term in category for term in ["bread", "cereal", "grain"]):
                return "Grains & Cereal Products"
            if any(term in category for term in ["dairy", "milk", "cheese"]):
                return "Dairy"
            if "fruit" in category:
                return "Fruits"
            if any(term in category for term in ["nut", "seed"]):
                return "Nuts and Seeds"
            if "vegetable" in category:
                return "Vegetables"

            # Name-based fallback for records with incomplete categories.
            if any(term in food for term in ["rice", "bread", "oat", "wheat", "millet", "corn", "pasta", "flour", "germ cereal"]):
                return "Grains & Cereal Products"
            if any(term in food for term in ["milk", "yogurt", "curd", "cheese", "paneer"]):
                return "Dairy"
            if any(term in food for term in ["apple", "banana", "orange", "grape", "fruit", "mango"]):
                return "Fruits"
            if any(term in food for term in ["almond", "cashew", "walnut", "pistachio", "seed"]):
                return "Nuts and Seeds"
            return "Other"

        food_df = food_df.copy()
        food_df["Food_Group"] = food_df.apply(classify_food_group, axis=1)

        # Include only clearly classified food types. "Needs Verification"
        # remains in the source file but is not automatically assigned.
        recommendation_df = food_df[
            food_df["Food_Type"].astype(str).str.strip().isin(
                ["Vegetarian", "Non-Vegetarian"]
            )
        ].copy()

        if food_preference != "All":
            recommendation_df = recommendation_df[
                recommendation_df["Food_Type"].astype(str).str.strip() == food_preference
            ].copy()

        meal_groups = {
            "Breakfast": ["Grains & Cereal Products", "Protein", "Dairy", "Fruits", "Nuts and Seeds"],
            "Lunch": ["Grains & Cereal Products", "Protein", "Vegetables"],
            "Dinner": ["Vegetables", "Protein", "Grains & Cereal Products", "Soups"]
        }

        selected_groups = meal_groups[meal_type]

        numeric_columns = [
            "Calories_per100g", "Carbs_per100g", "Fiber_per100g",
            "Protein_per100g", "Sugar_per100g"
        ]
        for col in numeric_columns:
            if col in recommendation_df.columns:
                recommendation_df[col] = pd.to_numeric(
                    recommendation_df[col], errors="coerce"
                )

        recommendation_df = recommendation_df[
            recommendation_df["Food_Group"].isin(selected_groups)
        ].copy()

        recommendation_df = recommendation_df.dropna(
            subset=["Calories_per100g", "Carbs_per100g"]
        )
        recommendation_df = recommendation_df[
            (recommendation_df["Calories_per100g"] >= 0)
            & (recommendation_df["Calories_per100g"] <= 600)
            & (recommendation_df["Carbs_per100g"] >= 0)
        ].copy()

        # Lower carbohydrate and higher fibre/protein values contribute
        # to a simple ranking score; this is not a medical prescription.
        if not recommendation_df.empty:
            carb_rank = recommendation_df["Carbs_per100g"].rank(pct=True, ascending=True)
            fiber_rank = recommendation_df["Fiber_per100g"].rank(pct=True, ascending=False).fillna(0.5)
            protein_rank = recommendation_df["Protein_per100g"].rank(pct=True, ascending=False).fillna(0.5)
            recommendation_df["Nutrition_Score"] = carb_rank + fiber_rank + protein_rank
            recommendation_df = recommendation_df.sort_values("Nutrition_Score")

        st.subheader(f"Recommended Food Groups for {meal_type}")

        group_foods = {}
        for group in selected_groups:
            group_df = recommendation_df[
                recommendation_df["Food_Group"] == group
            ].head(top_n).copy()
            group_foods[group] = group_df

            if not group_df.empty:
                st.markdown(f"**{group}**")
                group_df["Portion_g"] = portion_size

                portion_fields = {
                    "Calories_per100g": "Calories_per_portion",
                    "Carbs_per100g": "Carbs_per_portion",
                    "Fiber_per100g": "Fiber_per_portion",
                    "Protein_per100g": "Protein_per_portion",
                    "Sugar_per100g": "Sugar_per_portion"
                }
                for source_col, output_col in portion_fields.items():
                    if source_col in group_df.columns:
                        group_df[output_col] = group_df[source_col] * portion_size / 100

                display_columns = [
                    "Food", "Food_Type", "Portion_g",
                    "Calories_per_portion", "Carbs_per_portion",
                    "Fiber_per_portion", "Protein_per_portion",
                    "Sugar_per_portion"
                ]
                display_columns = [
                    col for col in display_columns if col in group_df.columns
                ]
                display_df = group_df[display_columns].copy()
                if "Sugar_per_portion" in display_df.columns:
                    display_df["Sugar_per_portion"] = display_df["Sugar_per_portion"].apply(
                        lambda value: "Not Available" if pd.isna(value) else round(float(value), 2)
                    )
                st.dataframe(
                    display_df.round(2) if "Sugar_per_portion" not in display_df.columns else display_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(f"No {group.lower()} foods were found for this preference in the dataset.")

        # Build a suggested combination using only foods found in the CSV.
        combination = []
        if meal_type == "Breakfast":
            required = ["Grains & Cereal Products", "Protein"]
            optional = ["Fruits", "Dairy", "Nuts and Seeds"]
        elif meal_type == "Lunch":
            required = ["Grains & Cereal Products", "Protein", "Vegetables"]
            optional = []
        else:
            required = ["Vegetables", "Protein"]
            optional = ["Grains & Cereal Products", "Soups"]

        for group in required:
            foods = group_foods.get(group)
            if foods is not None and not foods.empty:
                combination.append(str(foods.iloc[0]["Food"]))

        for group in optional:
            foods = group_foods.get(group)
            if foods is not None and not foods.empty:
                combination.append(str(foods.iloc[0]["Food"]))
                break

        st.divider()
        st.subheader("🍽️ Suggested Meal Combination")
        if combination:
            for item in combination:
                st.write(f"• {item}")
        else:
            st.warning("The dataset does not contain enough matching foods to form a combination for this selection.")

        missing_required = [
            group for group in required
            if group_foods.get(group) is None or group_foods[group].empty
        ]
        if missing_required:
            st.warning(
                "The following meal components are unavailable in the current "
                "dataset/filter: " + ", ".join(missing_required) + ". "
                "No foods have been invented or added."
            )

        st.caption(
            "Nutrition estimates use the dataset's per-100-g values and the "
            "selected portion size. Missing sugar values are unknown, not zero. "
            "Meal combinations are illustrative dataset-based suggestions, "
            "not clinically validated meal plans. Consult a registered dietitian "
            "for individual diabetes meal planning."
        )

        st.divider()

        # =============================================
        # FOOD NUTRITION CALCULATOR
        # =============================================

        st.subheader("🧮 Food Nutrition Calculator")
        st.write(
            "Search for a food name and enter the quantity "
            "to calculate its nutritional values."
        )

        food_names = sorted(
            food_df["Food"].dropna().astype(str).unique().tolist()
        )

        if not food_names:
            st.warning("No food names are available in food_final.csv.")
        else:
            selected_food = st.selectbox(
                "Search Food Name", food_names, key="nutrition_food_name"
            )
            calculator_portion = st.number_input(
                "Quantity (grams)",
                min_value=1.0,
                max_value=2000.0,
                value=100.0,
                step=5.0,
                key="nutrition_quantity"
            )

            if st.button("Calculate Nutrition"):
                selected_row = food_df[
                    food_df["Food"].astype(str) == selected_food
                ].iloc[0]

                nutrition_columns = [
                    ("Calories_per100g", "Calories", "kcal"),
                    ("Carbs_per100g", "Carbohydrates", "g"),
                    ("Fiber_per100g", "Fiber", "g"),
                    ("Protein_per100g", "Protein", "g"),
                    ("Fat_per100g", "Fat", "g"),
                    ("Sugar_per100g", "Sugar", "g")
                ]
                results = []
                for column, label, unit in nutrition_columns:
                    if column in selected_row.index and pd.notna(selected_row[column]):
                        value = float(selected_row[column]) * calculator_portion / 100
                        result = f"{value:.2f} {unit}"
                    else:
                        result = "Not available"
                    results.append({
                        "Nutrient": label,
                        f"Amount in {calculator_portion:g} g": result
                    })

                st.success(f"Nutrition estimate for {selected_food}")
                st.table(pd.DataFrame(results))
                st.caption(
                    "Values are estimates calculated using the nutritional "
                    "data available in your food dataset."
                )

    except Exception as e:
        st.error(f"Food recommendation error: {e}")

# =====================================================
# PATIENT HISTORY
# =====================================================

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
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Total Prediction Records",
            len(patient_records)
        )

        st.caption(
            "These records show previously saved model predictions. "
            "They are not confirmed medical diagnoses."
        )


# =====================================================
# DAILY PROGRESS
# =====================================================

elif page == "Daily Progress":

    st.header("📊 Daily Progress Dashboard")

    st.write(
        "Record daily glucose readings, exercise "
        "and food details to monitor progress."
    )

    # ---------------------------------------------
    # DAILY PROGRESS FORM
    # ---------------------------------------------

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

    # ---------------------------------------------
    # SAVE DAILY PROGRESS
    # ---------------------------------------------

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

    # ---------------------------------------------
    # VIEW DAILY RECORDS
    # ---------------------------------------------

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
                use_container_width=True,
                hide_index=True
            )

            st.metric(
                "Total Daily Records",
                len(progress_df)
            )

            # -------------------------------------
            # GLUCOSE PROGRESS CHART
            # -------------------------------------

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
