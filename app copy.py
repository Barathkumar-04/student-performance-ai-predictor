import streamlit as st
import pandas as pd
import joblib

# LOAD TRAINED MODELS

@st.cache_resource
def load_models():
    logistic = joblib.load("logistic_model.pkl")
    random_forest = joblib.load("random_forest_model.pkl")

    return logistic, random_forest

logistic_model, random_forest_model = load_models()
# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Student Performance AI Predictor",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------
# LOAD TRAINED MODELS
# --------------------------------

@st.cache_data
def load_dataset():
    df = pd.read_csv("student-mat.csv")

    # Clean column names
    df.columns = df.columns.str.strip()

    return df

df = load_dataset()



# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("🎓 Student Performance AI Predictor")

st.markdown("""
Predict student academic performance using
Machine Learning algorithms.
""")

st.success("Both Machine Learning models loaded successfully!")

st.divider()

# --------------------------------
# MODEL SELECTION
# --------------------------------

st.subheader("Select Machine Learning Model")

model_choice = st.selectbox(
    "Choose your prediction model",
    ["Logistic Regression", "Random Forest"]
)

# --------------------------------
# STUDENT INFORMATION FORM
# --------------------------------

st.header("Student Information")

with st.form("student_prediction_form"):

    st.subheader("1. Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])

        sex = st.selectbox("Gender", ["F", "M"])

        age = st.number_input(
            "Age",
            min_value=15,
            max_value=22,
            value=17
        )

    with col2:
        address = st.selectbox("Address", ["U", "R"])

        famsize = st.selectbox("Family Size", ["GT3", "LE3"])

        Pstatus = st.selectbox("Parent Status", ["T", "A"])

    with col3:
        Medu = st.selectbox("Mother Education", [0, 1, 2, 3, 4])

        Fedu = st.selectbox("Father Education", [0, 1, 2, 3, 4])

    st.divider()

    st.subheader("2. Family Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

    with col2:
        reason = st.selectbox(
            "School Selection Reason",
            ["home", "reputation", "course", "other"]
        )

        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )

    with col3:
        famrel = st.slider("Family Relationship", 1, 5, 4)

        schoolsup = st.selectbox("School Support", ["yes", "no"])

        famsup = st.selectbox("Family Support", ["yes", "no"])

    st.divider()

    st.subheader("3. Academic Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        studytime = st.slider("Study Time", 1, 4, 2)

        failures = st.slider("Previous Failures", 0, 3, 0)

        traveltime = st.slider("Travel Time", 1, 4, 1)

    with col2:
        G1 = st.slider("First Period Grade (G1)", 0, 20, 10)

        G2 = st.slider("Second Period Grade (G2)", 0, 20, 10)

        absences = st.number_input(
            "Number of Absences",
            min_value=0,
            max_value=100,
            value=0
        )

    with col3:
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])

        activities = st.selectbox("Extra Activities", ["yes", "no"])

        nursery = st.selectbox("Attended Nursery", ["yes", "no"])

    st.divider()

    st.subheader("4. Lifestyle Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])

        internet = st.selectbox("Internet Access", ["yes", "no"])

    with col2:
        romantic = st.selectbox("Romantic Relationship", ["yes", "no"])

        freetime = st.slider("Free Time", 1, 5, 3)

    with col3:
        goout = st.slider("Going Out", 1, 5, 3)

        health = st.slider("Health Status", 1, 5, 3)

    col1, col2 = st.columns(2)

    with col1:
        Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)

    with col2:
        Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)

    submit = st.form_submit_button(
        "Predict Student Performance",
        use_container_width=True
    )

# --------------------------------
# PREDICTION AND MODEL COMPARISON
# --------------------------------

if submit:

    # Create student input DataFrame

    student_data = pd.DataFrame([{
        'school': school,
        'sex': sex,
        'age': age,
        'address': address,
        'famsize': famsize,
        'Pstatus': Pstatus,
        'Medu': Medu,
        'Fedu': Fedu,
        'Mjob': Mjob,
        'Fjob': Fjob,
        'reason': reason,
        'guardian': guardian,
        'traveltime': traveltime,
        'studytime': studytime,
        'failures': failures,
        'schoolsup': schoolsup,
        'famsup': famsup,
        'paid': paid,
        'activities': activities,
        'nursery': nursery,
        'higher': higher,
        'internet': internet,
        'romantic': romantic,
        'famrel': famrel,
        'freetime': freetime,
        'goout': goout,
        'Dalc': Dalc,
        'Walc': Walc,
        'health': health,
        'absences': absences,
        'G1': G1,
        'G2': G2
    }])

    st.divider()
    st.header("🤖 Model Comparison Results")

    # Logistic Regression prediction

    lr_prediction = logistic_model.predict(student_data)[0]

    lr_probabilities = logistic_model.predict_proba(student_data)[0]

    lr_classes = list(logistic_model.classes_)

    lr_confidence = (
        lr_probabilities[lr_classes.index(lr_prediction)] * 100
    )

    # Random Forest prediction

    rf_prediction = random_forest_model.predict(student_data)[0]

    rf_probabilities = random_forest_model.predict_proba(student_data)[0]

    rf_classes = list(random_forest_model.classes_)

    rf_confidence = (
        rf_probabilities[rf_classes.index(rf_prediction)] * 100
    )

    # Display predictions

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Logistic Regression")

        if lr_prediction == "Pass":
            st.success("🎉 Predicted: PASS")
        else:
            st.error("⚠️ Predicted: FAIL")

        st.metric(
            "Prediction Confidence",
            f"{lr_confidence:.2f}%"
        )

    with col2:

        st.subheader("Random Forest")

        if rf_prediction == "Pass":
            st.success("🎉 Predicted: PASS")
        else:
            st.error("⚠️ Predicted: FAIL")

        st.metric(
            "Prediction Confidence",
            f"{rf_confidence:.2f}%"
        )

    # Comparison table

    st.divider()
    st.subheader("Model Comparison Table")

    comparison = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],
        "Prediction": [
            lr_prediction,
            rf_prediction
        ],
        "Probability": [
            f"{lr_confidence:.2f}%",
            f"{rf_confidence:.2f}%"
        ]
    })

    st.dataframe(comparison, use_container_width=True)

    # Model agreement

    st.subheader("Model Agreement")

    if lr_prediction == rf_prediction:
        st.success("Both models agree on the prediction!")
    else:
        st.warning(
            "The models disagree. Further evaluation is recommended."
        )

    # Probability chart

    st.subheader("Prediction Probability Comparison")

    probability_df = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],
        "Fail": [
            lr_probabilities[lr_classes.index("Fail")] * 100,
            rf_probabilities[rf_classes.index("Fail")] * 100
        ],
        "Pass": [
            lr_probabilities[lr_classes.index("Pass")] * 100,
            rf_probabilities[rf_classes.index("Pass")] * 100
        ]
    })

    st.bar_chart(
        probability_df.set_index("Model")
    )

    st.info(
        "This is a machine learning prediction, "
        "not a guaranteed academic outcome."
    )

    # --------------------------------
# PROFESSIONAL DASHBOARD
# --------------------------------

st.divider()

st.header("📊 Dashboard Overview")

# Load original dataset

@st.cache_data
def load_dataset():
    return pd.read_csv("student-mat.csv")

df = load_dataset()

# Calculate performance statistics

total_students = len(df)

average_grade = df["G3"].mean()

pass_count = (df["G3"] >= 10).sum()

fail_count = (df["G3"] < 10).sum()

pass_percentage = (pass_count / total_students) * 100

# KPI Cards

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Students",
    total_students
)

col2.metric(
    "Average Final Grade",
    f"{average_grade:.2f}/20"
)

col3.metric(
    "Pass Rate",
    f"{pass_percentage:.2f}%"
)

col4.metric(
    "Failed Students",
    fail_count
)

st.divider()

# Student Performance Analysis

st.subheader("📈 Student Performance Analysis")

col1, col2 = st.columns(2)

with col1:

    st.write("### Pass vs Fail Distribution")

    performance_data = pd.DataFrame({
        "Students": [pass_count, fail_count]
    }, index=["Pass", "Fail"])

    st.bar_chart(performance_data)

with col2:

    st.write("### Final Grade Distribution")

    grade_distribution = (
        df["G3"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(grade_distribution)

st.divider()

# Academic Performance Summary

st.subheader("🎓 Academic Performance Summary")

col1, col2 = st.columns(2)

with col1:

    st.write("Average First Period Grade")

    st.metric(
        "G1 Average",
        f"{df['G1'].mean():.2f}"
    )

with col2:

    st.write("Average Second Period Grade")

    st.metric(
        "G2 Average",
        f"{df['G2'].mean():.2f}"
    )