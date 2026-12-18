import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np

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
# PROFESSIONAL DASHBOARD STYLING
# --------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F5F7FB;
}

/* Main headings */
h1, [data-testid="stHeading"] h1 {
    color: #17365D !important;
    font-weight: 700;
}

h2, h3, [data-testid="stHeading"] h2,
[data-testid="stHeading"] h3 {
    color: #24476B !important;
    font-weight: 600;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E1E7EF;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #1F5A94;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

/* Button hover */
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #17436F;
    color: white;
    border: none;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #DCE3EC;
}

/* Success and information boxes */
[data-testid="stAlert"] {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR NAVIGATION
# --------------------------------

st.sidebar.title("🎓 Student AI Predictor")

st.sidebar.markdown("---")

st.sidebar.markdown("### Navigation")

st.sidebar.markdown("""
<a href="#dashboard-overview">🏠 Dashboard Overview</a><br><br>
<a href="#student-information">🎓 Student Prediction</a><br><br>
<a href="#confusion-matrix-evaluation">📊 Model Evaluation</a><br><br>
<a href="#feature-importance-analysis">🎯 Feature Importance</a><br><br>
<a href="#machine-learning-model-comparison">📈 Model Comparison</a>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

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
# MODEL PERFORMANCE METRICS
# --------------------------------

st.header("📊 Machine Learning Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Logistic Regression")

    st.metric("Accuracy", "87.34%")
    st.metric("Precision", "95.74%")
    st.metric("Recall", "84.91%")
    st.metric("F1 Score", "90.00%")

with col2:
    st.subheader("Random Forest")

    st.metric("Accuracy", "87.34%")
    st.metric("Precision", "95.74%")
    st.metric("Recall", "84.91%")
    st.metric("F1 Score", "90.00%")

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

 # --------------------------------
# CONFUSION MATRIX VISUALIZATION
# --------------------------------

st.divider()

st.header("📊 Confusion Matrix Evaluation")

# Load confusion matrix results
with open("confusion_matrices.json", "r") as file:
    confusion_results = json.load(file)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Logistic Regression")

    fig, ax = plt.subplots()

    ax.imshow(
        confusion_results["Logistic Regression"],
        cmap="Blues"
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_title("Logistic Regression Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                confusion_results["Logistic Regression"][i][j],
                ha="center",
                va="center"
            )

    st.pyplot(fig)
    plt.close(fig)


with col2:
    st.subheader("Random Forest")

    fig, ax = plt.subplots()

    ax.imshow(
        confusion_results["Random Forest"],
        cmap="Greens"
    )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_title("Random Forest Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                confusion_results["Random Forest"][i][j],
                ha="center",
                va="center"
            )

    st.pyplot(fig)
    plt.close(fig)  

    # --------------------------------
# FEATURE IMPORTANCE ANALYSIS
# --------------------------------

# --------------------------------
# FEATURE IMPORTANCE ANALYSIS
# --------------------------------

st.divider()

st.header("🎯 Feature Importance Analysis")

# Extract the Random Forest estimator from the pipeline
rf_pipeline = random_forest_model

rf_estimator = next(
    (
        step for step in rf_pipeline.named_steps.values()
        if hasattr(step, "feature_importances_")
    ),
    None
)

if rf_estimator is None:
    st.error("Random Forest estimator not found in the pipeline.")

else:
    # Get feature names after preprocessing
    try:
        feature_names = rf_pipeline[:-1].get_feature_names_out()
    except Exception:
        feature_names = [
            f"Feature {i}"
            for i in range(len(rf_estimator.feature_importances_))
        ]

    importance_values = rf_estimator.feature_importances_

    # Create feature importance DataFrame
    feature_importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    # Sort by importance
    feature_importance_df = feature_importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # Top 10 features
    top_features = feature_importance_df.head(10)

    st.subheader("Top 10 Important Features")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Student Features")
    ax.set_title("Top 10 Factors Influencing Student Performance")

    ax.invert_yaxis()

    st.pyplot(fig)
    plt.close(fig)

    # Display feature importance table
    st.subheader("Complete Feature Importance Scores")

    st.dataframe(
        feature_importance_df,
        use_container_width=True
    )

    # ==========================================
# EXPLAINABLE AI - SHAP ANALYSIS
# ==========================================

st.divider()

st.header("🧠 Explainable AI - SHAP Analysis")

st.write(
    "SHAP explains how student features influence the Random Forest "
    "model's prediction."
)

try:
    import shap

    # Select the trained Random Forest estimator
    rf_estimator = random_forest_model.steps[-1][1]

    # Get the preprocessed student input
    transformed_input = random_forest_model[:-1].transform(
    student_data)
    
    # Create SHAP explainer
    explainer = shap.TreeExplainer(rf_estimator)

    # Calculate SHAP values
    shap_values = explainer.shap_values(transformed_input)

    st.subheader("Feature Contribution to Prediction")

    if isinstance(shap_values, list):
        shap_values_to_plot = shap_values[-1]
    else:
        shap_values_to_plot = shap_values

    shap_values_to_plot = np.array(shap_values_to_plot)

    if shap_values_to_plot.ndim == 3:
        shap_values_to_plot = shap_values_to_plot[:, :, -1]

    shap_df = pd.DataFrame(
        shap_values_to_plot,
        columns=feature_names
    )

    st.bar_chart(
        shap_df.abs().mean().sort_values(ascending=False).head(10)
    )

    st.success("SHAP analysis completed successfully!")

except Exception as e:
    st.warning(f"SHAP analysis could not be generated: {e}")

# --------------------------------
# ROC CURVE AND AUC ANALYSIS
# --------------------------------

st.divider()

st.header("📈 ROC Curve and AUC Analysis")

# Load test data and predictions from the existing evaluation
# NOTE: We will use the saved evaluation data from Google Colab.

try:
    with open("roc_results (1).json", "r") as file:
        roc_results = json.load(file)

    fig, ax = plt.subplots(figsize=(9, 6))

    for model_name, results in roc_results.items():
        fpr = results["fpr"]
        tpr = results["tpr"]
        roc_auc = results["auc"]

        ax.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {roc_auc:.3f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

except FileNotFoundError:
    st.warning(
        "ROC results file not found. "
        "Please export roc_results.json from Google Colab."
    )

    # --------------------------------
# CLASSIFICATION REPORT
# --------------------------------

st.divider()

st.header("📋 Classification Report")

with open("classification_report.json", "r") as file:
    classification_results = json.load(file)

for model_name, report in classification_results.items():

    st.subheader(model_name)

    report_df = pd.DataFrame(report).transpose()

    report_df = report_df.round(3)

    st.dataframe(
        report_df,
        use_container_width=True
    )
    # --------------------------------
# MODEL COMPARISON VISUALISATION
# --------------------------------

st.divider()

st.header("📊 Machine Learning Model Comparison")

# Load classification results
with open("classification_report.json", "r") as file:
    classification_results = json.load(file)

# Load ROC results
with open("roc_results (1).json", "r") as file:
    roc_results = json.load(file)

# Extract evaluation metrics
comparison_data = []

for model_name, report in classification_results.items():

    comparison_data.append({
        "Model": model_name,
        "Accuracy": report["accuracy"],
        "Precision": report["weighted avg"]["precision"],
        "Recall": report["weighted avg"]["recall"],
        "F1 Score": report["weighted avg"]["f1-score"],
        "ROC-AUC": roc_results[model_name]["auc"]
    })

comparison_df = pd.DataFrame(comparison_data)

# Display comparison table
st.subheader("Model Performance Comparison")

st.dataframe(
    comparison_df.set_index("Model").style.format("{:.3f}"),
    use_container_width=True
)

# Create comparison chart
st.subheader("Performance Metrics Comparison")

chart_df = comparison_df.set_index("Model")

fig, ax = plt.subplots(figsize=(11, 6))

chart_df.plot(
    kind="bar",
    ax=ax,
    width=0.75
)

ax.set_title("Logistic Regression vs Random Forest")
ax.set_ylabel("Performance Score")
ax.set_xlabel("Machine Learning Models")
ax.set_ylim(0, 1.05)

ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=0)
plt.tight_layout()

st.pyplot(fig)

plt.close(fig)

# ==============================
# MODEL EVALUATION - CONFUSION MATRICES
# ==============================

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

st.markdown("---")
st.header("📊 Model Evaluation - Confusion Matrices")

st.write("Comparison of actual and predicted student performance on the test dataset.")

lr_cm = [[24, 2],
          [8, 45]]

rf_cm = [[24, 2],
         [8, 45]]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Logistic Regression")

    fig, ax = plt.subplots()

    ax.imshow(lr_cm, cmap="Blues")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Logistic Regression Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, lr_cm[i][j], ha="center", va="center")

    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("Random Forest")

    fig, ax = plt.subplots()

    ax.imshow(rf_cm, cmap="Greens")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Random Forest Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, rf_cm[i][j], ha="center", va="center")

    st.pyplot(fig)
    plt.close(fig)

st.success("Both models achieved 87.34% accuracy on the test dataset.")

st.markdown("---")
st.header("📊 Model Performance Comparison")

metrics = {
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Logistic Regression": [87.34, 95.74, 84.91, 90.00],
    "Random Forest": [87.34, 95.74, 84.91, 90.00]
}

metrics_df = pd.DataFrame(metrics)

st.bar_chart(
    metrics_df.set_index("Metric")
)

st.dataframe(metrics_df, use_container_width=True)

# ==========================================
# ROC CURVE ANALYSIS
# ==========================================

st.markdown("---")
st.header("📈 ROC Curve Analysis")

st.write(
    "ROC curves compare the ability of Logistic Regression "
    "and Random Forest to distinguish between Pass and Fail."
)

# ROC Curve Analysis

st.info(
    "ROC Curve analysis compares the ability of Logistic Regression "
    "and Random Forest to distinguish between Pass and Fail students."
)


# Load ROC-AUC results from Google Colab
import json
import os

import glob

project_folder = os.path.dirname(os.path.abspath(__file__))

roc_files = glob.glob(
    os.path.join(project_folder, "**", "roc_results*.json"),
    recursive=True
)

if roc_files:
    with open(roc_files[0], "r") as f:
        roc_results = json.load(f)

lr_auc = float(roc_results["Logistic Regression"]["auc"])
rf_auc = float(roc_results["Random Forest"]["auc"])

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Logistic Regression ROC-AUC",
        f"{lr_auc * 100:.2f}%"
    )

with col2:
    st.metric(
        "Random Forest ROC-AUC",
        f"{rf_auc * 100:.2f}%"
    )

st.bar_chart({
    "Model": ["Logistic Regression", "Random Forest"],
    "ROC-AUC": [lr_auc, rf_auc]
}, x="Model", y="ROC-AUC")

roc_file = "roc_results (1).json"
if os.path.exists(roc_file):

    with open(roc_file, "r") as f:
        roc_results = json.load(f)

    lr_auc = float(roc_results["Logistic Regression"]["auc"])
    rf_auc = float(roc_results["Random Forest"]["auc"])

    st.subheader("ROC-AUC Model Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Logistic Regression ROC-AUC",
            f"{lr_auc * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Random Forest ROC-AUC",
            f"{rf_auc * 100:.2f}%"
        )

    st.bar_chart({
        "Model": ["Logistic Regression", "Random Forest"],
        "ROC-AUC": [lr_auc, rf_auc]
    }, x="Model", y="ROC-AUC")

    if lr_auc > rf_auc:
        st.success(
            "Logistic Regression achieved a higher ROC-AUC score."
        )
    elif rf_auc > lr_auc:
        st.success(
            "Random Forest achieved a higher ROC-AUC score."
        )
    else:
        st.info("Both models achieved the same ROC-AUC score.")

else:
    st.warning("ROC results file not found. Please check the project folder.")