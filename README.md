# 🎓 Student Performance AI Predictor

## Project Overview

The Student Performance AI Predictor is a machine learning application designed to predict students' academic performance using demographic, family, social and academic information.

The project uses two supervised machine learning algorithms — Logistic Regression and Random Forest — to classify students into two categories:

- Pass
- Fail

The application provides predictions, probability comparisons, model evaluation metrics and visualisations through an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Clean and prepare student academic and demographic data.
- Perform Exploratory Data Analysis (EDA).
- Identify factors influencing student academic performance.
- Develop and train machine learning classification models.
- Compare the performance of different algorithms.
- Evaluate models using appropriate classification metrics.
- Build an interactive application for student performance prediction.

## 📂 Dataset

**Dataset:** Student Performance Dataset – Mathematics (`student-mat.csv`)

**Source:** UCI Machine Learning Repository – Student Performance Dataset.

Dataset characteristics:
- Records: 395 students.
- Attributes: 33 columns.
- Target variable: Final Grade (G3).
- Classification output: Pass or Fail.

The dataset includes demographic, family, lifestyle and academic information.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualisation |
| Streamlit | Interactive web application |
| Joblib | Saving and loading trained models |
| Jupyter Notebook | Model development and experimentation |
| VS Code | Development environment |

## 🤖 Machine Learning Algorithms

### 1. Logistic Regression

Logistic Regression is a supervised classification algorithm used to estimate the probability of a student belonging to the Pass or Fail category.

### 2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a classification result.

Both algorithms are evaluated using the same test dataset.

## 📊 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve
- Area Under the Curve (AUC)

### Reported Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 87.34% | 87.34% |
| Precision (weighted) | 88.9% | 88.9% |
| Recall (weighted) | 87.3% | 87.3% |
| F1-score (weighted) | 87.6% | 87.6% |
| ROC-AUC | 94.85% | 93.00% |

These are the current recorded evaluation results from the project notebook.

## 📈 Key Features

- Interactive student information input form.
- Pass/Fail predictions from two ML models.
- Prediction probability comparison.
- Model agreement indicator.
- Dataset statistics dashboard.
- Confusion matrix visualisations.
- ROC curve and AUC comparison.
- Classification reports.
- Feature importance analysis.
- Model performance comparison.
- Sidebar navigation.

## 🏗️ Project Structure

```text
Student-Performance-AI-Predictor/
│
├── app.py
├── app copy.py
├── student-mat.csv
├── logistic_model.pkl
├── random_forest_model.pkl
├── confusion_matrices.json
├── classification_report.json
├── roc_results.json
├── Student_Performance_AI_Predictor.ipynb
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project folder

```bash
cd Student-Performance-AI-Predictor
```

### Step 3: Install dependencies

```bash
pip install streamlit pandas numpy scikit-learn matplotlib joblib
```

### Step 4: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🚀 Application Workflow

1. Load and explore the student dataset.
2. Clean and preprocess the data.
3. Train Logistic Regression and Random Forest models.
4. Evaluate model performance.
5. Save trained models using Joblib.
6. Load the models into the Streamlit application.
7. Enter student information.
8. Generate Pass/Fail predictions.
9. Compare model predictions and evaluation results.

## 🔍 Limitations

- Predictions depend on the quality and representativeness of the dataset.
- The dataset contains information from a particular educational context.
- Model performance may differ when applied to other student populations.
- Predictions should not be treated as guaranteed academic outcomes.
- The system should support, rather than replace, professional educational judgement.

## 🔮 Future Improvements

- Test the models on additional student datasets.
- Explore more advanced classification algorithms.
- Improve explainability using SHAP.
- Introduce additional student support recommendations.
- Deploy the application on a cloud platform.
- Evaluate model fairness across student groups.

## 👨‍💻 Project Information

**Project:** Student Performance AI Predictor

**Organisation:** CognoRise Infotech

**Internship:** Machine Learning Internship

**Category:** Artificial Intelligence and Machine Learning

## 📌 Conclusion

This project demonstrates how machine learning can be applied to educational data to identify patterns associated with student academic performance.

By comparing Logistic Regression and Random Forest, the project provides an interactive approach to student performance prediction and model evaluation.

The application demonstrates the practical integration of Python, machine learning and Streamlit.