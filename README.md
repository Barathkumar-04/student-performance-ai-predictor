# 🎓 Student Performance AI Predictor

### Machine Learning-Based Student Academic Performance Prediction

An interactive Machine Learning application that predicts student academic performance using demographic, social, family, and academic-related information.

The project implements and compares two supervised Machine Learning classification algorithms: Logistic Regression and Random Forest.

---

## 📌 Project Overview

Student academic performance can be influenced by multiple factors, including previous grades, study habits, family background, school support, and lifestyle.

This project explores how Machine Learning can analyse these factors and predict whether a student is likely to pass or fail.

The application provides an interactive web interface where users can enter student information, generate predictions, and compare the results of two trained Machine Learning models.

---

## 🎯 Project Objectives

- Analyse student academic performance data.
- Identify relevant factors associated with academic outcomes.
- Develop supervised Machine Learning classification models.
- Compare Logistic Regression and Random Forest performance.
- Evaluate models using standard classification metrics.
- Build an interactive prediction application using Streamlit.
- Demonstrate how predictive analytics can support educational decision-making.

---

## 📊 Dataset

**Dataset:** Student Performance Dataset  
**Source:** UCI Machine Learning Repository  
**Subject:** Mathematics student performance

The dataset contains information relating to:

- Student demographics
- Family background
- School and educational support
- Study habits
- Social and lifestyle factors
- Previous academic grades
- Final mathematics grade

The mathematics dataset contains 395 student records and 33 attributes.

---

## 🤖 Machine Learning Models

### 1. Logistic Regression

Logistic Regression is a supervised classification algorithm used to estimate the probability of a student belonging to a particular performance category.

It provides a baseline classification model and supports probability-based predictions.

### 2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance and capture nonlinear relationships within the dataset.

It is used to compare predictive performance against Logistic Regression.

---

## 📈 Model Evaluation

The models are evaluated using the following performance metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted positive cases that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1 Score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two outcome classes |

Additional evaluation outputs include:

- Confusion matrices
- Classification reports
- ROC-AUC results
- Model comparison visualisations

---

## 🖥️ Application Features

The Streamlit application includes:

- Interactive student data input form
- Student academic performance prediction
- Logistic Regression prediction
- Random Forest prediction
- Prediction probability comparison
- Model performance dashboard
- Dataset overview and statistical summaries
- Model evaluation section
- Feature importance visualisation
- Model comparison charts

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and model evaluation |
| Streamlit | Interactive web application |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Joblib | Saving and loading trained models |
| Google Colab | Model development and experimentation |
| Visual Studio Code | Application development |
| Git and GitHub | Version control and project hosting |

---

## 📂 Project Structure

```text
student-performance-ai-predictor/
│
├── app.py
├── app copy.py
├── Student_Performance_AI_Predictor.ipynb
├── student-mat.csv
│
├── logistic_model.pkl
├── random_forest_model.pkl
│
├── classification_report.json
├── confusion_matrices.json
├── roc_results.json
│
├── README.md
└── requirements.txt
```

---

## 🚀 Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/Barathkumar-04/student-performance-ai-predictor.git
```

### Step 2: Navigate to the project folder

```bash
cd student-performance-ai-predictor
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 🔬 Research Significance

This project demonstrates the application of supervised Machine Learning in educational data analytics.

By comparing Logistic Regression and Random Forest, the project explores how different classification algorithms can be used to predict academic performance and support data-driven educational insights.

The application is intended as a predictive demonstration and should not be used as the sole basis for educational decisions.

---

## ⚠️ Disclaimer

Predictions are based on patterns learned from historical student data. They are estimates and do not guarantee an individual's future academic performance.

---

## 👨‍💻 Author

**Barath Kumar Janakiraman**

MSc Artificial Intelligence  
University of East London

---

## 📌 Project Status

Machine Learning model development, evaluation, and interactive Streamlit application completed. GitHub project repository established.
