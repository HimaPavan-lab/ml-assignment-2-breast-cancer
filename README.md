# Breast Cancer Classification - ML Assignment 2

## 1. Problem Statement

The objective of this project is to implement and compare multiple machine learning classification models on a breast cancer dataset. The goal is to evaluate and compare model performance using various evaluation metrics and deploy the models using Streamlit.

---

## 2. Dataset Description

The Breast Cancer dataset is a binary classification dataset.  
It contains features computed from digitized images of fine needle aspirates (FNA) of breast masses.

- Total instances: 569
- Total features: 30
- Target classes:
    0 → Malignant
    1 → Benign

The dataset was split into training and testing sets for evaluation.

---

## 3. Models Used

The following classification models were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Naive Bayes (Gaussian)
5. Random Forest (Ensemble)
6. XGBoost (Ensemble)

---

## 4. Model Evaluation Metrics Comparison

| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|-----------|----------|------|-----------|--------|-----|-----|
| Logistic Regression | 0.986 | 0.995 | 0.989 | 0.989 | 0.989 | 0.970 |
| Decision Tree | 0.972 | 0.974 | 0.989 | 0.967 | 0.978 | 0.941 |
| KNN | 0.993 | 1.000 | 0.989 | 1.000 | 0.994 | 0.985 |
| Naive Bayes | 0.986 | 0.999 | 0.978 | 1.000 | 0.989 | 0.970 |
| Random Forest | 0.986 | 0.999 | 1.000 | 0.978 | 0.989 | 0.971 |
| XGBoost | 0.986 | 0.999 | 1.000 | 0.978 | 0.989 | 0.971 |

---

## 5. Deployment

The application is deployed using Streamlit Community Cloud.

The app includes:

- CSV file upload option
- Model selection dropdown
- Evaluation metrics display
- Confusion matrix
- Classification report
- Download predictions feature

---

## 6. How to Run Locally

1. Install dependencies:
   pip install -r requirements.txt

2. Run the Streamlit app:
   streamlit run app.py
