import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

from sklearn.preprocessing import StandardScaler


# Page title
st.title("Breast Cancer Classification - ML Models Comparison")

st.write("Upload a CSV file to test different trained models.")


# Load models
model_files = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "KNN": "model/knn.pkl",
    "Naive Bayes": "model/naive_bayes.pkl",
    "Random Forest": "model/random_forest.pkl",
    "XGBoost": "model/xgboost.pkl"
}


selected_model_name = st.selectbox("Select Model", list(model_files.keys()))

uploaded_file = st.file_uploader("Upload Test CSV File", type=["csv"])


if uploaded_file is not None:

    test_data = pd.read_csv(uploaded_file)

    st.write("Preview of Uploaded Data:")
    st.dataframe(test_data.head())

    model = joblib.load(model_files[selected_model_name])

    # Separate features and target
    if "diagnosis_label" in test_data.columns:
        X = test_data.drop("diagnosis_label", axis=1)
        y_true = test_data["diagnosis_label"]
    else:
        st.error("CSV must contain 'diagnosis_label' column.")
        st.stop()

    # Scaling for LR and KNN
    if selected_model_name in ["Logistic Regression", "KNN"]:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    # Metrics
    accuracy = accuracy_score(y_true, predictions)
    auc = roc_auc_score(y_true, probabilities)
    precision = precision_score(y_true, predictions)
    recall = recall_score(y_true, predictions)
    f1 = f1_score(y_true, predictions)
    mcc = matthews_corrcoef(y_true, predictions)

    st.subheader("Evaluation Metrics")

    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"],
        "Value": [accuracy, auc, precision, recall, f1, mcc]
    })

    st.table(metrics_df)

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_true, predictions)
    st.write(cm)

    st.subheader("Classification Report")
    st.text(classification_report(y_true, predictions))

    # Download predictions
    test_data["Predicted_Label"] = predictions
    csv_download = test_data.to_csv(index=False)

    st.download_button(
        label="Download Predictions CSV",
        data=csv_download,
        file_name="predictions_output.csv",
        mime="text/csv"
    )
