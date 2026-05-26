# app.py

import streamlit as st
import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="KNN Classification App",
    layout="wide"
)

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>

h1 {
    text-align: center;
    color: #1f4e79;
    font-size: 45px !important;
}

.stButton > button {
    width: 100%;
    height: 50px;
    font-size: 20px !important;
    border-radius: 10px;
}

div[data-baseweb="input"] input {
    font-size: 18px !important;
}

[data-testid="stMetricValue"] {
    font-size: 28px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Load Dataset
# =========================
data = load_iris()

X = data.data
y = data.target

feature_names = data.feature_names

# =========================
# Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Scaling
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Model
# =========================
model = KNeighborsClassifier(
    n_neighbors=5
)

model.fit(X_train_scaled, y_train)

# =========================
# Predictions
# =========================
y_pred = model.predict(X_test_scaled)

# =========================
# Metrics
# =========================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

# =========================
# Load Saved Model
# =========================
joblib.dump(model, "models/knn_classifier.pkl")
joblib.dump(scaler, "models/scaler.pkl")

model = joblib.load("models/knn_classifier.pkl")
scaler = joblib.load("models/scaler.pkl")

# =========================
# Title
# =========================
st.title("Iris Flower Classification")

st.write("""
K-Nearest Neighbors Classification using the 
preloaded Iris Dataset from Scikit-learn.
""")

# =========================
# Sidebar
# =========================
st.sidebar.header("Flower Measurements")

sepal_length = st.sidebar.number_input(
    "Sepal Length",
    value=5.1
)

sepal_width = st.sidebar.number_input(
    "Sepal Width",
    value=3.5
)

petal_length = st.sidebar.number_input(
    "Petal Length",
    value=1.4
)

petal_width = st.sidebar.number_input(
    "Petal Width",
    value=0.2
)

# =========================
# Prediction
# =========================
if st.sidebar.button("Predict Flower"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    classes = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    result = classes[prediction[0]]

    st.success(f"Predicted Flower: {result}")

# =========================
# Statistics Section
# =========================
st.subheader("Model Statistics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

with col3:
    st.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

with col4:
    st.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )

# =========================
# Dataset Preview
# =========================
df = pd.DataFrame(
    X,
    columns=feature_names
)

df["target"] = y

st.subheader("Dataset Preview")

st.dataframe(df.head(15))

# =========================
# Confusion Matrix
# =========================
cm = confusion_matrix(
    y_test,
    y_pred
)

cm_df = pd.DataFrame(
    cm,
    columns=["Setosa", "Versicolor", "Virginica"],
    index=["Setosa", "Versicolor", "Virginica"]
)

st.subheader("Confusion Matrix")

st.dataframe(cm_df)

# =========================
# Predictions Table
# =========================
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

st.subheader("Prediction Results")

st.dataframe(results.head(20))

# =========================
# Footer
# =========================
st.markdown("""
---
### Built with Streamlit & Scikit-learn
""")