import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# =========================
# Load Preloaded Dataset
# =========================
data = load_iris()

X = data.data
y = data.target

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
# Feature Scaling
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# =========================
# KNN Classifier
# =========================
model = KNeighborsClassifier(
    n_neighbors=5
)

model.fit(X_train_scaled, y_train)

# =========================
# Save Model & Scaler
# =========================
joblib.dump(model, "models/knn_classifier.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Model Saved Successfully")