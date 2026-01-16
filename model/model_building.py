import pickle
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load dataset
data = load_breast_cancer()

X = data.data
y = data.target  # 0 = Malignant, 1 = Benign

# 2. Feature selection (only allowed features)
# Index mapping based on sklearn dataset
# radius_mean=0, texture_mean=1, perimeter_mean=2, area_mean=3, smoothness_mean=4
selected_features = [0, 1, 2, 3, 4]
X = X[:, selected_features]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Feature scaling (MANDATORY)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train model
model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

# 6. Evaluation
y_pred = model.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# 7. Save model + scaler
with open("breast_cancer_model.pkl", "wb") as f:
    pickle.dump((model, scaler), f)

print("Breast cancer model saved successfully.")
