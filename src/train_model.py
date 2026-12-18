
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Load and clean the dataset
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "raw" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates()

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

X = df.drop("Class", axis=1)
y = df["Class"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# --------------------------------------------------
# 3. Split into training, validation and test sets
# --------------------------------------------------

X_train_temp, X_test, y_train_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_temp,
    y_train_temp,
    test_size=0.2,
    random_state=42,
    stratify=y_train_temp
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))


# --------------------------------------------------
# 4. Train Logistic Regression
# --------------------------------------------------

scaler = StandardScaler()

X_train_lr = scaler.fit_transform(X_train_temp)
X_test_lr = scaler.transform(X_test)

logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train_lr, y_train_temp)

lr_test_prob = logistic_model.predict_proba(X_test_lr)[:, 1]
lr_test_pred = (lr_test_prob >= 0.5).astype(int)


# --------------------------------------------------
# 5. Train Random Forest on training data
#    and select threshold using validation data
# --------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_val_prob = rf_model.predict_proba(X_val)[:, 1]

thresholds = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]

print("\nRandom Forest validation threshold comparison:")

for threshold in thresholds:
    val_pred = (rf_val_prob >= threshold).astype(int)

    precision = precision_score(y_val, val_pred)
    recall = recall_score(y_val, val_pred)
    f1 = f1_score(y_val, val_pred)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1-score: {f1:.4f}"
    )

# Selected using validation F1-score
selected_threshold = 0.40


# --------------------------------------------------
# 6. Retrain Random Forest on the full 80% training set
# --------------------------------------------------

final_rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

final_rf_model.fit(X_train_temp, y_train_temp)

rf_test_prob = final_rf_model.predict_proba(X_test)[:, 1]
rf_test_pred = (rf_test_prob >= selected_threshold).astype(int)


# --------------------------------------------------
# 7. Evaluate both models on the untouched test set
# --------------------------------------------------

def evaluate_model(model_name, y_true, y_pred, y_prob):
    print(f"\n{'=' * 50}")
    print(model_name)
    print("=" * 50)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nAccuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1-score:", f1_score(y_true, y_pred))
    print("Average Precision:", average_precision_score(y_true, y_prob))


evaluate_model(
    "Logistic Regression",
    y_test,
    lr_test_pred,
    lr_test_prob
)

evaluate_model(
    "Random Forest",
    y_test,
    rf_test_pred,
    rf_test_prob
)


# --------------------------------------------------
# 8. Display model comparison
# --------------------------------------------------

comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Logistic Regression": [
        accuracy_score(y_test, lr_test_pred),
        precision_score(y_test, lr_test_pred),
        recall_score(y_test, lr_test_pred),
        f1_score(y_test, lr_test_pred)
    ],
    "Random Forest": [
        accuracy_score(y_test, rf_test_pred),
        precision_score(y_test, rf_test_pred),
        recall_score(y_test, rf_test_pred),
        f1_score(y_test, rf_test_pred)
    ]
})

print("\nFinal Model Performance Comparison:")
print(comparison.to_string(index=False))


# --------------------------------------------------
# 9. Save trained models and scaler
# --------------------------------------------------

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(logistic_model, MODEL_DIR / "logistic_regression.pkl")
joblib.dump(final_rf_model, MODEL_DIR / "random_forest.pkl")
joblib.dump(scaler, MODEL_DIR / "standard_scaler.pkl")

print("\nModels and scaler saved successfully!")
