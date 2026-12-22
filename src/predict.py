from pathlib import Path
import joblib
import pandas as pd

# Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Define the model file path
MODEL_PATH = PROJECT_DIR / "models" / "random_forest.pkl"

# Load the trained Random Forest model
model = joblib.load(MODEL_PATH)

# Define the prediction threshold
THRESHOLD = 0.40

# Read transaction data from a CSV file
input_path = PROJECT_DIR / "data" / "new_transactions.csv"
transactions = pd.read_csv(input_path)

# Make sure the input has exactly the expected features
expected_features = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8", "V9", "V10", "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20", "V21", "V22", "V23",
    "V24", "V25", "V26", "V27", "V28", "Amount"
]

if list(transactions.columns) != expected_features:
    raise ValueError(
        "Input CSV must contain the 30 expected feature columns "
        "in the correct order."
    )

# Calculate the probability of fraud
fraud_probabilities = model.predict_proba(transactions)[:, 1]

# Convert probabilities into predictions using the threshold
predictions = (fraud_probabilities >= THRESHOLD).astype(int)

# Add prediction results to the transaction data
transactions["Fraud_Probability"] = fraud_probabilities
transactions["Prediction"] = predictions

# Display the results
print("\nTransaction Prediction Results:")
print(transactions[["Fraud_Probability", "Prediction"]])

# Save the prediction results
output_path = PROJECT_DIR / "reports" / "prediction_results.csv"
transactions.to_csv(output_path, index=False)

print(f"\nPrediction results saved to: {output_path}")