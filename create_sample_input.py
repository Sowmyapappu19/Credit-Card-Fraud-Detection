import pandas as pd
from pathlib import Path

# Define project folder
PROJECT_DIR = Path(__file__).resolve().parent

# Load the original dataset
data_path = PROJECT_DIR / "data" / "raw" / "creditcard.csv"
df = pd.read_csv(data_path)

# Remove duplicate rows
df = df.drop_duplicates()

# Select one legitimate and one fraudulent transaction
legitimate = df[df["Class"] == 0].iloc[[0]]
fraudulent = df[df["Class"] == 1].iloc[[0]]

# Combine both transactions
sample_data = pd.concat([legitimate, fraudulent])

# Remove the actual Class column
sample_data = sample_data.drop(columns=["Class"])

# Save the sample input file
output_path = PROJECT_DIR / "data" / "new_transactions.csv"
sample_data.to_csv(output_path, index=False)

print("Sample transaction file created successfully!")
print("Number of transactions:", len(sample_data))
print("Columns:", len(sample_data.columns))