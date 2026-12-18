import pandas as pd

file_path = "data/raw/creditcard.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:")
print(df.columns)

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())
print("\nTransaction counts:")
print(df["Class"].value_counts())

print("\nTransaction percentages:")
print(df["Class"].value_counts(normalize=True) * 100)
print("\nMissing values in each column:")
print(df.isnull().sum())
print("\nNumber of duplicate rows:")
print(df.duplicated().sum())
print("\nDataset shape before removing duplicates:")
print(df.shape)

df_cleaned = df.drop_duplicates()

print("\nDataset shape after removing duplicates:")
print(df_cleaned.shape)

print("\nNumber of rows removed:")
print(df.shape[0] - df_cleaned.shape[0])
print("\nClass distribution after removing duplicates:")
print(df_cleaned["Class"].value_counts())

print("\nClass percentages after removing duplicates:")
print(df_cleaned["Class"].value_counts(normalize=True) * 100)