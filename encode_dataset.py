import pandas as pd

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_diabetes.csv")

# Convert text columns into numbers
encoded_data = pd.get_dummies(data, dtype=int)

# Save encoded dataset
encoded_data.to_csv("dataset/encoded_diabetes.csv", index=False)

print("ORIGINAL DATA:")
print(data.head())

print("\nENCODED DATA:")
print(encoded_data.head())

print("\nENCODED DATASET SHAPE:")
print(encoded_data.shape)

print("\nDataset encoding completed successfully!")