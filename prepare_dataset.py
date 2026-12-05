import pandas as pd

# Load original dataset
data = pd.read_csv("dataset/diabetes_data_upload.csv")

print("ORIGINAL DATASET:", data.shape)

# Remove extra spaces from column names
data.columns = data.columns.str.strip()

# Remove extra spaces from text values
for column in data.select_dtypes(include="object").columns:
    data[column] = data[column].str.strip()

# Remove exact duplicate rows
cleaned_data = data.drop_duplicates().copy()

# Save cleaned dataset
cleaned_data.to_csv("dataset/cleaned_diabetes.csv", index=False)

print("\nCLEANED DATASET:", cleaned_data.shape)

print("\nREMAINING DUPLICATES:")
print(cleaned_data.duplicated().sum())

print("\nCLASS DISTRIBUTION:")
print(cleaned_data["class"].value_counts())

print("\nDataset cleaned and saved successfully!")