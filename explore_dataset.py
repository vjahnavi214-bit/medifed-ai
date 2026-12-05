import pandas as pd

data = pd.read_csv("dataset/diabetes_data_upload.csv")

print("DATASET SIZE:")
print(data.shape)

print("\nDIABETES CLASS DISTRIBUTION:")
print(data["class"].value_counts())

print("\nDATA TYPES:")
print(data.dtypes)

print("\nDATASET DESCRIPTION:")
print(data.describe(include="all"))

print("\nDUPLICATE RECORDS:")
print(data.duplicated().sum())

print("\nFIRST 10 DUPLICATE RECORDS:")

duplicates = data[data.duplicated(keep=False)]

print(duplicates.head(10))

print("\nDUPLICATES BY CLASS:")
print(duplicates["class"].value_counts())

print("\nTOTAL RECORDS:")
print(len(data))

print("\nUNIQUE RECORDS:")
print(len(data.drop_duplicates()))

print("\nTOTAL DUPLICATES:")
print(data.duplicated().sum())

print("\nORIGINAL CLASS DISTRIBUTION:")
print(data["class"].value_counts())