import pandas as pd

data = pd.read_csv("dataset/diabetes_data_upload.csv")

print("FIRST FIVE RECORDS:")
print(data.head())

print("\nDATASET SHAPE:")
print(data.shape)

print("\nCOLUMN NAMES:")
print(data.columns)

print("\nDATASET INFORMATION:")
print(data.info())

print("\nMISSING VALUES:")
print(data.isnull().sum())
