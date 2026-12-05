import pandas as pd

# Load encoded dataset
data = pd.read_csv("dataset/encoded_diabetes.csv")

# Separate input features and target
X = data.drop("class_Positive", axis=1)
y = data["class_Positive"]

print("INPUT FEATURES (X):")
print(X.head())

print("\nTARGET OUTPUT (Y):")
print(y.head())

print("\nINPUT SHAPE:")
print(X.shape)

print("\nOUTPUT SHAPE:")
print(y.shape)

print("\nData separation completed successfully!")