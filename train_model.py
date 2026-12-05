import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_diabetes.csv")

# Separate features and target BEFORE encoding
X = data.drop("class", axis=1)
y = (data["class"] == "Positive").astype(int)

# Convert input features into numerical columns
X = pd.get_dummies(X, dtype=int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MODEL ACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nCorrected model training completed!")