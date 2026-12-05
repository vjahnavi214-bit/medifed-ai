import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_diabetes.csv")

# Separate features and target
X = data.drop("class", axis=1)
y = (data["class"] == "Positive").astype(int)

# Encode features
X = pd.get_dummies(X, dtype=int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model and feature names together
with open("diabetes_model.pkl", "wb") as file:
    pickle.dump({
        "model": model,
        "features": X.columns.tolist()
    }, file)

print("Model saved successfully!")