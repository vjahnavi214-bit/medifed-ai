import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
data = pd.read_csv("dataset/cleaned_diabetes.csv")

# Separate features and target
X = data.drop("class", axis=1)
y = (data["class"] == "Positive").astype(int)

# Encode categorical features
X = pd.get_dummies(X, dtype=int)

# Use the same train-test split for both models
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale using training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# CENTRALIZED MODEL
central_model = LogisticRegression(max_iter=1000)

central_model.fit(X_train, y_train)

central_predictions = central_model.predict(X_test)
central_probabilities = central_model.predict_proba(X_test)[:, 1]

# FEDERATED MODEL
clients = np.array_split(
    np.random.default_rng(42).permutation(len(X_train)), 3
)

weights = np.zeros(X_train.shape[1])
bias = 0.0

learning_rate = 0.05
rounds = 10
local_epochs = 5

for round_number in range(rounds):

    client_weights = []
    client_biases = []
    client_sizes = []

    for indices in clients:

        local_X = X_train[indices]
        local_y = y_train.iloc[indices].to_numpy()

        local_weights = weights.copy()
        local_bias = bias

        for epoch in range(local_epochs):

            probabilities = 1 / (
                1 + np.exp(-np.clip(
                    local_X @ local_weights + local_bias,
                    -30, 30
                ))
            )

            error = probabilities - local_y

            dw = (local_X.T @ error) / len(local_y)
            db = np.mean(error)

            local_weights -= learning_rate * dw
            local_bias -= learning_rate * db

        client_weights.append(local_weights)
        client_biases.append(local_bias)
        client_sizes.append(len(indices))

    total_samples = sum(client_sizes)

    weights = sum(
        w * size
        for w, size in zip(client_weights, client_sizes)
    ) / total_samples

    bias = sum(
        b * size
        for b, size in zip(client_biases, client_sizes)
    ) / total_samples

# Federated predictions
federated_probabilities = 1 / (
    1 + np.exp(-np.clip(
        X_test @ weights + bias,
        -30, 30
    ))
)

federated_predictions = (
    federated_probabilities >= 0.5
).astype(int)

# Evaluation function
def evaluate_model(name, actual, predicted, probabilities):

    print("\n", name)
    print("-------------------------")

    print("Accuracy:",
          round(accuracy_score(actual, predicted), 4))

    print("Precision:",
          round(precision_score(actual, predicted, zero_division=0), 4))

    print("Recall:",
          round(recall_score(actual, predicted, zero_division=0), 4))

    print("F1 Score:",
          round(f1_score(actual, predicted, zero_division=0), 4))

    print("ROC-AUC:",
          round(roc_auc_score(actual, probabilities), 4))


# Compare both models
evaluate_model(
    "CENTRALIZED LOGISTIC REGRESSION",
    y_test,
    central_predictions,
    central_probabilities
)

evaluate_model(
    "FEDERATED LOGISTIC REGRESSION",
    y_test,
    federated_predictions,
    federated_probabilities
)

print("\nMODEL COMPARISON COMPLETED!")


import matplotlib.pyplot as plt
import numpy as np

# Model performance results
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']

centralized = [0.8039, 0.9310, 0.7714, 0.8438, 0.9179]
federated = [0.7843, 1.0000, 0.6857, 0.8136, 0.9214]

# Create comparison graph
x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(x - width/2, centralized, width,
        label='Centralized Learning')

plt.bar(x + width/2, federated, width,
        label='Federated Learning')

plt.xlabel('Performance Metrics')
plt.ylabel('Score')
plt.title('Centralized vs Federated Learning Performance')

plt.xticks(x, metrics)
plt.ylim(0, 1.1)

plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()

plt.savefig('model_comparison.png', dpi=300)
plt.show()