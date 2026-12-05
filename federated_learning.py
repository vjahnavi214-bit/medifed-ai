import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_diabetes.csv")

# Separate input and output
X = data.drop("class", axis=1)
y = (data["class"] == "Positive").astype(int)

# Encode categorical features
X = pd.get_dummies(X, dtype=int)

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features using training data only
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to NumPy arrays
y_train = y_train.to_numpy()
y_test = y_test.to_numpy()

# Divide training data among 3 simulated clients
clients = np.array_split(
    np.random.default_rng(42).permutation(len(X_train)), 3
)

# Initialize global model parameters
weights = np.zeros(X_train.shape[1])
bias = 0.0

learning_rate = 0.05
rounds = 10
local_epochs = 5

print("FEDERATED LEARNING SIMULATION")
print("--------------------------------")

# Federated learning rounds
for round_number in range(rounds):

    client_weights = []
    client_biases = []
    client_sizes = []

    for client_id, indices in enumerate(clients):

        local_X = X_train[indices]
        local_y = y_train[indices]

        # Start from global model parameters
        local_weights = weights.copy()
        local_bias = bias

        # Local training
        for epoch in range(local_epochs):

            predictions = 1 / (
                1 + np.exp(-np.clip(
                    local_X @ local_weights + local_bias,
                    -30, 30
                ))
            )

            error = predictions - local_y

            dw = (local_X.T @ error) / len(local_y)
            db = np.mean(error)

            local_weights -= learning_rate * dw
            local_bias -= learning_rate * db

        client_weights.append(local_weights)
        client_biases.append(local_bias)
        client_sizes.append(len(indices))

    # FedAvg: weighted aggregation
    total_samples = sum(client_sizes)

    weights = sum(
        w * size
        for w, size in zip(client_weights, client_sizes)
    ) / total_samples

    bias = sum(
        b * size
        for b, size in zip(client_biases, client_sizes)
    ) / total_samples

    print(f"Round {round_number + 1} completed")

# Evaluate global model
test_probabilities = 1 / (
    1 + np.exp(-np.clip(
        X_test @ weights + bias,
        -30, 30
    ))
)

predictions = (test_probabilities >= 0.5).astype(int)

print("\nGLOBAL MODEL RESULTS")
print("----------------------------")

print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Federated Learning Completed!")