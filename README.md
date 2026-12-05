# MediFed AI 🩺

### A Privacy-Preserving Explainable Federated Learning Framework for Early-Stage Diabetes Risk Prediction

## 📌 Project Overview

MediFed AI is an educational research prototype that demonstrates how Federated Learning and Explainable AI can be combined for early-stage diabetes risk prediction.

The framework compares centralized machine learning with federated learning while using SHAP to explain model predictions.

## 🎯 Objectives

- Explore privacy-aware machine learning.
- Implement Federated Learning using simulated healthcare clients.
- Compare centralized and federated models.
- Explain predictions using SHAP.
- Develop an interactive Streamlit web application.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- SHAP
- Matplotlib

## 🧠 Methodology

1. Dataset collection and preprocessing.
2. Feature encoding and data splitting.
3. Centralized Logistic Regression training.
4. Federated Logistic Regression training.
5. Model evaluation and comparison.
6. Explainability using SHAP.
7. Streamlit application development.

## 🏥 Federated Learning

The project simulates three healthcare clients by dividing the training dataset into three parts.

Each client trains a local model. The model parameters are then combined using Federated Averaging (FedAvg).

**Note:** These are simulated clients, not actual hospitals.

## 📊 Model Performance

| Metric | Centralized | Federated |
|---|---:|---:|
| Accuracy | 0.8039 | 0.7843 |
| Precision | 0.9310 | 1.0000 |
| Recall | 0.7714 | 0.6857 |
| F1 Score | 0.8438 | 0.8136 |
| ROC-AUC | 0.9179 | 0.9214 |

These are experimental results from the project's current test split.

## 🌐 Web Application

The project includes a Streamlit application with:

- Diabetes risk prediction interface.
- User input form.
- Prediction results.
- SHAP-based explanation visualization.

## ▶️ How to Run

Install the required libraries:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib shap
```

Run the application:

```bash
streamlit run app.py
```

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not a medical diagnostic tool and must not be used to make medical decisions.

Federated Learning does not guarantee complete privacy. Additional techniques such as secure aggregation and differential privacy may provide further protection.

## 👩‍💻 Project

**Project Name:** MediFed AI

**Domain:** Machine Learning, Federated Learning and Explainable AI
