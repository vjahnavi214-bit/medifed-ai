import streamlit as st
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Page configuration
st.set_page_config(
    page_title="MediFed AI",
    page_icon="🏥",
    layout="wide"
)

# Load trained model
with open("diabetes_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
model_features = saved_data["features"]

# Load dataset
data = pd.read_csv("dataset/cleaned_diabetes.csv")

# Prepare background training data for SHAP
X = data.drop("class", axis=1)
y = (data["class"] == "Positive").astype(int)

X = pd.get_dummies(X, dtype=int)
X = X.reindex(columns=model_features, fill_value=0)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Sidebar navigation
st.sidebar.title("🏥 MediFed AI")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Diabetes Risk Prediction", "Model Comparison"]
)

# HOME PAGE
if page == "Home":

    st.title("🏥 MediFed AI")

    st.subheader(
        "Privacy-Preserving Explainable Federated Learning "
        "for Diabetes Risk Prediction"
    )

    st.write(
        "An educational platform demonstrating machine learning, "
        "explainable AI, and simulated federated learning."
    )

    st.divider()

    st.header("📊 Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "251")
    col2.metric("Model Accuracy", "80%")
    col3.metric("Learning Algorithm", "Logistic Regression")

    st.divider()

    st.header("About MediFed AI")

    st.write("""
    MediFed AI is an educational research prototype.

    It demonstrates machine learning, explainable AI,
    and simulated federated learning using diabetes data.
    """)

    st.info(
        "This is an educational prototype, not a medical diagnostic tool."
    )


# PREDICTION PAGE
elif page == "Diabetes Risk Prediction":

    st.title("🧪 Diabetes Risk Prediction")

    st.write("Enter sample information to see the model's prediction.")

    st.warning(
        "Educational demonstration only. This prediction cannot "
        "diagnose diabetes or replace medical advice."
    )

    input_data = {}

    with st.form("prediction_form"):

        st.subheader("Enter Sample Information")

        col1, col2 = st.columns(2)

        columns = [c for c in data.columns if c != "class"]

        for index, column in enumerate(columns):

            with (col1 if index % 2 == 0 else col2):

                if column == "Age":

                    input_data[column] = st.number_input(
                        "Age",
                        min_value=int(data[column].min()),
                        max_value=int(data[column].max()),
                        value=40
                    )

                else:

                    options = sorted(
                        data[column].dropna().astype(str).unique().tolist()
                    )

                    input_data[column] = st.selectbox(
                        column,
                        options
                    )

        submitted = st.form_submit_button("Predict")

    if submitted:

        input_df = pd.DataFrame([input_data])

        encoded_input = pd.get_dummies(input_df, dtype=int)

        encoded_input = encoded_input.reindex(
            columns=model_features,
            fill_value=0
        )

        prediction = model.predict(encoded_input)[0]

        probability = model.predict_proba(encoded_input)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Model output: Positive")
        else:
            st.success("Model output: Negative")

        st.metric(
            "Model-estimated Positive Probability",
            f"{probability * 100:.2f}%"
        )

        st.caption(
            "This is an educational model output, not a medical diagnosis."
        )

        # SHAP EXPLAINABILITY
        st.divider()

        st.header("🔍 Explainable AI (SHAP)")

        st.write(
            "The following graph shows how individual input features "
            "influenced the model's output score."
        )

        with st.spinner("Generating SHAP explanation..."):

            explainer = shap.LinearExplainer(
                model,
                X_train
            )

            shap_values = explainer(encoded_input)

            fig, ax = plt.subplots(figsize=(10, 7))

            shap.plots.waterfall(
                shap_values[0],
                max_display=12,
                show=False
            )

            st.pyplot(fig)

            plt.close(fig)

        st.info(
            "SHAP explains the model's output score. It does not "
            "identify medical causes or establish clinical risk."
        )

# MODEL COMPARISON PAGE
elif page == "Model Comparison":

    st.title("📊 Model Performance Comparison")

    st.write(
        "Comparison between Centralized and Federated "
        "Logistic Regression models."
    )

    comparison_data = {
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        "Centralized": [0.8039, 0.9310, 0.7714, 0.8438, 0.9179],
        "Federated": [0.7843, 1.0000, 0.6857, 0.8136, 0.9214]
    }

    comparison_df = pd.DataFrame(comparison_data)

    st.subheader("Performance Metrics")

    display_df = comparison_df.copy()

    for column in ["Centralized", "Federated"]:
        display_df[column] = display_df[column].map(
            lambda x: f"{x:.2%}"
        )

    st.dataframe(display_df, use_container_width=True)

    st.subheader("Visual Comparison")

    import plotly.express as px

    chart_data = comparison_df.melt(
        id_vars="Metric",
        var_name="Model",
        value_name="Score"
    )

    fig = px.bar(
        chart_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".2%"
    )

    fig.update_layout(yaxis_range=[0, 1])

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "These are experimental results from the current test split. "
        "They do not establish clinical validity."
    )
