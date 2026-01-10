from prefect import flow, task
import pandas as pd
import mlflow
import joblib

from src.components.data_transformation import FeatureEngineer, CategoricalCaster
from src.utils import evaluate_model
from src.logger import project_logger


# --------------------
# Tasks
# --------------------
@task
def load_artifacts():
    model = joblib.load("artifacts/best_model.pkl")
    return model


@task
def load_test_data():
    test_df = pd.read_csv("data/processed/test.csv")

    y_test = test_df["Churn"].map({"Yes": 1, "No": 0})
    X_test = test_df.drop(columns=["Churn"])

    return X_test, y_test


@task
def evaluate(model, X_test, y_test):
    # Feature engineering
    fe = FeatureEngineer()
    X_test = fe.transform(X_test)

    categorical_columns = [
        "Contract", "InternetService", "PaymentMethod",
        "OnlineSecurity", "TechSupport", "StreamingTV", "StreamingMovies",
        "DeviceProtection", "OnlineBackup", "SeniorCitizen", "Partner",
        "Dependents", "gender", "Senior_Contract", "Senior_Partner",
        "Gender_Partner", "Tenure_Bin"
    ]

    feature_columns = categorical_columns + [
        "MonthlyCharges",
        "TotalCharges"
    ]

    X_test = X_test[feature_columns].copy()

    # IMPORTANT: pipeline already contains CategoricalCaster
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = evaluate_model(
        y_test,
        y_proba,
        model_name="CatBoost_Churn_Model"
    )

    mlflow.set_experiment("Churn_Prediction_Experiment")
    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_metrics(metrics)

    return metrics



# --------------------
# Flow
# --------------------
@flow(name="Model Evaluation Flow")
def evaluate_flow():
    model = load_artifacts()
    X_test, y_test = load_test_data()
    metrics = evaluate(model, X_test, y_test)

    project_logger.info(f"📊 Evaluation metrics: {metrics}")
    return metrics
