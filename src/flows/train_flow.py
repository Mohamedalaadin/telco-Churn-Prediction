# train_flow.py
import prefect
from prefect import flow, task
from src.components.data_ingenstion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_training import ModelTrainer
from src.utils import save_object
import os
import mlflow
from prefect.artifacts import create_markdown_artifact

# -----------------------------
# Tasks
# -----------------------------
@task
def ingest_data():
    config = DataIngestionConfig()
    ingestion = DataIngestion(config)
    train_path, val_path, test_path = ingestion.initiate_data_ingestion(
        test_size=0.2, val_size=0.1, target_column="Churn"
    )
    return train_path, val_path, test_path

@task
def transform_data(train_path, val_path, test_path, mode):
    transformer = DataTransformation()
    
    X_train, y_train, X_val, y_val, X_test, y_test, preprocessor, cat_features = transformer.initiate_data_transformation(
        train_path, val_path, test_path, target_column="Churn", mode= mode
    )

    save_object("artifacts/preprocessor.pkl", preprocessor)

    return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor, cat_features

@task
def train_model(X_train, y_train, X_val, y_val, preprocessor, cat_features):
    trainer = ModelTrainer(preprocessor, cat_features)
    
    # Train and evaluate models
    results, best_model = trainer.train_and_evaluate(
        X_train, y_train, X_val, y_val,
        X_train_all=X_train, X_val_all=X_val
    )

    #Get latest MLflow run
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("Churn_Prediction_Experiment")
    runs = client.search_runs(experiment.experiment_id, order_by=["attributes.start_time DESC"], max_results=1)
    run = runs[0]

    mlflow_url = f"http://127.0.0.1:5000/#/experiments/{experiment.experiment_id}/runs/{run.info.run_id}"

    create_markdown_artifact(
        key="mlflow-best-run",
        markdown=f"""
        ### MLflow Best Run
        👉 [Open in MLflow]({mlflow_url})

        - Model: **{best_model['Model']}**
        - ROC-AUC: **{best_model['ROC-AUC']:.4f}**
        - Run ID: `{run.info.run_id}`
        """
    )
    
    
    return results, best_model

# -----------------------------
# Flow
# -----------------------------
@flow(name="ML Training Flow")
def training_flow():
    train_path, val_path, test_path = ingest_data()
    X_train, y_train, X_val, y_val, _, _, preprocessor, cat_features = transform_data(
        train_path, val_path, test_path, mode="sklearn"
    )
    results, best_model = train_model(X_train, y_train, X_val, y_val, preprocessor, cat_features)

    return results, best_model

if __name__ == "__main__": 
    training_flow()