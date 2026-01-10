# src/components/model_training.py

import os
import pandas as pd
import mlflow
import mlflow.sklearn
from dataclasses import dataclass

from sklearn.model_selection import RandomizedSearchCV
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTEENN

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from scipy.stats import randint, uniform

# Internal modules
from src.logger import project_logger, log_exception
from src.exception import ModelTrainingError
from src.utils import evaluate_model, save_object
from src.components.data_transformation import FeatureEngineer, CategoricalCaster

RANDOM_STATE = 42

# -------------------------------
# Config: Models + hyperparameters
# -------------------------------
@dataclass
class ModelTrainingConfig:
    models_params = {
        "LogisticRegression": (
            LogisticRegression(max_iter=500, random_state=RANDOM_STATE, n_jobs=-1),
            {
                "classifier__C": uniform(0.01, 10),
                "classifier__penalty": ["l2"],
                "classifier__solver": ["lbfgs", "saga"]
            }
        ),
        "SVM": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "classifier__C": uniform(0.01, 10),
                "classifier__kernel": ["linear", "rbf", "poly"],
                "classifier__gamma": ["scale", "auto"]
            }
        ),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {
                "classifier__n_neighbors": randint(3, 20),
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"]
            }
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "classifier__max_depth": randint(3, 20),
                "classifier__min_samples_split": randint(2, 20)
            }
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "classifier__n_estimators": randint(50, 300),
                "classifier__max_depth": randint(3, 20),
                "classifier__min_samples_split": randint(2, 20)
            }
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": randint(50, 200),
                "classifier__learning_rate": uniform(0.01, 2)
            }
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE, verbose=0),
            {
                "classifier__n_estimators": randint(50, 300),
                "classifier__max_depth": randint(3, 10),
                "classifier__learning_rate": uniform(0.01, 0.3)
            }
        ),
        "LightGBM": (
            LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
            {
                "classifier__n_estimators": randint(50, 300),
                "classifier__max_depth": randint(-1, 15),
                "classifier__learning_rate": uniform(0.01, 0.3)
            }
        ),
        "XGBoost": (
            XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0, n_jobs=-1),
            {
                "classifier__n_estimators": randint(50, 300),
                "classifier__max_depth": randint(3, 15),
                "classifier__learning_rate": uniform(0.01, 0.3),
                "classifier__subsample": uniform(0.6, 0.4)
            }
        ),
        "CatBoost": (
            CatBoostClassifier(verbose=0, random_state=RANDOM_STATE, thread_count=1, allow_writing_files=False),
            {
                "classifier__iterations": randint(100, 300),
                "classifier__depth": randint(3, 10),
                "classifier__learning_rate": uniform(0.01, 0.3),
                "classifier__l2_leaf_reg": randint(1, 10)
            }
        )
    }

# -------------------------------
# Model Trainer
# -------------------------------
class ModelTrainer:
    def __init__(self, preprocessor, selected_categorical_features):
        self.config = ModelTrainingConfig()
        self.preprocessor = preprocessor
        self.selected_categorical_features = selected_categorical_features
        self.results = []
        self.best_model = None  # Track best model

    @log_exception
    def train_and_evaluate(self, X_train, y_train, X_val, y_val,
                           X_train_all=None, X_val_all=None):
        try:
            mlflow.set_experiment("Churn_Prediction_Experiment")

            for name, (clf, param_dist) in self.config.models_params.items():
                with mlflow.start_run(run_name=name):
                    project_logger.info(f"🔎 Training {name} ...")
                    fit_params = {}

                    # CatBoost
                    if name == "CatBoost":
                        pipeline = ImbPipeline([
                            ("cast_categoricals", CategoricalCaster(self.selected_categorical_features, "catboost")),
                            ("classifier", clf)
                        ])

                        # Apply feature engineering
                        fe = FeatureEngineer()
                        X_train_all = fe.fit_transform(X_train_all)
                        X_val_all = fe.transform(X_val_all)

                        # Select only categorical + numeric columns for the model
                        X_train_model = X_train_all[self.selected_categorical_features + ["MonthlyCharges", "TotalCharges"]].copy()
                        X_val_model = X_val_all[self.selected_categorical_features + ["MonthlyCharges", "TotalCharges"]].copy()

                        # CatBoost needs categorical feature indices
                        cat_features_indices = [
                            X_train_model.columns.get_loc(col)
                            for col in self.selected_categorical_features
                        ]
                        fit_params = {
                            "classifier__cat_features": cat_features_indices
                        }

                        n_iter_search, n_jobs_search = 5, 1


                    # Other sklearn models
                    else:
                        pipeline = ImbPipeline([
                            ("feature_engineering", FeatureEngineer()),
                            ("preprocessor", self.preprocessor),
                            ("smote", SMOTEENN(random_state=RANDOM_STATE)),
                            ("classifier", clf)
                        ])
                        X_train_model, X_val_model = X_train.copy(), X_val.copy()
                        n_iter_search, n_jobs_search = 20, -1

                    # RandomizedSearchCV
                    search = RandomizedSearchCV(
                        pipeline,
                        param_distributions=param_dist,
                        n_iter=n_iter_search,
                        cv=3,
                        scoring="roc_auc",
                        n_jobs=n_jobs_search,
                        random_state=RANDOM_STATE
                    )

                    search.fit(X_train_model, y_train, **fit_params)

                    # Evaluate
                    y_val_proba = search.predict_proba(X_val_model)[:, 1]
                    metrics = evaluate_model(y_val, y_val_proba, model_name=name)
                    metrics["Best Params"] = search.best_params_
                    metrics["CV Best Score"] = search.best_score_
                    self.results.append(metrics)

                    # 🔹 Log to MLflow
                    mlflow.log_params(search.best_params_)
                    mlflow.log_metric("ROC-AUC", metrics["ROC-AUC"])
                    mlflow.log_metric("Precision", metrics["Precision"])
                    mlflow.log_metric("Recall", metrics["Recall"])
                    mlflow.log_metric("F1", metrics["F1"])
                    mlflow.sklearn.log_model(search.best_estimator_, f"{name}_model")

                    project_logger.info(f"✅ {name} done. Val ROC-AUC: {metrics['ROC-AUC']:.4f}")

                    # Track best model
                    if (self.best_model is None) or (metrics["ROC-AUC"] > self.best_model["ROC-AUC"]):
                        self.best_model = {
                            "Model": name,
                            "Estimator": search.best_estimator_,
                            "ROC-AUC": metrics["ROC-AUC"],
                            "Precision": metrics["Precision"],
                            "Recall": metrics["Recall"],
                            "F1": metrics["F1"],
                            "Params": search.best_params_
                        }

            # Save the best model
            if self.best_model:
                save_path = "artifacts/best_model.pkl"
                save_object(save_path, self.best_model["Estimator"])
                project_logger.info(f"Best Model: {self.best_model['Model']} with ROC-AUC: {self.best_model['ROC-AUC']:.4f}")
                project_logger.info(f"Model saved at {save_path}")

            return self.results, self.best_model

        except Exception as e:
            project_logger.exception("Error in model training")
            raise ModelTrainingError(str(e))
