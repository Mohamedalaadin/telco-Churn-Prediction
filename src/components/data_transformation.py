import os
import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

from src.logger import project_logger, log_exception
from src.exception import DataProcessingError
from src.utils import save_object


# -------------------------------
# Config
# -------------------------------
@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


# -------------------------------
# Custom Feature Engineering
# -------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Convert TotalCharges to numeric
        if "TotalCharges" in X.columns:
            X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

        # Create tenure group
        if "tenure" in X.columns:
            X["Tenure_Bin"] = pd.cut(
                X["tenure"],
                bins=[0, 12, 24, 36, 48, 60, 72],
                labels=["1–12", "13–24", "25–36", "37–48", "49–60", "61–72"],
                right=True
            )

        #Combine features into interactions
        if "SeniorCitizen" in X.columns and "Contract" in X.columns:
            X["Senior_Contract"] = X["SeniorCitizen"].astype(str) + "_" + X["Contract"].astype(str)

        if "SeniorCitizen" in X.columns and "Partner" in X.columns:
            X["Senior_Partner"] = X["SeniorCitizen"].astype(str) + "_" + X["Partner"].astype(str)

        if "gender" in X.columns and "Partner" in X.columns:
            X["Gender_Partner"] = X["gender"].astype(str) + "_" + X["Partner"].astype(str)


        return X


# -------------------------------
# Categorical Casting
# -------------------------------
class CategoricalCaster(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_features, strategy="catboost"):
        self.categorical_features = categorical_features
        self.strategy = strategy

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.categorical_features:
            if self.strategy == "catboost":
                X[col] = X[col].astype(str).fillna("missing")
            elif self.strategy == "lightgbm":
                X[col] = X[col].astype("category")
        return X
    
# -------------------------------
# Data Transformation Class
# -------------------------------
class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

        # Define categorical/numerical features
        self.numerical_columns = ["MonthlyCharges", "TotalCharges"]
        self.categorical_columns = [
            "Contract", "InternetService", "PaymentMethod",
            "OnlineSecurity", "TechSupport", "StreamingTV", "StreamingMovies",
            "DeviceProtection", "OnlineBackup", "SeniorCitizen", "Partner",
            "Dependents", "gender", "Senior_Contract", "Senior_Partner",
            "Gender_Partner", "Tenure_Bin"
        ]

    def get_data_transformer_object(self, mode="sklearn"):
        """
        Return a preprocessing object depending on the model type.
        - sklearn   : OneHot + Scaling
        - catboost  : FeatureEngineer only
        - lightgbm  : FeatureEngineer only
        """
        try:
            if mode == "sklearn":
                # Numerical pipeline
                num_pipeline = Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ])

                # Categorical pipeline
                cat_pipeline = Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ("scaler", StandardScaler(with_mean=False))
                ])

                preprocessor = ColumnTransformer(transformers=[
                    ("num_pipeline", num_pipeline, self.numerical_columns),
                    ("cat_pipeline", cat_pipeline, self.categorical_columns)
                ])

                return preprocessor

            elif mode in ["catboost", "lightgbm"]:
                return FeatureEngineer()  # only feature engineering

        except Exception as e:
            project_logger.exception("Error while creating data transformer object")
            raise DataProcessingError(str(e))

    @log_exception
    def initiate_data_transformation(self, train_path, val_path, test_path, target_column="Churn", mode="sklearn"):
        try:
            # Load datasets
            train_df = pd.read_csv(train_path)
            val_df = pd.read_csv(val_path)
            test_df = pd.read_csv(test_path)

            project_logger.info("✅ Read train, val, and test data successfully")

            # Map target column to numeric
            for df in [train_df, val_df, test_df]:
                df[target_column] = df[target_column].map({'Yes': 1, 'No': 0})

            # Split input/target
            X_train, y_train = train_df.drop(columns=[target_column]), train_df[target_column]
            X_val, y_val = val_df.drop(columns=[target_column]), val_df[target_column]
            X_test, y_test = test_df.drop(columns=[target_column]), test_df[target_column]


            # Build preprocessor
            preprocessor = self.get_data_transformer_object(mode=mode)


            return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor, self.categorical_columns

        except Exception as e:
            project_logger.exception("Error in data transformation")
            raise DataProcessingError(str(e))
