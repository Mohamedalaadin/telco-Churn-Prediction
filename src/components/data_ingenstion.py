# src/data_ingestion.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.logger import project_logger, log_exception


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("data", "raw", "Telco-Customer-Churn.csv")
    train_data_path: str = os.path.join("data", "processed", "train.csv")
    val_data_path: str = os.path.join("data", "processed", "val.csv")
    test_data_path: str = os.path.join("data", "processed", "test.csv")


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

        os.makedirs(os.path.dirname(self.config.train_data_path), exist_ok=True)
        if not os.path.exists(self.config.raw_data_path):
            raise FileNotFoundError(f"Raw dataset not found at {self.config.raw_data_path}")
    
    @log_exception
    def initiate_data_ingestion(self, test_size=0.2, val_size=0.1, target_column=None):
        """
        Splits raw data into train/val/test and saves them into data/processed/

        Args:
            test_size (float): proportion of test set
            val_size (float): proportion of validation set (from training)
            target_column (str): column name to stratify split (optional)
        """

        # 1. Load raw dataset
        project_logger.info(f"Loading dataset from {self.config.raw_data_path}")
        df = pd.read_csv(self.config.raw_data_path)
        project_logger.info(f"Dataset loaded with shape {df.shape}")

        # 2. Train/test split
        project_logger.info("Starting train/val/test split")
        if target_column:
            train, test = train_test_split(
                df, test_size=test_size, random_state=42, stratify=df[target_column]
            )
            train, val = train_test_split(
                train, test_size=val_size, random_state=42, stratify=train[target_column]
            )
        else:
            train, test = train_test_split(df, test_size=test_size, random_state=42)
            train, val = train_test_split(train, test_size=val_size, random_state=42)

        project_logger.info(f"Train set shape: {train.shape}")
        project_logger.info(f"Validation set shape: {val.shape}")
        project_logger.info(f"Test set shape: {test.shape}")

        # 3. Save splits
        train.to_csv(self.config.train_data_path, index=False)
        val.to_csv(self.config.val_data_path, index=False)
        test.to_csv(self.config.test_data_path, index=False)

        project_logger.info("✅ Data ingestion completed successfully")

        return (
            self.config.train_data_path,
            self.config.val_data_path,
            self.config.test_data_path,
        )
