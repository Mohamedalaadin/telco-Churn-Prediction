
from src.logger import log_exception, project_logger
import os
import dill
from src.exception import DataProcessingError
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score,f1_score

@log_exception
def save_object(file_path, obj):
    """
    save object with dill.
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, 'wb') as file_obj:
            dill.dump(obj, file_obj)
        project_logger.info(f"✅ Object saved to {file_path}")
    except Exception as e:
        raise DataProcessingError(str(e))

@log_exception
def load_object(file_path, obj):
    """
    load object with dill.
    """
    try:
        with open(file_path, 'rb') as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise DataProcessingError(str(e))

@log_exception  
def evaluate_model(y_true, y_pred_proba, model_name=""):
    """
    evaluate model with common metrics
    """

    y_pred = (y_pred_proba >= 0.5).astype(int)

    metrics = {
        "ROC-AUC": roc_auc_score(y_true, y_pred_proba),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred)
    }
    print(f"Evaluation metrics for {model_name}: {metrics}")
    return metrics

