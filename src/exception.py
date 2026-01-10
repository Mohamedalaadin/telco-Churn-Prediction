class DataProcessingError(Exception):
    """Exception raised for errors during data loading or preprocessing."""
    def __init__(self, massage: str):
        super().__init__(f'DataPreprocessingError: {massage}')


class ModelTrainingError(Exception):
    """Exception raised for errors during model training or evaluation."""
    def __init__(self, massege: str):
        super().__init__(f'ModelTrainingError: {massege}')

class ModelDeploymentError(Exception):
    """Exception raised for errors during model deployment or saving."""
    def __init__(self, massege):
        super().__init__(f'ModelDeploymentError: {massege}')

class ModelEvaluationError(Exception):
    """Exception raised for errors during model evaluation."""
    def __init__(self, massege):
        super().__init__(f'ModelEvaluationError: {massege}')