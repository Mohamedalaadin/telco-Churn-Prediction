import logging
import os
import functools

os.makedirs("logs", exist_ok=True)

#Function-level Logger 
project_logger = logging.getLogger("project")
project_logger.setLevel(logging.INFO)

fh = logging.FileHandler("logs/project.log")
fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
project_logger.addHandler(fh)


#Experment-level Logger

experment_logger = logging.getLogger("experment")
experment_logger.setLevel(logging.INFO)

fh2 = logging.FileHandler("logs/experments.log")
fh2.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
experment_logger.addHandler(fh2)


#Decorator to make the function level logging 

def log_exception(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        project_logger.info(f"Starting function '{func.__name__}'")
        try:
            result = func(*args, **kwargs)
            project_logger.info(f"Finished '{func.__name__}' successfully")
            return result
        except Exception as e:
            project_logger.exception(f"Exception in '{func.__name__}': {e}")
            raise

    return wrapper