from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import uvicorn

from src.components.data_transformation import FeatureEngineer

# -----------------------------
# Load model ONCE
# -----------------------------
MODEL_PATH = "artifacts/best_model.pkl"
model = joblib.load(MODEL_PATH)

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(
    title="Churn Prediction API",
    description="""
This API predicts **customer churn probability** using a trained ML model.

### Workflow
1. Receive customer attributes
2. Apply feature engineering
3. Run CatBoost inference
4. Return churn probability & decision

### Model
- CatBoost Classifier
- Threshold = 0.5
""",
    version="1.0",
    contact={
        "name": "Mohamed Alaadin",
        "email": "mohamedalaadin01@gmail.com"
    }
)

# -----------------------------
# Input schema
# -----------------------------
class ChurnRequest(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    Contract: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

# -----------------------------
# Health check
# -----------------------------
@app.get("/health", summary="Health Check")
def health():
    return {"status": "ok"}

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post(
    "/predict",
    summary="Predict Customer Churn",
    description="Predict churn probability for a customer given their attributes."
)
def predict(request: ChurnRequest):

    # 1️⃣ Request → DataFrame
    X = pd.DataFrame([request.dict()])

    # 2️⃣ Feature engineering (SAME AS EVALUATION)
    fe = FeatureEngineer()
    X = fe.transform(X)

    # 3️⃣ Select EXACT CatBoost features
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

    X = X[feature_columns]

    # 4️⃣ Predict (pipeline handles categoricals)
    proba = model.predict_proba(X)[0][1]

    return {
        "churn_probability": round(float(proba), 4),
        "churn_prediction": int(proba >= 0.5)
    }


def start_api(host: str = "0.0.0.0", port: int = 8000):
    uvicorn.run(app, host=host, port=port)
