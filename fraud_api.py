from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Healthcare Fraud Detection API!"}

# Load model
MODEL_PATH = "output/rf_model.pkl"
model = joblib.load(MODEL_PATH)

# input data schema (19 features)
class ProviderData(BaseModel):
    ClaimID_count: int
    InscClaimAmtReimbursed_sum: float
    InscClaimAmtReimbursed_mean: float
    DeductibleAmtPaid_sum: float
    DeductibleAmtPaid_mean: float
    ClaimDuration_mean: float
    Age_mean: float
    Gender_mean: float
    ChronicCond_Alzheimer_mean: float
    ChronicCond_Heartfailure_mean: float
    ChronicCond_KidneyDisease_mean: float
    ChronicCond_Cancer_mean: float
    ChronicCond_ObstrPulmonary_mean: float
    ChronicCond_Depression_mean: float
    ChronicCond_Diabetes_mean: float
    ChronicCond_IschemicHeart_mean: float
    ChronicCond_Osteoporasis_mean: float
    ChronicCond_rheumatoidarthritis_mean: float
    ChronicCond_stroke_mean: float

@app.post("/predict")
def predict(data: ProviderData):

    features = np.array([[
        data.ClaimID_count,
        data.InscClaimAmtReimbursed_sum,
        data.InscClaimAmtReimbursed_mean,
        data.DeductibleAmtPaid_sum,
        data.DeductibleAmtPaid_mean,
        data.ClaimDuration_mean,
        data.Age_mean,
        data.Gender_mean,
        data.ChronicCond_Alzheimer_mean,
        data.ChronicCond_Heartfailure_mean,
        data.ChronicCond_KidneyDisease_mean,
        data.ChronicCond_Cancer_mean,
        data.ChronicCond_ObstrPulmonary_mean,
        data.ChronicCond_Depression_mean,
        data.ChronicCond_Diabetes_mean,
        data.ChronicCond_IschemicHeart_mean,
        data.ChronicCond_Osteoporasis_mean,
        data.ChronicCond_rheumatoidarthritis_mean,
        data.ChronicCond_stroke_mean,
    ]])
    
    # Predict probability with threshold (same as your model)
    prob = model.predict_proba(features)[0][1]
    prediction = "Yes" if prob > 0.2 else "No"

    return {"PotentialFraud": prediction, "FraudProbability": round(prob, 3)}
