HEALTHCARE INSURANCE FRAUD DETECTION

OVERVIEW

This project detects potential fraud in healthcare insurance claims using a machine learning model.
The system processes Medicare claims and related datasets, trains a Random Forest classifier, and exposes a REST API for predictions using FastAPI.
The API is designed to integrate with various front-end systems, including Oracle Apex applications.

PROJECT STRUCTURE

HIFD/
│── data/                         # Raw datasets
│── output/                       # Trained model and results
│   ├── rf_model.pkl
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── final_train.csv
│   ├── final_test.csv
│   └── final_predictions.csv
│── model.py                      # Data processing and model training
│── api.py                        # FastAPI service for predictions
│── requirements.txt              # Python dependencies
└── README.md                     # Project documentation


INSTALLATION AND SETUP

1. Install dependencies:   pip install -r requirements.txt

2. Train the model:    python fraud_model.py
   This step processes the datasets, trains the model, and saves results in the output folder.

3. Run the API:     uvicorn api:app --reload
   The API will be available at http://127.0.0.1:8000.

API ENDPOINTS

1. Root
   Request:  GET /
   Response: {"message": "Welcome to the Healthcare Fraud Detection API!"}

2. Fraud Prediction
   Request:  POST /predict
   Body Example:  {
                    "ClaimID_count": 300,
                    "InscClaimAmtReimbursed_sum": 10000.0,
                    "InscClaimAmtReimbursed_mean": 33333.33,
                    "DeductibleAmtPaid_sum": 250000.0,
                    "DeductibleAmtPaid_mean": 833.33,
                    "ClaimDuration_mean": 80.0,
                    "Age_mean": 90,
                    "Gender_mean": 0.1,
                    "ChronicCond_Alzheimer_mean": 1.0,
                    "ChronicCond_Heartfailure_mean": 1.0,
                    "ChronicCond_KidneyDisease_mean": 1.0,
                    "ChronicCond_Cancer_mean": 0.9,
                    "ChronicCond_ObstrPulmonary_mean": 0.8,
                    "ChronicCond_Depression_mean": 0.9,
                    "ChronicCond_Diabetes_mean": 1.0,
                    "ChronicCond_IschemicHeart_mean": 1.0,
                    "ChronicCond_Osteoporasis_mean": 0.9,
                    "ChronicCond_rheumatoidarthritis_mean": 0.8,
                    "ChronicCond_stroke_mean": 0.8
                   }

   Response Example:  {
                        "PotentialFraud": "Yes",
                        "FraudProbability": 0.842
                      }
 
MODEL INFORMATION

Algorithm: Random Forest Classifier

Threshold: 0.3 (training) / 0.2 (API prediction)

Evaluation: Confusion Matrix, Classification Report

Feature importance chart is available in feature_importance.png.

