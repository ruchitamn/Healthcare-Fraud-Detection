import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)


BASE_DIR = "C:/Users/rucnayak/Desktop/HIFD"
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = BASE_DIR

# Load datasets
train_claim = pd.read_csv(os.path.join(DATA_DIR, "Train-1542865627584.csv"))
test_claim = pd.read_csv(os.path.join(DATA_DIR, "Test-1542969243754.csv"))

train_bene = pd.read_csv(os.path.join(DATA_DIR, "Train_Beneficiarydata-1542865627584.csv"))
test_bene = pd.read_csv(os.path.join(DATA_DIR, "Test_Beneficiarydata-1542969243754.csv"))

train_in = pd.read_csv(os.path.join(DATA_DIR, "Train_Inpatientdata-1542865627584.csv"))
test_in = pd.read_csv(os.path.join(DATA_DIR, "Test_Inpatientdata-1542969243754.csv"))

train_out = pd.read_csv(os.path.join(DATA_DIR, "Train_Outpatientdata-1542865627584.csv"))
test_out = pd.read_csv(os.path.join(DATA_DIR, "Test_Outpatientdata-1542969243754.csv"))

# Add claim type
train_in["ClaimType"] = "inpatient"
train_out["ClaimType"] = "outpatient"
test_in["ClaimType"] = "inpatient"
test_out["ClaimType"] = "outpatient"

# Merge inpatient + outpatient
train_claims = pd.concat([train_in, train_out], axis=0)
test_claims = pd.concat([test_in, test_out], axis=0)

# Add labels to train_claims
train_claims = train_claims.merge(train_claim[["Provider", "PotentialFraud"]].drop_duplicates(), on="Provider", how="left")

# Merge beneficiary data
train_claims = train_claims.merge(train_bene, on="BeneID", how="left")
test_claims = test_claims.merge(test_bene, on="BeneID", how="left")

# =======================
# FEATURE ENGINEERING
# =======================

def preprocess(df):
    # Date columns to datetime
    df["ClaimStartDt"] = pd.to_datetime(df["ClaimStartDt"])
    df["ClaimEndDt"] = pd.to_datetime(df["ClaimEndDt"])
    df["DOB"] = pd.to_datetime(df["DOB"])
    df["DOD"] = pd.to_datetime(df["DOD"], errors='coerce')  # Not all died

    # Age
    df["Age"] = df["ClaimStartDt"].dt.year - df["DOB"].dt.year

    # Claim duration
    df["ClaimDuration"] = (df["ClaimEndDt"] - df["ClaimStartDt"]).dt.days

    # Replace chronic condition codes: 1=No, 2=Yes, others=missing
    for col in df.columns:
        if "ChronicCond_" in col:
            df[col] = df[col].replace({1: 0, 2: 1})

    # Gender (1=Male, 2=Female)
    df["Gender"] = df["Gender"].replace({1: 0, 2: 1})

    return df

train_claims = preprocess(train_claims)
test_claims = preprocess(test_claims)

# =======================
# AGGREGATE BY PROVIDER
# =======================

def aggregate_provider(df, is_train=True):
    agg_funcs = {
        "ClaimID": "count",
        "InscClaimAmtReimbursed": ["sum", "mean"],
        "DeductibleAmtPaid": ["sum", "mean"],
        "ClaimDuration": "mean",
        "Age": "mean",
        "Gender": "mean",
    }

    chronic_cols = [col for col in df.columns if "ChronicCond_" in col]
    for col in chronic_cols:
        agg_funcs[col] = "mean"

    agg_df = df.groupby("Provider").agg(agg_funcs)
    agg_df.columns = ['_'.join(col).strip() for col in agg_df.columns.values]
    agg_df.reset_index(inplace=True)

    if is_train:
        labels = df[["Provider", "PotentialFraud"]].drop_duplicates()
        agg_df = agg_df.merge(labels, on="Provider", how="left")
        le = LabelEncoder()
        agg_df["PotentialFraud"] = le.fit_transform(agg_df["PotentialFraud"]) 

    return agg_df

final_train = aggregate_provider(train_claims, is_train=True)
final_test = aggregate_provider(test_claims, is_train=False)

# =======================
# MODEL TRAINING
# =======================
X = final_train.drop(columns=["Provider", "PotentialFraud"])
y = final_train["PotentialFraud"]

print(X.columns.tolist())

X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# ====== Predict with tuned threshold ======
y_proba = model.predict_proba(X_val)[:, 1]
threshold = 0.3
y_pred = (y_proba > threshold).astype(int)

# ====== Evaluation ======
acc = accuracy_score(y_val, y_pred)
print(f"\nValidation Accuracy: {acc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_val, y_pred)
print("\nConfusion Matrix:")
print(cm)

# Classification Report
report = classification_report(y_val, y_pred, target_names=["No", "Yes"])
print("\nClassification Report:")
print(report)

# ====== Set Output Directory ======
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ====== Plot Confusion Matrix ======
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.show()

# ====== Plot Feature Importances ======
importances = model.feature_importances_
features = X.columns
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices][:15], y=features[indices][:15], palette="viridis")
plt.title("Top 15 Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"))
plt.show()


# =======================
# PREDICT ON TEST SET
# =======================

X_test = final_test.drop(columns=["Provider"])
test_preds = model.predict(X_test)
pred_labels = np.where(test_preds == 1, "Yes", "No")

final_output = pd.DataFrame({
    "Provider": final_test["Provider"],
    "PotentialFraud": pred_labels
})

# =======================
# SAVE FILES
# =======================

final_train.to_csv(os.path.join(OUTPUT_DIR, "final_train.csv"), index=False)
final_test.to_csv(os.path.join(OUTPUT_DIR, "final_test.csv"), index=False)
final_output.to_csv(os.path.join(OUTPUT_DIR, "final_predictions.csv"), index=False)

print("Files saved: final_train.csv, final_test.csv, final_predictions.csv")


#===================================
#SAVE THE MODEL
#===================================
import joblib

# Save the trained model
joblib.dump(model, os.path.join(OUTPUT_DIR, "rf_model.pkl"))
print("Model saved to rf_model.pkl")
