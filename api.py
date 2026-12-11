from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal
import joblib
import pandas as pd

app = FastAPI(
    title="Loan Default Risk Prediction API",
    description="Real-time credit risk scoring microservice for banking, SACCO, and fintech systems.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

artifact = joblib.load("loan_default_model.pkl")
model = artifact["model"]
feature_columns = list(artifact["columns"])


class LoanApplicant(BaseModel):
    age: int = Field(..., ge=18, le=100, example=32, description="Applicant age in years")
    annual_income: float = Field(..., gt=0, example=65000.0, description="Annual income")
    credit_score: int = Field(..., ge=300, le=850, example=680, description="Credit bureau score (300-850)")
    debt_to_income: float = Field(..., ge=0.0, le=1.5, example=0.28, description="Debt-to-income ratio (e.g., 0.28)")
    loan_amount: float = Field(..., gt=0, example=15000.0, description="Requested loan amount")
    loan_term_months: int = Field(..., gt=0, example=36, description="Loan repayment period in months")
    late_payments_2yr: int = Field(..., ge=0, example=0, description="Late payments in the last 2 years")
    employment_type: Literal["salaried", "self_employed", "retired", "unemployed"] = Field(
        ..., example="salaried", description="Employment status"
    )
    home_ownership: Literal["own", "rent", "mortgage"] = Field(
        ..., example="rent", description="Housing status"
    )
    loan_purpose: Literal["business", "debt_consolidation", "home_improvement", "medical", "personal"] = Field(
        ..., example="business", description="Purpose of the loan"
    )


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "Loan Default Risk Prediction API",
        "model": "Random Forest Classifier",
        "expected_features": len(feature_columns)
    }


@app.post("/predict")
def predict_default_risk(applicant: LoanApplicant):
    try:
        input_data = {
            "age": applicant.age,
            "annual_income": applicant.annual_income,
            "credit_score": applicant.credit_score,
            "debt_to_income": applicant.debt_to_income,
            "loan_amount": applicant.loan_amount,
            "loan_term_months": applicant.loan_term_months,
            "late_payments_2yr": applicant.late_payments_2yr,
        }

        emp_col = f"employment_type_{applicant.employment_type.lower()}"
        home_col = f"home_ownership_{applicant.home_ownership.lower()}"
        purpose_col = f"loan_purpose_{applicant.loan_purpose.lower()}"

        input_data[emp_col] = 1
        input_data[home_col] = 1
        input_data[purpose_col] = 1

        df = pd.DataFrame([input_data]).reindex(columns=feature_columns, fill_value=0)

        prediction = int(model.predict(df)[0])
        probabilities = model.predict_proba(df)[0]
        repay_prob = round(float(probabilities[0]) * 100, 2)
        default_prob = round(float(probabilities[1]) * 100, 2)

        if default_prob < 30.0:
            risk_level = "Low Risk"
            recommendation = "Approve Loan"
        elif default_prob < 60.0:
            risk_level = "Moderate Risk"
            recommendation = "Manual Underwriting Review"
        else:
            risk_level = "High Risk"
            recommendation = "Decline / Require Collateral"

        return {
            "prediction": prediction,
            "status": "High Default Risk" if prediction == 1 else "Low Default Risk",
            "default_probability_percent": default_prob,
            "repayment_probability_percent": repay_prob,
            "risk_tier": risk_level,
            "lending_recommendation": recommendation
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
