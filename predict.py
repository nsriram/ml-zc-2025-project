from typing import Optional

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field


# Input data model for employee attrition record
class EmployeeRecord(BaseModel):
    Age: int = Field(..., ge=18, le=100, description="Employee age")
    Department: str = Field(..., description="Department (Sales, Engineering, Operations, Marketing, Finance, IT, HR)")
    JobLevel: int = Field(..., ge=1, le=5, description="Job level (1-5)")
    YearsAtCompany: int = Field(..., ge=0, description="Years at company")
    MonthlyIncome: float = Field(..., ge=0, description="Monthly income")
    JobSatisfaction: int = Field(..., ge=1, le=5, description="Job satisfaction (1-5)")
    WorkLifeBalance: int = Field(..., ge=1, le=4, description="Work-life balance (1-4)")
    OverTime: str = Field(..., description="Overtime (Yes/No)")
    DistanceFromHome: float = Field(..., ge=0, description="Distance from home in km")
    PromotionLast5Years: str = Field(..., description="Promotion in last 5 years (Yes/No)")
    PerformanceRating: int = Field(..., ge=1, le=4, description="Performance rating (1-4)")
    TrainingHoursLastYear: int = Field(..., ge=0, description="Training hours last year")


# Output data model for attrition prediction response
class AttritionPredictionResponse(BaseModel):
    attrition_probability: float
    will_leave: bool


# Load the trained model from a joblib file
model = joblib.load("employee_attrition_prediction_model_v1_0.joblib")


# Function to predict attrition probability
def predict_attrition(record: EmployeeRecord) -> float:
    data = pd.DataFrame([record.model_dump()])
    prob = model.predict_proba(data)[0, 1]
    return float(prob)


# Create FastAPI app
app = FastAPI(title="employee-attrition-prediction")


# Define a GET / endpoint that returns a welcome message
@app.get("/")
def home():
    return {"message": "Welcome to the Employee Attrition Prediction API!"}


# Define a POST /predict endpoint that takes an EmployeeRecord and returns AttritionPredictionResponse
@app.post("/predict")
def predict(record: EmployeeRecord) -> AttritionPredictionResponse:
    prob = predict_attrition(record)
    return AttritionPredictionResponse(
        attrition_probability=prob,
        will_leave=prob >= 0.5
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)