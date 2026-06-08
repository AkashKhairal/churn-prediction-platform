"""
Pydantic schemas for API request/response models.
"""

from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    """Single customer input for churn prediction."""
    gender: str = Field(..., description="Male or Female", examples=["Male"])
    SeniorCitizen: int = Field(..., ge=0, le=1, description="1 if senior, 0 otherwise", examples=[0])
    Partner: str = Field(..., description="Yes or No", examples=["Yes"])
    Dependents: str = Field(..., description="Yes or No", examples=["No"])
    tenure: int = Field(..., ge=0, le=72, description="Months with the company", examples=[12])
    PhoneService: str = Field(..., description="Yes or No", examples=["Yes"])
    MultipleLines: str = Field(..., description="Yes, No, or No phone service", examples=["No"])
    InternetService: str = Field(..., description="DSL, Fiber optic, or No", examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., description="Yes, No, or No internet service", examples=["No"])
    OnlineBackup: str = Field(..., description="Yes, No, or No internet service", examples=["Yes"])
    DeviceProtection: str = Field(..., description="Yes, No, or No internet service", examples=["No"])
    TechSupport: str = Field(..., description="Yes, No, or No internet service", examples=["No"])
    StreamingTV: str = Field(..., description="Yes, No, or No internet service", examples=["Yes"])
    StreamingMovies: str = Field(..., description="Yes, No, or No internet service", examples=["No"])
    Contract: str = Field(..., description="Month-to-month, One year, or Two year", examples=["Month-to-month"])
    PaperlessBilling: str = Field(..., description="Yes or No", examples=["Yes"])
    PaymentMethod: str = Field(
        ...,
        description="Electronic check, Mailed check, Bank transfer (automatic), or Credit card (automatic)",
        examples=["Electronic check"]
    )
    MonthlyCharges: float = Field(..., ge=0, le=200, description="Monthly charge amount", examples=[70.35])
    TotalCharges: float = Field(..., ge=0, description="Total charges to date", examples=[845.50])


class FeatureContribution(BaseModel):
    """A single feature contribution entry."""
    feature: str = Field(..., description="Feature name")
    importance: float = Field(..., description="Importance score")


class PredictionResponse(BaseModel):
    """Response from a single prediction."""
    customer_data: Dict = Field(..., description="Input data echoed back")
    churn_prediction: int = Field(..., description="0 = No Churn, 1 = Churn")
    churn_probability: float = Field(..., description="Probability of churn (0-1)")
    churn_label: str = Field(..., description="Human-readable label")
    risk_level: str = Field(..., description="Low, Medium, or High risk")
    top_features: List[FeatureContribution] = Field(
        ..., description="Top contributing features"
    )


class BatchInput(BaseModel):
    """Batch prediction input."""
    customers: List[CustomerInput] = Field(..., description="List of customer records")


class BatchResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse]
    summary: Dict = Field(..., description="Batch summary statistics")


class ModelInfo(BaseModel):
    """Model metadata response."""
    model_name: str
    metrics: Dict[str, float]
    n_features: int
    feature_names: List[str]


class FeatureImportance(BaseModel):
    """Feature importance response."""
    features: List[FeatureContribution]
    model_name: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    version: str
