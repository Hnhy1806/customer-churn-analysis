from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

ARTIFACTS_PATH = Path(__file__).resolve().parent / "models" / "churn_app_artifacts.joblib"

TIER_ACTIONS = {
    "Low": "No outreach needed. Below the 0.30 contact threshold.",
    "Medium": "Low-cost touch: email or check-in call.",
    "High": "Proactive outreach: service review and a retention offer.",
    "Critical": "Priority: personal call and a contract-upgrade offer.",
}
MIN_EFFECT = 0.05  # ignore tiny contributions when listing drivers


class CustomerFeatures(BaseModel):
    """Input features matching the Streamlit UI and model pipeline."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.10,
                "TotalCharges": 95.10,
            }
        }
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    tenure: int = Field(..., ge=0, description="Customer tenure in months.")
    PhoneService: Literal["No", "Yes"]
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["No", "Yes"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, description="Monthly charges in USD.")
    TotalCharges: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Total charges in USD. Defaults to tenure * MonthlyCharges if omitted.",
    )

    @model_validator(mode="after")
    def fill_default_total_charges(self) -> "CustomerFeatures":
        if self.TotalCharges is None:
            self.TotalCharges = round(self.tenure * self.MonthlyCharges, 2)
        return self


class FeatureDriver(BaseModel):
    feature: str
    label: str
    shap_value: float


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: bool
    contact_recommended: bool
    threshold: float
    risk_level: str
    recommended_action: str
    expected_monthly_loss: float
    total_charges_used: float
    raising_risk_drivers: list[FeatureDriver]
    lowering_risk_drivers: list[FeatureDriver]
    shap_contributions: dict[str, float]


def explain_customer(customer: pd.DataFrame, artifacts: dict) -> pd.Series:
    """Grouped SHAP values: weight * (customer value - training average)."""
    pipe = artifacts["pipeline"]
    x = pipe.named_steps["preprocess"].transform(customer)
    coef = pipe.named_steps["model"].coef_[0]
    contributions = pd.DataFrame(
        coef * (x - artifacts["feature_means"]),
        columns=artifacts["feature_names"],
        index=customer.index,
    )
    return contributions.T.groupby(artifacts["feature_groups"]).sum().T.iloc[0]


def assign_tier(probability: float, artifacts: dict) -> str:
    tier = pd.cut(
        np.array([probability]),
        bins=artifacts["risk_bins"],
        labels=artifacts["risk_labels"],
        right=False,
    )[0]
    return str(tier)


def driver_label(group: str, inputs: dict) -> str:
    if group == "Tenure & billing":
        return f"Tenure & billing ({inputs['tenure']} mo, ${inputs['MonthlyCharges']:.0f}/mo)"
    value = inputs[group]
    if group == "SeniorCitizen":
        value = "Yes" if value == 1 else "No"
    return f"{group} = {value}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifacts = joblib.load(ARTIFACTS_PATH)
    yield
    app.state.artifacts = None


app = FastAPI(
    title="Customer Churn Risk Predictor API",
    description="FastAPI inference service for customer churn probability, risk tiers, and SHAP drivers.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request) -> dict[str, bool | str]:
    loaded = getattr(request.app.state, "artifacts", None) is not None
    return {"status": "ok" if loaded else "unavailable", "model_loaded": loaded}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures, request: Request) -> PredictionResponse:
    artifacts = getattr(request.app.state, "artifacts", None)
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    inputs = features.model_dump()
    customer = pd.DataFrame([inputs])[artifacts["input_columns"]]

    probability = float(artifacts["pipeline"].predict_proba(customer)[0, 1])
    threshold = float(artifacts["threshold"])
    flagged = probability >= threshold
    tier = assign_tier(probability, artifacts)
    grouped = explain_customer(customer, artifacts)

    raising_series = grouped[grouped >= MIN_EFFECT].sort_values(ascending=False).head(3)
    lowering_series = grouped[grouped <= -MIN_EFFECT].sort_values().head(3)

    raising_drivers = [
        FeatureDriver(
            feature=group,
            label=driver_label(group, inputs),
            shap_value=round(float(val), 4),
        )
        for group, val in raising_series.items()
    ]
    lowering_drivers = [
        FeatureDriver(
            feature=group,
            label=driver_label(group, inputs),
            shap_value=round(float(val), 4),
        )
        for group, val in lowering_series.items()
    ]
    sorted_contributions = {
        group: round(float(val), 4)
        for group, val in grouped.reindex(
            grouped.abs().sort_values(ascending=False).index
        ).items()
    }

    return PredictionResponse(
        churn_probability=round(probability, 4),
        churn_prediction=flagged,
        contact_recommended=flagged,
        threshold=threshold,
        risk_level=tier,
        recommended_action=TIER_ACTIONS[tier],
        expected_monthly_loss=round(probability * inputs["MonthlyCharges"], 2),
        total_charges_used=float(inputs["TotalCharges"]),
        raising_risk_drivers=raising_drivers,
        lowering_risk_drivers=lowering_drivers,
        shap_contributions=sorted_contributions,
    )
