# ml_tools.py

"""
ML Tools Wrapper for LangGraph / LangChain

This file:
- Loads your 3 trained ML models
- Wraps them into clean, JSON-friendly tool functions
- Defines JSON schemas for tool-calling
"""

import joblib
import pandas as pd
from typing import Dict, Any, List
import os
from dotenv import load_dotenv

# Load env (not strictly required here, but good practice)
load_dotenv()


# ----------------------------------------------------------------------
# 1. Load all three ML models
# ----------------------------------------------------------------------

DEFECT_MODEL_PATH = "defect_probability_model.joblib"
ROOT_CAUSE_MODEL_PATH = "root_cause_classifier.joblib"
RISK_MODEL_PATH = "risk_forecast_model.joblib"

try:
    defect_model = joblib.load(DEFECT_MODEL_PATH)
    root_cause_model = joblib.load(ROOT_CAUSE_MODEL_PATH)
    risk_model = joblib.load(RISK_MODEL_PATH)
except Exception as e:
    print("Error loading models:", e)
    raise


# ----------------------------------------------------------------------
# 2. TOOL 1: Defect Probability
# ----------------------------------------------------------------------

def predict_defect_probability_tool(
    thickness: float,
    weight: float,
    temperature: float,
    humidity: float,
    machine_speed: float,
    operator_experience: int,
) -> Dict[str, Any]:
    df = pd.DataFrame([{
        "thickness": thickness,
        "weight": weight,
        "temperature": temperature,
        "humidity": humidity,
        "machine_speed": machine_speed,
        "operator_experience": operator_experience,
    }])

    prob = float(defect_model.predict_proba(df)[:, 1][0])

    return {
        "defect_probability": prob,
        "interpretation": (
            "Higher value means higher chance that the batch is defective. "
            "If probability > 0.6, batch requires inspection."
        ),
    }


def get_defect_probability_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "predict_defect_probability",
            "description": "Predict defect probability for a batch using process measurements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "thickness": {"type": "number"},
                    "weight": {"type": "number"},
                    "temperature": {"type": "number"},
                    "humidity": {"type": "number"},
                    "machine_speed": {"type": "number"},
                    "operator_experience": {"type": "integer"},
                },
                "required": [
                    "thickness",
                    "weight",
                    "temperature",
                    "humidity",
                    "machine_speed",
                    "operator_experience",
                ],
            },
        },
    }


# ----------------------------------------------------------------------
# 3. TOOL 2: Root Cause Classifier
# ----------------------------------------------------------------------

def predict_root_cause_tool(
    temp_deviation: float,
    vibration_level: float,
    moisture_level: float,
    operator_experience: int,
    material_batch_quality: float,
    shift: str,
    machine_id: str,
) -> Dict[str, Any]:
    df = pd.DataFrame([{
        "temp_deviation": temp_deviation,
        "vibration_level": vibration_level,
        "moisture_level": moisture_level,
        "operator_experience": operator_experience,
        "material_batch_quality": material_batch_quality,
        "shift": shift,
        "machine_id": machine_id,
    }])

    pred = root_cause_model.predict(df)[0]
    proba = root_cause_model.predict_proba(df)[0]
    classes = list(root_cause_model.classes_)

    class_probs = {cls: float(p) for cls, p in zip(classes, proba)}

    return {
        "predicted_root_cause": pred,
        "class_probabilities": class_probs,
    }


def get_root_cause_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "predict_root_cause",
            "description": "Classify the most likely root cause (MATERIAL, MACHINE, HUMAN, ENVIRONMENT).",
            "parameters": {
                "type": "object",
                "properties": {
                    "temp_deviation": {"type": "number"},
                    "vibration_level": {"type": "number"},
                    "moisture_level": {"type": "number"},
                    "operator_experience": {"type": "integer"},
                    "material_batch_quality": {"type": "number"},
                    "shift": {"type": "string"},
                    "machine_id": {"type": "string"},
                },
                "required": [
                    "temp_deviation",
                    "vibration_level",
                    "moisture_level",
                    "operator_experience",
                    "material_batch_quality",
                    "shift",
                    "machine_id",
                ],
            },
        },
    }


# ----------------------------------------------------------------------
# 4. TOOL 3: Risk Forecast Model
# ----------------------------------------------------------------------

def predict_risk_score_tool(
    avg_temp: float,
    temp_std: float,
    avg_vibration: float,
    vibration_spikes: int,
    unplanned_stops: int,
    defect_rate_last_24h: float,
    operator_changes: int,
) -> Dict[str, Any]:

    df = pd.DataFrame([{
        "avg_temp": avg_temp,
        "temp_std": temp_std,
        "avg_vibration": avg_vibration,
        "vibration_spikes": vibration_spikes,
        "unplanned_stops": unplanned_stops,
        "defect_rate_last_24h": defect_rate_last_24h,
        "operator_changes": operator_changes,
    }])

    score = float(risk_model.predict(df)[0])

    return {
        "risk_score": score,
        "interpretation": (
            "0 = low risk, 1 = extremely high risk. "
            "High vibration, temperature swings, and unplanned stops increase the score."
        ),
    }


def get_risk_forecast_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "predict_risk_score",
            "description": "Predict operational risk score (0-1) using the last 24 hours of metrics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "avg_temp": {"type": "number"},
                    "temp_std": {"type": "number"},
                    "avg_vibration": {"type": "number"},
                    "vibration_spikes": {"type": "integer"},
                    "unplanned_stops": {"type": "integer"},
                    "defect_rate_last_24h": {"type": "number"},
                    "operator_changes": {"type": "integer"},
                },
                "required": [
                    "avg_temp",
                    "temp_std",
                    "avg_vibration",
                    "vibration_spikes",
                    "unplanned_stops",
                    "defect_rate_last_24h",
                    "operator_changes",
                ],
            },
        },
    }


# ----------------------------------------------------------------------
# 5. Combine all tool schemas (optional helper)
# ----------------------------------------------------------------------

def get_all_ml_tool_schemas() -> List[Dict[str, Any]]:
    return [
        get_defect_probability_tool_schema(),
        get_root_cause_tool_schema(),
        get_risk_forecast_tool_schema(),
    ]


# ----------------------------------------------------------------------
# Manual test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    print("\nTesting Defect Probability Tool:")
    print(predict_defect_probability_tool(
        thickness=0.95,
        weight=10.1,
        temperature=85,
        humidity=45,
        machine_speed=130,
        operator_experience=1,
    ))

    print("\nTesting Root Cause Tool:")
    print(predict_root_cause_tool(
        temp_deviation=6,
        vibration_level=0.9,
        moisture_level=0.35,
        operator_experience=1,
        material_batch_quality=0.7,
        shift="NIGHT",
        machine_id="M3",
    ))

    print("\nTesting Risk Forecast Tool:")
    print(predict_risk_score_tool(
        avg_temp=83,
        temp_std=4,
        avg_vibration=0.7,
        vibration_spikes=5,
        unplanned_stops=2,
        defect_rate_last_24h=0.18,
        operator_changes=2,
    ))
