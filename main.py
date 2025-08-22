from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import numpy as np
from typing import List
import logging
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load trained RandomForest model
model = joblib.load("rf_model.pkl")

# Create FastAPI app
app = FastAPI(
    title="Iris RandomForest API",
    description="FastAPI app for Iris flower classification using RandomForest",
    version="1.0"
)

# Input schema
class IrisInput(BaseModel):
    SepalLengthCm: float
    SepalWidthCm: float
    PetalLengthCm: float
    PetalWidthCm: float

# Output schema with confidence
class PredictionOutput(BaseModel):
    prediction: str
    confidence: float = None

# Serve simple HTML form for testing
@app.get("/", response_class=HTMLResponse)
def read_root():
    try:
        with open("index.html", "r") as f:
            html_content = f.read()
        return html_content
    except Exception as e:
        logger.error(f"Error loading HTML form: {e}")
        raise HTTPException(status_code=500, detail="Could not load the HTML form")

# Health check endpoint
@app.get("/health")
def health_check():
    return {"status": "healthy", "message": "API is running"}

# Single prediction endpoint
@app.post("/predict", response_model=PredictionOutput)
def predict(data: IrisInput):
    logger.info(f"Received prediction request: {data}")
    try:
        features = np.array([[data.SepalLengthCm, data.SepalWidthCm,
                              data.PetalLengthCm, data.PetalWidthCm]])
        prediction = model.predict(features)[0]

        # Check if model supports probability prediction
        if hasattr(model, "predict_proba"):
            confidence = float(np.max(model.predict_proba(features)))
        else:
            confidence = None

        logger.info(f"Prediction result: {prediction} with confidence {confidence}")
        return PredictionOutput(prediction=prediction, confidence=confidence)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

# Batch prediction endpoint
@app.post("/batch_predict", response_model=List[PredictionOutput])
def batch_predict(data: List[IrisInput]):
    logger.info(f"Received batch prediction request with {len(data)} samples")
    try:
        features = np.array([[d.SepalLengthCm, d.SepalWidthCm, d.PetalLengthCm, d.PetalWidthCm] for d in data])
        predictions = model.predict(features)
        confidences = None
        if hasattr(model, "predict_proba"):
            confidences = np.max(model.predict_proba(features), axis=1)
        results = []
        for i, pred in enumerate(predictions):
            conf = float(confidences[i]) if confidences is not None else None
            results.append(PredictionOutput(prediction=pred, confidence=conf))
        logger.info(f"Batch prediction completed")
        return results
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=400, detail=str(e))

# Model info endpoint
@app.get("/model-info")
def model_info():
    return {
        "model_type": "Random Forest Classifier",
        "problem_type": "Classification",
        "features": ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
        "classes": model.classes_.tolist()
    }
