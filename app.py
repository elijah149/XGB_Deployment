from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# === LOAD MODEL ===
model_path = "R75_XGBoost_Model.pkl"
model = joblib.load(model_path)
print("Model loaded:", type(model))

app = FastAPI(title="XGBoost Classifier API")

# === INPUT SCHEMA ===
class InputData(BaseModel):
    features: list  # List of 14 numbers

# === PREDICTION ENDPOINT ===
@app.post("/predict")
def predict(data: InputData):
    try:
        x = np.array(data.features).reshape(1, -1)
        prediction = model.predict(x)
        probabilities = model.predict_proba(x)
        # Round highest probability to 1, others to 0
        probs_0_1 = (probabilities == probabilities.max(axis=1, keepdims=True)).astype(int).tolist()
        return {
            "prediction": int(prediction[0]),
            "probabilities": probs_0_1
        }
    except Exception as e:
        return {"error": str(e)}