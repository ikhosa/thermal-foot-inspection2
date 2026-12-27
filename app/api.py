import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import UnidentifiedImageError

from inference import Predictor

app = FastAPI(title="Thermal foot inspection (research demo)")
predictor = Predictor()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = file.file.read(5_000_001)
    if len(data) > 5_000_000:
        raise HTTPException(413, "Image is larger than 5 MB")
    try:
        score, label, _, _ = predictor(io.BytesIO(data))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Not a readable image")
    return {"score": round(score, 4), "label": label, "threshold": predictor.threshold,
            "note": "Research demo, not a medical diagnosis"}
