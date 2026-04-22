from fastapi import FastAPI, HTTPException
from app.schemas import PredictionResponse, TicketRequest
from pipelines.prediction_pipeline import PredictionPipeline

app = FastAPI(title="Ticket Resolution Time Prediction API")

@app.get("/")
def health_check():
    return {"status": "ok", "message": "API is running"}

@app.post("/predict", response_model=PredictionResponse)
def predict_resolution_time(request: TicketRequest):
    try:
        pipeline = PredictionPipeline()
        prediction = pipeline.predict(request.model_dump())
        return PredictionResponse(
            predicted_resolution_time_hours=prediction,
            message="Prediction generated successfully",
        )
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Model artifacts not found. Run training first.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
