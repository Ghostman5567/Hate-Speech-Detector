"""
Hate Speech Detection API
FastAPI backend serving the ML model with web interface
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os
from utils import preprocess_text
import numpy as np

# Initialize FastAPI app
app = FastAPI(
    title="Hate Speech Detection API",
    description="API for detecting hate speech and offensive language",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model
MODEL_PATH = 'hate_speech_model.pkl'
try:
    model = joblib.load(MODEL_PATH)
    print(f"✓ Model loaded successfully from {MODEL_PATH}")
except FileNotFoundError:
    print(f"⚠ Warning: Model file '{MODEL_PATH}' not found. Please train the model first.")
    model = None

# Class labels
CLASS_LABELS = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}

CLASS_DESCRIPTIONS = {
    0: "This text contains hate speech targeting individuals or groups.",
    1: "This text contains offensive language but may not be hate speech.",
    2: "This text appears to be neutral or non-offensive."
}

CLASS_COLORS = {
    0: "#ef4444",  # Red for hate speech
    1: "#f59e0b",  # Orange for offensive
    2: "#10b981"   # Green for neither
}

# Request/Response models
class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    prediction: str
    prediction_id: int
    confidence: float
    description: str
    color: str
    all_probabilities: dict

# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the landing page"""
    landing_path = os.path.join(static_dir, "landing.html")
    if os.path.exists(landing_path):
        return FileResponse(landing_path)
    return FileResponse(os.path.join(static_dir, "index.html"))

@app.get("/app", response_class=HTMLResponse)
async def read_app():
    """Serve the main app page"""
    html_path = os.path.join(static_dir, "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    else:
        return HTMLResponse(content="""
        <html>
            <body>
                <h1>Hate Speech Detection API</h1>
                <p>Frontend not found. Please create static/index.html</p>
                <p>API Documentation: <a href="/docs">/docs</a></p>
            </body>
        </html>
        """)

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict whether the input text contains hate speech, offensive language, or neither
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running train_model.py"
        )
    
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(
            status_code=400,
            detail="Text input cannot be empty"
        )
    
    try:
        # Preprocess the text
        cleaned_text = preprocess_text(request.text)
        
        if not cleaned_text:
            # If preprocessing removes everything, return neutral
            return PredictionResponse(
                prediction=CLASS_LABELS[2],
                prediction_id=2,
                confidence=0.95,
                description="Text contains no analyzable content after preprocessing.",
                color=CLASS_COLORS[2],
                all_probabilities={
                    "Hate Speech": 0.0,
                    "Offensive Language": 0.0,
                    "Neither": 1.0
                }
            )
        
        # Make prediction
        prediction_id = model.predict([cleaned_text])[0]
        probabilities = model.predict_proba([cleaned_text])[0]
        
        # Get confidence (probability of predicted class)
        confidence = float(probabilities[prediction_id])
        
        # Create probability dictionary
        all_probs = {
            CLASS_LABELS[i]: float(probabilities[i])
            for i in range(len(CLASS_LABELS))
        }
        
        return PredictionResponse(
            prediction=CLASS_LABELS[prediction_id],
            prediction_id=int(prediction_id),
            confidence=confidence,
            description=CLASS_DESCRIPTIONS[prediction_id],
            color=CLASS_COLORS[prediction_id],
            all_probabilities=all_probs
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during prediction: {str(e)}"
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/feedback")
async def submit_feedback(request: dict):
    """
    Submit user feedback on a prediction
    
    Request body:
    {
        "text": "original text",
        "model_prediction": "Hate Speech",
        "model_confidence": 0.85,
        "user_correction": "Neither",  // User's correction if model was wrong
        "is_correct": false,  // Whether user agrees with model
        "feedback_reason": "This is actually just a quote from a movie",
        "all_probabilities": {...}
    }
    """
    try:
        from feedback import save_feedback
        
        save_feedback(
            text=request.get('text', ''),
            model_prediction=request.get('model_prediction', ''),
            model_confidence=request.get('model_confidence', 0.0),
            user_correction=request.get('user_correction', ''),
            is_correct=request.get('is_correct', False),
            feedback_reason=request.get('feedback_reason', ''),
            all_probabilities=request.get('all_probabilities', {})
        )
        
        return {
            "status": "success",
            "message": "Thank you for your feedback! This will help improve the model."
        }
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error saving feedback: {str(e)}"
        )

@app.get("/feedback/stats")
async def get_feedback_statistics():
    """Get statistics about collected feedback"""
    try:
        from feedback import get_feedback_stats
        return get_feedback_stats()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving feedback stats: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Hate Speech Detection API...")
    print("📍 Server will be available at: http://localhost:8000")
    print("📚 API Documentation at: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
