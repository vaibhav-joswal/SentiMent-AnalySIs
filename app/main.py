"""
SentimentSense - FastAPI Application
------------------------------------
Main application file for the sentiment analysis web service.

To run the application:
    uvicorn app.main:app --reload
"""

import pickle
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from app.preprocess import preprocessor


# Initialize FastAPI app
app = FastAPI(
    title="SentimentSense API",
    description="A sentiment analysis API that classifies text as Positive, Negative, or Neutral",
    version="1.0.0"
)

# Setup Jinja2 templates for HTML rendering
templates = Jinja2Templates(directory="app/templates")


# Load the trained model and TF-IDF vectorizer
print("🔄 Loading ML model and vectorizer...")
try:
    with open('model/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model/tfidf.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    print("✅ Model and vectorizer loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Model files not found. Please run 'python train_model.py' first.")
    model = None
    tfidf = None


# Pydantic model for API request validation
class TextInput(BaseModel):
    """
    Request body model for the prediction endpoint
    """
    text: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "This movie was absolutely fantastic! I loved it!"
            }
        }


class PredictionResponse(BaseModel):
    """
    Response model for the prediction endpoint
    """
    text: str
    sentiment: str
    confidence: float
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "This movie was absolutely fantastic! I loved it!",
                "sentiment": "positive",
                "confidence": 95.8
            }
        }


def predict_sentiment(text: str):
    """
    Predict sentiment for a given text
    
    Args:
        text (str): Input text to analyze
        
    Returns:
        dict: Dictionary containing sentiment and confidence
    """
    if model is None or tfidf is None:
        return {
            "sentiment": "error",
            "confidence": 0.0,
            "message": "Model not loaded. Please train the model first."
        }
    
    # Preprocess the text
    cleaned_text = preprocessor.clean_text(text)
    
    # Vectorize the text
    vectorized_text = tfidf.transform([cleaned_text])
    
    # Make prediction
    prediction = model.predict(vectorized_text)[0]
    
    # Get prediction probabilities
    probabilities = model.predict_proba(vectorized_text)[0]
    confidence = max(probabilities) * 100
    
    return {
        "sentiment": prediction,
        "confidence": round(confidence, 2)
    }


# ==================== ROUTES ====================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """
    Render the home page with the sentiment analysis form
    """
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze", response_class=HTMLResponse)
async def analyze_form(request: Request, text: str = Form(...)):
    """
    Handle form submission from the web interface
    
    Args:
        text (str): User input from the form
        
    Returns:
        HTMLResponse: Rendered HTML with results
    """
    result = predict_sentiment(text)
    
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "text": text,
            "sentiment": result["sentiment"],
            "confidence": result["confidence"]
        }
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_api(input_data: TextInput):
    """
    REST API endpoint for sentiment prediction
    
    This endpoint accepts JSON input and returns sentiment prediction.
    Perfect for integration with other applications.
    
    Args:
        input_data (TextInput): JSON body with 'text' field
        
    Returns:
        PredictionResponse: JSON response with sentiment and confidence
    """
    result = predict_sentiment(input_data.text)
    
    return {
        "text": input_data.text,
        "sentiment": result["sentiment"],
        "confidence": result["confidence"]
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify the service is running
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "vectorizer_loaded": tfidf is not None
    }


@app.get("/stats")
async def model_stats():
    """
    Get information about the loaded model
    """
    if model is None or tfidf is None:
        return {"error": "Model not loaded"}
    
    return {
        "model_type": type(model).__name__,
        "vocabulary_size": len(tfidf.vocabulary_),
        "classes": model.classes_.tolist(),
        "n_features": model.n_features_in_
    }


# Run the app (for development only)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)