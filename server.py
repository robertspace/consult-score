"""
FastAPI service for consult quality scoring
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
from pathlib import Path


class UTF8JSONResponse(JSONResponse):
    # Without an explicit charset, Windows PowerShell 5.1 decodes Vietnamese text as Latin-1.
    media_type = "application/json; charset=utf-8"


app = FastAPI(
    default_response_class=UTF8JSONResponse,
    title="Consult Score API",
    description="Đánh giá chất lượng tư vấn nhân viên (1-5 điểm)",
    version="1.0.0"
)

# Config
MODEL_DIR = Path(__file__).resolve().parent / "model"
MAX_LENGTH = 128  # Match training config
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Score -> label mapping (must match train_colab.ipynb)
SCORE_LABELS = {
    1: "Kém",
    2: "Cần cải thiện",
    3: "Đạt",
    4: "Tốt",
    5: "Chuyên nghiệp",
}

print(f"Loading model from: {MODEL_DIR}")
print(f"Using device: {device}")

# Load model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

print("Model loaded successfully!")


# Request/Response models
class AnalyzeRequest(BaseModel):
    message: str


class AnalyzeResponse(BaseModel):
    message: str
    predicted_score: int  # 1-5
    predicted_label: str
    confidence: float
    score_distribution: dict
    label_distribution: dict
    latency_ms: int


@app.get("/health")
def health():
    """Health check endpoint"""
    return {
        "status": "ok",
        "model_loaded": True,
        "model_path": str(MODEL_DIR),
        "device": str(device)
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    """
    Đánh giá chất lượng tư vấn của nhân viên

    Returns:
        - predicted_score: Điểm dự đoán (1-5)
        - confidence: Độ tin cậy (0-1)
        - score_distribution: Phân bố xác suất cho từng điểm
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty")

    import time
    start = time.time()

    try:
        # Tokenize
        inputs = tokenizer(
            request.message,
            max_length=MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)

        # Inference
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)[0]

            # Get predicted class (0-4) and convert to score (1-5)
            predicted_class = torch.argmax(probs).item()
            predicted_score = predicted_class + 1
            confidence = probs[predicted_class].item()

            # Score distribution (by number + by label)
            score_distribution = {
                str(i + 1): round(probs[i].item(), 3)
                for i in range(5)
            }
            label_distribution = {
                SCORE_LABELS[i + 1]: round(probs[i].item(), 3)
                for i in range(5)
            }

        latency = int((time.time() - start) * 1000)

        return AnalyzeResponse(
            message=request.message[:100],  # Truncate for response
            predicted_score=predicted_score,
            predicted_label=SCORE_LABELS[predicted_score],
            confidence=round(confidence, 3),
            score_distribution=score_distribution,
            label_distribution=label_distribution,
            latency_ms=latency
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8104)
