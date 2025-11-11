"""
FastAPI backend for real-time avatar manipulation inference.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from inference import InferencePipeline
from dataset_gen import build_prompts


app = FastAPI(title="RAS Inference API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance (lazy loaded)
_pipeline: Optional[InferencePipeline] = None


def get_pipeline() -> InferencePipeline:
    """Get or initialize inference pipeline."""
    global _pipeline
    if _pipeline is None:
        raise HTTPException(
            status_code=500,
            detail="Pipeline not initialized. Call /init first or set environment variables."
        )
    return _pipeline


# Request/Response models
class PredictRequest(BaseModel):
    c_start: List[float]
    text_prompt: str
    strength: float = 1.0


class PredictResponse(BaseModel):
    delta_c: List[float]


class GenerateRequest(BaseModel):
    c_start: List[float]
    delta_c: List[float]


class GenerateResponse(BaseModel):
    texture: str  # base64 encoded image
    shape: str    # base64 encoded image
    normals: str  # base64 encoded image


class FullPipelineRequest(BaseModel):
    c_start: List[float]
    text_prompt: str
    strength: float = 1.0


class FullPipelineResponse(BaseModel):
    delta_c: List[float]
    texture: str
    shape: str
    normals: str
    views: List[str]  # base64 encoded images


def tensor_to_base64(tensor: torch.Tensor, pipeline: InferencePipeline) -> str:
    """Convert tensor to base64 encoded PNG."""
    img = pipeline.tensor_to_image(tensor)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "pipeline_loaded": _pipeline is not None}


@app.post("/init")
async def init_pipeline(
    student_path: str = "results/student/manipulation_net.pth",
    tbgan_path: str = "tbgan_pytorch_weights.pt",
    device: str = "cuda",
    image_size: int = 320,
):
    """Initialize the inference pipeline."""
    global _pipeline
    try:
        _pipeline = InferencePipeline(
            student_path=student_path,
            tbgan_path=tbgan_path,
            device=device,
            image_size=image_size,
        )
        return {"status": "ok", "message": "Pipeline initialized"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to initialize pipeline: {str(e)}")


@app.get("/presets")
async def get_presets():
    """Get list of preset prompts."""
    return {"prompts": build_prompts()}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Predict delta_c from text prompt."""
    pipeline = get_pipeline()
    
    try:
        c_start = torch.tensor(request.c_start, dtype=torch.float32)
        if len(c_start.shape) == 1:
            c_start = c_start.unsqueeze(0)
        
        delta_c = pipeline.predict_delta_c(
            c_start=c_start,
            text_prompt=request.text_prompt,
            strength=request.strength,
        )
        
        # Convert to list
        if delta_c.dim() > 1:
            delta_c = delta_c.squeeze(0)
        delta_c_list = delta_c.cpu().tolist()
        
        return PredictResponse(delta_c=delta_c_list)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """Generate avatar maps from latent codes."""
    pipeline = get_pipeline()
    
    try:
        c_start = torch.tensor(request.c_start, dtype=torch.float32)
        delta_c = torch.tensor(request.delta_c, dtype=torch.float32)
        
        if len(c_start.shape) == 1:
            c_start = c_start.unsqueeze(0)
        if len(delta_c.shape) == 1:
            delta_c = delta_c.unsqueeze(0)
        
        texture, shape, normals = pipeline.generate_avatar(c_start, delta_c)
        
        return GenerateResponse(
            texture=tensor_to_base64(texture, pipeline),
            shape=tensor_to_base64(shape, pipeline),
            normals=tensor_to_base64(normals, pipeline),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/full_pipeline", response_model=FullPipelineResponse)
async def full_pipeline(request: FullPipelineRequest):
    """Run full pipeline: predict → generate → render."""
    pipeline = get_pipeline()
    
    try:
        c_start = torch.tensor(request.c_start, dtype=torch.float32)
        if len(c_start.shape) == 1:
            c_start = c_start.unsqueeze(0)
        
        result = pipeline.full_pipeline(
            c_start=c_start,
            text_prompt=request.text_prompt,
            strength=request.strength,
        )
        
        # Convert delta_c to list
        delta_c = result["delta_c"]
        if delta_c.dim() > 1:
            delta_c = delta_c.squeeze(0)
        delta_c_list = delta_c.cpu().tolist()
        
        # Convert images to base64
        views_b64 = [tensor_to_base64(view, pipeline) for view in result["views"]]
        
        return FullPipelineResponse(
            delta_c=delta_c_list,
            texture=tensor_to_base64(result["texture"], pipeline),
            shape=tensor_to_base64(result["shape"], pipeline),
            normals=tensor_to_base64(result["normals"], pipeline),
            views=views_b64,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    
    # Auto-initialize pipeline if environment variables are set
    import os
    student_path = os.getenv("STUDENT_PATH", "results/student/manipulation_net.pth")
    tbgan_path = os.getenv("TBGAN_PATH", "tbgan_pytorch_weights.pt")
    device = os.getenv("DEVICE", "cuda")
    image_size = int(os.getenv("IMAGE_SIZE", "320"))
    
    if Path(student_path).exists() and Path(tbgan_path).exists():
        print("Auto-initializing pipeline...")
        _pipeline = InferencePipeline(
            student_path=student_path,
            tbgan_path=tbgan_path,
            device=device,
            image_size=image_size,
        )
    
    uvicorn.run(app, host="0.0.0.0", port=8000)

