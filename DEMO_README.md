# Real-Time Avatar Stylizer (RAS) - Demo Guide

## Overview

This demo showcases real-time text-driven 3D avatar manipulation using a trained student model that predicts latent code changes from text prompts.

## Prerequisites

1. **Trained Student Model**: `results/student/manipulation_net.pth`
   - Train using: `python train_student.py --data data/teacher_pairs --save results/student`
   
2. **TBGAN PyTorch Weights**: `tbgan_pytorch_weights.pt`
   - Already converted from TensorFlow model

3. **Dependencies**: All packages from `requirements.txt` plus:
   - `fastapi` (for API server)
   - `uvicorn` (for API server)
   - `gradio` (for web interface)

## Quick Start

### Option 1: Gradio Interface (Recommended)

The simplest way to run the demo:

```bash
# Activate virtual environment
source fourth/bin/activate

# Run the demo
python demo_app.py
```

Or use the startup script:

```bash
./run_demo.sh
```

Then open your browser to: `http://localhost:7860`

### Option 2: FastAPI Backend + Gradio Frontend

Run the API server:

```bash
# Terminal 1: Start API server
python api_server.py
```

Run the Gradio frontend (can connect to API):

```bash
# Terminal 2: Start Gradio
python demo_app.py
```

## Usage

### 1. Initialize Pipeline

1. Go to the **Setup** tab
2. Enter paths to:
   - Student model: `results/student/manipulation_net.pth`
   - TBGAN model: `tbgan_pytorch_weights.pt`
3. Select device (`cuda` or `cpu`)
4. Set image size (default: 320)
5. Click **"Initialize Pipeline"**

### 2. Manipulate Avatar

1. Go to the **Manipulate** tab
2. **Starting Latent Code**:
   - Leave empty to generate random
   - Or click "Generate Random Latent" to get a random code
   - Or paste a comma-separated list of 1536 values
3. **Text Prompt**:
   - Enter a custom prompt (e.g., "smiling", "older")
   - Or select from preset dropdown
4. **Manipulation Strength**: Adjust slider (0.0 to 1.5)
5. Click **"Generate Avatar"**

### 3. View Results

The demo will show:
- **Texture Map**: UV texture map
- **Shape Map**: 3D shape displacement map
- **Normal Map**: Surface normals
- **Multi-View Renders**: 6 rendered views from different angles

## API Endpoints (FastAPI)

If running the API server, available endpoints:

### Health Check
```bash
curl http://localhost:8000/health
```

### Initialize Pipeline
```bash
curl -X POST "http://localhost:8000/init?student_path=results/student/manipulation_net.pth&tbgan_path=tbgan_pytorch_weights.pt&device=cuda&image_size=320"
```

### Get Presets
```bash
curl http://localhost:8000/presets
```

### Predict Delta C
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "c_start": [0.0, ...],  # 1536 values
    "text_prompt": "smiling",
    "strength": 1.0
  }'
```

### Full Pipeline
```bash
curl -X POST "http://localhost:8000/full_pipeline" \
  -H "Content-Type: application/json" \
  -d '{
    "c_start": [0.0, ...],  # 1536 values
    "text_prompt": "smiling",
    "strength": 1.0
  }'
```

## Training the Student Model

Before using the demo, you need to train the student model:

### Step 1: Generate Dataset

```bash
python dataset_gen.py \
  --weights_pt tbgan_pytorch_weights.pt \
  --out_dir data/teacher_pairs \
  --num 1000 \
  --steps 120 \
  --image_size 320
```

This creates `data/teacher_pairs/pair_*.pt` files containing `(c_start, clip_text, delta_c)` tuples.

### Step 2: Train Student

Single GPU:
```bash
python train_student.py \
  --data data/teacher_pairs \
  --save results/student \
  --epochs 100 \
  --batch 256 \
  --latent_dim 1536 \
  --clip_dim 768
```

Multi-GPU (2 GPUs):
```bash
torchrun --nproc_per_node=2 train_student.py \
  --data data/teacher_pairs \
  --save results/student \
  --epochs 100 \
  --batch 256 \
  --latent_dim 1536 \
  --clip_dim 768
```

This saves `results/student/manipulation_net.pth`.

## Troubleshooting

### Pipeline Not Initialized
- Make sure model paths are correct
- Check that files exist: `ls -la results/student/manipulation_net.pth`
- Verify TBGAN weights: `ls -la tbgan_pytorch_weights.pt`

### CUDA Out of Memory
- Reduce `image_size` (try 256 or 128)
- Use `device="cpu"` (slower but works)
- Close other GPU processes

### Import Errors
- Activate virtual environment: `source fourth/bin/activate`
- Install missing packages: `pip install fastapi uvicorn gradio`

### Model Not Found
- Train the student model first (see Training section)
- Or use a pre-trained model if available

## File Structure

```
.
├── inference.py          # Core inference pipeline
├── api_server.py          # FastAPI backend
├── demo_app.py           # Gradio frontend
├── run_demo.sh           # Startup script
├── presets.json          # Preset prompts
├── DEMO_README.md        # This file
├── results/
│   └── student/
│       └── manipulation_net.pth  # Trained student model
└── tbgan_pytorch_weights.pt       # TBGAN PyTorch weights
```

## Notes

- The demo uses placeholder meshes for rendering (same as teacher optimization)
- For production, integrate real TBGAN mesh topology
- Inference is fast (~1-3ms for student prediction, ~100-500ms for full pipeline)
- Multi-view rendering adds ~50-200ms per view

## Citation

If you use this project, please cite:
- Canfes et al., Text and Image Guided 3D Avatar Generation and Manipulation, WACV 2023.
- Gecer et al., Synthesizing Coupled 3D Face Modalities by Trunk-Branch GANs, ECCV 2020.

