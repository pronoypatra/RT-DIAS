#!/bin/bash
# Startup script for RAS demo
# Launches both FastAPI backend and Gradio frontend

set -e

# Default values
STUDENT_PATH="${STUDENT_PATH:-results/student/manipulation_net.pth}"
TBGAN_PATH="${TBGAN_PATH:-tbgan_pytorch_weights.pt}"
DEVICE="${DEVICE:-cuda}"
IMAGE_SIZE="${IMAGE_SIZE:-320}"
API_PORT="${API_PORT:-8000}"
GRADIO_PORT="${GRADIO_PORT:-7860}"

echo "=========================================="
echo "Real-Time Avatar Stylizer (RAS) Demo"
echo "=========================================="
echo "Student Model: $STUDENT_PATH"
echo "TBGAN Model: $TBGAN_PATH"
echo "Device: $DEVICE"
echo "Image Size: $IMAGE_SIZE"
echo "API Port: $API_PORT"
echo "Gradio Port: $GRADIO_PORT"
echo "=========================================="
echo ""

# Check if models exist
if [ ! -f "$STUDENT_PATH" ]; then
    echo "WARNING: Student model not found at $STUDENT_PATH"
    echo "You can still run the demo, but need to initialize manually in the Setup tab."
fi

if [ ! -f "$TBGAN_PATH" ]; then
    echo "ERROR: TBGAN model not found at $TBGAN_PATH"
    exit 1
fi

# Activate virtual environment if it exists
if [ -d "fourth" ]; then
    echo "Activating virtual environment..."
    source fourth/bin/activate
fi

# Option 1: Run Gradio only (simpler, uses direct inference)
echo "Starting Gradio frontend..."
echo "Access the demo at: http://localhost:$GRADIO_PORT"
echo ""
export STUDENT_PATH
export TBGAN_PATH
export DEVICE
export IMAGE_SIZE

python demo_app.py

# Option 2: Run both FastAPI and Gradio (uncomment to use)
# echo "Starting FastAPI backend..."
# python api_server.py &
# API_PID=$!
# 
# sleep 2
# 
# echo "Starting Gradio frontend..."
# python demo_app.py &
# GRADIO_PID=$!
# 
# echo ""
# echo "Services running:"
# echo "  - FastAPI: http://localhost:$API_PORT"
# echo "  - Gradio: http://localhost:$GRADIO_PORT"
# echo ""
# echo "Press Ctrl+C to stop all services"
# 
# # Wait for user interrupt
# trap "kill $API_PID $GRADIO_PID; exit" INT TERM
# wait

