"""
Gradio frontend for real-time avatar manipulation demo.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import gradio as gr
import torch
import numpy as np
from PIL import Image

from inference import InferencePipeline
from dataset_gen import build_prompts


# Global pipeline instance
_pipeline: InferencePipeline = None


def init_pipeline(
    student_path: str,
    tbgan_path: str,
    device: str,
    image_size: int,
) -> str:
    """Initialize the inference pipeline."""
    global _pipeline
    try:
        _pipeline = InferencePipeline(
            student_path=student_path,
            tbgan_path=tbgan_path,
            device=device,
            image_size=image_size,
        )
        return "✓ Pipeline initialized successfully!"
    except Exception as e:
        return f"✗ Failed to initialize: {str(e)}"


def generate_random_latent() -> List[float]:
    """Generate a random latent code."""
    c_start = torch.randn(1536).tolist()
    return c_start


def parse_latent_input(c_start_text: str) -> List[float]:
    """Parse latent code from text input."""
    if not c_start_text or c_start_text.strip() == "":
        return generate_random_latent()
    
    try:
        # Parse comma-separated values
        values = [float(x.strip()) for x in c_start_text.split(",")]
        if len(values) != 1536:
            # If wrong length, generate random
            return generate_random_latent()
        return values
    except:
        # If parsing fails, generate random
        return generate_random_latent()


def manipulate_avatar(
    c_start_text: str,
    text_prompt: str,
    strength: float,
) -> Tuple[Image.Image, Image.Image, Image.Image, List[Image.Image], str]:
    """
    Run full manipulation pipeline.
    
    Returns:
        texture_img, shape_img, normals_img, views_list, info_text
    """
    global _pipeline
    
    if _pipeline is None:
        return None, None, None, [], "Error: Pipeline not initialized. Please initialize first."
    
    try:
        # Parse or generate latent code
        c_start_list = parse_latent_input(c_start_text)
        c_start = torch.tensor(c_start_list, dtype=torch.float32)
        
        # Run full pipeline
        result = _pipeline.full_pipeline(
            c_start=c_start,
            text_prompt=text_prompt,
            strength=strength,
        )
        
        # Convert tensors to images
        texture_img = _pipeline.tensor_to_image(result["texture"])
        shape_img = _pipeline.tensor_to_image(result["shape"])
        normals_img = _pipeline.tensor_to_image(result["normals"])
        
        # Convert views to images
        views_list = [_pipeline.tensor_to_image(view) for view in result["views"]]
        
        # Info text
        delta_c = result["delta_c"]
        if delta_c.dim() > 1:
            delta_c = delta_c.squeeze(0)
        delta_norm = delta_c.norm().item()
        info_text = f"✓ Success!\nDelta c norm: {delta_norm:.4f}\nPrompt: {text_prompt}\nStrength: {strength}"
        
        return texture_img, shape_img, normals_img, views_list, info_text
    
    except Exception as e:
        return None, None, None, [], f"Error: {str(e)}"


def create_demo():
    """Create Gradio interface."""
    
    # Preset prompts
    presets = build_prompts()
    
    with gr.Blocks(title="Real-Time Avatar Stylizer") as demo:
        gr.Markdown("# Real-Time Avatar Stylizer (RAS)")
        gr.Markdown("Text-driven 3D avatar manipulation with real-time inference.")
        
        with gr.Tab("Setup"):
            gr.Markdown("## Initialize Pipeline")
            with gr.Row():
                student_path = gr.Textbox(
                    value="results/student/manipulation_net.pth",
                    label="Student Model Path",
                    placeholder="Path to manipulation_net.pth",
                )
                tbgan_path = gr.Textbox(
                    value="tbgan_pytorch_weights.pt",
                    label="TBGAN Model Path",
                    placeholder="Path to tbgan_pytorch_weights.pt",
                )
            with gr.Row():
                device = gr.Dropdown(
                    choices=["cuda", "cpu"],
                    value="cuda",
                    label="Device",
                )
                image_size = gr.Slider(
                    minimum=128,
                    maximum=512,
                    value=320,
                    step=32,
                    label="Image Size",
                )
            init_btn = gr.Button("Initialize Pipeline", variant="primary")
            init_status = gr.Textbox(label="Status", interactive=False)
            
            init_btn.click(
                fn=init_pipeline,
                inputs=[student_path, tbgan_path, device, image_size],
                outputs=init_status,
            )
        
        with gr.Tab("Manipulate"):
            gr.Markdown("## Manipulate Avatar")
            
            with gr.Row():
                with gr.Column():
                    # Latent code input
                    c_start_input = gr.Textbox(
                        label="Starting Latent Code (1536 values, comma-separated)",
                        placeholder="Leave empty to generate random, or paste comma-separated values",
                        lines=3,
                        value="",  # Empty by default
                    )
                    random_btn = gr.Button("Generate Random Latent", variant="secondary")
                    
                    # Display current latent info
                    latent_info = gr.Textbox(
                        label="Latent Info",
                        value="Will generate random latent if empty",
                        interactive=False,
                    )
                    
                    # Prompt input
                    text_prompt = gr.Textbox(
                        label="Text Prompt",
                        value="smiling",
                        placeholder="Enter text prompt (e.g., 'smiling', 'older', 'happy')",
                    )
                    preset_dropdown = gr.Dropdown(
                        choices=presets,
                        label="Or Select Preset",
                        value=None,
                    )
                    
                    # Strength slider
                    strength = gr.Slider(
                        minimum=0.0,
                        maximum=1.5,
                        value=1.0,
                        step=0.1,
                        label="Manipulation Strength",
                    )
                    
                    # Generate button
                    generate_btn = gr.Button("Generate Avatar", variant="primary")
                    
                    # Info output
                    info_output = gr.Textbox(label="Info", interactive=False)
                
                with gr.Column():
                    # Outputs
                    texture_output = gr.Image(label="Texture Map", type="pil")
                    shape_output = gr.Image(label="Shape Map", type="pil")
                    normals_output = gr.Image(label="Normal Map", type="pil")
            
            # Multi-view gallery
            gr.Markdown("### Multi-View Renders")
            views_gallery = gr.Gallery(
                label="Rendered Views",
                show_label=True,
                elem_id="gallery",
                columns=3,
                rows=2,
            )
            
            # Connect preset dropdown to text prompt
            preset_dropdown.change(
                fn=lambda x: x,
                inputs=preset_dropdown,
                outputs=text_prompt,
            )
            
            # Generate random latent
            def format_latent_for_display(c_list: List[float]) -> str:
                """Format latent list as comma-separated string."""
                return ",".join([f"{x:.6f}" for x in c_list])
            
            random_btn.click(
                fn=lambda: format_latent_for_display(generate_random_latent()),
                outputs=c_start_input,
            )
            
            # Generate avatar
            generate_btn.click(
                fn=manipulate_avatar,
                inputs=[c_start_input, text_prompt, strength],
                outputs=[texture_output, shape_output, normals_output, views_gallery, info_output],
            )
        
        with gr.Tab("About"):
            gr.Markdown("""
            ## Real-Time Avatar Stylizer (RAS)
            
            This demo showcases real-time text-driven 3D avatar manipulation using:
            - **Student Model**: Fast MLP that predicts latent changes from text prompts
            - **TBGAN Generator**: 3D face generator producing texture, shape, and normal maps
            - **Multi-view Rendering**: PyTorch3D renderer for visualization
            
            ### Usage:
            1. Go to **Setup** tab and initialize the pipeline with model paths
            2. Go to **Manipulate** tab
            3. Enter a text prompt or select a preset
            4. Optionally set a starting latent code (or generate random)
            5. Adjust manipulation strength (0.0 to 1.5)
            6. Click "Generate Avatar" to see results
            
            ### Preset Prompts:
            - older, younger, happy, surprised, angry
            - big eyes, thick eyebrows, smiling, sad, serious
            - male, female
            """)
    
    return demo


if __name__ == "__main__":
    # Auto-initialize if models exist
    student_path = os.getenv("STUDENT_PATH", "results/student/manipulation_net.pth")
    tbgan_path = os.getenv("TBGAN_PATH", "tbgan_pytorch_weights.pt")
    device = os.getenv("DEVICE", "cuda")
    image_size = int(os.getenv("IMAGE_SIZE", "320"))
    
    if Path(student_path).exists() and Path(tbgan_path).exists():
        print("Auto-initializing pipeline...")
        init_pipeline(student_path, tbgan_path, device, image_size)
    
    demo = create_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

