"""
Real-time inference pipeline for student model.
Loads trained student, TBGAN generator, and CLIP model for fast inference.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional

import torch
import numpy as np
from PIL import Image

from tbgan_loader import load_tbgan_pytorch
from student_model import build_student
from losses import CLIPLoss
from renderer import build_renderer, CameraRig, uv_to_mesh, render_multiview


class InferencePipeline:
    """Pipeline for real-time avatar manipulation inference."""
    
    def __init__(
        self,
        student_path: str,
        tbgan_path: str,
        device: str = "cuda",
        image_size: int = 320,
    ):
        """
        Initialize inference pipeline.
        
        Args:
            student_path: Path to trained student model (`manipulation_net.pth`)
            tbgan_path: Path to TBGAN PyTorch weights (`tbgan_pytorch_weights.pt`)
            device: Device to run on ("cuda" or "cpu")
            image_size: Render image size
        """
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.image_size = image_size
        
        # Load student model
        print(f"Loading student model from {student_path}...")
        checkpoint = torch.load(student_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
        
        self.student = build_student(latent_dim=1536, clip_text_dim=768)
        self.student.load_state_dict(state_dict)
        self.student.to(self.device)
        self.student.eval()
        print(f"  Student model loaded on {self.device}")
        
        # Load TBGAN generator
        print(f"Loading TBGAN generator from {tbgan_path}...")
        self.tbgan = load_tbgan_pytorch(tbgan_path, device=self.device)
        self.tbgan.eval()
        # Freeze TBGAN parameters
        for param in self.tbgan.parameters():
            param.requires_grad = False
        print(f"  TBGAN generator loaded on {self.device}")
        
        # Load CLIP model
        print("Loading CLIP model...")
        self.clip = CLIPLoss(device=self.device)
        print(f"  CLIP model loaded on {self.device}")
        
        # Initialize renderer (lazy load when needed)
        self.renderer = None
        self.rig = None
        
        print("Inference pipeline ready!")
    
    def _ensure_renderer(self):
        """Lazy load renderer when needed."""
        if self.renderer is None:
            self.renderer = build_renderer(image_size=self.image_size, device=self.device)
            self.rig = CameraRig()
    
    @torch.no_grad()
    def predict_delta_c(
        self,
        c_start: torch.Tensor,
        text_prompt: str,
        strength: float = 1.0,
    ) -> torch.Tensor:
        """
        Predict delta_c from text prompt.
        
        Args:
            c_start: Starting latent code [1536] or [1, 1536]
            text_prompt: Text prompt string
            strength: Manipulation strength (0.0 to 1.5)
        
        Returns:
            delta_c: Predicted latent change [1536] or [1, 1536] (same shape as c_start)
        """
        # Ensure c_start is on correct device and has batch dimension
        if c_start.dim() == 1:
            c_start = c_start.unsqueeze(0)
        c_start = c_start.to(self.device)
        
        # Encode text prompt
        clip_text = self.clip.encode_text(text_prompt)  # [1, 768]
        
        # Concatenate inputs
        x = torch.cat([c_start, clip_text], dim=-1)  # [1, 2304]
        
        # Forward through student model
        delta_c = self.student(x)  # [1, 1536]
        
        # Apply strength
        delta_c = delta_c * strength
        
        # Return in same shape as input
        if c_start.dim() == 1:
            delta_c = delta_c.squeeze(0)
        
        return delta_c
    
    @torch.no_grad()
    def generate_avatar(
        self,
        c_start: torch.Tensor,
        delta_c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate avatar maps from latent code.
        
        Args:
            c_start: Starting latent code [1536] or [1, 1536]
            delta_c: Latent change [1536] or [1, 1536]
        
        Returns:
            texture: Texture map [3, H, W] in [0, 1]
            shape: Shape map [3, H, W] in [0, 1]
            normals: Normal map [3, H, W] in [0, 1]
        """
        # Ensure inputs are on correct device and have batch dimension
        if c_start.dim() == 1:
            c_start = c_start.unsqueeze(0)
        if delta_c.dim() == 1:
            delta_c = delta_c.unsqueeze(0)
        
        c_start = c_start.to(self.device)
        delta_c = delta_c.to(self.device)
        
        # Compute final latent
        c_end = c_start + delta_c
        
        # Generate labels (zeros for now)
        labels = torch.zeros(c_end.shape[0], self.tbgan.label_size, device=self.device)
        
        # Forward through TBGAN (no checkpointing needed for inference)
        output = self.tbgan(c_end, labels, use_checkpoint=False)  # [B, 9, H, W]
        
        # Split into texture, shape, normals
        texture = output[:, :3, :, :]  # [B, 3, H, W]
        shape = output[:, 3:6, :, :]    # [B, 3, H, W]
        normals = output[:, 6:9, :, :]  # [B, 3, H, W]
        
        # Normalize to [0, 1] range (assuming output is in some range, adjust as needed)
        # For now, use tanh normalization if values are in [-1, 1], otherwise clip
        texture = (texture + 1.0) / 2.0 if texture.min() < 0 else texture
        texture = torch.clamp(texture, 0.0, 1.0)
        
        shape = (shape + 1.0) / 2.0 if shape.min() < 0 else shape
        shape = torch.clamp(shape, 0.0, 1.0)
        
        normals = (normals + 1.0) / 2.0 if normals.min() < 0 else normals
        normals = torch.clamp(normals, 0.0, 1.0)
        
        # Remove batch dimension if input didn't have it
        if c_start.dim() == 1:
            texture = texture.squeeze(0)
            shape = shape.squeeze(0)
            normals = normals.squeeze(0)
        
        return texture, shape, normals
    
    @torch.no_grad()
    def render_views(
        self,
        texture: torch.Tensor,
        shape: torch.Tensor,
        normals: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Render multi-view images from maps.
        
        Args:
            texture: Texture map [3, H, W] or [H, W, 3] in [0, 1]
            shape: Shape map [3, H, W] or [H, W, 3] in [0, 1]
            normals: Normal map [3, H, W] or [H, W, 3] in [0, 1]
        
        Returns:
            views: List of rendered images, each [H, W, 3] in [0, 1]
        """
        self._ensure_renderer()
        
        # Ensure maps are on correct device
        texture = texture.to(self.device)
        shape = shape.to(self.device)
        normals = normals.to(self.device)
        
        # Convert to HWC format if needed
        if texture.dim() == 3 and texture.shape[0] == 3:
            texture = texture.permute(1, 2, 0)  # [H, W, 3]
        if shape.dim() == 3 and shape.shape[0] == 3:
            shape = shape.permute(1, 2, 0)  # [H, W, 3]
        if normals.dim() == 3 and normals.shape[0] == 3:
            normals = normals.permute(1, 2, 0)  # [H, W, 3]
        
        # Build mesh from UV maps
        # Note: This uses placeholder mesh - in production, use real TBGAN mesh topology
        # For now, create placeholder vertices/faces/UVs (same as teacher_optimize.py)
        B = 1
        device = texture.device
        
        # Placeholder mesh data (TODO: replace with real TBGAN mesh topology)
        verts = torch.zeros(B, 10, 3, device=device)  # placeholder
        faces = torch.zeros(B, 12, 3, dtype=torch.long, device=device)  # placeholder
        uv_verts = torch.zeros(B, 10, 2, device=device)  # placeholder
        uv_faces = torch.zeros(B, 12, 3, dtype=torch.long, device=device)  # placeholder
        
        # Ensure texture is in correct format [B, H, W, 3]
        if texture.dim() == 3:
            texture = texture.unsqueeze(0)  # [1, H, W, 3]
        if texture.shape[-1] != 3:
            texture = texture.permute(0, 2, 3, 1).contiguous()
        
        mesh = uv_to_mesh(
            vertices=verts,
            faces=faces,
            uv_verts=uv_verts,
            uv_faces=uv_faces,
            texture_uv=texture,
        )
        
        # Render multi-view
        views = render_multiview(self.renderer, mesh, self.rig)
        
        # Convert to list of tensors in [0, 1] range
        result_views = []
        for view in views:
            # view is [B, H, W, 4] RGBA, extract RGB
            if view.shape[-1] == 4:
                view = view[..., :3]
            # Ensure in [0, 1] range
            view = torch.clamp(view, 0.0, 1.0)
            result_views.append(view.squeeze(0) if view.dim() == 4 else view)
        
        return result_views
    
    @torch.no_grad()
    def full_pipeline(
        self,
        c_start: torch.Tensor,
        text_prompt: str,
        strength: float = 1.0,
    ) -> dict:
        """
        Run full pipeline: predict → generate → render.
        
        Args:
            c_start: Starting latent code [1536] or [1, 1536]
            text_prompt: Text prompt string
            strength: Manipulation strength (0.0 to 1.5)
        
        Returns:
            Dictionary with:
                - delta_c: Predicted latent change
                - texture: Texture map
                - shape: Shape map
                - normals: Normal map
                - views: List of rendered views
        """
        # Predict delta_c
        delta_c = self.predict_delta_c(c_start, text_prompt, strength)
        
        # Generate maps
        texture, shape, normals = self.generate_avatar(c_start, delta_c)
        
        # Render views
        views = self.render_views(texture, shape, normals)
        
        return {
            "delta_c": delta_c,
            "texture": texture,
            "shape": shape,
            "normals": normals,
            "views": views,
        }
    
    def tensor_to_image(self, tensor: torch.Tensor) -> Image.Image:
        """Convert tensor to PIL Image."""
        if tensor.dim() == 3:
            if tensor.shape[0] == 3:
                tensor = tensor.permute(1, 2, 0)
        tensor = tensor.detach().cpu().clamp(0, 1)
        array = (tensor.numpy() * 255).astype(np.uint8)
        return Image.fromarray(array)

