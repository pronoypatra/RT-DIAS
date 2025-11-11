from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
from pytorch3d.renderer import (
    FoVPerspectiveCameras,
    RasterizationSettings,
    MeshRasterizer,
    MeshRenderer,
    SoftPhongShader,
    PointLights,
    TexturesUV,
)
from pytorch3d.structures import Meshes


@dataclass
class CameraRig:
    num_views: int = 6
    distance: float = 1.0
    elevation_deg: Iterable[float] = (0, 10, -10, 15, -15, 0)
    azimuth_deg: Iterable[float] = (0, 30, -30, 60, -60, 180)


def build_renderer(image_size: int = 320, device: str = "cuda") -> MeshRenderer:
    raster_settings = RasterizationSettings(
        image_size=image_size, blur_radius=0.0, faces_per_pixel=1
    )
    lights = PointLights(device=device, location=[[0.0, 0.0, 3.0]])
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, lights=lights),
    )
    return renderer


def _build_cameras(device: str, rig: CameraRig) -> FoVPerspectiveCameras:
    elev = torch.tensor(list(rig.elevation_deg), device=device)
    azim = torch.tensor(list(rig.azimuth_deg), device=device)
    dist = torch.full_like(elev, rig.distance)
    return FoVPerspectiveCameras(device=device, R=None, T=None, znear=0.01)


def uv_to_mesh(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    uv_verts: torch.Tensor,
    uv_faces: torch.Tensor,
    texture_uv: torch.Tensor,
) -> Meshes:
    """
    Build a Meshes object with UV textures.

    Expected shapes (batch-aware):
      - vertices: [B, V, 3]
      - faces: [B, F, 3]
      - uv_verts: [B, Vt, 2]
      - uv_faces: [B, F, 3]
      - texture_uv: [B, H, W, 3] or [B, 3, H, W]
    """
    if texture_uv.dim() == 4 and texture_uv.shape[1] == 3:
        tex = texture_uv.permute(0, 2, 3, 1).contiguous()
    else:
        tex = texture_uv

    textures = TexturesUV(maps=tex, faces_uvs=uv_faces, verts_uvs=uv_verts)
    return Meshes(verts=vertices, faces=faces, textures=textures)


@torch.no_grad()
def render_multiview(
    renderer: MeshRenderer,
    meshes: Meshes,
    rig: CameraRig,
    view_range: tuple = None,
) -> List[torch.Tensor]:
    """Render a batch of meshes from a fixed camera rig; returns list of images per view.
    
    Args:
        renderer: MeshRenderer instance
        meshes: Meshes to render
        rig: CameraRig configuration
        view_range: Optional (start_idx, end_idx) to render only a subset of views
    """
    import time
    device = meshes.device
    images: List[torch.Tensor] = []
    # For simplicity, reuse same FoV camera and rotate meshes via .rotate_* as needed
    cameras = _build_cameras(device, rig)
    # Render from each (elev, azim) by rotating the mesh around Y/Z as proxy
    elev = torch.tensor(list(rig.elevation_deg), device=device)
    azim = torch.tensor(list(rig.azimuth_deg), device=device)
    
    # Use view_range if provided (for multi-GPU parallelization)
    if view_range is not None:
        start_idx, end_idx = view_range
        elev = elev[start_idx:end_idx]
        azim = azim[start_idx:end_idx]
        view_offset = start_idx
    else:
        view_offset = 0
    
    for view_idx, (el, az) in enumerate(zip(elev, azim)):
        view_start = time.time()
        # Simple yaw/pitch rotation matrices
        yaw = az * torch.pi / 180.0
        pitch = el * torch.pi / 180.0
        Ry = torch.tensor(
            [
                [torch.cos(yaw), torch.zeros(1, device=device), torch.sin(yaw)],
                [torch.zeros(1, device=device), torch.ones(1, device=device), torch.zeros(1, device=device)],
                [-torch.sin(yaw), torch.zeros(1, device=device), torch.cos(yaw)],
            ],
            device=device,
        ).squeeze(1)
        Rx = torch.tensor(
            [
                [torch.ones(1, device=device), torch.zeros(1, device=device), torch.zeros(1, device=device)],
                [torch.zeros(1, device=device), torch.cos(pitch), -torch.sin(pitch)],
                [torch.zeros(1, device=device), torch.sin(pitch), torch.cos(pitch)],
            ],
            device=device,
        ).squeeze(1)
        R = Rx @ Ry
        rotated = meshes.update_padded(meshes.verts_padded() @ R.T)
        render_start = time.time()
        img = renderer(rotated, cameras=cameras)
        render_time = time.time() - render_start
        images.append(img)
        view_time = time.time() - view_start
        # Debug output (can be removed later)
        actual_view_idx = view_idx + view_offset
        if actual_view_idx < 2 or actual_view_idx == len(list(rig.elevation_deg)) - 1:  # Log first 2 and last
            print(f"      View {actual_view_idx+1}/{len(list(rig.elevation_deg))}: render={render_time:.3f}s, total={view_time:.3f}s", flush=True)
    return images




