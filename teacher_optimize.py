from __future__ import annotations

import json
import time
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from torch.optim import AdamW

from tbgan_loader import load_tbgan_pytorch
from renderer import build_renderer, CameraRig, uv_to_mesh, render_multiview
from losses import CLIPLoss, IDLoss, LossWeights, latent_l2, multiview_consistency, SDSLoss

# Debug logging
def debug_log(msg: str, flush: bool = True):
    """Print debug message with timestamp."""
    timestamp = time.strftime("%H:%M:%S", time.localtime())
    print(f"[{timestamp}] {msg}", flush=flush)
    sys.stdout.flush()


@dataclass
class OptimizeConfig:
    weights_pt: str = "tbgan_pytorch_weights.pt"  # Changed from weights_pkl
    out_dir: str = "results/teacher_run"
    prompt: str = "smiling"
    steps: int = 120
    image_size: int = 320
    lambda_clip: float = 0.8
    lambda_id: float = 0.5
    lambda_lat: float = 0.05
    lambda_mv: float = 0.1
    lambda_sds: float = 1.0
    lr: float = 0.05
    device: str = "cuda"


def optimize_latent(cfg: OptimizeConfig) -> Dict[str, torch.Tensor]:
    debug_log("=" * 60)
    debug_log("Starting teacher optimization")
    debug_log(f"  Prompt: {cfg.prompt}")
    debug_log(f"  Steps: {cfg.steps}")
    debug_log(f"  Image size: {cfg.image_size}")
    debug_log(f"  Device: {cfg.device}")
    debug_log("=" * 60)
    
    device = cfg.device
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    debug_log(f"Output directory: {out}")
    
    # Set memory management
    if torch.cuda.is_available():
        # Limit memory fraction to avoid fragmentation
        torch.cuda.set_per_process_memory_fraction(0.9)
        torch.cuda.empty_cache()
        debug_log(f"  GPU memory fraction set to 0.9")
        debug_log(f"  GPU total memory: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB")

    # Check available GPUs
    num_gpus = torch.cuda.device_count()
    debug_log(f"Available GPUs: {num_gpus}")
    if num_gpus > 1:
        debug_log(f"  Using multi-GPU parallelization (2 GPUs)")
        use_multi_gpu = True
        device_ids = list(range(min(num_gpus, 2)))  # Use first 2 GPUs
    else:
        use_multi_gpu = False
        device_ids = [0]
    
    # Load PyTorch model (FROZEN - no gradients needed)
    debug_log("Loading TBGAN PyTorch model (FROZEN with gradient checkpointing)...")
    t0 = time.time()
    
    # Try loading on primary GPU first, fallback to GPU 1 if OOM
    model_loaded = False
    for gpu_id in device_ids:
        try:
            debug_log(f"  Attempting to load model on GPU {gpu_id}...")
            G = load_tbgan_pytorch(cfg.weights_pt, device=f"cuda:{gpu_id}")
            device = f"cuda:{gpu_id}"
            model_loaded = True
            debug_log(f"  ✓ Model loaded successfully on GPU {gpu_id}")
            break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                debug_log(f"  ✗ GPU {gpu_id} OOM, trying next GPU...")
                torch.cuda.empty_cache()
                continue
            else:
                raise
    
    if not model_loaded:
        raise RuntimeError("Failed to load model on any GPU")
    
    # Freeze the model - we only optimize the latent code, not the generator
    for param in G.parameters():
        param.requires_grad = False
    
    # Enable gradient checkpointing for memory efficiency
    # We need to set training=True for checkpointing to work, but params are frozen
    G.train()  # Checkpointing requires training mode
    
    # Note: With batch_size=1, we keep model on one GPU (whichever had space)
    # We'll use multi-GPU for parallel rendering of views
    debug_log(f"  Model loaded in {time.time() - t0:.2f}s")
    debug_log(f"  Latent size: {G.latent_size}, Label size: {G.label_size}")
    debug_log(f"  Model frozen: {all(not p.requires_grad for p in G.parameters())}")
    debug_log(f"  Gradient checkpointing: ENABLED (trading compute for memory)")
    debug_log(f"  Multi-GPU strategy: Model on {device}, Views split across {len(device_ids)} GPUs")
    
    debug_log("Building renderers...")
    t0 = time.time()
    # Create renderers for each GPU if multi-GPU
    if use_multi_gpu and len(device_ids) > 1:
        renderers = [build_renderer(image_size=cfg.image_size, device=f"cuda:{gpu_id}") for gpu_id in device_ids]
        debug_log(f"  Renderers built on {len(renderers)} GPUs in {time.time() - t0:.2f}s")
    else:
        renderers = [build_renderer(image_size=cfg.image_size, device=device)]
        debug_log(f"  Renderer built in {time.time() - t0:.2f}s")
    
    rig = CameraRig()
    debug_log(f"  Camera rig: {rig.num_views} views")
    
    # Split views across GPUs if multi-GPU
    if use_multi_gpu and len(device_ids) > 1:
        views_per_gpu = rig.num_views // len(device_ids)
        view_splits = []
        for i, gpu_id in enumerate(device_ids):
            start_idx = i * views_per_gpu
            if i == len(device_ids) - 1:
                end_idx = rig.num_views  # Last GPU gets remainder
            else:
                end_idx = (i + 1) * views_per_gpu
            view_splits.append((start_idx, end_idx))
        debug_log(f"  View distribution: {view_splits}")
    else:
        view_splits = [(0, rig.num_views)]
    
    debug_log("Initializing loss functions...")
    t0 = time.time()
    clip_loss = CLIPLoss(device=device)
    debug_log(f"  CLIP loss initialized in {time.time() - t0:.2f}s")
    
    t0 = time.time()
    id_loss = IDLoss(device=device)
    debug_log(f"  ID loss initialized in {time.time() - t0:.2f}s")
    
    t0 = time.time()
    sds_loss = SDSLoss(device=device, lazy_load=True)
    debug_log(f"  SDS loss initialized in {time.time() - t0:.2f}s")

    # Initialize latent around a random c_start
    # Use the actual latent size from the model
    latent_size = G.latent_size
    label_size = G.label_size
    debug_log(f"Initializing latent code (size: {latent_size})...")
    c_start = torch.randn(1, latent_size, device=device, requires_grad=False)
    labels = torch.zeros(1, label_size, device=device, requires_grad=False)
    c = c_start.clone().detach().requires_grad_(True)
    debug_log(f"  c_start shape: {c_start.shape}, range: [{c_start.min():.3f}, {c_start.max():.3f}]")

    opt = AdamW([c], lr=cfg.lr)
    weights = LossWeights(
        lambda_clip=cfg.lambda_clip,
        lambda_id=cfg.lambda_id,
        lambda_lat=cfg.lambda_lat,
        lambda_mv=cfg.lambda_mv,
        lambda_sds=cfg.lambda_sds,
    )
    debug_log(f"Loss weights: CLIP={weights.lambda_clip}, ID={weights.lambda_id}, "
              f"LAT={weights.lambda_lat}, MV={weights.lambda_mv}, SDS={weights.lambda_sds}")

    # Clear CUDA cache before starting
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        debug_log("  CUDA cache cleared")
    
    # Pre-render from c_start for ID loss baseline
    debug_log("Pre-rendering from c_start for ID loss baseline...")
    t0 = time.time()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):  # Use FP16 for memory
        G.eval()  # Switch to eval mode for pre-render (no checkpointing needed)
        # Use FP16 and disable cuDNN benchmark to reduce memory
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        output_start = G(c_start, labels, use_checkpoint=False)  # No checkpointing in no_grad
        torch.backends.cudnn.benchmark = True  # Re-enable for optimization
        debug_log(f"  Generator forward in {time.time() - t0:.2f}s")
        debug_log(f"  Output shape: {output_start.shape}")
        # Split: texture (3), shape (3), normals (3)
        texture_start = output_start[:, :3]  # [B, 3, H, W]
        shape_start = output_start[:, 3:6]
        normals_start = output_start[:, 6:9]
        # Convert to HWC for renderer (placeholder mesh - TODO: use real TBGAN mesh)
        texture_start_hwc = texture_start.permute(0, 2, 3, 1)  # [B, H, W, 3]
        debug_log(f"  Texture range: [{texture_start.min():.3f}, {texture_start.max():.3f}]")
    # Keep model in eval mode to save memory (no batch norm updates needed)
    # G.train() if hasattr(G, 'train') else None
    debug_log(f"  Pre-render complete in {time.time() - t0:.2f}s")
    
    # Clear cache after pre-render
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    debug_log("\n" + "=" * 60)
    debug_log("Starting optimization loop")
    debug_log("=" * 60 + "\n")
    
    # Initialize gradient scaler for mixed precision (once outside loop)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
    
    for step in range(cfg.steps):
        step_start = time.time()
        debug_log(f"Step {step+1}/{cfg.steps}")
        
        opt.zero_grad(set_to_none=True)

        # Forward generator with PyTorch model (frozen, no gradients)
        debug_log("  [1/7] Forward pass through generator (frozen)...")
        t_gen = time.time()
        
        # Since model is frozen, we can compute forward and then use autograd.grad
        # to get gradients only w.r.t. c. But for now, let's just compute normally.
        # PyTorch will still build computation graph, but with frozen params it should
        # use less memory. The real issue might be the model size itself.
        
        # Use autocast for memory efficiency + gradient checkpointing
        with torch.cuda.amp.autocast(enabled=True):
            # use_checkpoint=True enables gradient checkpointing to save memory
            # Model runs on primary GPU (GPU 0), views are split across GPUs for rendering
            output = G(c, labels, use_checkpoint=True)  # [B, 9, H, W]
        
        debug_log(f"    Generator forward: {time.time() - t_gen:.3f}s, output shape: {output.shape}")
        
        # Check memory usage
        if torch.cuda.is_available():
            mem_mb = torch.cuda.memory_allocated(device) / 1024**2
            debug_log(f"    GPU memory after forward: {mem_mb:.0f} MB")
        
        # Clear cache periodically
        if step % 5 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Split into components
        texture = output[:, :3]    # [B, 3, H, W] - Texture UV map
        shape = output[:, 3:6]      # [B, 3, H, W] - Shape map
        normals = output[:, 6:9]    # [B, 3, H, W] - Normal map
        
        # Convert to HWC format for renderer
        texture_hwc = texture.permute(0, 2, 3, 1).contiguous()  # [B, H, W, 3]
        debug_log(f"    Texture HWC shape: {texture_hwc.shape}")
        
        # TODO: Replace with real vertices/faces from TBGAN shape map
        # The shape map should be used to construct 3D geometry, but for now we use placeholders
        debug_log("  [2/7] Building mesh (placeholder)...")
        t_mesh = time.time()
        B, H, W, C = texture_hwc.shape
        verts = torch.zeros(B, 10, 3, device=device)  # placeholder - needs real mesh
        faces = torch.zeros(B, 12, 3, dtype=torch.long, device=device)  # placeholder
        uv_verts = torch.zeros(B, 10, 2, device=device)  # placeholder
        uv_faces = faces

        mesh = uv_to_mesh(
            vertices=verts,
            faces=faces,
            uv_verts=uv_verts,
            uv_faces=uv_faces,
            texture_uv=texture_hwc,  # Now in HWC format
        )
        debug_log(f"    Mesh built in {time.time() - t_mesh:.3f}s")
        
        debug_log(f"  [3/7] Rendering {rig.num_views} views...")
        t_render = time.time()
        
        # Parallel rendering across GPUs if available
        if use_multi_gpu and len(device_ids) > 1:
            import torch.multiprocessing as mp
            import concurrent.futures
            
            def render_views_on_gpu(gpu_id, view_range, mesh_on_gpu):
                """Render views on a specific GPU."""
                renderer_gpu = renderers[gpu_id]
                mesh_gpu = mesh.to(f"cuda:{gpu_id}")
                views_gpu = render_multiview(renderer_gpu, mesh_gpu, rig, view_range=view_range)
                return views_gpu
            
            # Render views in parallel across GPUs
            all_views = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(device_ids)) as executor:
                futures = []
                for gpu_idx, (start_idx, end_idx) in enumerate(view_splits):
                    # Move mesh to each GPU
                    mesh_gpu = mesh.to(f"cuda:{device_ids[gpu_idx]}")
                    future = executor.submit(
                        render_multiview,
                        renderers[gpu_idx],
                        mesh_gpu,
                        rig,
                        view_range=(start_idx, end_idx)
                    )
                    futures.append((future, start_idx))
                
                # Collect results in order
                results = {}
                for future, start_idx in futures:
                    views_gpu = future.result()
                    results[start_idx] = views_gpu
            
            # Combine views in correct order
            for start_idx in sorted(results.keys()):
                all_views.extend(results[start_idx])
            
            views = all_views
        else:
            views: List[torch.Tensor] = render_multiview(renderers[0], mesh, rig)
        
        debug_log(f"    Rendering complete in {time.time() - t_render:.3f}s")
        debug_log(f"    Views: {len(views)}, shapes: {[v.shape for v in views]}")

        # Use first view for ID loss comparison
        img_after = views[0][..., :3] if len(views) > 0 else torch.zeros(1, cfg.image_size, cfg.image_size, 3, device=device)
        # For now, use a placeholder for img_before (would need to pre-render from c_start)
        # TODO: Pre-render from c_start and use that for img_before
        img_before = img_after.detach()  # Temporary: replace with actual c_start render

        # Losses
        debug_log("  [4/7] Computing losses...")
        t_loss = time.time()
        
        debug_log("    Computing CLIP loss...")
        t_clip = time.time()
        loss_clip = clip_loss(views, cfg.prompt)
        debug_log(f"    CLIP loss: {loss_clip.item():.4f} ({time.time() - t_clip:.3f}s)")
        
        debug_log("    Computing ID loss...")
        t_id = time.time()
        loss_id = id_loss(img_before, img_after)
        debug_log(f"    ID loss: {loss_id.item():.4f} ({time.time() - t_id:.3f}s)")
        
        debug_log("    Computing multi-view consistency loss...")
        t_mv = time.time()
        loss_mv = multiview_consistency(views)
        debug_log(f"    MV loss: {loss_mv.item():.4f} ({time.time() - t_mv:.3f}s)")
        
        debug_log("    Computing latent L2 loss...")
        loss_lat = latent_l2(c - c_start)
        debug_log(f"    Latent loss: {loss_lat.item():.4f}")
        
        debug_log("    Computing SDS loss...")
        loss_sds = sds_loss(views, cfg.prompt)
        debug_log(f"    SDS loss: {loss_sds.item():.4f}")
        
        debug_log(f"  Total loss computation: {time.time() - t_loss:.3f}s")

        loss = (
            weights.lambda_clip * loss_clip
            + weights.lambda_id * loss_id
            + weights.lambda_mv * loss_mv
            + weights.lambda_lat * loss_lat
            + weights.lambda_sds * loss_sds
        )
        debug_log(f"  Combined loss: {loss.item():.4f}")

        debug_log("  [5/7] Backward pass...")
        t_backward = time.time()
        
        # Use gradient scaler for mixed precision if available
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        debug_log(f"    Backward: {time.time() - t_backward:.3f}s")
        
        debug_log(f"    Gradient norm: {c.grad.norm().item():.6f}" if c.grad is not None else "    No gradient")
        
        debug_log("  [6/7] Optimizer step...")
        t_step = time.time()
        
        # Use scaler for optimizer step if available
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        
        debug_log(f"    Step: {time.time() - t_step:.3f}s")
        
        # Clear cache after optimizer step
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        step_time = time.time() - step_start
        debug_log(f"  Step {step+1} total time: {step_time:.2f}s")
        debug_log(f"  Losses: total={loss.item():.4f} clip={loss_clip.item():.4f} "
                  f"id={loss_id.item():.4f} mv={loss_mv.item():.4f} "
                  f"lat={loss_lat.item():.4f} sds={loss_sds.item():.4f}")
        
        # Memory info
        if torch.cuda.is_available():
            mem_alloc = torch.cuda.memory_allocated(device) / 1024**3
            mem_reserved = torch.cuda.memory_reserved(device) / 1024**3
            debug_log(f"  GPU memory: {mem_alloc:.2f}GB allocated, {mem_reserved:.2f}GB reserved")
        
        debug_log("")  # Empty line between steps

    debug_log("\n" + "=" * 60)
    debug_log("Optimization complete!")
    debug_log("=" * 60)
    
    delta_c = (c.detach() - c_start.detach())
    debug_log(f"Delta c norm: {delta_c.norm().item():.6f}")
    debug_log(f"Delta c range: [{delta_c.min():.3f}, {delta_c.max():.3f}]")

    debug_log("Saving results...")
    torch.save(
        {
            "c_start": c_start.detach().cpu(),
            "c_end": c.detach().cpu(),
            "delta_c": delta_c.cpu(),
            "prompt": cfg.prompt,
        },
        out / "opt_result.pt",
    )
    debug_log(f"  Saved: {out / 'opt_result.pt'}")

    with open(out / "meta.json", "w") as f:
        json.dump({"prompt": cfg.prompt, "steps": cfg.steps}, f)
    debug_log(f"  Saved: {out / 'meta.json'}")

    debug_log("Done!")
    return {"c_start": c_start, "c_end": c.detach(), "delta_c": delta_c}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_pt", type=str, default="tbgan_pytorch_weights.pt",
                       help="Path to PyTorch weights file (.pt)")
    parser.add_argument("--prompt", type=str, required=True,
                       help="Text prompt for manipulation")
    parser.add_argument("--out_dir", type=str, default="results/teacher_run",
                       help="Output directory for results")
    parser.add_argument("--steps", type=int, default=120,
                       help="Number of optimization steps")
    parser.add_argument("--image_size", type=int, default=320,
                       help="Render image size")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device (cuda or cpu)")
    args = parser.parse_args()

    cfg = OptimizeConfig(
        weights_pt=args.weights_pt,
        prompt=args.prompt,
        out_dir=args.out_dir,
        steps=args.steps,
        image_size=args.image_size,
        device=args.device
    )
    optimize_latent(cfg)




