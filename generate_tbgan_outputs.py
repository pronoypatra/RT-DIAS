#!/usr/bin/env python
"""
Generate outputs from TBGAN PyTorch model.
Creates texture, shape, and normal maps from random latents.
"""
import torch
import numpy as np
import os
from pathlib import Path
from tbgan_loader import load_tbgan_pytorch

def save_image_tensor(tensor, path, normalize=True):
    """Save a tensor as an image file."""
    from PIL import Image
    
    # Convert to numpy
    if isinstance(tensor, torch.Tensor):
        img = tensor.detach().cpu().numpy()
    else:
        img = tensor
    
    # Handle batch dimension
    if len(img.shape) == 4:
        img = img[0]  # Take first batch
    
    # Handle channel dimension
    if img.shape[0] == 3:
        # CHW -> HWC
        img = np.transpose(img, (1, 2, 0))
    elif len(img.shape) == 3:
        # CHW -> HWC
        if img.shape[0] in [1, 3]:
            img = np.transpose(img, (1, 2, 0))
    
    # Normalize to [0, 255]
    if normalize:
        # Assume input is in some range (might be [-1, 1] or arbitrary)
        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        img = (img * 255).astype(np.uint8)
    else:
        img = np.clip(img, 0, 255).astype(np.uint8)
    
    # Handle grayscale
    if len(img.shape) == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    
    # Save
    Image.fromarray(img).save(path)
    print(f"  Saved: {path}")

def generate_samples(
    model,
    num_samples=4,
    output_dir="tbgan_outputs",
    seed=42,
    device="cuda"
):
    """Generate samples from TBGAN model."""
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print(f"Generating {num_samples} samples...")
    print(f"Output directory: {output_dir}")
    print()
    
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    model.eval()
    with torch.no_grad():
        for i in range(num_samples):
            print(f"Sample {i+1}/{num_samples}:")
            
            # Generate random latent
            latent = torch.randn(1, model.latent_size, device=device)
            labels = torch.zeros(1, model.label_size, device=device)
            
            # Forward pass
            output = model(latent, labels)  # [1, 9, H, W]
            
            # Split into components
            texture = output[:, :3]    # Texture UV map
            shape = output[:, 3:6]     # Shape map
            normals = output[:, 6:9]   # Normal map
            
            print(f"  Output shape: {output.shape}")
            print(f"  Texture range: [{texture.min():.3f}, {texture.max():.3f}]")
            print(f"  Shape range: [{shape.min():.3f}, {shape.max():.3f}]")
            print(f"  Normals range: [{normals.min():.3f}, {normals.max():.3f}]")
            
            # Save individual components
            save_image_tensor(texture, output_dir / f"sample_{i:02d}_texture.png")
            save_image_tensor(shape, output_dir / f"sample_{i:02d}_shape.png")
            save_image_tensor(normals, output_dir / f"sample_{i:02d}_normals.png")
            
            # Save combined (stacked side by side)
            combined = torch.cat([texture, shape, normals], dim=3)  # Concatenate horizontally
            save_image_tensor(combined, output_dir / f"sample_{i:02d}_combined.png")
            
            print()
    
    print(f"✓ Generated {num_samples} samples in {output_dir}/")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate TBGAN outputs')
    parser.add_argument('--weights', type=str, default='tbgan_pytorch_weights.pt',
                       help='Path to PyTorch weights file')
    parser.add_argument('--num-samples', type=int, default=4,
                       help='Number of samples to generate')
    parser.add_argument('--output-dir', type=str, default='tbgan_outputs',
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Check if weights file exists
    if not os.path.exists(args.weights):
        print(f"ERROR: Weights file not found: {args.weights}")
        print("Please convert TensorFlow model first:")
        print("  python convert_tf_to_pytorch.py --input network-snapshot-013600.pkl --output tbgan_pytorch_weights.pt")
        exit(1)
    
    # Load model
    print(f"Loading model from {args.weights}...")
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    model = load_tbgan_pytorch(args.weights, device=device)
    print(f"Model loaded on {device}")
    print(f"  Latent size: {model.latent_size}")
    print(f"  Label size: {model.label_size}")
    print(f"  Output resolution: {model.resolution}x{model.resolution}")
    print()
    
    # Generate samples
    generate_samples(
        model,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        seed=args.seed,
        device=device
    )
    
    print("\n✓ Done!")

