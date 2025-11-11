"""
Simplified PyTorch implementation of TBGAN Generator with proper weight loading.
This version focuses on getting it working first, then we can optimize.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict


class PixelNorm(nn.Module):
    """Pixelwise feature vector normalization."""
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, x):
        return x * torch.rsqrt(torch.mean(x**2, dim=1, keepdim=True) + self.epsilon)


class TBGANGeneratorSimple(nn.Module):
    """
    Simplified PyTorch TBGAN Generator that loads weights directly.
    """
    
    def __init__(self, weights_path: str, device: str = 'cuda'):
        super().__init__()
        
        # Load weights
        data = torch.load(weights_path, map_location=device)
        self.config = data.get('config', {})
        self.weights = data['weights']
        
        # Extract config
        self.resolution = self.config.get('resolution', 512)
        self.num_channels = self.config.get('num_channels', 9)
        self.label_size = self.config.get('label_size', 7)
        self.lod_sep = self.config.get('lod_sep', 7)
        self.resolution_log2 = int(np.log2(self.resolution))
        
        # Determine latent size from weights
        dense_weight = self.weights.get('4x4/Dense/weight')
        if dense_weight is not None:
            # Dense weight is [out_features, in_features]
            # in_features = latent_size + label_size
            self.latent_size = dense_weight.shape[1] - self.label_size
        else:
            self.latent_size = 512
        
        # Pixel norm
        self.pixel_norm = PixelNorm()
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.normalize_latents = True
        
        # Register lod as buffer
        self.register_buffer('lod', torch.tensor(0.0))
        
        print(f"Initialized TBGAN Generator:")
        print(f"  Resolution: {self.resolution}")
        print(f"  Latent size: {self.latent_size}")
        print(f"  Label size: {self.label_size}")
        print(f"  Channels: {self.num_channels}")
        print(f"  LOD separation: {self.lod_sep}")
    
    def _get_weight(self, name: str) -> torch.Tensor:
        """Get weight tensor by name."""
        if name not in self.weights:
            raise KeyError(f"Weight '{name}' not found. Available: {list(self.weights.keys())[:10]}...")
        return self.weights[name]
    
    def _apply_conv(self, x: torch.Tensor, weight_name: str, bias_name: str, transpose: bool = False) -> torch.Tensor:
        """Apply convolution using stored weights.
        
        Args:
            transpose: If True, use transpose convolution (for upsampling)
        """
        # Clear cache before memory-intensive operations
        if transpose and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        weight = self._get_weight(weight_name)  # [out_ch, in_ch, H, W]
        bias = self._get_weight(bias_name)  # [out_ch]
        
        if transpose:
            # Transpose convolution for upsampling
            # Output size is 2x input size
            # For 512x512 target, we need to be careful with padding
            # Try GPU first, fallback to CPU if OOM (slower but works)
            try:
                # Try with deterministic algorithms to reduce memory
                with torch.backends.cudnn.flags(deterministic=True, benchmark=False, allow_tf32=False):
                    x = F.conv_transpose2d(x, weight, bias, stride=2, padding=1, output_padding=1)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    # Fallback: compute on CPU (slower but guaranteed to work)
                    import warnings
                    warnings.warn(f"GPU OOM in transpose conv, using CPU fallback (slower)", UserWarning)
                    x_cpu = x.cpu()
                    weight_cpu = weight.cpu()
                    bias_cpu = bias.cpu()
                    x_out_cpu = F.conv_transpose2d(x_cpu, weight_cpu, bias_cpu, stride=2, padding=1, output_padding=1)
                    x = x_out_cpu.to(x.device)  # Move back to GPU
                    # Clear CPU cache
                    del x_cpu, weight_cpu, bias_cpu, x_out_cpu
                    torch.cuda.empty_cache()
                else:
                    raise
            # Crop if needed to match exact resolution
            if x.shape[-1] > 512:
                x = x[:, :, :512, :512]
            elif x.shape[-1] < 512:
                x = F.pad(x, (0, 512 - x.shape[-1], 0, 512 - x.shape[-2]))
        else:
            # Regular convolution
            x = F.conv2d(x, weight, bias, padding=1)
        
        # Clear cache after memory-intensive operations
        if transpose and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return x
    
    def _apply_dense(self, x: torch.Tensor, weight_name: str, bias_name: str) -> torch.Tensor:
        """Apply dense layer using stored weights."""
        weight = self._get_weight(weight_name)  # Should be [out_features, in_features] after conversion
        bias = self._get_weight(bias_name)  # [out_features] or different shape
        
        # Flatten if needed
        if x.dim() > 2:
            x = x.view(x.shape[0], -1)
        
        # Check shapes
        # Original TF weight is [in_features, out_features], we transposed to [out_features, in_features]
        # But the output might be reshaped, so bias might not match output_features
        # For now, use bias only if shapes match
        if bias.shape[0] == weight.shape[0]:
            x = F.linear(x, weight, bias)
        else:
            # Apply without bias or reshape bias
            x = F.linear(x, weight)
            # The bias might be for the reshaped output
            if bias.shape[0] * 16 == weight.shape[0]:  # 4x4 = 16
                # Reshape and add bias
                x = x.view(x.shape[0], bias.shape[0], 4, 4)
                x = x + bias.view(1, -1, 1, 1)
                x = x.view(x.shape[0], -1)
            elif bias.shape[0] == weight.shape[0] // 16:
                # Bias is for the channel dimension after reshape
                x = x.view(x.shape[0], bias.shape[0], 4, 4)
                x = x + bias.view(1, -1, 1, 1)
                x = x.view(x.shape[0], -1)
        return x
    
    def forward(self, latents: torch.Tensor, labels: Optional[torch.Tensor] = None, use_checkpoint: bool = True):
        """
        Forward pass with optional gradient checkpointing.
        
        Args:
            latents: [B, latent_size] tensor
            labels: [B, label_size] tensor (optional)
            use_checkpoint: If True, use gradient checkpointing to save memory
        
        Returns:
            images: [B, num_channels, resolution, resolution] tensor
        """
        if labels is None:
            labels = torch.zeros(latents.shape[0], self.label_size, device=latents.device, dtype=latents.dtype)
        
        # Combine latents and labels
        combo = torch.cat([latents, labels], dim=1)  # [B, latent_size + label_size]
        
        # Normalize latents (normalize across the feature dimension)
        if self.normalize_latents:
            # Pixel norm style normalization
            combo = combo * torch.rsqrt(torch.mean(combo**2, dim=1, keepdim=True) + 1e-8)
        
        # 4x4 Dense - checkpoint this block
        def _dense_block(x):
            x = self._apply_dense(x, '4x4/Dense/weight', '4x4/Dense/bias')
            x = x.view(x.shape[0], -1, 4, 4)  # Reshape to [B, C, 4, 4]
            x = self.pixel_norm(x)
            x = self.act(x)
            return x
        
        # Only use checkpointing if training mode AND use_checkpoint flag is True
        # In eval mode or no_grad, checkpointing is unnecessary and can cause issues
        if use_checkpoint and self.training and combo.requires_grad:
            from torch.utils.checkpoint import checkpoint
            x = checkpoint(_dense_block, combo, use_reentrant=False)
        else:
            x = _dense_block(combo)
        
        # 4x4 Conv
        def _conv4x4_block(x):
            x = self._apply_conv(x, '4x4/Conv/weight', '4x4/Conv/bias')
            x = self.pixel_norm(x)
            x = self.act(x)
            return x
        
        if use_checkpoint and self.training and x.requires_grad:
            x = checkpoint(_conv4x4_block, x, use_reentrant=False)
        else:
            x = _conv4x4_block(x)
        
        # Progressive blocks - trunk (up to lod_sep, which is resolution 128 = 2^7)
        # Use checkpointing at finer granularity for transpose convs
        for res in range(3, 8):  # 8x8 to 128x128 (res 3 to 7)
            res_str = f'{2**res}x{2**res}'
            
            # Checkpoint the transpose convolution separately (memory intensive)
            def _conv0_up(x_in):
                # Clear cache before checkpointed operation
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                x_out = self._apply_conv(x_in, f'{res_str}/Conv0_up/weight', f'{res_str}/Conv0_up/bias', transpose=True)
                x_out = self.pixel_norm(x_out)
                x_out = self.act(x_out)
                # Clear cache after
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return x_out
            
            if use_checkpoint and self.training and x.requires_grad:
                x = checkpoint(_conv0_up, x, use_reentrant=False)
            else:
                x = _conv0_up(x)
            
            # Conv1 (regular conv, less memory intensive)
            def _conv1(x_in):
                x_out = self._apply_conv(x_in, f'{res_str}/Conv1/weight', f'{res_str}/Conv1/bias')
                x_out = self.pixel_norm(x_out)
                x_out = self.act(x_out)
                return x_out
            
            if use_checkpoint and self.training and x.requires_grad:
                x = checkpoint(_conv1, x, use_reentrant=False)
            else:
                x = _conv1(x)
        
        # Branch: split into 3 streams (256x256 and above, res >= 8)
        # Checkpoint each stream separately for better memory efficiency
        for res in range(8, self.resolution_log2 + 1):  # 256x256 to final resolution
            res_str = f'{2**res}x{2**res}'
            
            # Split into 3 streams
            x_split = torch.split(x, x.shape[1] // 3, dim=1)
            stream_outputs = []
            
            for i, stream in enumerate(['tex', 'shp', 'nor']):
                stream_x = x_split[i]
                
                # Checkpoint transpose conv separately (memory intensive)
                def _stream_conv0_up(x_in):
                    x_out = self._apply_conv(
                        x_in,
                        f'{res_str}/{stream}/Conv0_up/weight',
                        f'{res_str}/{stream}/Conv0_up/bias',
                        transpose=True
                    )
                    x_out = self.pixel_norm(x_out)
                    x_out = self.act(x_out)
                    return x_out
                
                if use_checkpoint and self.training and stream_x.requires_grad:
                    stream_x = checkpoint(_stream_conv0_up, stream_x, use_reentrant=False)
                else:
                    stream_x = _stream_conv0_up(stream_x)
                
                # Conv1 (regular conv)
                def _stream_conv1(x_in):
                    x_out = self._apply_conv(
                        x_in,
                        f'{res_str}/{stream}/Conv1/weight',
                        f'{res_str}/{stream}/Conv1/bias'
                    )
                    x_out = self.pixel_norm(x_out)
                    x_out = self.act(x_out)
                    return x_out
                
                if use_checkpoint and self.training and stream_x.requires_grad:
                    stream_x = checkpoint(_stream_conv1, stream_x, use_reentrant=False)
                else:
                    stream_x = _stream_conv1(stream_x)
                
                stream_outputs.append(stream_x)
            
            # Concatenate feature maps for next resolution
            x = torch.cat(stream_outputs, dim=1)
        
        # Final output: Apply ToRGB layers
        def _torgb_block(x):
            lod = 0
            x_split = torch.split(x, x.shape[1] // 3, dim=1)  # Split into 3 streams
            rgb_outputs = []
            
            for i, stream in enumerate(['tex', 'shp', 'nor']):
                stream_x = x_split[i]
                # ToRGB is a 1x1 convolution
                stream_rgb = self._apply_conv(
                    stream_x,
                    f'ToRGB_lod{lod}/{stream}/weight',
                    f'ToRGB_lod{lod}/{stream}/bias',
                    transpose=False  # Regular 1x1 conv, not transpose
                )
                rgb_outputs.append(stream_rgb)
            
            # Concatenate: texture (3ch) + shape (3ch) + normals (3ch) = 9 channels
            img = torch.cat(rgb_outputs, dim=1)
            return img
        
        if use_checkpoint and self.training and x.requires_grad:
            img = checkpoint(_torgb_block, x, use_reentrant=False)
        else:
            img = _torgb_block(x)
        
        return img


def load_tbgan_pytorch(weights_path: str, device: str = 'cuda') -> TBGANGeneratorSimple:
    """Load TBGAN PyTorch model from converted weights."""
    model = TBGANGeneratorSimple(weights_path, device=device)
    model = model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    # Test loading
    weights_path = "tbgan_pytorch_weights.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model from {weights_path}...")
    model = load_tbgan_pytorch(weights_path, device=device)
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 1
    latents = torch.randn(batch_size, model.latent_size, device=device)
    labels = torch.zeros(batch_size, model.label_size, device=device)
    
    with torch.no_grad():
        output = model(latents, labels)
    
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Split into texture, shape, normals
    if output.shape[1] == 9:
        texture = output[:, :3]
        shape = output[:, 3:6]
        normals = output[:, 6:9]
        print(f"\nSplit outputs:")
        print(f"  Texture: {texture.shape}, range [{texture.min():.3f}, {texture.max():.3f}]")
        print(f"  Shape: {shape.shape}, range [{shape.min():.3f}, {shape.max():.3f}]")
        print(f"  Normals: {normals.shape}, range [{normals.min():.3f}, {normals.max():.3f}]")

