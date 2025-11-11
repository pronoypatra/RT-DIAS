from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch


@dataclass
class TBGANConfig:
    weights_pkl: str
    device: str = "cuda"
    dtype: torch.dtype = torch.float16  # use AMP/fp16 by default on RTX 2080


class TBGANWrapper(torch.nn.Module):
    """
    Thin wrapper around the TBGAN generator loaded from a .pkl.

    Exposes a stable interface:
      forward(c) -> dict(texture_uv, normal_uv, shape_map)

    Notes:
    - This expects the original TBGAN repository modules to be importable
      (e.g., `legacy`, `networks`) OR a compatible pickle containing a
      torch module for the generator. If unavailable, informative errors are raised.
    - The .pkl is assumed to contain a dict with a 'G_ema' or 'G' generator.
    """

    def __init__(self, config: TBGANConfig):
        super().__init__()
        self.config = config
        self._generator = None
        self._load_generator()

    def _load_generator(self) -> None:
        import os
        import sys
        import types
        
        weights_path = self.config.weights_pkl
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"TBGAN weights not found: {weights_path}")

        # Create stub modules to satisfy pickle imports
        
        # Ensure uv_gan package exists in filesystem and sys.modules
        uv_gan_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uv_gan')
        os.makedirs(uv_gan_base, exist_ok=True)
        
        # Create __init__.py files for package structure
        for submod in ['', 'networks', 'dnnlib', 'config', 'tfutil']:
            if submod:
                submod_path = os.path.join(uv_gan_base, submod)
                os.makedirs(submod_path, exist_ok=True)
                init_file = os.path.join(submod_path, '__init__.py')
                if not os.path.exists(init_file):
                    with open(init_file, 'w') as f:
                        if submod == 'tfutil':
                            f.write("class Network:\n    pass\n")
                        else:
                            f.write("# Stub module\n")
            else:
                init_file = os.path.join(uv_gan_base, '__init__.py')
                if not os.path.exists(init_file):
                    with open(init_file, 'w') as f:
                        f.write("# Stub package\n")
        
        # Add to Python path
        uv_gan_parent = os.path.dirname(uv_gan_base)
        if uv_gan_parent not in sys.path:
            sys.path.insert(0, uv_gan_parent)
        
        # Create uv_gan stub in sys.modules if it doesn't exist
        if 'uv_gan' not in sys.modules:
            import importlib.util
            spec = importlib.util.spec_from_file_location('uv_gan', os.path.join(uv_gan_base, '__init__.py'))
            uv_gan_module = importlib.util.module_from_spec(spec)
            sys.modules['uv_gan'] = uv_gan_module
            # Create nested modules that pickle might look for
            for submod in ['networks', 'dnnlib', 'config', 'tfutil']:
                submod_name = f'uv_gan.{submod}'
                if submod_name not in sys.modules:
                    submod_file = os.path.join(uv_gan_base, submod, '__init__.py')
                    spec = importlib.util.spec_from_file_location(submod_name, submod_file)
                    submod_module = importlib.util.module_from_spec(spec)
                    sys.modules[submod_name] = submod_module
                    if submod == 'tfutil':
                        # Add Network class
                        class Network:
                            pass
                        submod_module.Network = Network
        
        # Try torch.load first (most common for PyTorch models)
        try:
            # Use weights_only=False to allow arbitrary classes
            data = torch.load(weights_path, map_location=self.config.device, weights_only=False)
        except (ModuleNotFoundError, AttributeError, RuntimeError) as exc:
            # If torch.load fails, try standard pickle with custom handling
            import pickle
            class FlexibleUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    # Map known problematic modules
                    if module.startswith('uv_gan'):
                        # Create stub if needed
                        if module not in sys.modules:
                            sys.modules[module] = types.ModuleType(module)
                        # Return a dummy class that can be instantiated
                        return type(name, (), {})
                    return super().find_class(module, name)
            
            try:
                with open(weights_path, "rb") as f:
                    unpickler = FlexibleUnpickler(f)
                    data = unpickler.load()
            except Exception as exc2:  # noqa: BLE001
                raise RuntimeError(
                    f"Failed to read pickle: {weights_path}. "
                    f"Torch error: {exc}, Pickle error: {exc2}"
                ) from exc2
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to read pickle: {weights_path}") from exc

        # Handle different pickle formats
        if isinstance(data, dict):
            # Common keys: 'G_ema', 'G', 'generator'
            for key in ("G_ema", "G", "generator"):
                if key in data:
                    self._generator = data[key]
                    break
        elif isinstance(data, (tuple, list)):
            # TBGAN often stores as (G_ema, D, G_opt, D_opt, ...) or similar
            # First element is usually the generator
            if len(data) > 0:
                self._generator = data[0]
                print(f"DEBUG: Using first element of tuple (length {len(data)}) as generator")
        elif hasattr(data, "to") and callable(getattr(data, "to")):
            # Direct torch module
            self._generator = data
        
        if self._generator is None:
            raise RuntimeError(
                f"Could not locate generator in pickle. Got: {type(data).__name__}, "
                f"length: {len(data) if hasattr(data, '__len__') else 'N/A'}"
            )

        # Move to device/dtype (only for PyTorch modules)
        if hasattr(self._generator, "to"):
            self._generator = self._generator.to(self.config.device)
            try:
                self._generator = self._generator.to(self.config.dtype)
            except Exception:
                # Some modules may not support dtype move; rely on autocast at call time
                pass
        
        # Set eval mode if it's a PyTorch module
        if hasattr(self._generator, "eval"):
            self._generator.eval()
        
        print(f"DEBUG: Generator type: {type(self._generator).__name__}, has .to(): {hasattr(self._generator, 'to')}, has .eval(): {hasattr(self._generator, 'eval')}")

    @torch.no_grad()
    def sample(self, batch: int, latent_dim: int, device: Optional[str] = None) -> torch.Tensor:
        device = device or self.config.device
        return torch.randn(batch, latent_dim, device=device)

    def forward(self, c: torch.Tensor) -> Dict[str, torch.Tensor]:  # noqa: D401
        """Run the TBGAN generator.

        Parameters
        ----------
        c: torch.Tensor
            Latent code tensor of shape [B, C]. The expected dimensionality
            depends on the original TBGAN training setup.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dict with keys: 'texture_uv', 'normal_uv', 'shape_map'.
            Each tensor shape is expected [B, H, W, C] or [B, C, H, W]
            depending on the original implementation.
        """
        if self._generator is None:
            raise RuntimeError("TBGAN generator is not loaded")

        # Many legacy pickles are in TF or custom wrappers; real integration may
        # require adapting call signatures. We wrap in autocast for speed.
        with torch.cuda.amp.autocast(enabled=(self.config.dtype == torch.float16)):
            out = self._generator(c)

        # Normalize output to a common dict format
        if isinstance(out, dict):
            expected = {"texture_uv", "normal_uv", "shape_map"}
            if expected.issubset(set(out.keys())):
                return out  # already in expected format

        # Fallback: attempt to map tuple outputs
        if isinstance(out, (tuple, list)) and len(out) >= 3:
            texture_uv, normal_uv, shape_map = out[:3]
            return {
                "texture_uv": texture_uv,
                "normal_uv": normal_uv,
                "shape_map": shape_map,
            }

        raise RuntimeError(
            "Unexpected generator output format. Expected dict with keys"
            " {'texture_uv','normal_uv','shape_map'} or a 3-tuple."
        )


def load_tbgan(weights_pkl: str, device: str = "cuda") -> TBGANWrapper:
    return TBGANWrapper(TBGANConfig(weights_pkl=weights_pkl, device=device))


def load_tbgan_pytorch(weights_pt: str = "tbgan_pytorch_weights.pt", device: str = "cuda"):
    """Load TBGAN PyTorch model from converted weights.
    
    This is the recommended way to use TBGAN with PyTorch.
    First convert the TensorFlow pickle to PyTorch format using:
        python convert_tf_to_pytorch.py --input network-snapshot-013600.pkl --output tbgan_pytorch_weights.pt
    """
    try:
        from tbgan_pytorch_simple import load_tbgan_pytorch as _load_tbgan_pytorch
        return _load_tbgan_pytorch(weights_pt, device=device)
    except ImportError:
        raise ImportError("tbgan_pytorch_simple module not found. Make sure tbgan_pytorch_simple.py is in the same directory.")


if __name__ == "__main__":
    # Try PyTorch version first (recommended)
    pytorch_weights = "tbgan_pytorch_weights.pt"
    if os.path.exists(pytorch_weights):
        print("Testing PyTorch version...")
        try:
            model = load_tbgan_pytorch(pytorch_weights)
            device = next(model.parameters()).device if list(model.parameters()) else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            z = torch.randn(1, model.latent_size, device=device)
            labels = torch.zeros(1, model.label_size, device=device)
            
            with torch.no_grad():
                out = model(z, labels)
            
            print("✓ PyTorch model works!")
            print(f"Output shape: {out.shape}")
            
            # Split into texture, shape, normals
            if out.shape[1] == 9:
                texture = out[:, :3]
                shape = out[:, 3:6]
                normals = out[:, 6:9]
                print(f"  Texture: {texture.shape}, range [{texture.min():.3f}, {texture.max():.3f}]")
                print(f"  Shape: {shape.shape}, range [{shape.min():.3f}, {shape.max():.3f}]")
                print(f"  Normals: {normals.shape}, range [{normals.min():.3f}, {normals.max():.3f}]")
            
        except Exception as e:  # noqa: BLE001
            print(f"PyTorch model failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"PyTorch weights not found at {pytorch_weights}")
        print("Convert TensorFlow model first: python convert_tf_to_pytorch.py")
        print()
        # Fallback to TensorFlow version
        path = os.environ.get("TBGAN_WEIGHTS", "network-snapshot-013600.pkl")
        if os.path.exists(path):
            print("Testing TensorFlow wrapper (may not work without TensorFlow)...")
            model = load_tbgan(path)
            z = model.sample(batch=1, latent_dim=512)
            try:
                out = model(z)
                print("Keys:", list(out.keys()))
                for k, v in out.items():
                    if isinstance(v, torch.Tensor):
                        print(k, tuple(v.shape), v.dtype, v.device)
            except Exception as e:  # noqa: BLE001
                print("Forward failed:", e)
        else:
            print("No weights found. Set TBGAN_WEIGHTS env var or convert TF model to PyTorch.")




