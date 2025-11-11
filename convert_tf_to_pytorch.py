#!/usr/bin/env python
"""
Convert TBGAN TensorFlow model to PyTorch format.
Extracts weights directly from the pickle file without needing TensorFlow runtime.
"""
import os
import sys
import pickle
import numpy as np
import torch

def extract_weights_from_pickle(pkl_path):
    """Extract weights directly from pickle file."""
    
    print(f"Loading pickle file: {pkl_path}")
    
    # Use custom unpickler to handle TF Network objects
    class NetworkStub:
        """Stub for TF Network class to load pickle."""
        def __init__(self, state):
            self.name = state.get('name', 'Unknown')
            self.static_kwargs = state.get('static_kwargs', {})
            self.variables = state.get('variables', [])
            self.build_func_name = state.get('build_func_name', '')
            self.build_module_src = state.get('build_module_src', '')
    
    # Custom unpickler
    class CustomUnpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            # Handle persistent IDs if any
            return None
        
        def find_class(self, module, name):
            # Map TF Network class to our stub
            if module.startswith('tfutil') or module == 'tfutil':
                if name == 'Network':
                    return NetworkStub
            # Map other TF modules to stubs
            if 'tensorflow' in module or 'tf' in module:
                return type('TFStub', (), {})
            return super().find_class(module, name)
    
    try:
        with open(pkl_path, 'rb') as f:
            unpickler = CustomUnpickler(f)
            data = unpickler.load()
    except Exception as e:
        print(f"Error loading pickle: {e}")
        print("Trying alternative method...")
        # Try with torch.load which might handle it
        try:
            data = torch.load(pkl_path, map_location='cpu', weights_only=False)
        except Exception as e2:
            print(f"Also failed: {e2}")
            raise
    
    # Handle different pickle formats
    if isinstance(data, tuple):
        # Usually (G, D, Gs) or (G_ema, D, ...)
        if len(data) >= 3:
            G, D, Gs = data[0], data[1], data[2]
        elif len(data) >= 1:
            G = data[0]
            Gs = G  # Assume G is the smoothed version
        else:
            raise ValueError("Unexpected tuple format")
    elif isinstance(data, dict):
        # Look for generator keys
        if 'G_ema' in data:
            Gs = data['G_ema']
        elif 'G' in data:
            Gs = data['G']
        elif 'Gs' in data:
            Gs = data['Gs']
        else:
            raise ValueError("No generator found in dict")
    else:
        Gs = data  # Assume it's the generator directly
    
    # Extract weights from Network object
    # Try multiple methods to extract variables
    variables = []
    static_kwargs = {}
    
    if hasattr(Gs, 'variables'):
        # Direct access to variables list
        variables = Gs.variables
        static_kwargs = getattr(Gs, 'static_kwargs', {})
    elif hasattr(Gs, '__getstate__'):
        # Try to get state
        try:
            state = Gs.__getstate__()
            variables = state.get('variables', [])
            static_kwargs = state.get('static_kwargs', {})
        except:
            pass
    
    if not variables:
        # Try accessing vars attribute (dict-like)
        if hasattr(Gs, 'vars'):
            vars_dict = Gs.vars
            if isinstance(vars_dict, dict):
                variables = [(name, var) for name, var in vars_dict.items()]
            static_kwargs = getattr(Gs, 'static_kwargs', {})
    
    # If still no variables, try to access as dict
    if not variables and isinstance(Gs, dict):
        variables = Gs.get('variables', [])
        static_kwargs = Gs.get('static_kwargs', {})
    
    print(f"Found {len(variables)} variables")
    print(f"Static kwargs: {static_kwargs}")
    
    # Convert to dict
    weights_dict = {}
    skipped = []
    for name, value in variables:
        # Skip lod variable (it's a scalar, not a weight)
        if 'lod' in name.lower() and not isinstance(value, np.ndarray):
            continue
            
        if isinstance(value, np.ndarray):
            weights_dict[name] = value
        elif hasattr(value, 'numpy'):
            weights_dict[name] = value.numpy()
        elif isinstance(value, torch.Tensor):
            weights_dict[name] = value.numpy()
        else:
            # Try to convert to numpy array
            try:
                weights_dict[name] = np.array(value)
            except:
                skipped.append((name, type(value).__name__))
    
    if skipped:
        print(f"Warning: Skipped {len(skipped)} variables that couldn't be converted")
        if len(skipped) <= 5:
            for name, vtype in skipped:
                print(f"  {name}: {vtype}")
    
    return weights_dict, static_kwargs

def convert_weights_format(tf_weights, static_kwargs):
    """Convert TensorFlow weights to PyTorch-compatible format."""
    
    pytorch_weights = {}
    
    for tf_name, weight in tf_weights.items():
        # Skip lod variable (scalar, not a weight tensor)
        # But don't skip ToRGB layers that happen to have 'lod' in their name
        if 'lod' in tf_name.lower() and not any(x in tf_name for x in ['ToRGB', 'weight', 'bias']):
            continue
        
        # Convert numpy array to torch tensor
        if not isinstance(weight, np.ndarray):
            weight = np.array(weight)
        
        # Remove network scope prefix
        parts = tf_name.split('/')
        # Remove prefixes like 'G_paper', 'Gs', 'G'
        if len(parts) > 0 and parts[0] in ['G_paper', 'Gs', 'G']:
            parts = parts[1:]
        
        pytorch_name = '/'.join(parts)
        
        # Convert weight formats
        # TF conv: [H, W, in_ch, out_ch] -> PyTorch: [out_ch, in_ch, H, W]
        # TF dense: [in_features, out_features] -> PyTorch: [out_features, in_features]
        
        if 'weight' in pytorch_name.lower():
            if 'Dense' in pytorch_name:
                # Dense layer: transpose
                if len(weight.shape) == 2:
                    weight = weight.T
            elif 'Conv' in pytorch_name or 'ToRGB' in pytorch_name:
                # Conv layer: transpose from [H,W,in,out] to [out,in,H,W]
                # ToRGB layers also use 1x1 convolutions
                if len(weight.shape) == 4:
                    weight = np.transpose(weight, (3, 2, 0, 1))
        
        # Convert to torch tensor
        pytorch_weights[pytorch_name] = torch.from_numpy(weight.astype(np.float32))
    
    return pytorch_weights

def save_converted_weights(weights_dict, static_kwargs, output_path):
    """Save converted weights and metadata."""
    
    save_data = {
        'weights': weights_dict,
        'config': static_kwargs,
        'format': 'pytorch',
        'version': '1.0'
    }
    
    torch.save(save_data, output_path)
    print(f"\n✓ Saved converted weights to: {output_path}")
    
    total_params = sum(w.numel() for w in weights_dict.values())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Total size: {total_params * 4 / 1024**2:.2f} MB (float32)")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert TBGAN TensorFlow model to PyTorch')
    parser.add_argument('--input', type=str, default='network-snapshot-013600.pkl',
                       help='Input TensorFlow pickle file')
    parser.add_argument('--output', type=str, default='tbgan_pytorch_weights.pt',
                       help='Output PyTorch weights file')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)
    
    try:
        # Extract weights
        tf_weights, static_kwargs = extract_weights_from_pickle(args.input)
        
        if not tf_weights:
            print("ERROR: No weights extracted!")
            sys.exit(1)
        
        print(f"\nExtracted {len(tf_weights)} weight tensors")
        
        # Convert format
        print("\nConverting weights to PyTorch format...")
        pytorch_weights = convert_weights_format(tf_weights, static_kwargs)
        
        # Save
        save_converted_weights(pytorch_weights, static_kwargs, args.output)
        
        print("\n✓ Conversion complete!")
        print(f"\nNext steps:")
        print(f"  1. Implement PyTorch TBGAN generator architecture")
        print(f"  2. Load weights: torch.load('{args.output}')")
        print(f"  3. Map weights to PyTorch layers")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
