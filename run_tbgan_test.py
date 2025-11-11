#!/usr/bin/env python
"""
Simple test script to run TBGAN model with pretrained weights.
This uses the original TensorFlow implementation.
"""
import os
import sys
import numpy as np

# Add tbgan_repo to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'tbgan_repo'))

try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    print("ERROR: TensorFlow is not installed.")
    print("Please install TensorFlow: pip install tensorflow-gpu")
    sys.exit(1)

try:
    import misc
    import tfutil
    import config_test
    print("TBGAN modules imported successfully")
except ImportError as e:
    print(f"ERROR: Failed to import TBGAN modules: {e}")
    sys.exit(1)

def test_tbgan_model(pkl_path):
    """Load and test TBGAN model from pickle file."""
    
    if not os.path.exists(pkl_path):
        print(f"ERROR: Model file not found: {pkl_path}")
        return False
    
    print(f"\nLoading model from: {pkl_path}")
    
    # Initialize TensorFlow
    print("Initializing TensorFlow...")
    os.environ.update(config_test.env)
    tfutil.init_tf(config_test.tf_config)
    
    # Load the model
    try:
        print("Loading network pickle...")
        G, D, Gs = misc.load_pkl(pkl_path)
        print(f"Generator input shape: {G.input_shape}")
        print(f"Generator output shape: {G.output_shape}")
        
        # Generate some test images
        print("\nGenerating test images...")
        num_images = 4
        latents = misc.random_latents(num_images, Gs)
        labels = np.zeros([num_images, 0], np.float32)  # No labels for unconditional generation
        
        print(f"Input latents shape: {latents.shape}")
        
        # Run generation
        images = Gs.run(
            latents, 
            labels, 
            minibatch_size=4, 
            num_gpus=config_test.num_gpus,
            out_shrink=1
        )
        
        print(f"Generated images shape: {images.shape}")
        print(f"Image dtype: {images.dtype}")
        print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
        
        # Check if it's the expected 3-channel output (texture, normal, shape)
        if len(images.shape) == 4:
            channels = images.shape[1]
            print(f"\nOutput has {channels} channels")
            if channels == 3:
                print("  - Channel 0: Texture UV")
                print("  - Channel 1: Normal UV") 
                print("  - Channel 2: Shape map")
        
        print("\n✓ TBGAN model loaded and tested successfully!")
        return True
        
    except Exception as e:
        print(f"\n✗ ERROR during model execution: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Default path
    pkl_path = os.environ.get("TBGAN_WEIGHTS", "network-snapshot-013600.pkl")
    
    if len(sys.argv) > 1:
        pkl_path = sys.argv[1]
    
    success = test_tbgan_model(pkl_path)
    sys.exit(0 if success else 1)

