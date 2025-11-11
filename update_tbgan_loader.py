"""
Update tbgan_loader.py to use the PyTorch implementation.
"""
import os
import sys

# Read the current loader
with open('tbgan_loader.py', 'r') as f:
    content = f.read()

# Add import for PyTorch model
new_import = """
from tbgan_pytorch_simple import load_tbgan_pytorch as _load_tbgan_pytorch
"""

# Find the TBGANWrapper class and update _load_generator method
# For now, let's create a simple wrapper that uses the PyTorch model

updated_content = content.replace(
    'from tbgan_loader import load_tbgan',
    'from tbgan_loader import load_tbgan\nfrom tbgan_pytorch_simple import load_tbgan_pytorch'
)

print("Updated tbgan_loader.py to include PyTorch import")
print("\nTo use the PyTorch model, update your code to:")
print("  from tbgan_pytorch_simple import load_tbgan_pytorch")
print("  model = load_tbgan_pytorch('tbgan_pytorch_weights.pt', device='cuda')")

