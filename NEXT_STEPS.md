# Next Steps: TBGAN PyTorch Integration

## Current Status ✅

You have successfully:
1. **Converted TBGAN from TensorFlow to PyTorch** - The model weights are in `tbgan_pytorch_weights.pt`
2. **Implemented PyTorch TBGAN Generator** - `tbgan_pytorch_simple.py` loads and runs the model
3. **Basic generation works** - `generate_tbgan_outputs.py` can generate texture, shape, and normal maps
4. **Updated `teacher_optimize.py`** - Now uses PyTorch model instead of TensorFlow

## What's Been Updated

### `teacher_optimize.py`
- ✅ Changed from `load_tbgan()` to `load_tbgan_pytorch()`
- ✅ Uses correct latent dimension from model (`G.latent_size`, `G.label_size`)
- ✅ Handles PyTorch model output format `[B, 9, H, W]` (CHW) and converts to HWC for renderer
- ✅ Splits output into texture, shape, and normals correctly

## Critical TODO Items (Based on Plan)

### 1. **Real Mesh Integration** 🔴 HIGH PRIORITY
The current code uses placeholder meshes. You need to:
- Load the actual TBGAN mesh/UV topology (vertices, faces, UV coordinates)
- Convert the shape map output to 3D geometry
- Use the UV mapping from TBGAN to properly texture the mesh

**Files to check:**
- TBGAN repository might have mesh loading utilities
- Look for face mesh templates or UV coordinate files
- The `512_UV_dict.pkl` in `tbgan_repo/` might contain UV mappings

**Action:**
```python
# In teacher_optimize.py, replace placeholder:
# TODO: Load real TBGAN mesh
# verts, faces, uv_verts, uv_faces = load_tbgan_mesh()
```

### 2. **Test Teacher Optimization**
Once mesh is integrated, test the optimization loop:

```bash
python teacher_optimize.py \
  --weights_pt tbgan_pytorch_weights.pt \
  --prompt "smiling" \
  --out_dir results/teacher_smile \
  --steps 120 \
  --image_size 320
```

**Expected output:**
- `opt_result.pt` with `c_start`, `c_end`, `delta_c`
- `meta.json` with prompt and step info

### 3. **Implement Proper SDS Loss** 🟡 MEDIUM PRIORITY
Current `SDSLoss` in `losses.py` is a placeholder returning 0.0. According to the plan:
- Use frozen Stable Diffusion UNet
- Compute score-distillation sampling gradients
- 4-8 timesteps per outer optimization step
- Guidance scale g ∈ [7.5, 15.0]

**Reference:** Score Distillation Sampling (SDS) from DreamFusion / Zero-1-to-3

### 4. **Dataset Generation** (Phase 2)
Once teacher optimization works:
- Run `dataset_gen.py` to create (c_start, E(t), Δc) pairs
- Target: 1k-3k pairs for initial student training
- With 2×2080: ~12-20 edits/hour → ~2-3 days for 1k pairs

### 5. **Student Model Training** (Phase 2)
- Student MLP architecture is already in `student_model.py`
- Training script `train_student.py` needs to be implemented/verified
- Use DDP for multi-GPU training

## Immediate Next Steps (Recommended Order)

### Step 1: Verify PyTorch Model Works
```bash
# Test generation
python generate_tbgan_outputs.py --num-samples 2 --output-dir test_outputs

# Check outputs
ls -la test_outputs/
```

### Step 2: Find/Integrate TBGAN Mesh
```bash
# Search for mesh files
find . -name "*.obj" -o -name "*.ply" -o -name "*mesh*" -o -name "*face*"
find . -name "*UV*" -o -name "*uv*"

# Check the UV dict
python -c "import pickle; data=pickle.load(open('tbgan_repo/512_UV_dict.pkl','rb')); print(list(data.keys()) if isinstance(data,dict) else type(data))"
```

### Step 3: Update Renderer Integration
- Modify `teacher_optimize.py` to load real mesh
- Ensure shape map → 3D geometry conversion works
- Test rendering with real mesh

### Step 4: Test Teacher Optimization
- Run a single optimization with a simple prompt
- Verify gradients flow correctly
- Check that outputs are reasonable

## Notes

### Model Output Format
- PyTorch model: `[B, 9, H, W]` where:
  - Channels 0-2: Texture UV map
  - Channels 3-5: Shape map
  - Channels 6-8: Normal map
- Output resolution: 514×514 (slight padding from transpose convs)
- Latent size: 1536 (from model config)
- Label size: 7

### Latent Space
- TBGAN uses latent codes `c` of size 1536
- Labels are 7-dimensional (likely demographic attributes)
- For optimization, only `c` is optimized (labels stay at 0)

### Performance Expectations
- Teacher optimization: ~6-10 edits/hour per GPU (2×2080)
- Student inference: ~1-3 ms (target from plan)
- Render resolution: 256-384px for teacher (320px default)

## Troubleshooting

### If teacher_optimize.py fails:
1. Check PyTorch model loads: `python -c "from tbgan_loader import load_tbgan_pytorch; G=load_tbgan_pytorch('tbgan_pytorch_weights.pt'); print(G.latent_size)"`
2. Verify CUDA/device: `python -c "import torch; print(torch.cuda.is_available())"`
3. Check renderer dependencies: PyTorch3D installed correctly?

### If mesh rendering fails:
- Placeholder meshes are too simple - need real TBGAN mesh topology
- Check PyTorch3D installation: `python -c "import pytorch3d; print('OK')"`

## Files Structure
```
tbgan_pytorch_weights.pt          # ✅ Converted weights
tbgan_pytorch_simple.py           # ✅ PyTorch model
teacher_optimize.py                # ✅ Updated to use PyTorch
tbgan_loader.py                   # ✅ Loader functions
generate_tbgan_outputs.py          # ✅ Generation script
renderer.py                        # ✅ Multi-view renderer
losses.py                          # ⚠️ SDS loss is placeholder
student_model.py                   # ✅ Student MLP architecture
dataset_gen.py                     # ⚠️ Needs verification
train_student.py                   # ⚠️ Needs verification
```

## Questions to Resolve

1. **Where is the TBGAN mesh topology?** (vertices, faces, UV coords)
2. **How to convert shape map to 3D geometry?** (displacement mapping?)
3. **What are the 7 label dimensions?** (age, gender, ethnicity, etc.?)

## References

- Plan: `.cursor/plans/ras-5e030d2b.plan.md`
- TBGAN Paper: [ECCV 2020](https://github.com/barisgecer/TBGAN)
- Usage Guide: `TBGAN_PYTORCH_USAGE.md`

---

**Last Updated:** After PyTorch integration update
**Status:** Ready for mesh integration and testing

