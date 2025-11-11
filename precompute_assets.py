from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch

from tbgan_loader import load_tbgan


def precompute(
    weights_pkl: str,
    out_dir: str,
    bases: int = 20,
    prompts: List[str] | None = None,
    strengths: List[float] | None = None,
    device: str = "cuda",
) -> None:
    prompts = prompts or [
        "older",
        "younger",
        "happy",
        "surprised",
        "angry",
        "big eyes",
        "thick eyebrows",
        "smiling",
        "sad",
        "serious",
        "male",
        "female",
    ]
    strengths = strengths or [0.5, 1.0, 1.5]

    out = Path(out_dir)
    (out / "textures").mkdir(parents=True, exist_ok=True)
    (out / "normals").mkdir(parents=True, exist_ok=True)
    (out / "shapes").mkdir(parents=True, exist_ok=True)

    G = load_tbgan(weights_pkl, device=device)

    index: Dict[str, Dict] = {}

    for b in range(bases):
        base_id = f"base_{b:03d}"
        c_start = torch.randn(1, 512, device=device)
        # No student/diffusion here; this script is a placeholder for exporting base assets only
        out_dict = G(c_start)
        # Save raw tensors as pt (frontend will not load these directly; this is for completeness)
        torch.save({k: v.cpu() for k, v in out_dict.items()}, out / "shapes" / f"{base_id}.pt")

        index[base_id] = {}
        for p in prompts:
            index[base_id][p] = {}
            for a in strengths:
                # Placeholder paths; actual baking of UVs/meshes to PNG/GLB should be added
                index[base_id][p][str(a)] = {
                    "texture": f"textures/{base_id}_{p}_{a}.png",
                    "normal": f"normals/{base_id}_{p}_{a}.png",
                    "shape": f"shapes/{base_id}.pt",
                }

    with open(out / "assets.json", "w") as f:
        json.dump(index, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_pkl", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="public/assets")
    parser.add_argument("--bases", type=int, default=20)
    args = parser.parse_args()

    precompute(args.weights_pkl, args.out_dir, bases=args.bases)




