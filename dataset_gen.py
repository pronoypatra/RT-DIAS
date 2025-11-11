from __future__ import annotations

import json
from pathlib import Path
from typing import List

import torch

from teacher_optimize import OptimizeConfig, optimize_latent
from losses import CLIPLoss


def build_prompts() -> List[str]:
    return [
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


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_pt", type=str, default="tbgan_pytorch_weights.pt",
                       help="Path to PyTorch weights file (.pt)")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--num", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--image_size", type=int, default=320,
                       help="Render image size")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device (cuda or cpu)")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prompts = build_prompts()
    clip = CLIPLoss(device=args.device)

    for i in range(args.num):
        prompt = prompts[i % len(prompts)]
        run_dir = out / f"sample_{i:06d}"
        cfg = OptimizeConfig(
            weights_pt=args.weights_pt,
            out_dir=str(run_dir),
            prompt=prompt,
            steps=args.steps,
            image_size=args.image_size,
            device=args.device
        )
        res = optimize_latent(cfg)

        # Build a training tuple: (c_start, E(t), delta_c)
        c_start = res["c_start"].squeeze(0).cpu()
        delta_c = res["delta_c"].squeeze(0).cpu()
        clip_text = clip.encode_text(prompt).squeeze(0).cpu()
        torch.save({"c_start": c_start, "delta_c": delta_c, "clip_text": clip_text}, out / f"pair_{i:06d}.pt")

        with open(out / f"pair_{i:06d}.json", "w") as f:
            json.dump({"prompt": prompt}, f)


if __name__ == "__main__":
    main()




