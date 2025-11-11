from __future__ import annotations

from typing import List

import torch
import lpips

from losses import CLIPLoss, IDLoss


@torch.no_grad()
def compute_metrics(before: List[torch.Tensor], after: List[torch.Tensor], prompt: str, device: str = "cuda") -> dict:
    # before/after: list of renders [B, H, W, 3]
    clip = CLIPLoss(device=device)
    idl = IDLoss(device=device)
    lp = lpips.LPIPS(net='alex').to(device)

    imgs_b = torch.cat(before, dim=0)[..., :3]
    imgs_a = torch.cat(after, dim=0)[..., :3]
    if imgs_b.shape[1] == 3:
        imgs_b = imgs_b.permute(0, 2, 3, 1)
        imgs_a = imgs_a.permute(0, 2, 3, 1)

    # CLIP edit strength: delta between after vs before similarity
    s_before = -clip(before, prompt).item()
    s_after = -clip(after, prompt).item()
    edit_strength = s_after - s_before

    # ID similarity (lower loss → higher similarity)
    id_loss_val = idl(imgs_b, imgs_a).item()
    id_similarity = 1.0 - id_loss_val

    # LPIPS perceptual change (lower is closer)
    # Convert to NCHW float in [-1,1]
    def to_nchw(x):
        x = x.permute(0, 3, 1, 2)
        return (x * 2.0 - 1.0).clamp(-1, 1)
    lpips_val = lp(to_nchw(imgs_b).to(device), to_nchw(imgs_a).to(device)).mean().item()

    return {
        'clip_edit_strength': edit_strength,
        'id_similarity': id_similarity,
        'lpips': lpips_val,
    }




