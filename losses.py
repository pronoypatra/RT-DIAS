from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import torch
import torch.nn.functional as F


@dataclass
class LossWeights:
    lambda_clip: float = 0.8
    lambda_id: float = 0.5
    lambda_lat: float = 0.05
    lambda_mv: float = 0.1
    lambda_sds: float = 1.0


class CLIPLoss:
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", device: str = "cuda"):
        from transformers import CLIPProcessor, CLIPModel

        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        tokens = self.processor(text=[text], return_tensors="pt")
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        return self.model.get_text_features(**tokens)

    def __call__(self, images: List[torch.Tensor], text: str) -> torch.Tensor:
        # images: list of [B, H, W, 3] in [0,1]
        imgs = torch.cat([img for img in images], dim=0)
        if imgs.shape[1] == 3:
            imgs = imgs.permute(0, 2, 3, 1)
        inputs = self.processor(images=imgs, text=[text] * imgs.shape[0], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs)
        logits_per_image = out.logits_per_image  # [N, 1]
        # Maximize image-text similarity → minimize negative mean
        return -logits_per_image.mean()


class IDLoss:
    def __init__(self, device: str = "cuda"):
        # Use insightface for ArcFace embedding
        import insightface

        self.device = device
        self.model = insightface.app.FaceAnalysis(name="buffalo_l")
        self.model.prepare(ctx_id=0 if device.startswith("cuda") else -1)

    @torch.no_grad()
    def _embed(self, images: torch.Tensor) -> torch.Tensor:
        # Convert to numpy HWC BGR uint8 for insightface
        imgs = images.clamp(0, 1)
        if imgs.shape[1] == 3:
            imgs = imgs.permute(0, 2, 3, 1)
        imgs = (imgs * 255.0).byte().cpu().numpy()
        feats = []
        for img in imgs:
            faces = self.model.get(img)
            if len(faces) == 0:
                feats.append(torch.zeros(512))
            else:
                feats.append(torch.tensor(faces[0].normed_embedding))
        return torch.stack(feats, dim=0).to(self.device)

    def __call__(self, imgs_before: torch.Tensor, imgs_after: torch.Tensor) -> torch.Tensor:
        eb = self._embed(imgs_before)
        ea = self._embed(imgs_after)
        eb = F.normalize(eb, dim=-1)
        ea = F.normalize(ea, dim=-1)
        # Maximize cosine similarity → minimize (1 - cos)
        return (1.0 - (eb * ea).sum(dim=-1)).mean()


def latent_l2(delta_c: torch.Tensor) -> torch.Tensor:
    return (delta_c ** 2).mean()


def multiview_consistency(images: List[torch.Tensor]) -> torch.Tensor:
    # Simple consistency: penalize variance across views per pixel
    stack = torch.stack([img for img in images], dim=0)  # [V, B, H, W, 3]
    var = stack.var(dim=0)
    return var.mean()


class SDSLoss:
    def __init__(self, model_id: str = "runwayml/stable-diffusion-v1-5", device: str = "cuda", lazy_load: bool = True):
        """
        SDS Loss placeholder.
        
        Args:
            lazy_load: If True, skip loading the model (since __call__ is a placeholder anyway).
                      Set to False to actually load SD model for future full implementation.
        """
        self.device = device
        self.model_id = model_id
        self.pipe = None
        
        if not lazy_load:
            try:
                from diffusers import StableDiffusionPipeline
                self.pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
                self.pipe = self.pipe.to(device)
                self.pipe.requires_safety_checker = False
            except Exception as e:
                print(f"Warning: Could not load Stable Diffusion model: {e}")
                print("  Continuing with placeholder SDS loss (returns 0.0)")

    def __call__(self, images: List[torch.Tensor], text: str, guidance_scale: float = 7.5, steps: int = 4) -> torch.Tensor:
        # NOTE: This is a placeholder scalar penalty; a full SDS would backprop score wrt images.
        # Here we proxy with negative log prob via CLIP inside SD text encoder to produce a usable signal.
        # For now, returns 0.0 to keep the code runnable without requiring SD model download.
        with torch.no_grad():
            # Encode prompt, compute a dummy mismatch penalty on image features (not full SDS)
            # This keeps the code runnable; swap with true SDS gradients in your environment.
            return torch.tensor(0.0, device=self.device)




