from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Dict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from student_model import build_student


class DeltaCDataset(Dataset):
    def __init__(self, root: str):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {root}")

    def __len__(self) -> int:  # noqa: D401
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        data = torch.load(self.files[idx], map_location="cpu")
        # expected keys: c_start [D], clip_text [T], delta_c [D]
        return {
            "c_start": data["c_start"].float(),
            "clip_text": data["clip_text"].float(),
            "delta_c": data["delta_c"].float(),
        }


def setup_ddp() -> tuple[int, int]:
    """Setup distributed training if available, otherwise return single GPU config."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size > 1:
            dist.init_process_group(backend="nccl")
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        return rank, world_size
    return 0, 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to delta_c dataset (.pt files)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=1536, help="TBGAN latent dimension")
    parser.add_argument("--clip_dim", type=int, default=768, help="CLIP text embedding dimension")
    parser.add_argument("--save", type=str, default="results/student")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split ratio (0.0 to disable)")
    args = parser.parse_args()

    save_dir = Path(args.save)
    save_dir.mkdir(parents=True, exist_ok=True)

    rank, world_size = setup_ddp()
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu"

    # Load dataset and split into train/val if needed
    full_ds = DeltaCDataset(args.data)
    if args.val_split > 0.0 and args.val_split < 1.0:
        val_size = int(len(full_ds) * args.val_split)
        train_size = len(full_ds) - val_size
        train_ds, val_ds = torch.utils.data.random_split(full_ds, [train_size, val_size])
    else:
        train_ds = full_ds
        val_ds = None

    # Create data loaders
    train_sampler = DistributedSampler(train_ds) if world_size > 1 else None
    train_dl = DataLoader(
        train_ds, batch_size=args.batch, sampler=train_sampler,
        shuffle=(train_sampler is None), num_workers=4, pin_memory=True
    )
    val_dl = None
    if val_ds is not None:
        val_sampler = DistributedSampler(val_ds) if world_size > 1 else None
        val_dl = DataLoader(
            val_ds, batch_size=args.batch, sampler=val_sampler,
            shuffle=False, num_workers=2, pin_memory=True
        )

    model = build_student(latent_dim=args.latent_dim, clip_text_dim=args.clip_dim)
    model = model.to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[int(os.environ.get('LOCAL_RANK', 0))])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Cosine learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred, target)

    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        # Training phase
        model.train()
        train_total = 0.0
        train_count = 0
        for batch in train_dl:
            c_start = batch["c_start"].to(device)
            clip_text = batch["clip_text"].to(device)
            delta_c = batch["delta_c"].to(device)
            x = torch.cat([c_start, clip_text], dim=-1)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                pred = model(x)
                loss = loss_fn(pred, delta_c)
            scaler.scale(loss).backward()
            # Gradient clipping
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            train_total += loss.item() * c_start.size(0)
            train_count += c_start.size(0)

        scheduler.step()

        # Validation phase
        val_loss = None
        if val_dl is not None:
            model.eval()
            val_total = 0.0
            val_count = 0
            with torch.no_grad():
                for batch in val_dl:
                    c_start = batch["c_start"].to(device)
                    clip_text = batch["clip_text"].to(device)
                    delta_c = batch["delta_c"].to(device)
                    x = torch.cat([c_start, clip_text], dim=-1)
                    with torch.cuda.amp.autocast():
                        pred = model(x)
                        loss = loss_fn(pred, delta_c)
                    val_total += loss.item() * c_start.size(0)
                    val_count += c_start.size(0)
            val_loss = val_total / val_count if val_count > 0 else float('inf')

        if rank == 0:
            train_loss = train_total / train_count if train_count > 0 else float('inf')
            if val_loss is not None:
                print(f"epoch {epoch+1}/{args.epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={scheduler.get_last_lr()[0]:.6f}")
                # Save best model based on validation loss
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(
                        {"model": model.state_dict() if world_size == 1 else model.module.state_dict(),
                         "epoch": epoch + 1,
                         "train_loss": train_loss,
                         "val_loss": val_loss},
                        save_dir / "manipulation_net.pth"
                    )
            else:
                print(f"epoch {epoch+1}/{args.epochs} train_loss={train_loss:.6f} lr={scheduler.get_last_lr()[0]:.6f}")
                # Save every epoch if no validation
                torch.save(
                    {"model": model.state_dict() if world_size == 1 else model.module.state_dict(),
                     "epoch": epoch + 1,
                     "train_loss": train_loss},
                    save_dir / "manipulation_net.pth"
                )


if __name__ == "__main__":
    main()




