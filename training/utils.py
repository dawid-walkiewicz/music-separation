from pathlib import Path

import torch


def save_checkpoint(
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        scaler: torch.cuda.amp.GradScaler | None,
        layers: int = 6
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "layers": layers,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        str(path),
    )


def load_checkpoint(path: Path,
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    scaler: torch.cuda.amp.GradScaler | None = None):
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt and ckpt["optimizer"]:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    epoch = int(ckpt.get("epoch", 0))
    return epoch