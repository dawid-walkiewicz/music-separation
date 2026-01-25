from pathlib import Path

import torch


def save_checkpoint(
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None,
        epoch: int,
        scaler: torch.cuda.amp.GradScaler | None,
        layers: int = 6,
        final: bool = False,
        scheduler: object | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    if final:
        payload = {
            "model": model.state_dict(),
            "layers": layers,
            "epoch": epoch,
        }
    else:
        payload = {
            "model": model.state_dict(),
            "layers": layers,
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
        }
    torch.save(payload, str(path))



def load_checkpoint(path: Path,
                    model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    scaler: torch.cuda.amp.GradScaler | None = None,
                    scheduler: object | None = None):
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer"):
        optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception:
            pass
    epoch = int(ckpt.get("epoch", 0))
    return epoch