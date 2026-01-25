import argparse
from pathlib import Path
import torch


def convert_checkpoint(inp: Path, out: Path | None = None, layers: int | None = None):
    if out is None:
        out = inp.with_name(f"final_{inp.name}")
    state = torch.load(str(inp), map_location="cpu", weights_only=True)
    if "model" not in state:
        raise RuntimeError(f"Checkpoint {inp} does not contain 'model' weights")

    if "layers" in state:
        layers_val = state["layers"]
    elif layers is not None:
        layers_val = layers
    else:
        raise RuntimeError("Number of layers not found in checkpoint and not provided as argument")

    payload = {
        "model": state["model"],
        "layers": layers_val,
        "epoch": int(state.get("epoch", 0)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out))
    return out


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Convert training checkpoint to lightweight eval weights")
    parser.add_argument("--ckpt", required=True, type=str, help="Path to training checkpoint .pt")
    parser.add_argument("--out", type=str, default=None,
                        help="Override output path for eval weights .pt (default: final_<ckpt>)")
    parser.add_argument("--layers", type=int, default=None,
                        help="Override number of U-Net layers from checkpoint if provided")
    args = parser.parse_args(argv)

    inp = Path(args.ckpt)
    if not inp.exists():
        raise FileNotFoundError(f"Ckpt not found: {inp}")
    out_path = Path(args.out) if args.out else None
    out = convert_checkpoint(inp, out_path, layers=args.layers)
    print(f"Converted checkpoint saved to: {out}")


if __name__ == "__main__":
    main()
