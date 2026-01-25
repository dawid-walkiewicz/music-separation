from __future__ import annotations

import argparse
import random
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.unet2d.separate import load_model_from_ckpt, TARGET_SR
from models.unet2d import separate as separate_module
from demonstration import museval_single_track, spectrogram_demo

SOURCES = ["vocals", "drums", "bass", "other"]

_have_museval = False
try:
    from museval import metrics as muse_metrics
    _have_museval = True
except ImportError:
    muse_metrics = None


def get_test_tracks(musdb_root: Path) -> List[str]:
    test_dir = musdb_root / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    tracks = []
    for track_dir in sorted(test_dir.iterdir()):
        if track_dir.is_dir():
            tracks.append(track_dir.name)

    return tracks


def separate_track(model, musdb_root: Path, track_name: str, output_dir: Path,
                   device: torch.device, chunk_seconds: float = 8.0) -> Path:
    track_dir = musdb_root / "test" / track_name
    mixture_path = track_dir / "mixture.wav"

    if not mixture_path.exists():
        raise FileNotFoundError(f"Mixture file not found: {mixture_path}")

    wav = separate_module.read_audio(mixture_path, TARGET_SR)

    print(f"  Separating {track_name}...")
    sources = separate_module.separate_chunked(
        model=model,
        wav=wav,
        sr=TARGET_SR,
        device=device,
        chunk_seconds=chunk_seconds,
        overlap_seconds=1.0,
        amp=True
    )

    track_output_dir = output_dir / "separated" / track_name
    track_output_dir.mkdir(parents=True, exist_ok=True)

    for i, source_name in enumerate(SOURCES):
        output_path = track_output_dir / f"{source_name}.wav"
        separate_module.write_audio(output_path, sources[i], TARGET_SR)

    return track_output_dir


def compute_metrics(musdb_root: Path, track_name: str, estimates_dir: Path) -> Dict:
    if not _have_museval:
        return {"error": "museval not installed"}

    try:
        refs_np = museval_single_track.load_reference_sources(musdb_root, track_name)
        ests_np = museval_single_track.load_estimated_sources(estimates_dir, track_name)

        L = min(refs_np.shape[1], ests_np.shape[1])
        refs_np = refs_np[:, :L]
        ests_np = ests_np[:, :L]

        sdr, sir, sar, isr = muse_metrics.bss_eval_sources(refs_np, ests_np)

        mean_sdr = sdr.mean(axis=1)
        mean_sir = sir.mean(axis=1)
        mean_sar = sar.mean(axis=1)
        mean_isr = isr.mean(axis=1)

        results = {
            "per_source": {},
            "overall": {
                "sdr": float(np.mean(mean_sdr)),
                "sir": float(np.mean(mean_sir)),
                "sar": float(np.mean(mean_sar)),
                "isr": float(np.mean(mean_isr)),
            }
        }

        for i, name in enumerate(SOURCES):
            results["per_source"][name] = {
                "sdr": float(mean_sdr[i]),
                "sir": float(mean_sir[i]),
                "sar": float(mean_sar[i]),
                "isr": float(mean_isr[i]),
            }

        return results
    except Exception as e:
        return {"error": str(e)}


def create_spectrogram_visualization(musdb_root: Path, track_name: str,
                                     separated_dir: Path, output_path: Path,
                                     max_seconds: float = None):
    import matplotlib
    matplotlib.use("Agg")

    track_dir = musdb_root / "test" / track_name

    mixture = museval_single_track.load_wav_mono(track_dir / "mixture.wav")

    max_samples = None
    if max_seconds is not None:
        max_samples = int(max_seconds * TARGET_SR)
        mixture = mixture[:max_samples]

    refs = []
    ests = []
    for source_name in SOURCES:
        ref = museval_single_track.load_wav_mono(track_dir / f"{source_name}.wav")
        est = museval_single_track.load_wav_mono(separated_dir / f"{source_name}.wav")

        if max_samples is not None:
            ref = ref[:max_samples]
            est = est[:max_samples]

        refs.append(ref)
        ests.append(est)

    min_len = min(mixture.shape[0],
                  min(r.shape[0] for r in refs),
                  min(e.shape[0] for e in ests))
    mixture = mixture[:min_len]
    refs_np = np.stack([r[:min_len] for r in refs], axis=0)
    ests_np = np.stack([e[:min_len] for e in ests], axis=0)

    mixture_np = mixture[None, :]  # (1, L)
    refs_np = refs_np[:, None, :]  # (S, 1, L)
    ests_np = ests_np[:, None, :]  # (S, 1, L)

    window = torch.hann_window(spectrogram_demo.DEFAULT_N_FFT)

    spectrogram_demo.plot_stack(
        mixture=mixture_np,
        targets=refs_np,
        predictions=ests_np,
        stem_names=SOURCES,
        sr=TARGET_SR,
        n_fft=spectrogram_demo.DEFAULT_N_FFT,
        hop=spectrogram_demo.DEFAULT_HOP_LENGTH,
        window=window,
        title=f"Track: {track_name}",
        out_path=output_path
    )


def generate_markdown_report(ckpt_path: Path, output_dir: Path,
                             all_metrics: List[Dict], track_names: List[str],
                             layers: int) -> None:
    report_path = output_dir / "report.md"

    if _have_museval and all_metrics:
        valid_metrics = [m for m in all_metrics if "overall" in m]
        if valid_metrics:
            avg_metrics = {
                "sdr": np.mean([m["overall"]["sdr"] for m in valid_metrics]),
                "sir": np.mean([m["overall"]["sir"] for m in valid_metrics]),
                "sar": np.mean([m["overall"]["sar"] for m in valid_metrics]),
                "isr": np.mean([m["overall"]["isr"] for m in valid_metrics]),
            }

            per_source_avg = {}
            for source in SOURCES:
                per_source_avg[source] = {
                    "sdr": np.mean([m["per_source"][source]["sdr"] for m in valid_metrics]),
                    "sir": np.mean([m["per_source"][source]["sir"] for m in valid_metrics]),
                    "sar": np.mean([m["per_source"][source]["sar"] for m in valid_metrics]),
                    "isr": np.mean([m["per_source"][source]["isr"] for m in valid_metrics]),
                }
        else:
            avg_metrics = None
            per_source_avg = None
    else:
        avg_metrics = None
        per_source_avg = None

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Audio Separation Report\n\n")
        f.write(f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Model Information\n\n")
        f.write(f"- **Checkpoint:** `{ckpt_path.name}`\n")
        f.write(f"- **Layers:** {layers}\n")
        f.write(f"- **Number of test tracks:** {len(track_names)}\n\n")

        if avg_metrics:
            f.write("## Overall Metrics\n\n")
            f.write("Average metric values across all tracks:\n\n")
            f.write("| Metric | Value |\n")
            f.write("|---------|--------|\n")
            f.write(f"| SDR | {avg_metrics['sdr']:.2f} dB |\n")
            f.write(f"| SIR | {avg_metrics['sir']:.2f} dB |\n")
            f.write(f"| SAR | {avg_metrics['sar']:.2f} dB |\n")
            f.write(f"| ISR | {avg_metrics['isr']:.2f} dB |\n\n")

            f.write("### Per-Source Metrics (Averages)\n\n")
            f.write("| Source | SDR | SIR | SAR | ISR |\n")
            f.write("|--------|-----|-----|-----|-----|\n")
            for source in SOURCES:
                m = per_source_avg[source]
                f.write(f"| {source} | {m['sdr']:.2f} dB | {m['sir']:.2f} dB | "
                       f"{m['sar']:.2f} dB | {m['isr']:.2f} dB |\n")
            f.write("\n")

        f.write("## Results for Individual Tracks\n\n")

        for i, (track_name, metrics) in enumerate(zip(track_names, all_metrics)):
            f.write(f"### {i+1}. {track_name}\n\n")

            # Spectrogram
            safe_name = sanitize_filename(track_name)
            spec_rel_path = f"spectrograms/{safe_name}.png"
            f.write(f"![Spectrogram]({spec_rel_path})\n\n")

            if "per_source" in metrics:
                f.write("**Metrics:**\n\n")
                f.write("| Source | SDR | SIR | SAR | ISR |\n")
                f.write("|--------|-----|-----|-----|-----|\n")
                for source in SOURCES:
                    m = metrics["per_source"][source]
                    f.write(f"| {source} | {m['sdr']:.2f} dB | {m['sir']:.2f} dB | "
                           f"{m['sar']:.2f} dB | {m['isr']:.2f} dB |\n")
                f.write("\n")
                f.write(f"**Average for track:** SDR = {metrics['overall']['sdr']:.2f} dB\n\n")
            else:
                f.write("*Metrics unavailable (museval not installed)*\n\n")

    print(f"\nReport saved to: {report_path}")


def sanitize_filename(name: str) -> str:
    """Return a sanitized filename for track names: replace slashes and spaces, remove unsafe chars."""
    s = name.replace("/", "_")
    s = s.replace("\\", "_")
    s = s.replace(" ", "_")
    # remove any character that is not alphanumeric, dash, underscore or dot
    s = re.sub(r"[^\w\-\._]", "", s)
    return s


def main():
    parser = argparse.ArgumentParser(
        description="Generate a markdown report evaluating an audio source separation model"
    )
    parser.add_argument("--ckpt", type=str, required=True,
                       help="Path to model checkpoint (.pt)")
    parser.add_argument("--output", type=str, default="./reports/evaluation",
                       help="Output directory for the report")
    parser.add_argument("--layers", type=int, default=0,
                       help="Number of U-Net layers (0 = auto from checkpoint)")
    parser.add_argument("--num_tracks", type=int, default=5,
                       help="Number of randomly selected tracks for evaluation")
    parser.add_argument("--data_root", type=str, default="./musdb18-wav",
                       help="Path to MUSDB18-wav dataset directory")
    parser.add_argument("--seed", type=int, default=None,
                       help="Random seed")
    parser.add_argument("--chunk_seconds", type=float, default=8.0,
                       help="Chunk length for separation (seconds)")

    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"Error: Checkpoint does not exist: {ckpt_path}")
        sys.exit(1)

    musdb_root = Path(args.data_root)
    if not musdb_root.exists():
        print(f"Error: MUSDB18-wav directory does not exist: {musdb_root}")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("AUDIO SOURCE SEPARATION MODEL EVALUATION REPORT")
    print("=" * 70)
    print(f"\nCheckpoint: {ckpt_path}")
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    print(f"Number of tracks: {args.num_tracks}")

    print("\nLoading model...")
    model = load_model_from_ckpt(ckpt_path, device, args.layers)

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    layers = args.layers if args.layers > 0 else ckpt.get("layers", 6)

    print("\nFetching test track list...")
    all_tracks = get_test_tracks(musdb_root)
    print(f"Found {len(all_tracks)} test tracks")

    random.seed(args.seed)
    num_tracks = min(args.num_tracks, len(all_tracks))
    selected_tracks = random.sample(all_tracks, num_tracks)

    print(f"\nSelected tracks ({num_tracks}):")
    for i, track in enumerate(selected_tracks, 1):
        print(f"  {i}. {track}")

    print("\n" + "=" * 70)
    print("PROCESSING TRACKS")
    print("=" * 70)

    all_metrics = []

    for i, track_name in enumerate(selected_tracks, 1):
        print(f"\n[{i}/{num_tracks}] Processing: {track_name}")

        try:
            separated_dir = separate_track(
                model=model,
                musdb_root=musdb_root,
                track_name=track_name,
                output_dir=output_dir,
                device=device,
                chunk_seconds=args.chunk_seconds,
            )

            print(f"  Computing metrics...")
            metrics = compute_metrics(musdb_root, track_name, separated_dir.parent)
            all_metrics.append(metrics)

            if "overall" in metrics:
                print(f"  SDR: {metrics['overall']['sdr']:.2f} dB")

            # Generate spectrogram
            print(f"  Generating spectrogram...")
            safe_name = sanitize_filename(track_name)
            spec_output = output_dir / "spectrograms" / f"{safe_name}.png"
            spec_output.parent.mkdir(parents=True, exist_ok=True)
            create_spectrogram_visualization(
                musdb_root=musdb_root,
                track_name=track_name,
                separated_dir=separated_dir,
                output_path=spec_output,
                max_seconds=args.chunk_seconds
            )

        except Exception as e:
            print(f"  Error processing {track_name}: {e}")
            all_metrics.append({"error": str(e)})

    print("\n" + "=" * 70)
    print("GENERATING REPORT")
    print("=" * 70)

    generate_markdown_report(
        ckpt_path=ckpt_path,
        output_dir=output_dir,
        all_metrics=all_metrics,
        track_names=selected_tracks,
        layers=layers,
    )

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
