import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from models.unet2d.model import Unet2DWrapper
from models.unet2d.separate import (
    TARGET_SR,
    load_model_from_ckpt,
    separate_chunked
)


def compute_sdr_metrics(
        estimates: np.ndarray,
        references: np.ndarray,
        eps: float = 1e-8
) -> Dict[str, float]:
    """
    Computes SDR, SI-SDR.

    Args:
        estimates: shape (n_sources, n_samples) or (n_samples,)
        references: shape (n_sources, n_samples) or (n_samples,)
        eps: Epsilon for numerical stability

    Returns:
        Dict with metrics: sdr, si_sdr
    """
    if estimates.ndim == 1:
        estimates = estimates[np.newaxis, :]
    if references.ndim == 1:
        references = references[np.newaxis, :]

    def si_sdr(est, ref):
        # Zero-mean
        est_zm = est - np.mean(est)
        ref_zm = ref - np.mean(ref)

        # Projection
        dot = np.sum(est_zm * ref_zm)
        ref_energy = np.sum(ref_zm ** 2) + eps
        projection = (dot / ref_energy) * ref_zm

        # Noise
        noise = est_zm - projection

        # SI-SDR
        si_sdr_val = 10 * np.log10(
            (np.sum(projection ** 2) + eps) / (np.sum(noise ** 2) + eps)
        )
        return si_sdr_val

    def sdr(est, ref):
        num = np.sum(ref ** 2)
        den = np.sum((est - ref) ** 2) + eps
        return 10 * np.log10(num / den)

    n_sources = estimates.shape[0]
    metrics = {
        'sdr': [],
        'si_sdr': []
    }

    for i in range(n_sources):
        est = estimates[i]
        ref = references[i]

        metrics['sdr'].append(sdr(est, ref))
        metrics['si_sdr'].append(si_sdr(est, ref))

    return {
        'sdr': float(np.mean(metrics['sdr'])),
        'si_sdr': float(np.mean(metrics['si_sdr'])),
    }


def evaluate_track(
        track_path: Path,
        model: Unet2DWrapper,
        device: torch.device,
        sources: List[str],
        chunk_seconds: float = 10.0,
        use_amp: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate one track form MUSDB18.

    Returns:
        Dict: {stem_name: {metric_name: value}}
    """
    try:
        import musdb
    except ImportError:
        raise RuntimeError("musdb package required. Install: pip install musdb stempeg")

    db = musdb.DB(root=str(track_path.parent.parent), is_wav=True)
    track_name = track_path.stem

    track = next((t for t in db if t.name == track_name), None)
    if track is None:
        raise RuntimeError(f"Track not found: {track_name}")

    mixture = track.audio.T.astype(np.float32)

    separated = separate_chunked(model, mixture, TARGET_SR, device, chunk_seconds, 1.0, use_amp)
    separated_dict = {name: separated[i] for i, name in enumerate(["vocals", "drums", "bass", "other"])}

    results = {}
    for stem_name in sources:
        if stem_name not in separated_dict:
            continue

        ref_mono = track.sources[stem_name].audio.T.astype(np.float32).mean(axis=0)
        est_mono = separated_dict[stem_name]

        min_len = min(len(est_mono), len(ref_mono))
        metrics = compute_sdr_metrics(est_mono[:min_len], ref_mono[:min_len])
        results[stem_name] = metrics

    return results


def evaluate(
        model_path: Path,
        data_root: Path,
        sources: List[str],
        device: torch.device,
        subset: str = "test",
        chunk_seconds: float = 11.5,
        use_amp: bool = True,
        layers: int = 0
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate on test set"""
    print(f"\n{'=' * 70}")
    print(f"Evaluating: {model_path.name}")
    print(f"{'=' * 70}")

    print("Loading model...")
    model = load_model_from_ckpt(model_path, device, layers)
    model.eval()

    test_dir = data_root / subset
    if not test_dir.exists():
        raise RuntimeError(f"Test directory not found: {test_dir}")

    track_paths = sorted(test_dir.iterdir())
    print(f"Found {len(track_paths)} tracks to evaluate")

    all_metrics = {source: {metric: [] for metric in ['sdr', 'si_sdr']}
                   for source in sources}

    for track_path in tqdm(track_paths, desc="Evaluating tracks"):
        try:
            track_results = evaluate_track(
                track_path, model, device, sources,
                chunk_seconds=chunk_seconds,
                use_amp=use_amp
            )

            for source, metrics in track_results.items():
                for metric, value in metrics.items():
                    all_metrics[source][metric].append(value)

        except Exception as e:
            print(f"\nError processing {track_path.stem}: {e}")
            continue

    aggregate_metrics = {}
    for source in sources:
        aggregate_metrics[source] = {}
        for metric in ['sdr', 'si_sdr']:
            values = all_metrics[source][metric]
            if values:
                aggregate_metrics[source][metric] = {'mean': float(np.mean(values))}

    return aggregate_metrics



def save_results_to_json(aggregate_metrics: Dict[str, Dict], output_path: Path):
    all_si_sdr = []
    all_sdr = []

    for source_metrics in aggregate_metrics.values():
        all_si_sdr.append(source_metrics['si_sdr']['mean'])
        all_sdr.append(source_metrics['sdr']['mean'])

    json_data = {
        'si_sdr': float(np.mean(all_si_sdr)),
        'sdr': float(np.mean(all_sdr))
    }

    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)

    print(f"JSON results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare music separation models on MUSDB18 test set"
    )
    parser.add_argument('--ckpt', type=str, required=True, help='Path to model checkpoint to evaluate')
    parser.add_argument('--data_root', type=str, default='./musdb18-wav', help='Path to MUSDB18-WAV dataset')
    parser.add_argument('--subset', type=str, default='test', choices=['test', 'train'],
                        help='Dataset subset to evaluate on')
    parser.add_argument('--sources', type=str, nargs='+', default=['vocals', 'drums', 'bass', 'other'],
                        help='Source names to evaluate')
    parser.add_argument('--out', type=str, default=None, help='Output JSON file path for results')
    parser.add_argument('--chunk_seconds', type=float, default=11.5, help='Chunk size for processing long tracks')
    parser.add_argument('--no_amp', action='store_true', help='Disable mixed precision')
    parser.add_argument('--layers', type=int, default=0, help='Override number of layers from checkpoint')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    data_root = Path(args.data_root)
    if not data_root.exists():
        print(f"Data root not found: {data_root}")
        sys.exit(1)

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    start_time = time.time()

    try:
        aggregate_metrics = evaluate(
            model_path=ckpt_path,
            data_root=data_root,
            sources=args.sources,
            device=device,
            subset=args.subset,
            chunk_seconds=args.chunk_seconds,
            use_amp=(not args.no_amp),
            layers=args.layers
        )

        print(f"\n{'=' * 70}")
        print(f"Results for: {ckpt_path.name}")
        print(f"{'=' * 70}")
        for source in args.sources:
            if source in aggregate_metrics:
                si_sdr = aggregate_metrics[source]['si_sdr']['mean']
                sdr = aggregate_metrics[source]['sdr']['mean']
                print(f"  {source:8s}: SI-SDR={si_sdr:6.2f} dB, SDR={sdr:6.2f} dB")

        if args.out:
            json_path = Path(args.out)
            if json_path.is_dir() or (not json_path.suffix and not json_path.is_file()):
                json_path = json_path / 'results.json'
            save_results_to_json(aggregate_metrics, json_path)

    except Exception as e:
        print(f"Error evaluating {ckpt_path.name}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - start_time


    print(f"\n{'=' * 70}")
    print(f"Evaluation complete! Time: {elapsed / 60:.1f} minutes")
    print(f"{'=' * 70}")

if __name__ == '__main__':
    main()
