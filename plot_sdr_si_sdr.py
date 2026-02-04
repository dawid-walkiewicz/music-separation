import json
from pathlib import Path
import matplotlib.pyplot as plt

MODEL_METRICS = {
    "06.01": "runs/unet2d/06.01.2026_14-31-57/results.json",
    "19.01": "runs/unet2d/19.01.2026/results.json",
    "25.01": "runs/unet2d/25.01.2026_19-07-30/results.json",
    "27.01": "runs/unet2d/27.01.2026_02-00-20/results.json",
    "30.01": "runs/unet2d/30.01.2026_00-27-13/results.json",
}


def load_metrics(json_path: Path) -> dict:
    with open(json_path, 'r') as f:
        data = json.load(f)

    if 'sdr' not in data or 'si_sdr' not in data:
        raise ValueError(f"JSON {json_path} must contain 'sdr' and 'si_sdr' keys")

    return {
        'sdr': float(data['sdr']),
        'si_sdr': float(data['si_sdr'])
    }


def plot_metrics(model_names: list, sdr_values: list, si_sdr_values: list, output_path: Path):
    plt.figure(figsize=(12, 6))

    x = range(len(model_names))

    plt.plot(x, sdr_values, marker='o', linewidth=2, markersize=8, label='SDR', color='#2E86AB')
    plt.plot(x, si_sdr_values, marker='s', linewidth=2, markersize=8, label='SI-SDR', color='#A23B72')

    plt.xlabel('Model', fontsize=12, fontweight='bold')
    plt.ylabel('dB', fontsize=12, fontweight='bold')
    plt.title('SDR and SI-SDR Comparison Across Models', fontsize=14, fontweight='bold')
    plt.xticks(x, model_names, rotation=45, ha='right')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    plt.close()


def main():
    model_names = []
    sdr_values = []
    si_sdr_values = []

    for model_name, json_path_str in MODEL_METRICS.items():
        json_path = Path(json_path_str)

        if not json_path.exists():
            print(f"Warning: {json_path} not found, skipping {model_name}")
            continue

        try:
            metrics = load_metrics(json_path)
            model_names.append(model_name)
            sdr_values.append(metrics['sdr'])
            si_sdr_values.append(metrics['si_sdr'])
            print(f"{model_name}: SDR={metrics['sdr']:.2f} dB, SI-SDR={metrics['si_sdr']:.2f} dB")
        except Exception as e:
            print(f"Error loading {model_name} from {json_path}: {e}")
            continue

    if not model_names:
        print("No valid metrics found. Update MODEL_METRICS dict with correct paths.")
        return

    output_path = Path(__file__).parent / "model_metrics.png"
    plot_metrics(model_names, sdr_values, si_sdr_values, output_path)


if __name__ == '__main__':
    main()
