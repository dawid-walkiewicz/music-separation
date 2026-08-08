# Music Separation

A simple music source separation project using U-Net. This project was created as part of a course and is used to train, test, and demonstrate a model that splits a song into four stems: `vocals`, `drums`, `bass`, and `other`.

## Project Scope

- training a 2D U-Net model on MUSDB18-WAV,
- separating audio file into stems,
- evaluating models with SDR and SI-SDR metrics,
- generating plots, spectrograms, and simple demonstration reports,
- saving checkpoints, CSV logs, and TensorBoard logs.

## Structure

- `models/unet2d/` - main 2D U-Net model, inference, and helper functions,
- `models/unet1d/` - earlier 1D U-Net model,
- `training/` - MUSDB18 dataset handling, training, evaluation, losses, and logging,
- `demonstration/` - scripts for reports, spectrograms, and single-track evaluation,
- `evaluate_models.py` - checkpoint evaluation on MUSDB18,
- `plot_sdr_si_sdr.py` - result visualization,
- `runs/` - example training outputs, checkpoints, and logs.

## Requirements

The project requires Python and libraries used for audio processing and PyTorch, including:

- `torch`, `torchaudio`,
- `numpy`,
- `soundfile` or `torchaudio` for reading and writing audio,
- `resampy` for resampling,
- `musdb`, `stempeg` for working with MUSDB18,
- `torchmetrics`, `mir_eval`, `museval` for evaluation,
- `matplotlib`, `tensorboard` for visualization and logs.

The repository also includes `training/env-cuda.yml` for a CUDA environment setup.

## Data

By default, the scripts expect the MUSDB18-WAV dataset in:

```bash
./musdb18-wav
```

The expected structure is the standard MUSDB18 split, for example `train` and `test` directories with `mixture.wav`, `vocals.wav`, `drums.wav`, `bass.wav`, and `other.wav` files.

## Training

Basic training command:

```bash
python -m training.train --data_root ./musdb18-wav --workdir ./runs/unet2d
```

Example with commonly used parameters:

```bash
python -m training.train --data_root ./musdb18-wav --epochs 400 --batch_size 4 --layers 6 --eval_every 5 --loss l1
```

Checkpoints, CSV logs, and TensorBoard logs are saved in `runs/unet2d/<training_date>/`.

## Audio Separation

Separate a single file or a directory with the 2D U-Net model:

```bash
python -m models.unet2d.separate --ckpt runs/unet2d/<run>/final_epoch_XXXX.pt --input path/to/audio.wav --out usage/separated
```

The output contains separate WAV files for each source:

- `vocals.wav`,
- `drums.wav`,
- `bass.wav`,
- `other.wav`.

## Evaluation

Evaluate a checkpoint on MUSDB18:

```bash
python evaluate_models.py --ckpt runs/unet2d/<run>/final_epoch_XXXX.pt --data_root ./musdb18-wav --out results.json
```

The script prints SI-SDR and SDR results for each source and can save them to a JSON file.

## Demonstrations

Generate spectrograms comparing reference sources and predictions:

```bash
python -m demonstration.spectrogram_demo --ckpt runs/unet2d/<run>/final_epoch_XXXX.pt --data_root ./musdb18-wav
```

Generate a model report:

```bash
python -m demonstration.generate_report --ckpt runs/unet2d/<run>/final_epoch_XXXX.pt --data_root ./musdb18-wav
```

## Notes

- This is an educational project created as part of a course.
- The main model used for training is `Unet2DWrapper`.
- Inference runs in chunks with overlap-add to reduce memory usage and limit boundary artifacts.
- Scripts automatically use CUDA when available.
