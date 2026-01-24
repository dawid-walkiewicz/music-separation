import hashlib
from typing import List, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class MusdbTrackDataset(Dataset):
    """
    Dataset returning segments from MUSDB18, one or more segments per track per epoch.

    In each epoch, every track is visited exactly `chunks_per_track` times with
    deterministic but epoch-dependent segment offsets. This ensures full coverage
    of the training set while providing variety across epochs.

    - sources: e.g. ["vocals", "drums", "bass", "other"]
    - mono: averages stereo channels to mono
    - segment_samples: length of each segment in samples (should match model window)
    - chunks_per_track: number of different segments to extract from each track per epoch

    Requires packages: musdb, stempeg
    """

    def __init__(
            self,
            root: str = "./musdb18-wav",
            subset: str = "train",
            sources: List[str] = ("vocals", "drums", "bass", "other"),
            sample_rate: int = 44100,
            segment_samples: int = 523264,  # default: Unet2DWrapper window
            mono: bool = True,
            seed: int = 42,
            max_tracks: Optional[int] = None,
            chunks_per_track: int = 1,
    ) -> None:
        super().__init__()
        try:
            import musdb  # noqa: F401
        except Exception as e:
            raise RuntimeError(
                "The 'musdb' package is not installed. Add to requirements: musdb, stempeg"
            ) from e

        # Load MUSDB
        import musdb
        self.db = musdb.DB(
            root=root,
            subsets=[subset],
            is_wav=True
        )
        self.tracks = sorted(list(iter(self.db)), key=lambda t: t.name)
        if len(self.tracks) == 0:
            raise RuntimeError(
                f"No tracks found in {root} for subset={subset}. "
            )

        # Optionally limit number of tracks (useful for fast eval)
        if max_tracks is not None and max_tracks < len(self.tracks):
            self.tracks = self.tracks[:max_tracks]

        self.sources = list(sources)
        self.sample_rate = sample_rate
        self.segment_samples = segment_samples
        self.mono = mono
        self.seed = seed
        self.epoch = 0
        self.chunks_per_track = chunks_per_track

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch for deterministic segment selection."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.tracks) * self.chunks_per_track

    def _get_start_sample(self, track_name: str, track_length_samples: int, chunk_idx: int) -> int:
        """Compute deterministic start sample based on track name, epoch, chunk index, and seed."""
        if track_length_samples <= self.segment_samples:
            return 0

        max_start = track_length_samples - self.segment_samples

        # Create deterministic hash from (track_name, epoch, chunk_idx, seed)
        hash_input = f"{track_name}_{self.epoch}_{chunk_idx}_{self.seed}".encode('utf-8')
        hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)

        return hash_value % (max_start + 1)

    def _ensure_channels_first(self, x: np.ndarray) -> np.ndarray:
        """Return array in (C, L) layout. Accepts (L, C) or (C, L) or (L,).
        Forces dtype float32.
        """
        if x.ndim == 1:
            # (L,) -> (1, L)
            x = x.astype(np.float32, copy=False)
            return x[None, :]
        # We expect one of two shapes: (samples, channels) or (channels, samples)
        # If the first dimension is very small (<= 4), it's likely (C, L)
        if x.shape[0] <= 4 and x.shape[1] > x.shape[0]:
            x = x.astype(np.float32, copy=False)
            return x
        # Otherwise assume (L, C) and transpose
        x = x.astype(np.float32, copy=False)
        return np.transpose(x, (1, 0))  # (C, L)

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        # x: (C, L)
        if self.mono:
            x = x.mean(axis=0, keepdims=True)  # (1, L)
        return torch.from_numpy(x.copy())  # float32

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Map idx to (track_index, chunk_index)
        track_idx = idx // self.chunks_per_track
        chunk_idx = idx % self.chunks_per_track
        track = self.tracks[track_idx]

        track_length_samples = int(track.duration * self.sample_rate)
        start_sample = self._get_start_sample(track.name, track_length_samples, chunk_idx)

        # Set chunk for musdb
        track.chunk_start = start_sample / self.sample_rate
        track.chunk_duration = self.segment_samples / self.sample_rate

        target_dict: Dict[str, torch.Tensor] = {}
        for src in self.sources:
            audio = track.sources[src].audio
            audio = self._ensure_channels_first(audio)

            L_here = audio.shape[1]
            if L_here < self.segment_samples:
                pad = self.segment_samples - L_here
                audio = np.pad(audio, ((0, 0), (0, pad)))

            if audio.shape[1] > self.segment_samples:
                audio = audio[:, :self.segment_samples]

            target_dict[src] = self._to_tensor(audio)  # (C, L)

        # Build mixture as sum of all requested stems
        stacked = torch.stack(list(target_dict.values()), dim=0)  # (S, C, L)
        mixture = stacked.sum(dim=0)  # (C, L)

        return {
            "mixture": mixture,
            "targets": target_dict,
        }
