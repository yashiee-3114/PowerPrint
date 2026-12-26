import numpy as np
import torch
from torch.utils.data import Dataset


class Seq2PointNilmDataset(Dataset):
    """Memory-light sliding-window dataset for sequence-to-point NILM."""

    def __init__(self, aggregate: np.ndarray, target: np.ndarray, window_size: int = 31) -> None:
        if window_size % 2 == 0 or window_size < 3:
            raise ValueError("window_size must be an odd integer >= 3")
        if len(aggregate) != len(target):
            raise ValueError("aggregate and target must have equal length")

        self.window_size = window_size
        self.half = window_size // 2
        self.agg = np.asarray(aggregate, dtype=np.float32)
        self.target = np.asarray(target, dtype=np.float32)
        self.valid_len = max(0, len(self.agg) - self.window_size + 1)

    def __len__(self) -> int:
        return self.valid_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = idx + self.window_size
        window = self.agg[idx:end]
        # Normalize each window locally by its own mean/std to stay scale-invariant
        mean = float(window.mean())
        std = float(window.std())
        norm_window = (window - mean) / (std + 1e-6)

        x = torch.from_numpy(norm_window).unsqueeze(0)  # (1, L)
        y = torch.tensor(self.target[idx + self.half], dtype=torch.float32)
        return x, y