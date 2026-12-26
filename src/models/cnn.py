import torch
from torch import nn


class Seq2PointCNN(nn.Module):
    """Compact 1D CNN for single-appliance power disaggregation."""

    def __init__(self, window_size: int = 31) -> None:
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv_stack(x)
        return self.head(features).squeeze(-1)