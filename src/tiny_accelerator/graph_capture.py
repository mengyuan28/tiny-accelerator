"""Milestone 1: define and export a tiny PyTorch model."""

import torch
from torch import nn


class TinyMlp(nn.Module):
    """A small MLP used to introduce graph capture."""

    def __init__(self) -> None:
        super().__init__()
        self.linear_in = nn.Linear(128, 256)
        self.activation = nn.GELU()
        self.linear_out = nn.Linear(256, 128)
        self.normalization = nn.LayerNorm(128)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.normalization(
            self.linear_out(self.activation(self.linear_in(inputs)))
        )


def export_tiny_mlp(
    model: TinyMlp, example_inputs: tuple[torch.Tensor, ...]
) -> torch.export.ExportedProgram:
    """Capture ``model`` for inputs shaped like ``example_inputs``."""
    return torch.export.export(model, example_inputs)
