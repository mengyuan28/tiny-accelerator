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
    model: TinyMlp,
    example_inputs: tuple[torch.Tensor, ...],
    *,
    dynamic_batch: bool = False,
) -> torch.export.ExportedProgram:
    """Capture ``model``, optionally allowing batch sizes from 1 through 64."""
    dynamic_shapes = None
    if dynamic_batch:
        batch = torch.export.Dim("batch", min=1, max=64)
        dynamic_shapes = ({0: batch},)

    return torch.export.export(
        model,
        example_inputs,
        dynamic_shapes=dynamic_shapes,
    )
