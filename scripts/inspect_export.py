"""Print the exported TinyMlp graph in a readable form."""

import torch

from tiny_accelerator.graph_capture import TinyMlp, export_tiny_mlp


def main() -> None:
    torch.manual_seed(0)
    model = TinyMlp().eval()
    example_inputs = (torch.randn(2, 128),)
    exported_program = export_tiny_mlp(model, example_inputs)

    print(exported_program.graph_module.print_readable(print_output=False))


if __name__ == "__main__":
    main()
