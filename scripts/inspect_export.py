"""Print the exported TinyMlp graph in a readable form."""

import torch

from tiny_accelerator.graph_capture import TinyMlp, export_tiny_mlp


def main() -> None:
    torch.manual_seed(0)
    model = TinyMlp().eval()
    example_inputs = (torch.randn(2, 128),)
    exported_program = export_tiny_mlp(
        model,
        example_inputs,
        dynamic_batch=True,
    )

    print("\n=== Range Constraints ===")
    print(exported_program.range_constraints)

    print("\n=== Run with batch=2 ===")
    result = exported_program.module()(torch.randn(2, 128))
    print(result.shape)

    print("\n=== Run with batch=4 ===")
    result = exported_program.module()(torch.randn(4, 128))
    print(result.shape)

    print("=== Readable generated code ===")
    print(exported_program.graph_module.print_readable(print_output=False))

    print("\n=== FX graph ===")
    print(exported_program.graph)

    print("\n=== FX node details ===")
    for node in exported_program.graph.nodes:
        print("name:", node.name)
        print("op:", node.op)
        print("target:", node.target)
        print("args:", node.args)
        print("users:", list(node.users))
        print()

    print("\n=== Graph signature ===")
    print(exported_program.graph_signature)

    print("\n=== Tensor Metadata ===")
    for node in exported_program.graph.nodes:
        value = node.meta.get("val")
        print(
            node.name,
            node.op,
            node.target,
            getattr(value, "shape", None),
            getattr(value, "dtype", None),
        )

    print("\n=== Node table ===")
    exported_program.graph_module.graph.print_tabular()


if __name__ == "__main__":
    main()
