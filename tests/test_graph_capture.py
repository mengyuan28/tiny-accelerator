import torch

from tiny_accelerator.graph_capture import TinyMlp, export_tiny_mlp


def test_exported_tiny_mlp_matches_eager_model() -> None:
    torch.manual_seed(0)
    model = TinyMlp().eval()
    inputs = torch.randn(4, 128)

    with torch.no_grad():
        eager_result = model(inputs)

    exported_program = export_tiny_mlp(model, (inputs,))
    with torch.no_grad():
        exported_result = exported_program.module()(inputs)

    torch.testing.assert_close(exported_result, eager_result)


def test_exported_tiny_mlp_accepts_dynamic_batch_size() -> None:
    torch.manual_seed(0)
    model = TinyMlp().eval()
    capture_inputs = (torch.randn(2, 128),)
    runtime_inputs = torch.randn(4, 128)

    exported_program = export_tiny_mlp(
        model,
        capture_inputs,
        dynamic_batch=True,
    )

    with torch.no_grad():
        eager_result = model(runtime_inputs)
        exported_result = exported_program.module()(runtime_inputs)

    torch.testing.assert_close(exported_result, eager_result)
