# Tiny Accelerator

Tiny Accelerator is a small educational ML systems project. Its long-term goal is to make the full path from a PyTorch model to GPU execution understandable:

1. capture a model with `torch.export` and FX,
2. inspect and transform its graph,
3. lower operations to Triton kernels,
4. execute the result, and
5. study the resulting GPU behavior.

Milestone 1 implements a tiny MLP and captures its computation with
`torch.export`. No graph transformations are performed yet.

## Repository layout

```text
.
├── src/tiny_accelerator/  # Installable Python package
├── tests/                 # Small pytest tests
├── examples/              # Runnable demonstrations
├── docs/                  # Explanations and inspection notes
├── scripts/               # Repeatable development and inspection tasks
├── Makefile               # Build, test, and lint commands
└── pyproject.toml         # Packaging, dependencies, and test configuration
```

## Setup

Create a virtual environment and install the package with test dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Triton is kept optional because its supported platforms and GPU requirements differ from ordinary Python dependencies. On a supported Linux system, install it with:

```bash
python -m pip install -e '.[dev,triton]'
```

PyTorch provides both `torch.export` and FX; they require no separate packages.

## Verify the setup

Use the repository's small development command surface:

```bash
make build  # build source and wheel distributions
make test   # run the pytest suite
make lint   # check formatting and static lint rules
```

The underlying tools can also be run directly with `python -m build`,
`python -m pytest`, and `python -m ruff check .`. The Makefile defaults to
`python3`; override it when needed, for example with `make test PYTHON=python`.

Inspect the installed package and dependency versions:

```bash
python -c "import torch, tiny_accelerator; print(torch.__version__, tiny_accelerator.__version__)"
```

## Milestone 1: capture an MLP

Print the normalized exported graph for the milestone model:

```bash
python scripts/inspect_export.py
```

See [the graph capture notes](docs/graph_capture.md) for what `torch.export`
produces, the expected nodes, and the information stored on each node.

## Development approach

Each compiler milestone will be introduced separately: explain the concept, implement the smallest useful version, add a focused test, and provide a way to inspect its output. Future stages are intentionally not scaffolded in advance.
