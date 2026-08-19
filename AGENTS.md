# Repository Guidelines

## Project Structure & Module Organization

This educational ML systems project traces PyTorch models through graph capture, compiler transformations, Triton kernels, runtime execution, and GPU behavior. The repository is currently a clean scaffold. Prefer this layout as code is added:

- `src/` for production code, grouped by feature or hardware block.
- `tests/` for automated tests that mirror the structure under `src/`.
- `examples/` for runnable demonstrations.
- `docs/` for architecture notes and inspection instructions.
- `scripts/` for repeatable development and verification tasks.

Do not commit generated outputs, caches, waveform dumps, or local tool state.

## Build, Test, and Development Commands

No build system exists yet. When adding one, expose a small command surface through a `Makefile` or equivalent:

- `make build` — compile the project.
- `make test` — run all tests.
- `make lint` — run static analysis and formatting checks.

Document exact prerequisites and commands in `README.md`.

## Development Scope & Workflow

Do not implement future milestones unless explicitly requested. Prefer the smallest implementation that exposes the current concept; avoid speculative abstractions and premature optimization.

For every major implementation:

1. Explain the concept and its place in the model-to-hardware path.
2. Implement a small, understandable version.
3. Add a focused test.
4. Show how to inspect it, for example by printing a graph, dumping generated code or Triton IR, or running a profiler.

## Coding Style & Naming Conventions

Use the language's standard formatter and linter. Use spaces unless tooling requires tabs. Prefer `snake_case` for files and functions, `PascalCase` for types, and `UPPER_SNAKE_CASE` for constants. Favor direct, focused code.

## Testing Guidelines

Every behavior change should include a deterministic test. Mirror `src/` beneath `tests/`; for example, test `src/graph_capture.py` in `tests/test_graph_capture.py`. Use behavior-oriented test names and add regression tests for fixes.

## Commit & Pull Request Guidelines

There is no existing commit history. Use concise, imperative subjects, optionally following Conventional Commits, such as `feat: capture FX graph`. Keep each commit to one logical change.

Pull requests should explain the concept and implementation, list test and inspection commands with results, and link issues. Include graphs, generated code, profiler output, or waveforms when useful.
