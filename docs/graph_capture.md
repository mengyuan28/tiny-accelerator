# Milestone 1: graph capture with `torch.export`

This milestone captures a four-operation MLP without changing its graph:

```text
Linear(128, 256) -> GELU -> Linear(256, 128) -> LayerNorm(128)
```

Run the inspection script after installing the project:

```bash
python scripts/inspect_export.py
```

## What `torch.export` produces

`torch.export.export` traces the tensor computation for the supplied example
inputs and returns an `ExportedProgram`. Its main pieces are an FX
`GraphModule` containing a normalized graph, a graph signature that relates
graph inputs and outputs to parameters, buffers, and user inputs, the model
state, and input shape/range constraints. Unlike ordinary eager execution, the
result is a self-contained representation intended for analysis and later
lowering. This milestone does not apply decompositions or transformations.

Calling `exported_program.module()` produces a runnable module whose parameters
are restored as module state. The test uses that public interface rather than
calling the `ExportedProgram` directly.

## Expected nodes

Exact generated names can vary between PyTorch releases, but the graph should
contain:

- `placeholder` nodes for the two linear layers' weights and biases, the layer
  norm weight and bias, and the user input. Parameters are lifted to graph
  inputs in the exported functional graph; the graph signature records which
  placeholders represent which parameters.
- `call_function` nodes targeting normalized ATen operators: two linear calls,
  one GELU call, and one layer-norm call. A PyTorch release may expose a more
  decomposed equivalent form, but the dataflow remains the same.
- one `output` node returning the final tensor.

There should be no Python-level `call_module` nodes for `nn.Linear`, `nn.GELU`,
or `nn.LayerNorm`: export records their tensor operations rather than retaining
those module calls.

## What an FX node contains

Each node has an operation kind (`op`), a graph-unique `name`, a `target`,
positional `args`, keyword `kwargs`, downstream `users`, and a `meta` mapping.
For a `call_function`, the target identifies the ATen operation and its overload;
for a placeholder, it identifies a graph input. Arguments point to earlier
nodes or hold constants, so together they encode dataflow.

Export populates metadata used by compiler passes. Common entries include a
fake/example tensor value (shape, dtype, device, and stride information), source
locations or stack traces, and the originating module/function stack. Metadata
keys are not a stable public schema and can differ by PyTorch version. The
readable printout emphasizes operator signatures and tensor annotations; for
programmatic inspection, iterate over `exported_program.graph.nodes` and inspect
the node fields directly.
