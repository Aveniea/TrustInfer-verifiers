# Changelog

## Unreleased

- Expose array and callback interfaces for all six checks. Callers supply
  layer and branch identities, input views, policy fields and transfer operations.
  The [integration guide](docs/integration.md) lists the entry points.
- Add a CMake interface target and a device round-trip test for A5.
- Combine the A4 host callbacks and CUDA kernels in `src/inference/a4/check.inc`.
  A4 now requires a V2 tolerance policy and both branch bindings at setup.
  Add a joint CPU and GPU test for warnings and continued execution.
- Stop the current load on the first A1, A2 or A3 violation. Integrators
  must handle `trustinfer::load_rejected` at the loader boundary.
- Emit a consistent warning for each A4, A5 or A6 discrepancy and continue
  inference. Remove the CPU A4 and A5 diagnostic limits and report A4
  device warnings alongside the existing GPU counters.
- Add log and control-flow checks, including an optional CUDA device test.

- Package the load-time checks for FFN weights, neuron mappings and placement
  policy under the same IDs used in the paper.
- Separate the runtime checks for sparse FFN results, CPU-to-GPU transfers
  and predictor scores from the experiment drivers.
- Document how A5 checks the full payload of each sampled copy and how A6
  checks independently sampled CPU and GPU calls with two random projections.
- Provide an isolated placement adapter, host-side test fixtures, optional
  A4 CUDA compilation and a checker map.
