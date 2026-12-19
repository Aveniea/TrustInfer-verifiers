# A4 · Sparse FFN result verification

**Inference** · **R** (intermediate results) · [Checker map](../../../README.md#checker-map) · [Integration guide](../../../docs/integration.md)

A4 checks sampled FFN up-projection results on both the CPU and GPU. Each
branch recomputes its own dot products from the current input and trusted
weights. For finite values, it warns when

```text
abs(observed - reference) > atol + rtol * abs(reference)
```

Equality at the tolerance boundary passes. The CPU and GPU can have distinct
tolerance pairs. A NaN difference does not trigger the CPU comparison.
The GPU kernel explicitly checks for non-finite values.

## Attach both branches

[check.inc](check.inc) provides the host callbacks, CUDA kernels and launch helper.
Add `src` to the include path and include `"inference/a4/check.inc"` once in
a C++17 translation unit for the host and once in a CUDA translation unit for
the GPU. To use a single CUDA translation unit for both, define
`TRUSTINFER_A4_HOST` before including the file. The
[joint test](../../../tests/inference/a4/test_dual_check.cu) shows the complete
call sequence.

1. Call `trustinfer_a4_load_policy(path, expected_sha256)` with the trusted
   SHA-256 digest of the policy file. Its format is
   `TRUSTINFER_A4_TOLERANCE_V2 cpu_atol cpu_rtol gpu_atol gpu_rtol`.
   Each pair must be finite and nonnegative with at least one positive
   tolerance. A failed load invalidates the previous policy.
2. Set `a4_verify_seed` and `a4_verify_rate` before starting a request. Keep
   the seed and sampling fraction in effect for the entire request. The
   fraction must be in (0, 1].
3. Call `trustinfer_a4_begin_case(bind_cpu, bind_gpu)`. The CPU binding saves
   the task and result callbacks. The GPU binding copies the supplied
   `a4_gpu_config` and calls `trustinfer_a4_reset_gpu_stats(stats, stream)`
   before scheduling any checks. Each binding returns true only when ready.
   If setup fails, remove partial bindings and stop setup.
4. Dispatch both branches for the same request. Pass an `a4_layer` with a
   nonnegative layer index and a stable, nonempty identifier for each
   up-projection. Use the same identifier and step on both branches. The
   sampler combines the seed, identifier bytes, step, input row and global
   neuron index. Keep the identifier valid for the duration of the task.
5. Finish all workers and pending GPU operations before reading the counters
   or starting another request. The host setup and counters are shared across
   workers and support one active request at a time.

## CPU callbacks

Call `a4_begin_sparse_compute(layer, step)` on each worker before processing
a sparse task. It starts a new input cache epoch. Check its return value
before forwarding any results. For each completed up-projection, call
`trustinfer_a4_post_compute(neuron, row, n, weights, input, result)` before
activation. Pass the global neuron index, input row index, two contiguous
arrays of `n` binary16 bit patterns in `uint16_t` storage and a pointer to
the observed `float`. Keep the input row unchanged within a task. The checker
expands the operands to FP32 and accumulates products in double precision.

## GPU kernels

Call `trustinfer_a4_check_sparse_results` after producing the GPU results.
Supply the layer, step, finite activation threshold, saved configuration,
workspace and CUDA stream. The input arrays use contiguous row-major storage.

| Device buffer | Type | Shape or capacity |
| --- | --- | --- |
| Trusted weights | `half` | `gpu_neurons * input_dim` |
| Current input | `float` | `input_rows * input_dim` |
| Observed results and predictor scores | `float` | `input_rows * full_neurons` each |
| Local-to-global neuron indices | `int32_t` | `gpu_neurons`, or null for identity |
| Selected slots | `int64_t` | `input_rows * gpu_neurons` |
| Selection count | `unsigned long long` | One entry |
| Request statistics | `unsigned long long` | Six entries |

The helper clears the selection count before each launch. It then samples
active neurons and recomputes the selected dot products using FP32 warp
reductions on the same stream. Check the return value and stream completion
status. Request statistics accumulate across launches. Entries 0 to 2 count
eligible results, sampled results and warnings. Entries 3 and 4 store the
maximum absolute and scaled errors as FP32 bit patterns. Entry 5 counts
comparisons with non-finite operands.

## Inference warning

The CPU and GPU report the absolute error and the tolerance. Neither branch
changes the computed result or stops inference. The GPU example is from
the optional device test. Check `stats[2]` after synchronization for the
GPU alarm count, since the CUDA output buffer can fill up.

```text
[TrustInfer][WARN][A4] CONTINUE_INFERENCE | FFN result mismatch | branch=cpu layer=7 step=7 row=0 neuron=3 abs_error=0.312500119 tolerance=0.3125
[TrustInfer][WARN][A4] CONTINUE_INFERENCE | FFN result mismatch | branch=gpu row=0 neuron=0 abs_error=1 tolerance=0.25
```

[Alert handling](../../../docs/integration.md#alert-handling) · [Alert tests](../../../tests/check_alerts.cmake)
