# A6 · Predictor score verification

**Inference** · **C** (control metadata) · [Checker map](../../../README.md#checker-map) · [Integration guide](../../../docs/integration.md)

The checker uses **two random sign projections** to verify predictor
scores. It samples eligible CPU and GPU calls independently at the same
rate. A call may be checked on just one branch, and a request may have
no sampled calls.

## Projection check

For each sampled call, compare the observed scores `y` with the prediction
implied by the trusted weight matrix `W` and current input `h`. For each row,
use two sign vectors `r₁` and `r₂` with entries in {−1, +1}.

```text
gap(r)   = abs(rᵀy - (rᵀW)h)
residual = max(gap(r₁), gap(r₂)) / (1 + sum(abs(y)))
```

The hook takes the largest residual across rows and logs an alert if it
exceeds the calibrated threshold. It caches both projections of the trusted
weights on the first check for each layer.

## Integration

Include [a6_projection.inc](a6_projection.inc) in one C11 translation unit.
Pass the branch (`TI_A6_CPU` or `TI_A6_GPU`) and zero-based layer ID
(0–255) for each predictor call. Both branches use the following contiguous,
row-major FP32 arrays.

| Argument | Shape | Contents |
| --- | --- | --- |
| `weights` | `outputs × inputs` | Trusted predictor weights for this layer |
| `hidden` | `rows × inputs` | Current predictor inputs |
| `observed` | `rows × outputs` | Scores reported by this call |

Provide host-readable arrays. For a sampled GPU call, synchronize the device
writes and stage the inputs and scores on the host before checking. Convert
other storage formats to FP32. Both branches must share one immutable trusted
weight array per layer. Keep its address and dimensions fixed until
`ti_a6_projection_release()`.

## Configuration

| Environment variable | Meaning |
| --- | --- |
| `TRUSTINFER_A6_PROJECTION_PILOT` | Set to `1` to enable sampling. |
| `TRUSTINFER_A6_PROJECTION_RATE_PCT` | Percentage of eligible calls per branch, from 0 to 100. |
| `TRUSTINFER_A6_PROJECTION_SAMPLE_SEED` | Nonzero sampling seed. CPU and GPU draws use separate domains. |
| `TRUSTINFER_A6_PROJECTION_SEED` | Nonzero projection seed. Set explicitly on systems without `/dev/urandom`, the default source. |
| `TRUSTINFER_A6_PROJECTION_THRESHOLD` | Positive threshold from clean calibration. Without it the hook logs residuals only. |

## Request handling

Start each request with `ti_a6_projection_set_case(id)` using a positive
identifier. Run the following for each eligible call on either branch.

```c
if (ti_a6_projection_select(branch, layer)) {
    // Supply synchronized host arrays for the selected call.
    ti_a6_projection_check(branch, layer, weights, hidden, observed, inputs, outputs, rows);
}
```

End the request with `ti_a6_projection_end_case(id)`. The checker writes
warnings to standard error and leaves the scores intact. The first warning
from either branch flags the request. Invalid configuration and invalid
inputs to the checker are fatal caller errors.

Serialize requests and access to shared state. Call `ti_a6_projection_release()`
between models or at shutdown, after the last request and before freeing the
weights. Set a threshold calibrated for the next model before use.
The [C fixture](../../../tests/inference/a6/test_projection.c) exercises
both branches, cache reuse and cleanup.

## Inference warning

The case ID links the warning to a request. The normalized residual exceeds
the calibrated threshold in this example. Inference continues.

```text
[TrustInfer][WARN][A6] CONTINUE_INFERENCE | Predictor score mismatch | branch=cpu layer=0 case=1 norm_residual=0.0909090909 threshold=0.01
```

[Alert handling](../../../docs/integration.md#alert-handling) · [Alert tests](../../../tests/check_alerts.cmake)
