# A5 · CPU-to-GPU transfer verification

**Inference** · **B** (transfer buffers) · [Checker map](../../../README.md#checker-map) · [Integration guide](../../../docs/integration.md)

A5 samples whole CPU-to-GPU copy calls. For a selected call it retains all
source rows in a private buffer, uploads that packed payload, reads back
the destination and compares every payload byte. Row padding is excluded.

## Integration

Include [transfer_hook.inc](transfer_hook.inc) once in a C++17 source file.
It includes [transfer_state.inc](transfer_state.inc) for sampling and counters.
Call `trustinfer::a5::check_copy` before the ordinary copy, with a view of
the source and three callbacks bound to the same destination and queue.

| Field | Meaning |
| --- | --- |
| `source`, `source_bytes` | Pointer to the first row and the readable extent from that pointer |
| `rows`, `row_bytes`, `row_stride` | Row count, payload bytes per row and byte distance between row starts |
| `label` | Diagnostic name supplied by the caller |
| `contiguous_elements`, `host_to_device` | Whether the row contents and transfer direction are eligible |

The destination must hold the packed rows. The callbacks return zero on
success and an integer backend error on failure. The synchronization
callback must finish pending buffer accesses before returning. Keep
the source stable until the call returns.

| Callback | Responsibility |
| --- | --- |
| `upload(const void *data, size_t bytes)` | Copy the retained payload to the device destination. |
| `readback(void *data, size_t bytes)` | Read that same device region into the supplied buffer. |
| `synchronize()` | Wait for the preceding copy to finish. |

## Handling the result

- `status::skipped` leaves the transfer to the caller. Run the normal copy once.
- `status::checked` means the transfer already completed. A mismatch sets
  `mismatch`, increments the warning count and emits a warning. Continue inference.
- `status::invalid_layout` indicates missing storage, a truncated buffer or an
  invalid stride. No copy was issued.
- `status::backend_error` carries the backend error in `error`. The upload may
  have completed. Handle the failure before using the destination.

[Host tests](../../../tests/inference/a5/test_transfer.cpp) cover sampling,
layout validation, byte comparisons and failure propagation. The
[device example](../../../tests/inference/a5/test_device_copy.cu) supplies
CUDA callbacks for a real round trip.

## Sampling

Set `TRUSTINFER_A5_RUNTIME=1` and `TRUSTINFER_A5_DETECT=1` before process
startup. `TRUSTINFER_A5_VERIFY_RATE` is a fraction between zero and one.
The selection is deterministic given `TRUSTINFER_A5_VERIFY_SEED` and the
eligible copy index, starting at one. For separate counters, pass a
`trustinfer_a5_infer_state` as the final argument.

## Inference warning

```text
[TrustInfer][WARN][A5] CONTINUE_INFERENCE | Transfer payload mismatch | direction=cpu_to_gpu call=3 tensor=sample bytes=4
```

[Alert handling](../../../docs/integration.md#alert-handling) · [Alert tests](../../../tests/check_alerts.cmake)
