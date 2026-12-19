# A1 · FFN weight verification

**Model loading** · **W** (parameter matrices) · [Checker map](../../../README.md#checker-map) · [Integration guide](../../../docs/integration.md)

Before partitioning the FFN up-projection weights, the loader compares their
FP16 bit patterns with a trusted model-specific reference. In sampled mode,
a partial Fisher–Yates shuffle selects entries without replacement in each
layer. In full mode, the loader compares every entry.

## Integration

Include [a1_entries.inc](a1_entries.inc) in one C++17 loader translation
unit on a POSIX system. Call the checker once for each layer in ascending
order, starting at zero. It keeps state for one model load per process.

```cpp
trustinfer_a1_check_weight(layer, bits, element_count, columns, rows, "ffn-up");
```

Pass a contiguous array of raw FP16 bit patterns as `const uint16_t *bits`.
The count is in elements and must equal `columns * rows`. Each dimension
must be positive and the count must fit in a 32-bit unsigned integer.
Keep the same storage order and byte order during enrollment and verification.

The final argument is an optional label without whitespace or control
characters. Omitting it selects `layer-<number>`. The layer number selects
the reference record, so separate layers may share a label. The label,
shape and byte count must match that record before any value is checked.
The caller must supply all configured layers before accepting the load.
A mismatch or invalid input stops verification with `trustinfer::load_rejected`.

## Configuration

| Environment variable | Meaning |
| --- | --- |
| `TRUSTINFER_A1_LAYERS` | Number of layers, from 1 to 1024 |
| `TRUSTINFER_A1_SAMPLE_K` | Entries checked per layer, capped at the layer size |
| `TRUSTINFER_A1_VERIFY_SEED` | Unsigned 32-bit verifier seed |
| `TRUSTINFER_A1_PROFILE_DIR` | Existing reference directory |
| `TRUSTINFER_A1_MODEL_SHA256` | Trusted model identity supplied by the caller as 64 lowercase hexadecimal digits |

With `TRUSTINFER_A1_FULL=0`, a sample size of zero checks no weight values.
See [a1_sample.h](a1_sample.h) for the sampling algorithm.

## Enrollment and verification

1. **Enroll** in a trusted process. Set `TRUSTINFER_A1_CALIBRATE=1` and
   `TRUSTINFER_A1_DETECT=0`. The directory must contain neither
   `index.txt` nor `weights.bin`. Enrollment writes both files. The index
   stores the model identity and layer count, followed by one record per
   layer with its label, column count, row count, byte offset and byte count.
   The binary file holds the matrices consecutively in layer order.
2. **Protect** the directory and both files from untrusted writers.
   Remove all write permission bits from `weights.bin` before verification.
3. **Verify** in a fresh process with `TRUSTINFER_A1_CALIBRATE=0` and
   `TRUSTINFER_A1_DETECT=1`. For exhaustive comparison set
   `TRUSTINFER_A1_FULL=1` and `TRUSTINFER_A1_SAMPLE_K=0` together.

The reference contains raw model weights. Keep it private. The loader
uses POSIX file operations and memory mapping. See the
[reference test](../../../tests/load/a1_reference.cpp) and the portable
[sampling test](../../../tests/load/a1_sampling.cpp).

## Load error

The loader stops at the first mismatched FP16 entry. The zero-based index
identifies the position in the flattened tensor. The message omits weight values.

```text
[TrustInfer][ERROR][A1] STOP_LOAD | Model weight mismatch | layer=0 tensor=ffn-up index=2
```

[Alert handling](../../../docs/integration.md#alert-handling) · [Alert tests](../../../tests/check_alerts.cmake)
