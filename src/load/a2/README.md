# A2 · Neuron mapping verification

**Model loading** · **C** (control metadata) · [Checker map](../../../README.md#checker-map) · [Integration guide](../../../docs/integration.md)

The loader validates the structure of each layer’s ownership mask
(`ownership`) and ordered GPU neuron list (`gpu_ids`). It compares entries
in both tables with a trusted V5 reference. Swapping two assignments can
preserve the GPU neuron count and still fail the comparison.

## Integration

Include [a2_entries.inc](a2_entries.inc) in one C++17 loader translation
unit. Call the entry checker once per layer, in ascending
order from 0. During verification the checker returns zero on success and
throws `trustinfer::load_rejected` on failure. During enrollment it returns
a nonzero status on failure.

```cpp
const int status = a2_verify_entries(layer, flags, flag_count, ids, id_count,
                                     expected_neurons, layers, calibrating);
if (calibrating && status != 0) {
    throw std::runtime_error("Mapping enrollment failed");
}
```

Both input arrays are contiguous `const int32_t *` buffers. Counts are in
elements. The caller supplies the expected layer width independently.

- `flags` has exactly `expected_neurons` entries, one per neuron. A value
  of 1 assigns that neuron to the GPU. A value of 0 assigns it to the CPU.
- `ids` lists zero-based GPU neuron indices in strictly increasing order.
  Its length must equal the number of ones in `flags`. A single-device
  layer may instead supply `nullptr` and a count of zero. Use the same
  list-presence convention during enrollment and verification.

## Configuration

| Environment variable | Meaning |
| --- | --- |
| `TRUSTINFER_A2_BASELINE` | File holding the model-specific mapping reference |
| `TRUSTINFER_A2_MODEL_SHA256` | Trusted model identity, 64 lowercase hex digits |
| `TRUSTINFER_A2_ADAPTER_SHA256` | Trusted adapter identity, 64 lowercase hex digits |
| `TRUSTINFER_A2_VERIFY_BP` | Basis points per table, from 0 to 10000. Defaults to full comparison |
| `TRUSTINFER_A2_VERIFY_SEED` | Unsigned 32-bit verifier seed, default 0 |

## Enrollment and verification

Enroll once with `calibrating=true` on trusted inputs. Layer 0 truncates
the baseline file. Protect the completed file and supply the trusted model
and adapter identities independently during verification. Use
`calibrating=false` for all subsequent checks. The loader compares the
supplied identities with the file header.

The V5 reference starts with four newline-terminated text lines.

```text
TRUSTINFER_A2_ENTRIES_V5
model_sha256 <model identity>
adapter_sha256 <adapter identity>
layers <number of layers>
```

Binary records follow immediately in layer order. Each record contains
three little-endian unsigned 32-bit integers giving the layer width, GPU
neuron count and list-presence flag. Next come `ceil(width / 8)` mask bytes.
Neuron `i` uses bit `i % 8` of byte `i / 8`, counting from the least
significant bit. When the list is present, one little-endian signed 32-bit
index per GPU neuron follows. The reader requires a little-endian host.

During enrollment the loader checks every listed GPU index against the
mask. During verification it checks the mask values, list length, index
range and order, and reference dimensions even at a zero sampling budget.
A zero budget skips entry comparisons against the reference.

The [sampler](entry_state.inc) draws without replacement. It rounds
`entry_count * basis_points / 10000` up separately for each table in each
layer. The [mapping test](../../../tests/load/a2_mapping.cpp)
distinguishes structural errors from entry mismatches.

## Load error

The loader stops at the first discrepancy. The table name identifies the
ownership mask or the GPU index list. The index is zero-based within that
table. A malformed mapping or an invalid reference has a separate error message.

```text
[TrustInfer][ERROR][A2] STOP_LOAD | Neuron mapping mismatch | layer=0 table=ownership index=3
```

[Alert handling](../../../docs/integration.md#alert-handling) · [Alert tests](../../../tests/check_alerts.cmake)
