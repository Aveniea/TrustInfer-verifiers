# A3 · Attention-output placement verification

**Model loading** · **C** (control metadata) · [Checker map](../../../README.md#checker-map) · [Integration guide](../../../docs/integration.md)

For every eligible attention-output tensor, the loader compares both
the original and effective placement levels with the trusted policy.
If one or both fields differ, the checker records the evidence, emits one
error and stops the current load. Measuring physical device residency
requires separate evidence from the backend.

## Integration

Include [placement_check.h](placement_check.h) in one C++17 loader
translation unit. Call the placement checker for each candidate tensor.

```cpp
trustinfer_a3_check_policy(layer, tensor_name, expected_level,
                           original_level, actual_level, true);
```

Use a fresh loader process for each model. The caller identifies eligible
tensors, supplies an independently trusted `expected_level`, and calls
the check once per candidate layer. Supply a non-null label in `tensor_name`.
The checker records it for diagnostics. The layer number identifies the
record. Choose integer codes for the placement categories and apply them
consistently to all three levels. The final argument enables checking.

## Coverage and alerts

Before accepting the load, the host should verify all three conditions.

1. `a3_quiet::invalid` is false. Layer indices must be in the range 0–1023
   and tensor names must be shorter than 96 bytes.
2. `a3_checked_count` matches the expected count. For every expected layer,
   verify `a3_quiet::checks[layer].seen` and the recorded tensor name.
3. `a3_detected_count` is zero. If a violation occurs,
   `a3_alerted_layer_ids` identifies the affected layers.

The [placement test](../../../tests/load/a3_placement.cpp) checks valid
placements and mismatches in either or both fields.

## Load error

The loader stops at the first violation. Here the original placement differs
from the authorized level even though the effective placement matches it.

```text
[TrustInfer][ERROR][A3] STOP_LOAD | Placement policy mismatch | layer=3 expected=2 original=0 effective=2
```

[Alert handling](../../../docs/integration.md#alert-handling) · [Alert tests](../../../tests/check_alerts.cmake)
