# Integrating the verifier cores

[Checker map](../README.md#checker-map)

## Add the checkers to a project

TrustInfer accepts arrays, placement fields and callbacks. The host chooses
where these values become available and identifies each layer and branch.
The checks are independent of the host's computation graph.

To use CMake, put this directory under `vendor/TrustInfer` and link the
header-only target to a consumer target called `my_runtime`.

```cmake
add_subdirectory(vendor/TrustInfer)
target_link_libraries(my_runtime PRIVATE TrustInfer::verifiers)
```

Alternatively add `src/` to the include search path and preserve its layout.
Include each implementation once in the translation unit that owns its state.
Use C++17 for A1–A5 and a C11 translation unit for A6. A1 requires POSIX
file and memory-mapping support. The A4 guide covers CUDA compilation.

| Check | Include relative to `src/` | Data the caller supplies |
| --- | --- | --- |
| [A1](../src/load/a1/README.md) | `load/a1/a1_entries.inc` | Layer ID, contiguous FP16 weight bits and dimensions |
| [A2](../src/load/a2/README.md) | `load/a2/a2_entries.inc` | Ownership flags, ordered GPU IDs and counts |
| [A3](../src/load/a3/README.md) | `load/a3/placement_check.h` | Authorized, original and effective placement levels |
| [A4](../src/inference/a4/README.md) | `inference/a4/check.inc` | CPU and GPU bindings, layer and step, inputs, weights and completed dot products |
| [A5](../src/inference/a5/README.md) | `inference/a5/transfer_hook.inc` | Source rows and upload, readback and synchronization callbacks |
| [A6](../src/inference/a6/README.md) | `inference/a6/a6_projection.inc` | Branch, layer and host-readable FP32 weights, inputs and observed scores |

## Model loading

1. In a trusted process, enroll [FFN weights](../src/load/a1/README.md) and
   [mapping tables](../src/load/a2/README.md). Keep the resulting references
   read-only and separate from the inputs under verification.
2. During a new load, check each FFN weight tensor before partitioning it.
   Validate the ownership mask and ordered GPU indices for the same layer.
3. Check each [attention-output placement](../src/load/a3/README.md) against
   the authorized device policy before accepting the load. A3 records both
   fields before it stops the load on a policy mismatch.

A1, A2 and A3 use state scoped to one model load. Use a fresh process when
switching models unless your host implements and validates a full reset.
A trusted reference identifier only helps if the host obtains it independently.

## Token processing

The order of the hooks follows the execution graph. Check [predictor
scores](../src/inference/a6/README.md) when scores are available. Check
[neuron results](../src/inference/a4/README.md) when a sparse dot product
finishes. Check [transfers](../src/inference/a5/README.md) where the CPU
hands its result to the GPU. A matching transfer can carry a wrong numerical
result. A correct computation can also be followed by a bad transfer.

## Alert handling

Each checker decides when to report a violation and supplies the checker ID,
reason and location. The [shared alert header](../src/common/alert.h) defines
the message format and a single exception type for all load failures.
Keep the relative layout of `src/common`, `src/load` and `src/inference`
when integrating these files. Enable C++ exceptions in the loader.

| Phase | Level | Action | Host responsibility |
| --- | --- | --- | --- |
| A1–A3 | `ERROR` | `STOP_LOAD` | Discard the incomplete model and fail this load. |
| A4–A6 | `WARN` | `CONTINUE_INFERENCE` | Record the warning against the request and continue processing. |

**Loader boundary.** A1–A3 log once and throw `trustinfer::load_rejected`
on a detected violation. Check the A2 enrollment return code separately.

Keep ownership of the partial model inside the guarded load. For example,
a host that returns an owning model pointer can use the following pattern.

```cpp
try {
    auto candidate = load_and_verify_model();
    return candidate;
} catch (const trustinfer::load_rejected &) {
    return nullptr;
}
```

Here `load_and_verify_model()` is the host's entry point. Its local resources
must be released on exception. Catch the exception before crossing a C API
boundary. Do not catch it inside the layer loop or reuse the failed load.
The checker has already logged the error. A configuration or reference
failure prevents verification and does not establish that an attack occurred.

**Inference.** Host warnings go to standard error. A4 GPU warnings use CUDA
device `printf` on standard output and may appear at synchronization. The
device output buffer is finite. Read `stats[2]` after synchronization for the
GPU alarm count. Runtime warnings preserve the observed data, so a flagged
output may still be incorrect. A5 passes copy and synchronization errors back
to the caller as backend error codes. Keep routine measurement logs separate from the
`[TrustInfer][WARN]` and `[TrustInfer][ERROR]` records.

## Verification budgets

| Checker | Sampling unit or coverage | Example |
|:--|:--|:--|
| A1 | Entries per layer | `256` selects up to 256 weights. |
| A2 | Basis points per table per layer | `10` means 0.1%, rounded up per table. |
| A3 | Every eligible placement | No sampling parameter. |
| A4 | Fraction of eligible results on each branch | `0.005` means 0.5%. |
| A5 | Fraction of eligible copy calls | `0.01` means 1% of calls. |
| A6 | Percentage of eligible predictor calls on each branch | `2` means 2% per branch. |

These examples explain units. They do not specify benchmark settings or
recommended deployment thresholds.

## Runtime integration

- **A4** requires both CPU and GPU verification for the same request.
  Load the V2 tolerance policy and call `trustinfer_a4_begin_case(bind_cpu, bind_gpu)`.
  Treat a false return as a setup failure. Follow the [joint integration
  steps](../src/inference/a4/README.md) to install both
  callbacks and collect the counters.
- **A5** samples eligible CPU-to-GPU copy calls. For each selected call,
  it reads back the entire payload and compares every byte with the retained
  source. Row padding is excluded. Run the ordinary copy only when the
  checker returns `status::skipped`.
- **A6** samples predictor calls independently on the CPU and GPU at the
  same rate. Synchronize each selected device call before exposing the
  observed scores to the host. The host must associate each alert with the current request
  and flag it on the first alert from either branch. A request may have
  no sampled calls.
- Tests use small, deterministic examples. A real deployment
  needs trusted enrollment, independently chosen sampling inputs, clean
  calibration data and an explicit response to alerts.

## Optional CUDA compile check

Set the CUDA compiler on `PATH` and select an architecture supported by your
toolkit. For example, with CUDA 12.3 and architecture 86, run

```sh
cmake -S . -B build-cuda -DTRUSTINFER_COMPILE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --target trustinfer_a4_cuda_compile
```

This target produces an object file. It checks syntax and device compilation.
It does not exercise a physical GPU, memory transfers or stream ordering.

## Optional GPU test

The [joint fixture](../tests/inference/a4/test_dual_check.cu) checks matching
results, tolerance boundaries, mismatches on either or both devices and
continued execution in a single request. Select the target GPU architecture.
The [device fixture](../tests/inference/a4/test_gpu_check.cu) checks that a
disabled alarm and a result exactly at the tolerance boundary stay silent,
then verifies one warning and a successful clean launch on the same device.
The [A5 device test](../tests/inference/a5/test_device_copy.cu) checks a
padded host buffer through a CUDA stream and a packed device allocation.

```sh
cmake -S . -B build-gpu -DTRUSTINFER_TEST_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-gpu --config Release --parallel 4
ctest --test-dir build-gpu -C Release -R "a4_gpu_warning|a4_dual_check|a5_device_copy" -V
```

## Test environment

The default Linux suite runs without a network connection. A1 reference
enrollment needs POSIX file permissions and memory mapping. Under WSL, use
a build directory on the Linux filesystem if the mounted Windows drive
cannot preserve permission bits. CTest runs every case in its own process.
When running on a non-UNIX platform, CMake omits the A1 POSIX file test.
