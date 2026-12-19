# TrustInfer

[![Verifier tests on main](https://github.com/Aveniea/TrustInfer-verifiers/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/Aveniea/TrustInfer-verifiers/actions/workflows/verify.yml)

TrustInfer checks the integrity of **hybrid CPU–GPU inference** for large
language models that split feed-forward network (FFN) neurons across devices.
At load time it checks weights, neuron mappings and device policies. During
inference it checks predictor outputs, neuron results and CPU-to-GPU transfers.

The checkers take explicit arrays, layer IDs, placement fields and transfer
callbacks. You can build and run the tests without an inference engine.
To verify a live request, connect the checks to your runtime at the points
where these values are available. A4 requires both CPU and CUDA execution.

[Run the tests](#run-the-tests) · [Checker map](#checker-map) · [Alerts](#alerts) · [Integration guide](docs/integration.md) · [Citation](CITATION.cff)

## Checker map

A CPU can compute the wrong result and send it intact. A correct result can
also change in transit. **A4** checks the computation by recomputing sampled
results. **A5** checks the transfer by comparing the bytes at both ends.

| ID | Stage | Data object | How the check works |
|:--|:--|:--|:--|
| [A1](src/load/a1/README.md) | Load | **W**&nbsp;·&nbsp;Weights | Compare FP16 bit patterns with trusted FFN up-projection weights, either on a sample or in full. |
| [A2](src/load/a2/README.md) | Load | **C**&nbsp;·&nbsp;Neuron&nbsp;map | Validate both mapping tables and compare ownership flags and ordered GPU indices with the reference, either on a sample or in full. |
| [A3](src/load/a3/README.md) | Load | **C**&nbsp;·&nbsp;Device&nbsp;policy | Check both placement fields of every eligible attention-output tensor against the authorized policy. |
| [A4](src/inference/a4/README.md) | Inference | **R**&nbsp;·&nbsp;FFN&nbsp;results | Recompute sampled FFN up-projection results on both CPU and GPU using each branch’s tolerances. |
| [A5](src/inference/a5/README.md) | Inference | **B**&nbsp;·&nbsp;Transfer&nbsp;buffers | Compare every payload byte of a sampled CPU-to-GPU copy with the retained source. |
| [A6](src/inference/a6/README.md) | Inference | **C**&nbsp;·&nbsp;Prediction | Sample CPU and GPU predictor calls independently and check the scores with two random sign projections. |

The paper groups these objects into **W** (parameter matrices), **C** (control
metadata), **R** (intermediate results) and **B** (transfer buffers).

## Alerts

Each line identifies the checker, the action, the discrepancy and its location.
Each checker detects the mismatch locally and selects the message fields.
[alert.h](src/common/alert.h) supplies a common log format and the loader
exception. The following examples come from separate test runs.

**Model loading · A1–A3**

The first discrepancy stops the current load. Catch `trustinfer::load_rejected`
at the loader boundary and discard the partially loaded model.

```text
[TrustInfer][ERROR][A1] STOP_LOAD | Model weight mismatch | layer=0 tensor=ffn-up index=2
[TrustInfer][ERROR][A2] STOP_LOAD | Neuron mapping mismatch | layer=0 table=ownership index=3
[TrustInfer][ERROR][A3] STOP_LOAD | Placement policy mismatch | layer=3 expected=2 original=0 effective=2
```

**Inference · A4–A6**

A discrepancy produces a warning. The checker leaves the observed data
intact and lets inference continue. Flag the affected request for review.

```text
[TrustInfer][WARN][A4] CONTINUE_INFERENCE | FFN result mismatch | branch=cpu layer=7 step=7 row=0 neuron=3 abs_error=0.312500119 tolerance=0.3125
[TrustInfer][WARN][A4] CONTINUE_INFERENCE | FFN result mismatch | branch=gpu row=0 neuron=0 abs_error=1 tolerance=0.25
[TrustInfer][WARN][A5] CONTINUE_INFERENCE | Transfer payload mismatch | direction=cpu_to_gpu call=3 tensor=sample bytes=4
[TrustInfer][WARN][A6] CONTINUE_INFERENCE | Predictor score mismatch | branch=cpu layer=0 case=1 norm_residual=0.0909090909 threshold=0.01
```

See [alert handling](docs/integration.md#alert-handling) for the loader
contract, GPU output and the distinction between warnings and API failures.

## Run the tests

The tests exercise all six checkers with small, deterministic inputs.
The default suite uses a host substitute for the GPU. The [joint A4 test](docs/integration.md#optional-gpu-test) runs both branches on the same request. Neither suite requires model or dataset downloads.
Start in the repository root with CMake 3.20 or newer.

### Linux

Use a C11 compiler and a C++17 compiler. The reference setup uses GCC 11
on Ubuntu 22.04.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

### Windows

Open Developer PowerShell for Visual Studio 2022 with the **Desktop development
with C++** workload installed.

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

Expect **16 passing tests on Linux** and **15 on Windows** with the default
build. The extra Linux test exercises POSIX file mapping in the A1 loader.

### Inspect the alert examples

Run the [alert policy test](tests/check_alerts.cmake) after building. It
checks the log text and the behavior following each discrepancy. Windows
skips the A1 loader example.

```sh
ctest --test-dir build -C Release -R '^alerts[.]policy$' -V
```

The [A6 fixture](tests/inference/a6/test_projection.c) checks every call.
Changing one score from `-2` to `-1` gives a normalized residual of `1/11`,
above the threshold of `0.01`. Both simulated branches warn, and a subsequent
clean call succeeds in the same request.

## What the tests cover

- [Load checks](tests/load/) exercise sampling, reference files, mapping validation and placement decisions.
- [Inference checks](tests/inference/) use small tensors and host memory to test recomputation, copy verification and prediction.
- The [optional CUDA build](docs/integration.md#optional-cuda-compile-check) compiles the A4 kernels. The [CUDA tests](docs/integration.md#optional-gpu-test) exercise A4 on both branches and verify A5 on a real device buffer.

This repository contains the verifier cores and test fixtures. It omits the
inference engine, attack drivers, model files, calibrated references and
benchmark logs. The tests exercise individual checker decisions. They do
not reproduce the paper’s end-to-end detection rates or timings.

## Using this work

Use the [integration guide](docs/integration.md) to add the
`TrustInfer::verifiers` target to a CMake project or include the source files
directly. The host must protect the verifier,
its references and the observations it receives. A passing sample establishes
agreement only at the positions checked.

When citing TrustInfer, include the [software citation](CITATION.cff), the
commit you used and your checker configuration.

[Contributing](CONTRIBUTING.md) · [Third-party notices](#third-party-notices)

## Third-party notices

The CUDA toolkit is supplied by the local development environment for
device builds. It is not distributed with the verifier sources.

<details>
<summary>Third-party MIT copyright and permission notice</summary>

MIT License

Copyright (c) 2023 Georgi Gerganov
Copyright (c) 2023 SJTU-IPADS

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

</details>
