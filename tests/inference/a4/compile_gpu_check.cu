#include "check.inc"

// Reference both kernels so the CUDA toolchain emits device code for each.
cudaError_t a4_kernel_attributes(cudaFuncAttributes *selection, cudaFuncAttributes *verification) {
    const auto status = cudaFuncGetAttributes(selection, trustinfer_a4_select_sparse_results);
    if (status != cudaSuccess) {
        return status;
    }
    return cudaFuncGetAttributes(verification, trustinfer_a4_verify_sparse_results);
}
