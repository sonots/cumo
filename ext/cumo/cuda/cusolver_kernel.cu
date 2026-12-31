#include "cumo/narray_kernel.h"

// uplo is 'U' or 'L' to look only at that triangle of the column-major a with
// m rows, and 0 to look at all of it. A complex element is two of T. mark tells
// a NaN found now from one an earlier call found, so found needs no clearing.
template <typename T>
__global__ void cumo_cusolver_find_nan_kernel(const T *a, uint64_t m, uint64_t size, int parts, char uplo, int mark, int *found)
{
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < size; i += (uint64_t)blockDim.x * gridDim.x) {
        if (isnan(a[i * parts]) || (parts == 2 && isnan(a[i * parts + 1]))) {
            uint64_t row = i % m;
            uint64_t col = i / m;
            if (uplo == 0 || (uplo == 'U' ? row <= col : row >= col)) { *found = mark; }
        }
    }
}

extern "C" void
cumo_cusolver_find_nan_kernel_launch(const void *a, uint64_t m, uint64_t n, int is_double, int is_complex, char uplo, int mark, int *found)
{
    uint64_t size = m * n;
    size_t grid_dim = cumo_get_grid_dim(size);
    size_t block_dim = cumo_get_block_dim(size);
    int parts = is_complex ? 2 : 1;

    if (is_double) {
        cumo_cusolver_find_nan_kernel<double><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>((const double*)a, m, size, parts, uplo, mark, found);
    } else {
        cumo_cusolver_find_nan_kernel<float><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>((const float*)a, m, size, parts, uplo, mark, found);
    }
    cumo_cuda_runtime_check_kernel_launch();
}
