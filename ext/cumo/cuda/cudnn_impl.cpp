#ifdef CUDNN_FOUND

#include "cumo/cuda/cudnn.h"

#include <assert.h>
#include <ruby.h>
#include <cudnn.h>
#include "cumo.h"
#include "cumo/narray.h"
#include "cumo/template.h"
#include "cumo/cuda/runtime.h"
#include "cumo/cuda/memory_pool.h"

#include <mutex>
#include <unordered_map>

#if defined(__cplusplus)
extern "C" {
#if 0
} /* satisfy cc-mode */
#endif
#endif

// cover_all=true is not supported
size_t
cumo_cuda_cudnn_GetConvOutDim(
        size_t in_dim,
        size_t kernel_size,
        size_t stride,
        size_t pad) {
    int64_t numerator;

    // ruby.h defines NDEBUG, so the assert this used to carry never ran and a
    // stride of zero reached the division below as a SIGFPE
    if (stride == 0) {
        rb_raise(rb_eArgError, "stride must be positive");
    }
    // if (cover_all) {
    //     numerator = in_dim + pad * 2 - kernel_size + stride - 1;
    // } else {
    numerator = in_dim + pad * 2 - kernel_size;
    // }
    if (numerator < 0) {
        rb_raise(rb_eRuntimeError, "Output size should be positive.");
    }
    return (size_t)(numerator / stride + 1);
}

// cover_all=true is not supported
size_t
cumo_cuda_cudnn_GetConvTransposeOutDim(
        size_t in_dim,
        size_t kernel_size,
        size_t stride,
        size_t pad) {
    // if (cover_all) {
    //     return stride * (in_dim - 1) + kernel_size - stride + 1 - 2 * pad;
    // }
    int64_t out_size;

    if (stride == 0) {
        rb_raise(rb_eArgError, "stride must be positive");
    }
    out_size = stride * (in_dim - 1) + kernel_size - 2 * pad;
    if (out_size < 0) {
        rb_raise(rb_eRuntimeError, "Output size should be positive.");
    }
    return (size_t)out_size;
}

cudnnStatus_t
cumo_cuda_cudnn_CreateTensorDescriptorFromShape(
        cudnnTensorDescriptor_t *desc,
        int ndim, size_t *shape, cudnnDataType_t cudnn_dtype) {
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;

    status = cudnnCreateTensorDescriptor(desc);
    if (status != CUDNN_STATUS_SUCCESS) return status;

    if (ndim == 4) {
        status = cudnnSetTensor4dDescriptor(
                *desc, CUDNN_TENSOR_NCHW, cudnn_dtype, shape[0], shape[1], shape[2], shape[3]);
    }
    else if (ndim < 4) {
        // cuDNN 9 fix: Force 4D (N, C, H, W)
        int pad_shape[4] = {1, 1, 1, 1};

        if (ndim == 1) {
            // 1D: arrays are treated as "Channel" (1, C, 1, 1)
            pad_shape[1] = (int)(shape[0]);
        } else {
            // 2D: [N, C] -> [N, C, 1, 1]
            // 3D: [N, C, H] -> [N, C, H, 1]
            for (int idim = 0; idim < ndim; ++idim) {
                pad_shape[idim] = (int)(shape[idim]);
            }
        }

        status = cudnnSetTensor4dDescriptor(
                *desc, CUDNN_TENSOR_NCHW, cudnn_dtype,
                pad_shape[0], pad_shape[1], pad_shape[2], pad_shape[3]);
    }
    else {
        int int_shape[CUMO_NA_MAX_DIMENSION];
        for (int idim = 0; idim < ndim; ++idim) {
            int_shape[idim] = (int)(shape[idim]);
        }
        int int_strides[CUMO_NA_MAX_DIMENSION]; // strides divided by item size
        int stride = 1;
        for (int idim = ndim - 1; idim >= 0; --idim) {
            int_strides[idim] = stride;
            stride *= int_shape[idim];
        }
        status = cudnnSetTensorNdDescriptor(*desc, cudnn_dtype, ndim, int_shape, int_strides);
    }
    return status;
}

// Only the shape is read: the descriptor is NCHW and the caller passes the
// contiguous copy, so a non-contiguous a still describes what is read.
cudnnStatus_t
cumo_cuda_cudnn_CreateTensorDescriptor(
        cudnnTensorDescriptor_t *desc,
        VALUE a, cudnnDataType_t cudnn_dtype) {
    cumo_narray_t *na;
    CumoGetNArray(a, na);
    return cumo_cuda_cudnn_CreateTensorDescriptorFromShape(desc, (int)(na->ndim), na->shape, cudnn_dtype);
}

// The bias is one value a channel, and cuDNN broadcasts it from a descriptor
// shaped like the output. Shared because conv and conv_transpose add it alike.
cudnnStatus_t
cumo_cuda_cudnn_AddBias(cumo_cuda_cudnn_conv_run_t *r, cudnnDataType_t dtype, const void *one) {
    size_t bias_shape[CUMO_NA_MAX_DIMENSION];
    cumo_narray_t *nb;
    cudnnStatus_t status;

    if (!RTEST(r->b_cont)) return CUDNN_STATUS_SUCCESS;

    CumoGetNArray(r->b_cont, nb);
    bias_shape[0] = 1;
    bias_shape[1] = nb->size;
    for (size_t i = 0; i < r->ndim; ++i) {
        bias_shape[i + 2] = 1;
    }
    status = cumo_cuda_cudnn_CreateTensorDescriptorFromShape(
            &r->held.b_desc, (int)(r->ndim + 2), bias_shape, dtype);
    if (status != CUDNN_STATUS_SUCCESS) return status;

    return cudnnAddTensor(
            r->handle,
            one,
            r->held.b_desc,
            (void*)r->b_cont_ptr,
            one,
            r->held.y_desc,
            (void*)r->y_ptr);
}

cudnnStatus_t
cumo_cuda_cudnn_CreateFilterDescriptor(
        cudnnFilterDescriptor_t *desc,
        VALUE a,
        cudnnDataType_t cudnn_dtype) {
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    cumo_narray_t *na;
    int ndim;
    size_t *shape;

    CumoGetNArray(a, na);
    ndim = (int)(na->ndim);
    shape = na->shape;

    // only the shape is read, as in CreateTensorDescriptor above
    status = cudnnCreateFilterDescriptor(desc);
    if (status != CUDNN_STATUS_SUCCESS) return status;

    if (ndim == 4) {
        status = cudnnSetFilter4dDescriptor(
                *desc, cudnn_dtype, CUDNN_TENSOR_NCHW, shape[0], shape[1], shape[2], shape[3]);
    } else {
        int int_shape[CUMO_NA_MAX_DIMENSION];
        for (int idim = 0; idim < ndim; ++idim) {
            int_shape[idim] = (int)(shape[idim]);
        }
        status = cudnnSetFilterNdDescriptor(*desc, cudnn_dtype, CUDNN_TENSOR_NCHW, ndim, int_shape);
    }

    return status;
}

cudnnStatus_t
cumo_cuda_cudnn_CreateConvolutionDescriptor(
        cudnnConvolutionDescriptor_t *desc,
        size_t ndim,
        int* int_stride,
        int* int_pad,
        cudnnDataType_t compute_dtype,
        cudnnMathType_t math_type) {
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    int int_dilation[CUMO_NA_MAX_DIMENSION];
    for (size_t idim = 0; idim < ndim; ++idim) {
        int_dilation[idim] = 1;
    }

    status = cudnnCreateConvolutionDescriptor(desc);
    if (status != CUDNN_STATUS_SUCCESS) return status;

    if (ndim == 2) {
        status = cudnnSetConvolution2dDescriptor(
                *desc,
                int_pad[0],
                int_pad[1],
                int_stride[0],
                int_stride[1],
                int_dilation[0],
                int_dilation[1],
                CUDNN_CROSS_CORRELATION,
                compute_dtype);
    } else {
        status = cudnnSetConvolutionNdDescriptor(
                *desc,
                ndim,
                int_pad,
                int_stride,
                int_dilation,
                CUDNN_CROSS_CORRELATION,
                compute_dtype);
    }
    if (status != CUDNN_STATUS_SUCCESS) return status;

    // CUDNN_DEFAULT_MATH reads as "tensor cores are allowed", so a single
    // precision convolution takes them as soon as the algorithm search reaches
    // an algorithm that has them, and rounds the operands to a 10 bit
    // significand. The half types name CUDNN_TENSOR_OP_MATH and are asking for
    // exactly that; single precision is not.
    if (math_type == CUDNN_DEFAULT_MATH &&
        compute_dtype == CUDNN_DATA_FLOAT &&
        !cumo_allow_tf32_p()) {
        math_type = CUDNN_FMA_MATH;
    }
    return cudnnSetConvolutionMathType(*desc, math_type);
}

// The search reports the math type it settled on, and the descriptor has to
// name the same one or the convolution is rejected. It reports
// CUDNN_DEFAULT_MATH even where the descriptor refused tensor cores, so taking
// the report as it comes would put single precision back on them.
cudnnStatus_t
cumo_cuda_cudnn_SetConvolutionMathTypeFromPerf(
        cudnnConvolutionDescriptor_t desc,
        cudnnMathType_t found)
{
    cudnnMathType_t asked;
    cudnnStatus_t status = cudnnGetConvolutionMathType(desc, &asked);
    if (status != CUDNN_STATUS_SUCCESS) return status;
    // The search ran against this descriptor, so the algorithm it picked is one
    // that runs without tensor cores. Keeping the refusal needs no fallback.
    if (asked == CUDNN_FMA_MATH) return CUDNN_STATUS_SUCCESS;
    return cudnnSetConvolutionMathType(desc, found);
}

cudnnStatus_t
cumo_cuda_cudnn_CreatePoolingDescriptor(
        cudnnPoolingDescriptor_t *desc,
        cudnnPoolingMode_t mode,
        size_t ndim,
        int* int_kernel_size,
        int* int_stride,
        int* int_pad) {
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;

    status = cudnnCreatePoolingDescriptor(desc);
    if (status != CUDNN_STATUS_SUCCESS) return status;

    if (ndim == 2) {
        status = cudnnSetPooling2dDescriptor(
                *desc,
                mode,
                CUDNN_NOT_PROPAGATE_NAN,
                int_kernel_size[0],
                int_kernel_size[1],
                int_pad[0],
                int_pad[1],
                int_stride[0],
                int_stride[1]);
    } else {
        status = cudnnSetPoolingNdDescriptor(
                *desc,
                mode,
                CUDNN_NOT_PROPAGATE_NAN,
                ndim,
                int_kernel_size,
                int_pad,
                int_stride);
    }

    return status;
}

// Borrowed from boost::hash_combine
//
// TODO(sonots): hash combine in 64bit
static void HashCombine(std::size_t& seed, std::size_t hash_value) {
    seed ^= hash_value + 0x9e3779b9 + (seed << 6) + (seed >> 2);
}

// Partially Borrowed from ChainerX
struct AlgoCacheKey {
    int device_id;
    size_t ndim;  // # of spatial dimensions
    size_t x_shape[CUMO_NA_MAX_DIMENSION];
    size_t w_shape[CUMO_NA_MAX_DIMENSION];
    size_t y_shape[CUMO_NA_MAX_DIMENSION];
    size_t pad[CUMO_NA_MAX_DIMENSION];
    size_t stride[CUMO_NA_MAX_DIMENSION];
    cudnnDataType_t dtype;
    size_t max_workspace_size;

    bool operator==(const AlgoCacheKey& other) const {
        if (device_id != other.device_id) return false;
        if (ndim != other.ndim) return false;
        if (dtype != other.dtype) return false;
        if (max_workspace_size != other.max_workspace_size) return false;
        for (size_t idim = 0; idim < ndim + 2; ++idim) {
            if (x_shape[idim] != other.x_shape[idim]) return false;
        }
        for (size_t idim = 0; idim < ndim + 2; ++idim) {
            if (w_shape[idim] != other.w_shape[idim]) return false;
        }
        for (size_t idim = 0; idim < ndim + 2; ++idim) {
            if (y_shape[idim] != other.y_shape[idim]) return false;
        }
        for (size_t idim = 0; idim < ndim; ++idim) {
            if (pad[idim] != other.pad[idim]) return false;
        }
        for (size_t idim = 0; idim < ndim; ++idim) {
            if (stride[idim] != other.stride[idim]) return false;
        }
        return true;
    }

    bool operator!=(const AlgoCacheKey& other) const { return !operator==(other); }
};

struct AlgoCacheKeyHash {
    using result_type = std::size_t;
    std::size_t operator()(const AlgoCacheKey& key) const {
        std::size_t seed = 0;
        size_t ndim = key.ndim;
        HashCombine(seed, std::hash<int>()(key.device_id));
        HashCombine(seed, std::hash<size_t>()(key.ndim));
        for (size_t idim = 0; idim < ndim + 2; ++idim) {
            HashCombine(seed, std::hash<size_t>()(key.x_shape[idim]));
        }
        for (size_t idim = 0; idim < ndim + 2; ++idim) {
            HashCombine(seed, std::hash<size_t>()(key.w_shape[idim]));
        }
        for (size_t idim = 0; idim < ndim + 2; ++idim) {
            HashCombine(seed, std::hash<size_t>()(key.y_shape[idim]));
        }
        for (size_t idim = 0; idim < ndim; ++idim) {
            HashCombine(seed, std::hash<size_t>()(key.pad[idim]));
        }
        for (size_t idim = 0; idim < ndim; ++idim) {
            HashCombine(seed, std::hash<size_t>()(key.stride[idim]));
        }
        HashCombine(seed, std::hash<int>()((int)(key.dtype)));
        HashCombine(seed, std::hash<size_t>()(key.max_workspace_size));
        return seed;
    }
};

// The math type belongs with the algorithm: the descriptor's own setting is
// only a permission, and cuDNN reports which one the chosen algorithm actually
// used. Handing that algorithm to the convolution under a different math type
// is rejected, or answers something else.
// A template cannot be declared with C linkage, and this file's exports are
// wrapped in extern "C".
extern "C++" {
template <typename Algo>
struct AlgoCacheEntry {
    Algo algo;
    size_t memory;
    cudnnMathType_t math_type;
};

// Nothing may reach the C caller: it has no handler, so an escaping exception
// is std::terminate. The cache only saves a later search, so one that cannot
// grow leaves the answer this call already has.
static std::mutex algo_cache_mutex_;

template <typename Map>
void StoreAlgoCache(Map& map, const AlgoCacheKey& key, const typename Map::mapped_type& entry) {
    std::lock_guard<std::mutex> lock{algo_cache_mutex_};
    try {
        map[key] = entry;
    } catch (...) {
    }
}

template <typename Map, typename Perf>
bool LookupAlgoCache(Map& map, const AlgoCacheKey& key, Perf* perf_result) {
    std::lock_guard<std::mutex> lock{algo_cache_mutex_};
    auto it = map.find(key);
    if (it == map.end()) {
        return false;
    }
    auto entry = it->second;
    // clear the fields the search would have filled but the cache drops
    *perf_result = {};
    perf_result->algo = entry.algo;
    perf_result->memory = entry.memory;
    perf_result->mathType = entry.math_type;
    return true;
}

// What runs for the first time also pays for loading its kernels and for the
// first touch of its memory, so the first search can put a slow algorithm
// ahead. Only the second one compares the algorithms themselves.
template <typename Search>
cudnnStatus_t SearchTwice(Search search) {
    cudnnStatus_t status = search();
    if (status != CUDNN_STATUS_SUCCESS) return status;
    return search();
}
}

using FwdAlgoCacheMap = std::unordered_map<AlgoCacheKey, AlgoCacheEntry<cudnnConvolutionFwdAlgo_t>, AlgoCacheKeyHash>;
using BwdDataAlgoCacheMap = std::unordered_map<AlgoCacheKey, AlgoCacheEntry<cudnnConvolutionBwdDataAlgo_t>, AlgoCacheKeyHash>;
using BwdFilterAlgoCacheMap = std::unordered_map<AlgoCacheKey, AlgoCacheEntry<cudnnConvolutionBwdFilterAlgo_t>, AlgoCacheKeyHash>;

// Every search builds the same key. Leaving each of the three to do it by hand
// is how the device id came to be set in one of them and not the others.
static AlgoCacheKey
MakeAlgoCacheKey(
        cumo_narray_t* nx, cumo_narray_t* nw, cumo_narray_t* ny,
        int* int_stride, int* int_pad, size_t ndim,
        cudnnDataType_t cudnn_dtype, size_t max_workspace_size)
{
    auto key = AlgoCacheKey{};
    cumo_cuda_runtime_check_status(cudaGetDevice(&(key.device_id)));
    key.ndim = ndim;
    for (size_t idim = 0; idim < ndim + 2; ++idim) {
        key.x_shape[idim] = nx->shape[idim];
        key.w_shape[idim] = nw->shape[idim];
        key.y_shape[idim] = ny->shape[idim];
    }
    for (size_t idim = 0; idim < ndim; ++idim) {
        key.pad[idim] = int_pad[idim];
        key.stride[idim] = int_stride[idim];
    }
    key.dtype = cudnn_dtype;
    key.max_workspace_size = max_workspace_size;
    return key;
}

static FwdAlgoCacheMap fwd_algo_cache_map_{};
static BwdDataAlgoCacheMap bwd_data_algo_cache_map_{};
static BwdFilterAlgoCacheMap bwd_filter_algo_cache_map_{};

cudnnStatus_t
cumo_cuda_cudnn_FindConvolutionForwardAlgorithm(
        cudnnConvolutionFwdAlgoPerf_t *perf_result,
        cudnnHandle_t handle,
        cudnnTensorDescriptor_t x_desc,
        VALUE x,
        cudnnFilterDescriptor_t w_desc,
        VALUE w,
        cudnnConvolutionDescriptor_t conv_desc,
        cudnnTensorDescriptor_t y_desc,
        VALUE y,
        size_t max_workspace_size,
        int* int_stride,
        int* int_pad,
        size_t ndim,
        cudnnDataType_t cudnn_dtype)
{
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    cumo_narray_t *nx, *nw, *ny;
    CumoGetNArray(x, nx);
    CumoGetNArray(w, nw);
    CumoGetNArray(y, ny);

    auto key = MakeAlgoCacheKey(nx, nw, ny, int_stride, int_pad, ndim,
                                cudnn_dtype, max_workspace_size);

    auto& algo_cache_map = fwd_algo_cache_map_;
    if (LookupAlgoCache(algo_cache_map, key, perf_result)) {
        return CUDNN_STATUS_SUCCESS;
    }

    char* x_ptr = cumo_na_get_offset_pointer_for_read(x);
    char* w_ptr = cumo_na_get_offset_pointer_for_read(w);
    char* y_ptr = cumo_na_get_offset_pointer_for_read(y);

    char* workspace = cumo_cuda_runtime_malloc(max_workspace_size);
    int returned_algo_count{};
    status = SearchTwice([&] {
        return cudnnFindConvolutionForwardAlgorithmEx(
                handle,
                x_desc,
                (void*)x_ptr,
                w_desc,
                (void*)w_ptr,
                conv_desc,
                y_desc,
                (void*)y_ptr,
                1,  // requested algo count,
                &returned_algo_count,
                perf_result,
                (void*)workspace,
                max_workspace_size);
    });
    cumo_cuda_runtime_return_scratch(workspace, 1, NULL);
    if (status != CUDNN_STATUS_SUCCESS) return status;
    // A search that answers success with nothing to report would leave
    // perf_result untouched, and its algo and math type are used below.
    if (returned_algo_count < 1) return CUDNN_STATUS_NOT_SUPPORTED;
    if (perf_result->status != CUDNN_STATUS_SUCCESS) return perf_result->status;

    StoreAlgoCache(algo_cache_map, key, {perf_result->algo, perf_result->memory, perf_result->mathType});
    return status;
}

cudnnStatus_t
cumo_cuda_cudnn_FindConvolutionBackwardDataAlgorithm(
        cudnnConvolutionBwdDataAlgoPerf_t *perf_result,
        cudnnHandle_t handle,
        cudnnFilterDescriptor_t w_desc,
        VALUE w,
        cudnnTensorDescriptor_t x_desc,
        VALUE x,
        cudnnConvolutionDescriptor_t conv_desc,
        cudnnTensorDescriptor_t y_desc,
        VALUE y,
        size_t max_workspace_size,
        int* int_stride,
        int* int_pad,
        size_t ndim,
        cudnnDataType_t cudnn_dtype)
{
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    cumo_narray_t *nx, *nw, *ny;
    CumoGetNArray(x, nx);
    CumoGetNArray(w, nw);
    CumoGetNArray(y, ny);

    auto key = MakeAlgoCacheKey(nx, nw, ny, int_stride, int_pad, ndim,
                                cudnn_dtype, max_workspace_size);

    auto& algo_cache_map = bwd_data_algo_cache_map_;
    if (LookupAlgoCache(algo_cache_map, key, perf_result)) {
        return CUDNN_STATUS_SUCCESS;
    }

    char* x_ptr = cumo_na_get_offset_pointer_for_read(x);
    char* w_ptr = cumo_na_get_offset_pointer_for_read(w);
    char* y_ptr = cumo_na_get_offset_pointer_for_read(y);

    char* workspace = cumo_cuda_runtime_malloc(max_workspace_size);
    int returned_algo_count{};
    status = SearchTwice([&] {
        return cudnnFindConvolutionBackwardDataAlgorithmEx(
                handle,
                w_desc,
                (void*)w_ptr,
                x_desc,
                (void*)x_ptr,
                conv_desc,
                y_desc,
                (void*)y_ptr,
                1,  // requested algo count,
                &returned_algo_count,
                perf_result,
                (void*)workspace,
                max_workspace_size);
    });
    cumo_cuda_runtime_return_scratch(workspace, 1, NULL);
    if (status != CUDNN_STATUS_SUCCESS) return status;
    // A search that answers success with nothing to report would leave
    // perf_result untouched, and its algo and math type are used below.
    if (returned_algo_count < 1) return CUDNN_STATUS_NOT_SUPPORTED;
    if (perf_result->status != CUDNN_STATUS_SUCCESS) return perf_result->status;

    StoreAlgoCache(algo_cache_map, key, {perf_result->algo, perf_result->memory, perf_result->mathType});
    return status;
}

cudnnStatus_t
cumo_cuda_cudnn_FindConvolutionBackwardFilterAlgorithm(
        cudnnConvolutionBwdFilterAlgoPerf_t *perf_result,
        cudnnHandle_t handle,
        cudnnTensorDescriptor_t x_desc,
        VALUE x,
        cudnnTensorDescriptor_t gy_desc,
        VALUE gy,
        cudnnConvolutionDescriptor_t conv_desc,
        cudnnFilterDescriptor_t gw_desc,
        VALUE gw,
        size_t max_workspace_size,
        int* int_stride,
        int* int_pad,
        size_t ndim,
        cudnnDataType_t cudnn_dtype)
{
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    cumo_narray_t *nx, *ngy, *ngw;
    CumoGetNArray(x, nx);
    CumoGetNArray(gy, ngy);
    CumoGetNArray(gw, ngw);

    auto key = MakeAlgoCacheKey(nx, ngw, ngy, int_stride, int_pad, ndim,
                                cudnn_dtype, max_workspace_size);

    auto& algo_cache_map = bwd_filter_algo_cache_map_;
    if (LookupAlgoCache(algo_cache_map, key, perf_result)) {
        return CUDNN_STATUS_SUCCESS;
    }

    char* x_ptr = cumo_na_get_offset_pointer_for_read(x);
    char* gy_ptr = cumo_na_get_offset_pointer_for_read(gy);
    char* gw_ptr = cumo_na_get_offset_pointer_for_read(gw);

    char* workspace = cumo_cuda_runtime_malloc(max_workspace_size);
    int returned_algo_count{};
    status = SearchTwice([&] {
        return cudnnFindConvolutionBackwardFilterAlgorithmEx(
                handle,
                x_desc,
                (void*)x_ptr,
                gy_desc,
                (void*)gy_ptr,
                conv_desc,
                gw_desc,
                (void*)gw_ptr,
                1,  // requested algo count,
                &returned_algo_count,
                perf_result,
                (void*)workspace,
                max_workspace_size);
    });
    cumo_cuda_runtime_return_scratch(workspace, 1, NULL);
    if (status != CUDNN_STATUS_SUCCESS) return status;
    // A search that answers success with nothing to report would leave
    // perf_result untouched, and its algo and math type are used below.
    if (returned_algo_count < 1) return CUDNN_STATUS_NOT_SUPPORTED;
    if (perf_result->status != CUDNN_STATUS_SUCCESS) return perf_result->status;

    StoreAlgoCache(algo_cache_map, key, {perf_result->algo, perf_result->memory, perf_result->mathType});
    return status;
}

// x reaches cuDNN as N, C and the rest, and cuDNN normalizes over N alone
// (PER_ACTIVATION) or over every axis but C (SPATIAL). Any other axis would be
// normalized as one of these without a word, so it is refused.
cudnnBatchNormMode_t
cumo_cuda_cudnn_GetBatchNormMode(size_t x_ndim, size_t axis_ndim, int* axis) {
    bool all_but_channel = x_ndim >= 2 && axis_ndim == x_ndim - 1 && axis[0] == 0;
    for (size_t i = 1; all_but_channel && i < axis_ndim; ++i) {
        all_but_channel = axis[i] == (int)(i + 1);
    }
    if (x_ndim > 5) {
        rb_raise(rb_eArgError, "batch normalization on cuDNN takes up to 5 dimensions, not %d", (int)x_ndim);
    }
    if (all_but_channel) {
        // CUDNN_BATCHNORM_SPATIAL_PERSISTENT is not worth taking. The overflow
        // check it asks for is cheap, but the mode is faster only where the
        // spatial extent is large, and slower on 32x256x14x14 backward.
        // Worse, on 32x64x56x56 it raises CUDNN_STATUS_RUNTIME_FP_OVERFLOW for x
        // in [-2, 2] with gamma 1 and beta 0, answering bit for bit what SPATIAL
        // does; honouring that means running SPATIAL again on top. The mode, and
        // the batch normalization API it belongs to, are deprecated as of cuDNN
        // 9.0.0 besides.
        return CUDNN_BATCHNORM_SPATIAL;
    }
    if (axis_ndim == 1 && axis[0] == 0) {
        return CUDNN_BATCHNORM_PER_ACTIVATION;
    }
    rb_raise(rb_eArgError,
             "batch normalization on cuDNN takes axis [0] or every axis but 1, as [0, 2, 3] for 4 dimensions");
}

cudnnStatus_t
cumo_cuda_cudnn_CreateBNTensorDescriptor(
        cudnnTensorDescriptor_t *desc,
        cudnnTensorDescriptor_t x_desc,
        cudnnBatchNormMode_t mode)
{
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    status = cudnnCreateTensorDescriptor(desc);
    if (status != CUDNN_STATUS_SUCCESS) return status;

    status = cudnnDeriveBNTensorDescriptor(*desc, x_desc, mode);
    return status;
}

size_t
cumo_cuda_cudnn_GetTotalSize(cumo_cuda_cudnn_shape_t *shape)
{
    size_t i = 0;
    size_t total_size = 1;
    for (i = 0; i < shape->ndim; ++i) {
        total_size *= shape->data[i];
    }
    return total_size;
}

cumo_cuda_cudnn_shape_t
cumo_cuda_cudnn_ReduceShape(
        size_t shape_ndim,
        size_t *shape,
        size_t axes_ndim,
        int *axes,
        char keepdims)
{
    cumo_cuda_cudnn_shape_t reduced_shape{};
    size_t i_axis = 0;
    assert(shape_ndim >= axes_ndim);
    for (size_t i = 0; i < shape_ndim; ++i) {
        if (i_axis < axes_ndim && i == (size_t)axes[i_axis]) {
            ++i_axis;
            if (keepdims) {
                reduced_shape.data[reduced_shape.ndim++] = 1;
            }
        } else {
            reduced_shape.data[reduced_shape.ndim++] = shape[i];
        }
    }
    assert(i_axis == axes_ndim);
    assert(reduced_shape.ndim == shape_ndim - static_cast<int8_t>(!keepdims) * axes_ndim);
    return reduced_shape;
}

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

#endif // CUDNN_FOUND
