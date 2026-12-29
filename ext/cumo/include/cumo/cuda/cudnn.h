#ifndef CUMO_CUDA_CUDNN_H
#define CUMO_CUDA_CUDNN_H

#include <ruby.h>
#ifdef CUDNN_FOUND
#include <cudnn.h>
#endif // CUDNN_FOUND
#include "cumo/narray.h"
#include "cumo/check.h"

#if defined(__cplusplus)
extern "C" {
#if 0
} /* satisfy cc-mode */
#endif
#endif

extern VALUE cumo_cuda_eCUDNNError;

#ifdef CUDNN_FOUND

extern VALUE cumo_na_eShapeError;

#define CUMO_CUDA_CUDNN_DEFAULT_MAX_WORKSPACE_SIZE (128 * 1024 * 1024)

// How much scratch cuDNN may use to pick a convolution algorithm. The faster
// algorithms are the ones that need the most, and the search leaves out
// whatever does not fit. The search reserves the whole ceiling whatever the
// convolution's size and hands it back to the pool afterwards, so the ceiling
// costs a peak rather than a residency. CUMO_CUDNN_MAX_WORKSPACE_SIZE moves it.
size_t
cumo_cuda_cudnn_max_workspace_size();

// An output array given by the caller is written through a descriptor built
// from another operand, or as if it were contiguous, so cuDNN never learns how
// long it really is. It has to be checked here instead.
static inline void
cumo_cuda_cudnn_check_output(VALUE out, VALUE type, size_t ndim, size_t *shape)
{
    cumo_narray_t *na;

    CUMO_CHECK_NARRAY_TYPE(out, type, "output");
    CumoGetNArray(out, na);
    CUMO_CHECK_DIM_EQ((size_t)(na->ndim), ndim);
    for (size_t idim = 0; idim < ndim; ++idim) {
        CUMO_CHECK_SIZE_EQ(na->shape[idim], shape[idim]);
    }
    if (cumo_na_check_contiguous(out) != Qtrue) {
        rb_raise(cumo_na_eShapeError, "output NArray must be contiguous");
    }
}

// cuDNN derives the batch-norm parameter descriptor from x and the mode, so it
// reaches at least x's channel count in gamma, beta and the rest. An axis that
// folds the channel away can leave fewer, and cuDNN has no way to know.
static inline void
cumo_cuda_cudnn_check_reduced_size(size_t reduced_total_size, size_t x_ndim, size_t *x_shape)
{
    size_t channel_size = (x_ndim == 1) ? x_shape[0] : x_shape[1];

    if (reduced_total_size < channel_size) {
        rb_raise(cumo_na_eShapeError,
                 "the axis reduces to %d, fewer than the %d channels cuDNN accesses",
                 (int)reduced_total_size, (int)channel_size);
    }
}

// An input array is read through a descriptor built from another operand, so
// cuDNN reads whatever length that descriptor claims rather than the length the
// array really has. A non-contiguous one is copied before it is read, so unlike
// an output it does not have to be contiguous here.
static inline void
cumo_cuda_cudnn_check_input(VALUE in, VALUE type, size_t ndim, size_t *shape)
{
    cumo_narray_t *na;

    CUMO_CHECK_NARRAY_TYPE(in, type, "input");
    CumoGetNArray(in, na);
    CUMO_CHECK_DIM_EQ((size_t)(na->ndim), ndim);
    for (size_t idim = 0; idim < ndim; ++idim) {
        CUMO_CHECK_SIZE_EQ(na->shape[idim], shape[idim]);
    }
}

// cuDNN reads its inputs while it writes its outputs, so an input that shares
// memory with any of them is read from a copy. One that is not given is nil.
static inline VALUE
cumo_cuda_cudnn_keep_apart(VALUE in, const VALUE *outs, size_t n)
{
    if (in == Qnil) {
        return in;
    }
    for (size_t i = 0; i < n; ++i) {
        if (outs[i] != Qnil && cumo_na_overlaps(outs[i], in)) {
            return cumo_na_copy(in);
        }
    }
    return in;
}

// Batch normalization also works in place, so the very same elements may be
// read and written. Any other overlap is copied here too.
static inline VALUE
cumo_cuda_cudnn_keep_apart_or_in_place(VALUE in, VALUE out)
{
    return cumo_na_store_overlaps(out, in) ? cumo_na_copy(in) : in;
}

// Batch normalization for training moves half values two at a time. A view that
// starts between two of them raises a misaligned address on the GPU, and that
// leaves the CUDA context unusable. The buffers themselves are always aligned.
static inline int
cumo_cuda_cudnn_misaligned(VALUE v)
{
    return cumo_na_get_offset(v) % 4 != 0;
}

// cuDNN derives the batch norm parameter descriptor from x, and widens it to
// float for a half x, so the parameters do not always take x's own class.
static inline void
cumo_cuda_cudnn_check_param_type(VALUE param, VALUE type, const char* name)
{
    CUMO_CHECK_NARRAY_TYPE(param, type, name);
}

void
cumo_cuda_cudnn_check_status(cudnnStatus_t status);

// Raises, so the methods that clean up through a label take it before they
// hold a descriptor: a raise runs no label.
cudnnHandle_t
cumo_cuda_cudnn_handle();

// What a convolution holds while it works. A raise runs no error label, so the
// work goes under rb_ensure and the handler gives these back instead.
typedef struct {
    cudnnTensorDescriptor_t      x_desc;
    cudnnTensorDescriptor_t      y_desc;
    cudnnTensorDescriptor_t      b_desc;
    cudnnFilterDescriptor_t      w_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    char                        *workspace;
    cudaError_t                  wait_status;
} cumo_cuda_cudnn_conv_held_t;

// Takes the held as its argument so it can be handed to rb_ensure as it is.
VALUE
cumo_cuda_cudnn_release_conv_held(VALUE held);

// What conv and conv_transpose carry into the run the ensure above guards.
typedef struct {
    cumo_cuda_cudnn_conv_held_t held;
    cudnnHandle_t handle;
    VALUE   x_cont, w_cont, y, b_cont;
    char   *x_cont_ptr, *w_cont_ptr, *y_ptr, *b_cont_ptr;
    size_t  ndim;
    int    *int_stride, *int_pad;
    cudnnStatus_t status;
} cumo_cuda_cudnn_conv_run_t;

// Adds nothing when the run carries no bias, so callers need no guard.
cudnnStatus_t
cumo_cuda_cudnn_AddBias(cumo_cuda_cudnn_conv_run_t *r, cudnnDataType_t dtype, const void *one);

// VALUE is Ruby Array
static inline void
cumo_cuda_cudnn_get_int_ary(int* int_ary, VALUE ary, size_t ndim, int default_value)
{
    if (ary == Qnil) {
        // default to 1
        for (size_t idim = 0; idim < ndim; ++idim) {
            int_ary[idim] = default_value;
        }
    } else if (RB_INTEGER_TYPE_P(ary)) {
        for (size_t idim = 0; idim < ndim; ++idim) {
            int_ary[idim] = NUM2INT(ary);
        }
    } else {
        Check_Type(ary, T_ARRAY);
        CUMO_CHECK_DIM_EQ((size_t)(RARRAY_LEN(ary)), ndim);
        for (size_t idim = 0; idim < ndim; ++idim) {
            int_ary[idim] = NUM2INT(rb_ary_entry(ary, idim));
        }
    }
}

// cuDNN refuses a negative pad for a convolution but crops by it for a pooling,
// so leaving it to cuDNN would give the two different answers.
static inline void
cumo_cuda_cudnn_get_int_pad(int* int_pad, VALUE pad, size_t ndim)
{
    cumo_cuda_cudnn_get_int_ary(int_pad, pad, ndim, 0);
    for (size_t idim = 0; idim < ndim; ++idim) {
        if (int_pad[idim] < 0) {
            rb_raise(rb_eArgError, "pad must not be negative, but was %d", int_pad[idim]);
        }
    }
}

// VALUE is Ruby Array
static inline size_t
cumo_cuda_cudnn_get_int_axis(int* int_axis, VALUE axis)
{
    size_t axis_ndim;
    Check_Type(axis, T_ARRAY);
    axis_ndim = (size_t)(RARRAY_LEN(axis));
    if (CUMO_NA_MAX_DIMENSION <= axis_ndim) {
        rb_raise(rb_eArgError, "Size of axis must be smaller than %d, but was %d",
                (int)CUMO_NA_MAX_DIMENSION, (int)axis_ndim);
    }
    for (size_t idim = 0; idim < axis_ndim; ++idim) {
        int_axis[idim] = NUM2INT(rb_ary_entry(axis, (long)idim));
    }
    return axis_ndim;
}

// The axis names dimensions of x, and the parameter sizes and the batch
// normalization mode are taken from it. One outside x, repeated, or out of
// order names no dimensions, so it is refused before either is taken.
static inline void
cumo_cuda_cudnn_check_axis(size_t axis_ndim, int* int_axis, size_t x_ndim)
{
    for (size_t idim = 0; idim < axis_ndim; ++idim) {
        if (int_axis[idim] < 0 || (size_t)int_axis[idim] >= x_ndim) {
            rb_raise(rb_eArgError, "axis[%d]=%d is out of range for a %d-dimensional array",
                     (int)idim, int_axis[idim], (int)x_ndim);
        }
        if (idim > 0 && int_axis[idim] <= int_axis[idim - 1]) {
            rb_raise(rb_eArgError, "axis must increase, but axis[%d]=%d follows axis[%d]=%d",
                     (int)idim, int_axis[idim], (int)(idim - 1), int_axis[idim - 1]);
        }
    }
}

size_t
cumo_cuda_cudnn_GetConvOutDim(
        size_t in_dim,
        size_t kernel_size,
        size_t stride,
        size_t pad);

size_t
cumo_cuda_cudnn_GetConvTransposeOutDim(
        size_t in_dim,
        size_t kernel_size,
        size_t stride,
        size_t pad);

cudnnStatus_t
cumo_cuda_cudnn_CreateTensorDescriptor(
        cudnnTensorDescriptor_t *desc,
        VALUE a,
        cudnnDataType_t cudnn_dtype);

cudnnStatus_t
cumo_cuda_cudnn_CreateTensorDescriptorFromShape(
        cudnnTensorDescriptor_t *desc,
        int ndim,
        size_t *shape,
        cudnnDataType_t cudnn_dtype);

cudnnStatus_t
cumo_cuda_cudnn_CreateFilterDescriptor(
        cudnnFilterDescriptor_t *desc,
        VALUE a,
        cudnnDataType_t cudnn_dtype);

cudnnStatus_t
cumo_cuda_cudnn_CreateConvolutionDescriptor(
        cudnnConvolutionDescriptor_t *desc,
        size_t ndim,
        int* int_stride,
        int* int_pad,
        cudnnDataType_t compute_dtype,
        cudnnMathType_t math_type);

// Names on the descriptor the math type the algorithm search settled on, which
// the convolution needs before it can use that algorithm. A descriptor that
// refused tensor cores keeps the refusal.
cudnnStatus_t
cumo_cuda_cudnn_SetConvolutionMathTypeFromPerf(
        cudnnConvolutionDescriptor_t desc,
        cudnnMathType_t found);

cudnnStatus_t
cumo_cuda_cudnn_CreatePoolingDescriptor(
        cudnnPoolingDescriptor_t *desc,
        cudnnPoolingMode_t mode,
        size_t ndim,
        int* int_kernel_size,
        int* int_stride,
        int* int_pad);

cudnnStatus_t
cumo_cuda_cudnn_FindConvolutionForwardAlgorithm(
        cudnnConvolutionFwdAlgoPerf_t *perf_result,
        cudnnHandle_t handle,
        cudnnTensorDescriptor_t x_desc,
        VALUE x,
        cudnnFilterDescriptor_t w_desc,
        VALUE w,
        cudnnConvolutionDescriptor_t conv_desc,
        cudnnTensorDescriptor_t y_sec,
        VALUE y,
        size_t max_workspace_size,
        int* int_stride,
        int* int_pad,
        size_t ndim,
        cudnnDataType_t cudnn_dtype);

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
        cudnnDataType_t cudnn_dtype);

cudnnStatus_t
cumo_cuda_cudnn_FindConvolutionBackwardFilterAlgorithm(
        cudnnConvolutionBwdFilterAlgoPerf_t *perf_result,
        cudnnHandle_t handle,
        cudnnTensorDescriptor_t x_desc,
        VALUE x,
        cudnnTensorDescriptor_t dy_desc,
        VALUE dy,
        cudnnConvolutionDescriptor_t conv_desc,
        cudnnFilterDescriptor_t dw_desc,
        VALUE dw,
        size_t max_workspace_size,
        int* int_stride,
        int* int_pad,
        size_t ndim,
        cudnnDataType_t cudnn_dtype);

cudnnBatchNormMode_t
cumo_cuda_cudnn_GetBatchNormMode(size_t x_ndim, size_t axis_ndim, int* int_axis);

cudnnStatus_t
cumo_cuda_cudnn_CreateBNTensorDescriptor(
        cudnnTensorDescriptor_t *desc,
        cudnnTensorDescriptor_t x_desc,
        cudnnBatchNormMode_t mode);


typedef struct {
    size_t ndim;
    size_t data[CUMO_NA_MAX_DIMENSION];
} cumo_cuda_cudnn_shape_t;

size_t
cumo_cuda_cudnn_GetTotalSize(cumo_cuda_cudnn_shape_t *shape);

cumo_cuda_cudnn_shape_t
cumo_cuda_cudnn_ReduceShape(
        size_t shape_ndim,
        size_t *shape,
        size_t axes_ndim,
        int *axes,
        char keepdims);

#endif // CUDNN_FOUND

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

#endif /* ifndef CUMO_CUDA_CUDNN_H */
