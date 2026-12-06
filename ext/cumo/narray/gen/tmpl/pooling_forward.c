// The stub comes first so that the function yard documents is the one below.
#ifndef CUDNN_FOUND
#include "cumo/cuda/cudnn.h"

static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    rb_raise(cumo_cuda_eCUDNNError, "cuDNN is not available");
}
#else // CUDNN_FOUND


// cover_all=true is not supported with CUDNN
/*
  Pooling over windows of kernel_size, on cuDNN. mode is one of the
  CUDNN_POOLING_* constants of Cumo::CUDA::CUDNN, which max_pool and avg_pool
  of that module pick. self is (batch, channels, d1, ..., dN) with N of 2 or
  3, and the result is (batch, channels, o1, ..., oN), where each o is
  (d + 2 * pad - kernel_size) / stride + 1 rounded down.

  @overload pooling_forward(mode, kernel_size, stride: kernel_size, pad: 0, y: nil)
    @param [Integer] mode  A CUDNN_POOLING_* constant.
    @param [Integer,Array<Integer>] kernel_size  The window, for every spatial axis or one per axis.
    @param [Integer,Array<Integer>] stride  The stride, for every spatial axis or one per axis.
    @param [Integer,Array<Integer>] pad  The padding on both sides, for every spatial axis or one per axis. Max pooling and the average that excludes padding leave padded positions out, and the average that includes padding counts them as zeros.
    @param [Cumo::<%=class_name%>] y  A contiguous array of the shape of the result to write the result into and return.
    @return [Cumo::<%=class_name%>]
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    cudnnDataType_t cudnn_dtype = <%= cudnn_dtype %>;
    cudnnStatus_t status = 0;
    cudnnHandle_t handle = 0;
    <%=cudnn_scalar_t%> alpha = 1;
    <%=cudnn_scalar_t%> beta = 0;

    VALUE x=self, mode, kernel_size, stride, pad, y;
    VALUE kw_hash = Qnil;
    ID kw_table[4] = {rb_intern("stride"), rb_intern("pad"), rb_intern("y")};
    VALUE opts[4] = {Qundef, Qundef, Qundef};

    size_t ndim;
    cumo_narray_t *nx;
    size_t *x_shape;

    VALUE x_cont;
    size_t x_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t y_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t x_size, y_size;
    cudnnTensorDescriptor_t x_desc = 0;
    cudnnTensorDescriptor_t y_desc = 0;
    cudnnPoolingDescriptor_t pool_desc = 0;
    char *x_cont_ptr, *y_ptr;

    cudnnPoolingMode_t int_mode;
    int int_kernel_size[CUMO_NA_MAX_DIMENSION];
    int int_stride[CUMO_NA_MAX_DIMENSION];
    int int_pad[CUMO_NA_MAX_DIMENSION];

    rb_scan_args(argc, argv, "2:", &mode, &kernel_size, &kw_hash);
    rb_get_kwargs(kw_hash, kw_table, 0, 3, opts);
    stride = cumo_option_value(opts[0], Qnil);
    pad = cumo_option_value(opts[1], Qnil);
    y = cumo_option_value(opts[2], Qnil);

    CumoGetNArray(x, nx);

    CUMO_CHECK_NARRAY_TYPE(x, cT, "x");
    if (nx->ndim - 2 < 2) {
        rb_raise(cumo_na_eShapeError, "CUDNN pooling requires number of spatial "
                "dimensions to be greater than or equal to 2, but %d", nx->ndim - 2);
    }
    ndim = nx->ndim - 2;  // Number of spatial dimensions

    // Reshaping an array xfrees its shape and leaves it holding another count,
    // and every conversion below is Ruby that can do it, so what the checks
    // run against is taken first and held to where the pointers are.
    memcpy(x_shape_was, nx->shape, (ndim + 2) * sizeof(size_t));
    x_size = nx->size;

    // required parameter
    int_mode = (cudnnPoolingMode_t)NUM2INT(mode);
    cumo_cuda_cudnn_get_int_ary(int_kernel_size, kernel_size, ndim, 0);
    // default to kernel_size
    if (stride == Qnil) {
        memcpy(int_stride, int_kernel_size, sizeof(int) * ndim);
    } else {
        cumo_cuda_cudnn_get_int_ary(int_stride, stride, ndim, 0);
    }
    // default to 0
    cumo_cuda_cudnn_get_int_ary(int_pad, pad, ndim, 0);

    x_shape = x_shape_was;

    {
        size_t *y_shape = y_shape_was;
        // out_shape = (batch_size, num_channels, out_1, out_2, ..., out_N)
        y_shape[0] = x_shape[0];
        y_shape[1] = x_shape[1];
        for (size_t i = 0; i < ndim; ++i) {
            y_shape[i + 2] = cumo_cuda_cudnn_GetConvOutDim(
                    x_shape[i + 2], int_kernel_size[i], int_stride[i], int_pad[i]);
        }
        if (y == Qnil) {
            y = cumo_na_new(cT, ndim + 2, y_shape);
        }
        else {
            cumo_cuda_cudnn_check_output(y, cT, ndim + 2, y_shape);
        }
    }

    x_cont = cumo_na_as_contiguous_array(x);

    y_size = 1;
    for (size_t i = 0; i < ndim + 2; ++i) { y_size *= y_shape_was[i]; }
    // Every argument is given its buffer first: that runs allocate, which is
    // Ruby, and Ruby is free to take the buffer of another argument.
    cumo_na_arg_ready(x_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(y, CUMO_NA_ARG_WRITE);

    handle = cumo_cuda_cudnn_handle();

    // Then the pointers, with no Ruby left to run. The descriptors and the
    // algorithm cache key are built from these shapes after the Ruby, and the
    // key reads as many dimensions as the call was set up with.
    cumo_na_arg_check_shape(x_cont, ndim + 2, x_shape_was, "x");
    cumo_na_arg_check_shape(y, ndim + 2, y_shape_was, "y");
    x_cont_ptr = cumo_na_arg_pointer(x_cont, CUMO_NA_ARG_READ, "x", x_size);
    y_ptr = cumo_na_arg_pointer(y, CUMO_NA_ARG_WRITE, "y", y_size);

    status = cumo_cuda_cudnn_CreateTensorDescriptor(&x_desc, x_cont, cudnn_dtype);
    if (status != CUDNN_STATUS_SUCCESS) goto POLLING_FORWARD_ERROR;
    status = cumo_cuda_cudnn_CreateTensorDescriptor(&y_desc, y, cudnn_dtype);
    if (status != CUDNN_STATUS_SUCCESS) goto POLLING_FORWARD_ERROR;
    status = cumo_cuda_cudnn_CreatePoolingDescriptor(&pool_desc, int_mode, ndim, int_kernel_size, int_stride, int_pad);
    if (status != CUDNN_STATUS_SUCCESS) goto POLLING_FORWARD_ERROR;

    status = cudnnPoolingForward(
            handle,
            pool_desc,
            (void*)&alpha,
            x_desc,
            (void*)x_cont_ptr,
            (void*)&beta,
            y_desc,
            (void*)y_ptr);
    if (status != CUDNN_STATUS_SUCCESS) goto POLLING_FORWARD_ERROR;

POLLING_FORWARD_ERROR:
    if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
    if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
    if (pool_desc) cudnnDestroyPoolingDescriptor(pool_desc);
    cumo_cuda_cudnn_check_status(status);

    return y;
}

#endif // CUDNN_FOUND
