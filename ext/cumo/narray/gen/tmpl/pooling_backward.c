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
  The gradient of pooling_forward, on cuDNN. self is the input of
  pooling_forward, y its result and gy the gradient of y.

  @overload pooling_backward(mode, y, gy, kernel_size, stride: kernel_size, pad: 0, gx: nil)
    @param [Integer] mode  The mode given to pooling_forward.
    @param [Cumo::<%=class_name%>] y  The result of pooling_forward.
    @param [Cumo::<%=class_name%>] gy  The gradient of y.
    @param [Integer,Array<Integer>] kernel_size  The kernel_size given to pooling_forward.
    @param [Integer,Array<Integer>] stride  The stride, for every spatial axis or one per axis.
    @param [Integer,Array<Integer>] pad  The padding on both sides, for every spatial axis or one per axis. Max pooling and the average that excludes padding leave padded positions out, and the average that includes padding counts them as zeros.
    @param [Cumo::<%=class_name%>] gx  A contiguous array of the shape of self to write the result into and return.
    @return [Cumo::<%=class_name%>] the gradient, shaped like self.
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    cudnnDataType_t cudnn_dtype = <%= cudnn_dtype %>;
    cudnnStatus_t status = 0;
    cudnnHandle_t handle = 0;
    <%=cudnn_scalar_t%> alpha = 1;
    <%=cudnn_scalar_t%> beta = 0;

    VALUE x=self, y, gy, mode, kernel_size, stride, pad, gx;
    VALUE kw_hash = Qnil;
    ID kw_table[4] = {rb_intern("stride"), rb_intern("pad"), rb_intern("gx")};
    VALUE opts[4] = {Qundef, Qundef, Qundef};

    size_t ndim;
    cumo_narray_t *nx;
    size_t *x_shape;

    VALUE x_cont, y_cont, gy_cont;
    size_t x_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t y_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t x_size, y_size, gy_size, gx_size;
    cudnnTensorDescriptor_t x_desc = 0;
    cudnnTensorDescriptor_t y_desc = 0;
    cudnnPoolingDescriptor_t pool_desc = 0;
    char *x_cont_ptr, *y_cont_ptr, *gy_cont_ptr, *gx_ptr;

    cudnnPoolingMode_t int_mode;
    int int_kernel_size[CUMO_NA_MAX_DIMENSION];
    int int_stride[CUMO_NA_MAX_DIMENSION];
    int int_pad[CUMO_NA_MAX_DIMENSION];

    rb_scan_args(argc, argv, "4:", &mode, &y, &gy, &kernel_size, &kw_hash);
    rb_get_kwargs(kw_hash, kw_table, 0, 3, opts);
    stride = cumo_option_value(opts[0], Qnil);
    pad = cumo_option_value(opts[1], Qnil);
    gx = cumo_option_value(opts[2], Qnil);

    CumoGetNArray(x, nx);

    CUMO_CHECK_NARRAY_TYPE(x, cT, "x");
    if (nx->ndim - 2 < 2) {
        rb_raise(cumo_na_eShapeError, "cuDNN pooling requires number of spatial "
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
        // y and gy are both read through y_desc, which is built from one shape
        // and this class's dtype, so neither one's own length ever reaches
        // cuDNN. Require both to be the pooling output of x.
        size_t *y_shape = y_shape_was;
        y_shape[0] = x_shape[0];
        y_shape[1] = x_shape[1];
        for (size_t i = 0; i < ndim; ++i) {
            y_shape[i + 2] = cumo_cuda_cudnn_GetConvOutDim(
                    x_shape[i + 2], int_kernel_size[i], int_stride[i], int_pad[i]);
        }
        cumo_cuda_cudnn_check_input(y, cT, ndim + 2, y_shape);
        cumo_cuda_cudnn_check_input(gy, cT, ndim + 2, y_shape);
    }

    if (gx == Qnil) {
        gx = cumo_na_new(cT, ndim + 2, x_shape);
    }
    else {
        cumo_cuda_cudnn_check_output(gx, cT, ndim + 2, x_shape);
    }

    x_cont = cumo_na_as_contiguous_array(x);
    y_cont = cumo_na_as_contiguous_array(y);
    gy_cont = cumo_na_as_contiguous_array(gy);

    y_size = 1;
    for (size_t i = 0; i < ndim + 2; ++i) { y_size *= y_shape_was[i]; }
    gy_size = y_size;
    gx_size = x_size;
    // Every argument is given its buffer first: that runs allocate, which is
    // Ruby, and Ruby is free to take the buffer of another argument.
    cumo_na_arg_ready(x_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(y_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(gy_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(gx, CUMO_NA_ARG_WRITE);

    handle = cumo_cuda_cudnn_handle();

    // Then the pointers, with no Ruby left to run. The descriptors are built
    // from these shapes after the Ruby, and y and gy are both read through the
    // one y_cont gives, so neither one's own length ever reaches cuDNN.
    cumo_na_arg_check_shape(x_cont, ndim + 2, x_shape_was, "x");
    cumo_na_arg_check_shape(y_cont, ndim + 2, y_shape_was, "y");
    cumo_na_arg_check_shape(gy_cont, ndim + 2, y_shape_was, "gy");
    cumo_na_arg_check_shape(gx, ndim + 2, x_shape_was, "gx");
    x_cont_ptr = cumo_na_arg_pointer(x_cont, CUMO_NA_ARG_READ, "x", x_size);
    y_cont_ptr = cumo_na_arg_pointer(y_cont, CUMO_NA_ARG_READ, "y", y_size);
    gy_cont_ptr = cumo_na_arg_pointer(gy_cont, CUMO_NA_ARG_READ, "gy", gy_size);
    gx_ptr = cumo_na_arg_pointer(gx, CUMO_NA_ARG_WRITE, "gx", gx_size);

    status = cumo_cuda_cudnn_CreateTensorDescriptor(&x_desc, x_cont, cudnn_dtype);
    if (status != CUDNN_STATUS_SUCCESS) goto POOLING_BACKAWARD_ERROR;
    status = cumo_cuda_cudnn_CreateTensorDescriptor(&y_desc, y_cont, cudnn_dtype);
    if (status != CUDNN_STATUS_SUCCESS) goto POOLING_BACKAWARD_ERROR;
    status = cumo_cuda_cudnn_CreatePoolingDescriptor(&pool_desc, int_mode, ndim, int_kernel_size, int_stride, int_pad);
    if (status != CUDNN_STATUS_SUCCESS) goto POOLING_BACKAWARD_ERROR;

    status = cudnnPoolingBackward(
            handle,
            pool_desc,
            (void*)&alpha,
            y_desc,
            (void*)y_cont_ptr,
            y_desc,
            (void*)gy_cont_ptr,
            x_desc,
            (void*)x_cont_ptr,
            (void*)&beta,
            x_desc,
            (void*)gx_ptr);
    if (status != CUDNN_STATUS_SUCCESS) goto POOLING_BACKAWARD_ERROR;

POOLING_BACKAWARD_ERROR:
    if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
    if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
    if (pool_desc) cudnnDestroyPoolingDescriptor(pool_desc);
    cumo_cuda_cudnn_check_status(status);

    return gx;
}

#endif // CUDNN_FOUND
