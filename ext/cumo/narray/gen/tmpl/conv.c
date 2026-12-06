// The stub comes first so that the function yard documents is the one below.
#ifndef CUDNN_FOUND
#include "cumo/cuda/cudnn.h"

static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    rb_raise(cumo_cuda_eCUDNNError, "cuDNN is not available");
}
#else // CUDNN_FOUND


// Everything here holds a descriptor or the workspace, and the two allocations
// below raise on their own when the device is full.
static VALUE
<%=c_iter%>_run(VALUE v)
{
    cumo_cuda_cudnn_conv_run_t *r = (cumo_cuda_cudnn_conv_run_t*)v;
    cudnnDataType_t cudnn_dtype = <%= cudnn_dtype %>;
    <%=cudnn_scalar_t%> alpha = 1;
    <%=cudnn_scalar_t%> beta = 0;
    cudnnConvolutionFwdAlgoPerf_t perf_result;
    size_t workspace_size;

    r->status = cumo_cuda_cudnn_CreateTensorDescriptor(&r->held.x_desc, r->x_cont, cudnn_dtype);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;
    r->status = cumo_cuda_cudnn_CreateTensorDescriptor(&r->held.y_desc, r->y, cudnn_dtype);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;
    r->status = cumo_cuda_cudnn_CreateFilterDescriptor(&r->held.w_desc, r->w_cont, cudnn_dtype);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;
    r->status = cumo_cuda_cudnn_CreateConvolutionDescriptor(&r->held.conv_desc, r->ndim, r->int_stride, r->int_pad, <%=cudnn_compute_dtype%>, <%=cudnn_math_type%>);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;

    // auto tune
    r->status = cumo_cuda_cudnn_FindConvolutionForwardAlgorithm(
            &perf_result,
            r->handle,
            r->held.x_desc,
            r->x_cont,
            r->held.w_desc,
            r->w_cont,
            r->held.conv_desc,
            r->held.y_desc,
            r->y,
            cumo_cuda_cudnn_max_workspace_size(),
            r->int_stride,
            r->int_pad,
            r->ndim,
            cudnn_dtype);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;
    // The convolution needs the descriptor to name the math type the search
    // settled on, except where the descriptor refused tensor cores.
    r->status = cumo_cuda_cudnn_SetConvolutionMathTypeFromPerf(r->held.conv_desc, perf_result.mathType);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;

    // The search may look at algorithms needing up to max_workspace_size,
    // but only the one it picked has to be paid for.
    workspace_size = perf_result.memory;
    if (workspace_size > 0) r->held.workspace = cumo_cuda_runtime_malloc(workspace_size);
    r->status = cudnnConvolutionForward(
            r->handle,
            (void*)&alpha,
            r->held.x_desc,
            (void*)r->x_cont_ptr,
            r->held.w_desc,
            (void*)r->w_cont_ptr,
            r->held.conv_desc,
            perf_result.algo,
            (void*)r->held.workspace,
            workspace_size,
            (void*)&beta,
            r->held.y_desc,
            (void*)r->y_ptr);
    if (r->status != CUDNN_STATUS_SUCCESS) return Qnil;

    r->status = cumo_cuda_cudnn_AddBias(r, cudnn_dtype, &alpha);
    return Qnil;
}

// cover_all=true is not supported with CUDNN
// dilation > 1 is not supported yet
/*
  Convolves self with the filters w on cuDNN, as a convolution layer does.
  self is (batch, in_channels, d1, ..., dN) with N of 2 or 3, w is
  (out_channels, in_channels, k1, ..., kN), and the result is (batch,
  out_channels, o1, ..., oN), where each o is (d + 2 * pad - k) / stride + 1
  rounded down.

  @overload conv(w, b: nil, stride: 1, pad: 0, y: nil)
    @param [Cumo::<%=class_name%>] w  The filters.
    @param [Cumo::<%=class_name%>] b  A bias shaped [out_channels], added to each output channel.
    @param [Integer,Array<Integer>] stride  The stride, for every spatial axis or one per axis.
    @param [Integer,Array<Integer>] pad  The zero padding on both sides, for every spatial axis or one per axis.
    @param [Cumo::<%=class_name%>] y  A contiguous array of the shape of the result to write the result into and return.
    @return [Cumo::<%=class_name%>]
    @raise [Cumo::NArray::ShapeError] when the numbers of dimensions or the in_channels do not match.
    @raise [RuntimeError] when a filter is larger than the padded input.
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    cumo_cuda_cudnn_conv_run_t r;

    VALUE x=self, w, b, stride, pad, y;
    VALUE kw_hash = Qnil;
    ID kw_table[4] = {rb_intern("stride"), rb_intern("pad"), rb_intern("b"), rb_intern("y")};
    VALUE opts[4] = {Qundef, Qundef, Qundef, Qundef};

    size_t ndim;
    cumo_narray_t *nx, *nw;
    size_t *x_shape, *w_shape;
    size_t out_channels, batch_size;

    VALUE x_cont, w_cont;
    size_t x_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t w_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t y_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t x_size, w_size, y_size;
    int int_stride[CUMO_NA_MAX_DIMENSION];
    int int_pad[CUMO_NA_MAX_DIMENSION];

    memset(&r, 0, sizeof(r));
    rb_scan_args(argc, argv, "1:", &w, &kw_hash);
    rb_get_kwargs(kw_hash, kw_table, 0, 4, opts);
    stride = cumo_option_value(opts[0], Qnil);
    pad = cumo_option_value(opts[1], Qnil);
    b = cumo_option_value(opts[2], Qnil);
    y = cumo_option_value(opts[3], Qnil);

    CumoGetNArray(x, nx);
    CumoGetNArray(w, nw);

    CUMO_CHECK_DIM_EQ(nx->ndim, nw->ndim);
    CUMO_CHECK_NARRAY_TYPE(x, cT, "x");
    CUMO_CHECK_NARRAY_TYPE(w, cT, "w");
    if (nx->ndim - 2 < 2) {
        rb_raise(cumo_na_eShapeError, "CUDNN convolution requires number of spatial "
                "dimensions to be greater than or equal to 2, but %d", nx->ndim - 2);
    }
    ndim = nx->ndim - 2;  // Number of spatial dimensions

    // Reshaping an array xfrees its shape and leaves it holding another count,
    // and every conversion below is Ruby that can do it, so what the checks
    // run against is taken first and held to where the pointers are.
    memcpy(x_shape_was, nx->shape, (ndim + 2) * sizeof(size_t));
    memcpy(w_shape_was, nw->shape, (ndim + 2) * sizeof(size_t));
    x_size = nx->size;
    w_size = nw->size;
    x_shape = x_shape_was;
    w_shape = w_shape_was;

    cumo_cuda_cudnn_get_int_ary(int_stride, stride, ndim, 1);
    cumo_cuda_cudnn_get_int_ary(int_pad, pad, ndim, 0);
    batch_size = x_shape[0]; // x_shape = (batch_size, in_channels, d_1, d_2, ..., d_N)
    out_channels = w_shape[0]; // w.shape = (out_channels, in_channels, k_1, k_2, ..., k_N)
    if (x_shape[1] != w_shape[1]) {
        rb_raise(cumo_na_eShapeError, "x_shape[1]:%d does not match with w_shape[1]:%d",
                (int)x_shape[1], (int)w_shape[1]);
    }

    {
        size_t *y_shape = y_shape_was;
        // out_shape = (batch_size, out_channels, out_1, out_2, ..., out_N)
        y_shape[0] = batch_size;
        y_shape[1] = out_channels;
        for (size_t i = 0; i < ndim; ++i) {
            y_shape[i + 2] = cumo_cuda_cudnn_GetConvOutDim(
                    x_shape[i + 2], w_shape[i + 2], int_stride[i], int_pad[i]);
        }
        if (y == Qnil) {
            y = cumo_na_new(cT, ndim + 2, y_shape);
        }
        else {
            cumo_cuda_cudnn_check_output(y, cT, ndim + 2, y_shape);
        }
    }

    y_size = cumo_cuda_cudnn_shape_size(ndim + 2, y_shape_was);

    x_cont = cumo_na_as_contiguous_array(x);
    w_cont = cumo_na_as_contiguous_array(w);

    r.x_cont = x_cont;
    r.w_cont = w_cont;
    r.y = y;
    r.ndim = ndim;
    r.int_stride = int_stride;
    r.int_pad = int_pad;

    // Taking the bias runs Ruby, which can raise, so it is settled before the
    // ensure below has anything to give back.
    if (b != Qnil) {
        cumo_cuda_cudnn_check_input(b, cT, 1, &out_channels);
        r.b_cont = cumo_na_as_contiguous_array(b);
    }
    // Every argument is given its buffer first: that runs allocate, which is
    // Ruby, and Ruby is free to take the buffer of another argument.
    cumo_na_arg_ready(x_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(w_cont, CUMO_NA_ARG_READ);
    if (b != Qnil) { cumo_na_arg_ready(r.b_cont, CUMO_NA_ARG_READ); }
    cumo_na_arg_ready(y, CUMO_NA_ARG_WRITE);
    r.handle = cumo_cuda_cudnn_handle();
    // Then the pointers, with no Ruby left to run. The descriptors and the
    // algorithm cache key are built from these shapes after the Ruby, and the
    // key reads as many dimensions as the call was set up with.
    cumo_na_arg_check_shape(x_cont, ndim + 2, x_shape_was, "x");
    cumo_na_arg_check_shape(w_cont, ndim + 2, w_shape_was, "w");
    cumo_na_arg_check_shape(y, ndim + 2, y_shape_was, "y");
    if (b != Qnil) { cumo_na_arg_check_shape(r.b_cont, 1, &out_channels, "b"); }
    r.x_cont_ptr = cumo_na_arg_pointer(x_cont, CUMO_NA_ARG_READ, "x", x_size);
    r.w_cont_ptr = cumo_na_arg_pointer(w_cont, CUMO_NA_ARG_READ, "w", w_size);
    r.y_ptr = cumo_na_arg_pointer(y, CUMO_NA_ARG_WRITE, "y", y_size);
    if (b != Qnil) {
        r.b_cont_ptr = cumo_na_arg_pointer(r.b_cont, CUMO_NA_ARG_READ, "b", out_channels);
    }

    rb_ensure(<%=c_iter%>_run, (VALUE)&r, cumo_cuda_cudnn_release_conv_held, (VALUE)&r.held);
    RB_GC_GUARD(r.b_cont);
    cumo_cuda_cudnn_check_status(r.status);
    cumo_cuda_runtime_check_status(r.held.wait_status);

    return y;
}

#endif // CUDNN_FOUND
