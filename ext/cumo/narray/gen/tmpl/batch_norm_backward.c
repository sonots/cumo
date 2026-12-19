<% param_class = cudnn_param_class == "cT" ? class_name : "SFloat" %>
// The stub comes first so that the function yard documents is the one below.
#ifndef CUDNN_FOUND
#include "cumo/cuda/cudnn.h"

static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    rb_raise(cumo_cuda_eCUDNNError, "cuDNN is not available");
}
#else // CUDNN_FOUND


/*
  The gradients of batch_norm, on cuDNN. self is the input of batch_norm and
  gy the gradient of its result. mean and inv_std are given together, as
  batch_norm wrote them, or both left out to have cuDNN compute them again.

  @overload batch_norm_backward(gamma, gy, mean: nil, inv_std: nil, eps: 2e-5, axis: [0], gx: nil, ggamma: nil, gbeta: nil)
    @param [Cumo::<%=param_class%>] gamma  The scale given to batch_norm.
    @param [Cumo::<%=class_name%>] gy  The gradient of the result of batch_norm.
    @param [Cumo::<%=param_class%>] mean  The mean that batch_norm wrote.
    @param [Cumo::<%=param_class%>] inv_std  The inv_std that batch_norm wrote.
    @param [Float] eps  The eps given to batch_norm.
    @param [Array<Integer>] axis  The axis given to batch_norm.
    @param [Cumo::<%=class_name%>] gx  A contiguous array of the shape of self to write the gradient of self into.
    @param [Cumo::<%=param_class%>] ggamma  An array of the shape of gamma to write the gradient of gamma into.
    @param [Cumo::<%=param_class%>] gbeta  An array of the shape of gamma to write the gradient of beta into.
    @return [Array] [gx, ggamma, gbeta], where gx is a Cumo::<%=class_name%> and the other two are Cumo::<%=param_class%>.
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    cudnnDataType_t cudnn_dtype = <%= cudnn_dtype %>;
    cudnnStatus_t status = 0;
    cudnnHandle_t handle = 0;
    <%=cudnn_scalar_t%> coef_one = 1;
    <%=cudnn_scalar_t%> coef_zero = 0;

    VALUE x=self, gamma, gy, mean, inv_std, eps, axis, gx, ggamma, gbeta;
    VALUE kw_hash = Qnil;
    ID kw_table[] = {
        rb_intern("mean"),
        rb_intern("inv_std"),
        rb_intern("eps"),
        rb_intern("axis"),
        rb_intern("gx"),
        rb_intern("ggamma"),
        rb_intern("gbeta")
    };
    VALUE opts[] = {Qundef, Qundef, Qundef, Qundef, Qundef, Qundef, Qundef};

    cumo_narray_t *nx, *ngamma, *ngy;
    size_t x_ndim, gamma_ndim, gy_ndim;

    VALUE x_cont, gamma_cont, gy_cont;
    size_t x_shape[CUMO_NA_MAX_DIMENSION];
    size_t gamma_shape[CUMO_NA_MAX_DIMENSION];
    size_t gy_shape[CUMO_NA_MAX_DIMENSION];
    size_t param_size;
    cudnnTensorDescriptor_t x_desc = 0;
    cudnnTensorDescriptor_t bn_desc = 0;
    char *x_cont_ptr, *gamma_cont_ptr, *gy_cont_ptr, *gx_ptr, *ggamma_ptr, *gbeta_ptr;

    cudnnBatchNormMode_t mode;

    // default values
    char *mean_ptr=NULL;
    char *inv_std_ptr=NULL;
    double double_eps = 2e-5;
    int int_axis[CUMO_NA_MAX_DIMENSION] = {0};
    size_t axis_ndim = 1;

    rb_scan_args(argc, argv, "2:", &gamma, &gy, &kw_hash);
    rb_get_kwargs(kw_hash, kw_table, 0, 7, opts);
    mean = cumo_option_value(opts[0], Qnil);
    inv_std = cumo_option_value(opts[1], Qnil);
    eps = cumo_option_value(opts[2], Qnil);
    axis = cumo_option_value(opts[3], Qnil);
    gx = cumo_option_value(opts[4], Qnil);
    ggamma = cumo_option_value(opts[5], Qnil);
    gbeta = cumo_option_value(opts[6], Qnil);

    if (eps != Qnil) {
        double_eps = NUM2DBL(eps);
    }
    if (axis != Qnil) {
        axis_ndim = cumo_cuda_cudnn_get_int_axis(int_axis, axis);
    }

    CumoGetNArray(x, nx);
    CumoGetNArray(gamma, ngamma);
    x_ndim = nx->ndim;
    cumo_cuda_cudnn_check_axis(axis_ndim, int_axis, x_ndim);
    // Reshaping an array xfrees its shape and leaves it holding another count,
    // and the Ruby below is free to do that to any argument, so what the
    // checks run against is taken before any of it runs.
    memcpy(x_shape, nx->shape, x_ndim * sizeof(size_t));
    gamma_ndim = ngamma->ndim;
    memcpy(gamma_shape, ngamma->shape, gamma_ndim * sizeof(size_t));
    CumoGetNArray(gy, ngy);
    gy_ndim = (size_t)ngy->ndim;
    memcpy(gy_shape, ngy->shape, gy_ndim * sizeof(size_t));

    {
        cumo_narray_t *nmean, *ninv_std;
        cumo_cuda_cudnn_shape_t reduced_shape = cumo_cuda_cudnn_ReduceShape(x_ndim, x_shape, axis_ndim, int_axis, 1);

        param_size = cumo_cuda_cudnn_GetTotalSize(&reduced_shape);
        cumo_cuda_cudnn_check_reduced_size(param_size, x_ndim, x_shape);
        // before the parameters are held to the size this axis gives them
        mode = cumo_cuda_cudnn_GetBatchNormMode(x_ndim, axis_ndim, int_axis);

        CUMO_CHECK_SIZE_EQ(nx->size, ngy->size);

        CUMO_CHECK_SIZE_EQ(ngamma->size, param_size);
        if (mean != Qnil) {
            CumoGetNArray(mean, nmean);
            CUMO_CHECK_SIZE_EQ(nmean->size, param_size);
        }
        if (inv_std != Qnil) {
            CumoGetNArray(inv_std, ninv_std);
            CUMO_CHECK_SIZE_EQ(ninv_std->size, param_size);
        }
    }

    CUMO_CHECK_NARRAY_TYPE(x, cT, "x");
    cumo_cuda_cudnn_check_param_type(gamma, <%=cudnn_param_class%>, "gamma");
    CUMO_CHECK_NARRAY_TYPE(gy, cT, "gy");
    if (mean != Qnil) cumo_cuda_cudnn_check_param_type(mean, <%=cudnn_param_class%>, "mean");
    if (inv_std != Qnil) cumo_cuda_cudnn_check_param_type(inv_std, <%=cudnn_param_class%>, "inv_std");

    x_cont = cumo_na_as_contiguous_array(x);
    gamma_cont = cumo_na_as_contiguous_array(gamma);
    gy_cont = cumo_na_as_contiguous_array(gy);
    if (mean != Qnil && cumo_na_check_contiguous(mean) != Qtrue) {
        rb_raise(rb_eRuntimeError, "mean must be contiguous");
    }
    if (inv_std != Qnil && cumo_na_check_contiguous(inv_std) != Qtrue) {
        rb_raise(rb_eRuntimeError, "inv_std must be contiguous");
    }

    if (gx == Qnil) {
        gx = cumo_na_new(cT, x_ndim, x_shape);
    } else {
        cumo_cuda_cudnn_check_output(gx, cT, x_ndim, x_shape);
    }
    if (ggamma == Qnil) {
        ggamma = cumo_na_new(<%=cudnn_param_class%>, gamma_ndim, gamma_shape);
    } else {
        cumo_cuda_cudnn_check_output(ggamma, <%=cudnn_param_class%>, gamma_ndim, gamma_shape);
    }
    if (gbeta == Qnil) {
        gbeta = cumo_na_new(<%=cudnn_param_class%>, gamma_ndim, gamma_shape);
    } else {
        cumo_cuda_cudnn_check_output(gbeta, <%=cudnn_param_class%>, gamma_ndim, gamma_shape);
    }
    {
        VALUE outs[] = {gx, ggamma, gbeta};
        gy_cont = cumo_cuda_cudnn_keep_apart_or_in_place(gy_cont, gx);
        gy_cont = cumo_cuda_cudnn_keep_apart(gy_cont, outs + 1, 2);
        x_cont = cumo_cuda_cudnn_keep_apart(x_cont, outs, 3);
        gamma_cont = cumo_cuda_cudnn_keep_apart(gamma_cont, outs, 3);
        mean = cumo_cuda_cudnn_keep_apart(mean, outs, 3);
        inv_std = cumo_cuda_cudnn_keep_apart(inv_std, outs, 3);
    }

    // Every argument is given its buffer first: that runs allocate, which is
    // Ruby, and Ruby is free to take the buffer of another argument.
    cumo_na_arg_ready(x_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(gamma_cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(gy_cont, CUMO_NA_ARG_READ);
    if (mean != Qnil) { cumo_na_arg_ready(mean, CUMO_NA_ARG_READ); }
    if (inv_std != Qnil) { cumo_na_arg_ready(inv_std, CUMO_NA_ARG_READ); }
    cumo_na_arg_ready(gx, CUMO_NA_ARG_WRITE);
    cumo_na_arg_ready(ggamma, CUMO_NA_ARG_WRITE);
    cumo_na_arg_ready(gbeta, CUMO_NA_ARG_WRITE);

    handle = cumo_cuda_cudnn_handle();

    // Then the pointers, with no Ruby left to run. cuDNN sizes every parameter
    // from the channels it finds in x's shape, so x is held to the shape the
    // parameters were checked against.
    x_cont_ptr = cumo_na_arg_pointer_for_shape(x_cont, CUMO_NA_ARG_READ, "x", x_ndim, x_shape);
    gamma_cont_ptr = cumo_na_arg_pointer(gamma_cont, CUMO_NA_ARG_READ, "gamma", param_size);
    gy_cont_ptr = cumo_na_arg_pointer_for_shape(gy_cont, CUMO_NA_ARG_READ, "gy", gy_ndim, gy_shape);
    gx_ptr = cumo_na_arg_pointer_for_shape(gx, CUMO_NA_ARG_WRITE, "gx", x_ndim, x_shape);
    ggamma_ptr = cumo_na_arg_pointer_for_shape(ggamma, CUMO_NA_ARG_WRITE, "ggamma", gamma_ndim, gamma_shape);
    gbeta_ptr = cumo_na_arg_pointer_for_shape(gbeta, CUMO_NA_ARG_WRITE, "gbeta", gamma_ndim, gamma_shape);
    if (mean != Qnil) {
        mean_ptr = cumo_na_arg_pointer(mean, CUMO_NA_ARG_READ, "mean", param_size);
    }
    if (inv_std != Qnil) {
        inv_std_ptr = cumo_na_arg_pointer(inv_std, CUMO_NA_ARG_READ, "inv_std", param_size);
    }

    status = cumo_cuda_cudnn_CreateTensorDescriptor(&x_desc, x_cont, cudnn_dtype);
    if (status != CUDNN_STATUS_SUCCESS) goto BATCH_NORM_BACKWARD_ERROR;

    status = cumo_cuda_cudnn_CreateBNTensorDescriptor(&bn_desc, x_desc, mode);
    if (status != CUDNN_STATUS_SUCCESS) goto BATCH_NORM_BACKWARD_ERROR;
    // cuDNN derives the parameter descriptor as float for a half x and as x's
    // own type otherwise, and the checks above hold every parameter to exactly
    // that class, so none of them needs a cast.

    status = cudnnBatchNormalizationBackward(
            handle,
            mode,
            (void*)&coef_one,
            (void*)&coef_zero,
            (void*)&coef_one,
            (void*)&coef_zero,
            x_desc,
            x_cont_ptr,
            x_desc,
            gy_cont_ptr,
            x_desc,
            gx_ptr,
            bn_desc,
            gamma_cont_ptr,
            ggamma_ptr,
            gbeta_ptr,
            double_eps,
            mean_ptr,
            inv_std_ptr);
    if (status != CUDNN_STATUS_SUCCESS) goto BATCH_NORM_BACKWARD_ERROR;

BATCH_NORM_BACKWARD_ERROR:
    if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
    if (bn_desc) cudnnDestroyTensorDescriptor(bn_desc);
    cumo_cuda_cudnn_check_status(status);

    {
        VALUE ret = rb_ary_new2(3);
        rb_ary_push(ret, gx);
        rb_ary_push(ret, ggamma);
        rb_ary_push(ret, gbeta);
        return ret;
    }
}

#endif // CUDNN_FOUND
