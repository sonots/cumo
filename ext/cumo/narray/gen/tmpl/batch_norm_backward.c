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

    cumo_narray_t *nx, *ngamma;
    size_t *x_shape, *gamma_shape;
    size_t x_ndim, gamma_ndim;

    VALUE x_cont, gamma_cont, gy_cont;
    size_t x_size, gamma_size, gy_size, gx_size, ggamma_size, gbeta_size;
    size_t x_shape_was[CUMO_NA_MAX_DIMENSION];
    size_t x_ndim_was;
    size_t mean_size = 0, inv_std_size = 0;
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
    x_shape = nx->shape;
    gamma_ndim = ngamma->ndim;
    gamma_shape = ngamma->shape;

    {
        cumo_narray_t *ngy, *nmean, *ninv_std;
        cumo_cuda_cudnn_shape_t reduced_shape = cumo_cuda_cudnn_ReduceShape(x_ndim, x_shape, axis_ndim, int_axis, 1);
        size_t reduced_total_size = cumo_cuda_cudnn_GetTotalSize(&reduced_shape);

        cumo_cuda_cudnn_check_reduced_size(reduced_total_size, x_ndim, x_shape);

        CumoGetNArray(gy, ngy);
        CUMO_CHECK_SIZE_EQ(nx->size, ngy->size);

        CUMO_CHECK_SIZE_EQ(ngamma->size, reduced_total_size);
        if (mean != Qnil) {
            CumoGetNArray(mean, nmean);
            CUMO_CHECK_SIZE_EQ(nmean->size, reduced_total_size);
        }
        if (inv_std != Qnil) {
            CumoGetNArray(inv_std, ninv_std);
            CUMO_CHECK_SIZE_EQ(ninv_std->size, reduced_total_size);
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

    // The descriptors below are built from x's shape after the Ruby, and cuDNN
    // sizes every parameter array from the channels it finds there, so the
    // shape is held to the one the parameters were checked against.
    x_ndim_was = (size_t)CUMO_RNARRAY_NDIM(x_cont);
    memcpy(x_shape_was, CUMO_RNARRAY_SHAPE(x_cont), x_ndim_was * sizeof(size_t));
    // What the shapes above were checked as, before the Ruby below can leave
    // an array holding fewer elements.
    x_size = CUMO_RNARRAY_SIZE(x_cont);
    gamma_size = CUMO_RNARRAY_SIZE(gamma_cont);
    gy_size = CUMO_RNARRAY_SIZE(gy_cont);
    gx_size = CUMO_RNARRAY_SIZE(gx);
    ggamma_size = CUMO_RNARRAY_SIZE(ggamma);
    gbeta_size = CUMO_RNARRAY_SIZE(gbeta);
    if (mean != Qnil) { mean_size = CUMO_RNARRAY_SIZE(mean); }
    if (inv_std != Qnil) { inv_std_size = CUMO_RNARRAY_SIZE(inv_std); }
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

    mode = cumo_cuda_cudnn_GetBatchNormMode(axis_ndim, int_axis);
    handle = cumo_cuda_cudnn_handle();

    // Then the pointers, with no Ruby left to run.
    cumo_na_arg_check_shape(x_cont, x_ndim_was, x_shape_was, "x");
    x_cont_ptr = cumo_na_arg_pointer(x_cont, CUMO_NA_ARG_READ, "x", x_size);
    gamma_cont_ptr = cumo_na_arg_pointer(gamma_cont, CUMO_NA_ARG_READ, "gamma", gamma_size);
    gy_cont_ptr = cumo_na_arg_pointer(gy_cont, CUMO_NA_ARG_READ, "gy", gy_size);
    gx_ptr = cumo_na_arg_pointer(gx, CUMO_NA_ARG_WRITE, "gx", gx_size);
    ggamma_ptr = cumo_na_arg_pointer(ggamma, CUMO_NA_ARG_WRITE, "ggamma", ggamma_size);
    gbeta_ptr = cumo_na_arg_pointer(gbeta, CUMO_NA_ARG_WRITE, "gbeta", gbeta_size);
    if (mean != Qnil) {
        mean_ptr = cumo_na_arg_pointer(mean, CUMO_NA_ARG_READ, "mean", mean_size);
    }
    if (inv_std != Qnil) {
        inv_std_ptr = cumo_na_arg_pointer(inv_std, CUMO_NA_ARG_READ, "inv_std", inv_std_size);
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
