#undef int_t
#define int_t uint64_t

void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_bit_reduction_arg_t* arg);

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    cumo_na_bit_reduction_arg_t arg = cumo_na_make_bit_reduction_arg(lp, 1);
    <%="cumo_#{c_iter}_kernel_launch"%>(&arg);
}

static VALUE
<%=c_func(-1)%>_cpu(int argc, VALUE *argv, VALUE self);

// The counts as an array of type, which is one of the 64 bit integers.
static VALUE
<%=c_func(-1)%>_as(VALUE type, int argc, VALUE *argv, VALUE self)
{
    VALUE v, reduce;
    cumo_narray_t *na;
    cumo_ndfunc_arg_in_t ain[2] = {{cT,0},{cumo_sym_reduce,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{type,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_STRIDE_LOOP_NIP|CUMO_NDF_FLAT_REDUCE|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_EMPTY_IDENTITY, 2, 1, ain, aout };

    CumoGetNArray(self,na);
    reduce = cumo_na_reduce_dimension(argc, argv, 1, &self, &ndf, 0);
    if (CUMO_NA_SIZE(na)==0) {
        // There are no bits to count either way.
        v = cumo_na_reduce_empty(self, reduce, type, CUMO_NDF_TEST(&ndf, CUMO_NDF_KEEP_DIM) != 0);
        rb_funcall(v, rb_intern("fill"), 1, INT2FIX(0));
    } else if (cumo_na_has_idx_p(self)) {
        // The reduction addresses its input by stride, so an index array
        // has to go first. cumo_na_copy moves whole bytes and a Bit element
        // is one bit, so the copy has to be this class's own.
        VALUE copy = <%=find_tmpl("copy").c_func%>(self);
        v = cumo_na_ndloop(&ndf, 2, copy, reduce);
    } else {
        v = cumo_na_ndloop(&ndf, 2, self, reduce);
    }
    return v;
}

/*
  Returns the number of bits.
  If argument is supplied, return Int-array counted along the axes.
  @overload <%=op_map%>(axis:nil, keepdims:false)
    <%= axis_param(:count) %>
    <%= keepdims_param %>
    @return [Cumo::UInt64, Cumo::Int64, Integer] compatible mode counts into
      a Cumo::Int64, or an Integer when the result is 0-dimensional.
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *argv, VALUE self)
{
    if (cumo_compatible_mode_enabled_p()) {
        return <%=c_func(-1)%>_cpu(argc, argv, self);
    }
    return <%=c_func(-1)%>_as(cumo_cUInt64, argc, argv, self);
}
