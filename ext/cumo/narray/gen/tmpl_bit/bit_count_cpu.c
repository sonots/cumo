/*
  Returns the number of bits.
  If argument is supplied, return Int-array counted along the axes.
  @overload <%=op_map%>(axis:nil, keepdims:false)
    <%= axis_param(:count) %>
    <%= keepdims_param %>
    @return [Integer,Cumo::Int64] an Integer when the result is 0-dimensional, and for an empty self.
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *argv, VALUE self)
{
    VALUE v;
    cumo_narray_t *na;

    CumoGetNArray(self,na);
    if (CUMO_NA_SIZE(na)==0) {
        return INT2FIX(0);
    }
    // A host read waits for the whole device under a stream of the caller's,
    // where another stream may still be writing the bits.
    if (cumo_cuda_stream_no_raise(NULL) != 0) {
        cumo_cuda_runtime_device_synchronize();
    }
    v = <%=c_func(-1).sub(/_cpu\z/, "_as")%>(cumo_cInt64, argc, argv, self);
    return rb_funcall(v,rb_intern("extract_cpu"),0);
}
