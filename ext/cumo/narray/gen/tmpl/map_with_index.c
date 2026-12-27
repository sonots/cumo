static inline dtype
yield_map_with_index(dtype x, size_t *c, VALUE *a, int nd, int md)
{
    return m_num_to_data(cumo_na_yield_with_index(m_data_to_num(x),c,a,nd,md));
}

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    size_t  i;
    char   *p1, *p2;
    ssize_t s1, s2;
    size_t *idx1, *idx2;
    dtype x;
    VALUE *a;
    size_t *c;
    int nd, md;

    // In place, a view that visits an element twice reads what it wrote the
    // first time, so the copy the elements are read from takes the write too,
    // after the element read next was copied again.
    int own = lp->args[0].value == lp->args[1].value;
    int counts = cumo_na_ndloop_writes_existing(lp);
    // RObject data is host memory, which no kernel touches.
    int managed = <%= type_name == 'robject' ? '0' : '1' %>;

    c = (size_t*)(lp->opt_ptr);
    cumo_na_with_index_dims(lp->ndim, &nd, &md);
    a = ALLOCA_N(VALUE,md);

    CUMO_INIT_COUNTER(lp, i);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    idx2 = cumo_na_ndloop_host_index(lp, 1);

    if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }

    c[nd] = 0;
    if (idx1) {
        if (idx2) {
            for (; i--;) {
                char *q = p1 + *idx1;
                CUMO_GET_DATA_INDEX(p1,idx1,dtype,x);
                x = yield_map_with_index(x,c,a,nd,md);
                if (i) cumo_na_ndloop_refresh_next(lp, p1 + *idx1, sizeof(dtype));
                if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
                if (own) *(dtype*)q = x;
                CUMO_SET_DATA_INDEX(p2,idx2,dtype,x);
                if (counts) cumo_na_ndloop_wrote(lp);
                c[nd]++;
            }
        } else {
            for (; i--;) {
                char *q = p1 + *idx1;
                CUMO_GET_DATA_INDEX(p1,idx1,dtype,x);
                x = yield_map_with_index(x,c,a,nd,md);
                if (i) cumo_na_ndloop_refresh_next(lp, p1 + *idx1, sizeof(dtype));
                if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
                if (own) *(dtype*)q = x;
                CUMO_SET_DATA_STRIDE(p2,s2,dtype,x);
                if (counts) cumo_na_ndloop_wrote(lp);
                c[nd]++;
            }
        }
    } else {
        if (idx2) {
            for (; i--;) {
                char *q = p1;
                CUMO_GET_DATA_STRIDE(p1,s1,dtype,x);
                x = yield_map_with_index(x,c,a,nd,md);
                if (i) cumo_na_ndloop_refresh_next(lp, p1, sizeof(dtype));
                if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
                if (own) *(dtype*)q = x;
                CUMO_SET_DATA_INDEX(p2,idx2,dtype,x);
                if (counts) cumo_na_ndloop_wrote(lp);
                c[nd]++;
            }
        } else {
            for (; i--;) {
                char *q = p1;
                CUMO_GET_DATA_STRIDE(p1,s1,dtype,x);
                x = yield_map_with_index(x,c,a,nd,md);
                if (i) cumo_na_ndloop_refresh_next(lp, p1, sizeof(dtype));
                if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
                if (own) *(dtype*)q = x;
                CUMO_SET_DATA_STRIDE(p2,s2,dtype,x);
                if (counts) cumo_na_ndloop_wrote(lp);
                c[nd]++;
            }
        }
    }
}

/*
  Invokes the given block once for each element of self,
  passing that element and indices along each axis as parameters.
  Creates a new NArray containing the values returned by the block.
  Inplace option is allowed, i.e., `nary.inplace.map` overwrites `nary`.
  @overload <%=name%>
  For a block `{|x,i,j,...| ... }`,
  @yieldparam [<%= is_object ? 'Object' : 'Numeric' %>] x  an element
  @yieldparam [Integer] i,j,...  multitimensional indices
  @return [Cumo::NArray] mapped array
  @see #map
  @see #each_with_index
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    cumo_ndfunc_arg_in_t ain[1] = {{Qnil,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{cT,0}};
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_HOST_READ|CUMO_NDF_HOST_STEPS, 1,1, ain,aout};

    return cumo_na_ndloop_with_index(&ndf, 1, self);
}
