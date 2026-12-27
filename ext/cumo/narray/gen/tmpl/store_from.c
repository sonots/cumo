//<% unless c_iter.include? 'robject' %>
void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_iarray_t* a2, cumo_na_indexer_t* indexer);
void <%="cumo_#{c_iter}_stridx_kernel_launch"%>(cumo_na_iarray_stridx_t* a1, cumo_na_iarray_stridx_t* a2, cumo_na_indexer_t* indexer);
//<% end %>

//<% if from_robject? %>
static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    size_t  i;
    char   *p1, *p2;
    ssize_t s1, s2;
    size_t *idx2;
    <%=dtype%> x;
    dtype y;

    CUMO_INIT_COUNTER(lp, i);
    CUMO_INIT_PTR(lp, 0, p1, s1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    idx2 = cumo_na_ndloop_host_index(lp, 1);
    if (idx2) {
        for (; i--;) {
            CUMO_GET_DATA_INDEX(p2,idx2,<%=dtype%>,x);
            y = <%=macro%>(x);
            CUMO_SET_DATA_STRIDE(p1,s1,dtype,y);
        }
    } else {
        for (; i--;) {
            CUMO_GET_DATA_STRIDE(p2,s2,<%=dtype%>,x);
            y = <%=macro%>(x);
            CUMO_SET_DATA_STRIDE(p1,s1,dtype,y);
        }
    }
}

static VALUE <%=c_func(:nodef)%>(VALUE self, VALUE obj);

// Runs once, with the view held. A view can leave gaps, so a kernel stores the
// values, all of which have been converted by then.
static void
<%=c_iter%>_view(cumo_na_loop_t *const lp)
{
    VALUE *args = (VALUE*)lp->opt_ptr;
    VALUE v;
    cumo_narray_t *na;

    CumoGetNArray(args[0], na);
    v = cumo_na_new(cT, CUMO_NA_NDIM(na), CUMO_NA_SHAPE(na));
    <%=c_func(:nodef)%>(v, args[1]);
    <%=c_func_of_own_type%>(args[0], cumo_na_last_of_repeated(args[0], v));
}

static VALUE
<%=c_func(:nodef)%>(VALUE self, VALUE obj)
{
    cumo_ndfunc_arg_in_t ain[2] = {{CUMO_OVERWRITE,0},{Qnil,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP_NIP|CUMO_NDF_HOST_WRITE, 2, 0, ain, 0 };
    cumo_ndfunc_t ndf_view = { <%=c_iter%>_view, CUMO_FULL_LOOP_NIP|CUMO_NDF_INDEXER_LOOP, 2, 0, ain, 0 };
    VALUE args[2] = {self, obj};
    cumo_narray_t *na;

    CumoGetNArray(self, na);
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T) {
        cumo_na_ndloop3(&ndf_view, args, 2, self, obj);
    } else {
        cumo_na_ndloop(&ndf, 2, self, obj);
    }
    return self;
}
//<% else %>
static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    //<% if c_iter.include? 'robject' %>
    size_t  i, s1, s2;
    char   *p1, *p2;
    size_t *idx1, *idx2;

    CUMO_INIT_COUNTER(lp, i);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    idx1 = cumo_na_ndloop_host_index(lp, 0);
    //<% if stages_source? %>
    // HOST_READ has staged the source, index arrays and all.
    //<% else %>
    idx2 = cumo_na_ndloop_host_index(lp, 1);
    //<% end %>
    {
        <%=dtype%> x;
        dtype y;
        if (idx2) {
            if (idx1) {
                for (; i--;) {
                    CUMO_GET_DATA_INDEX(p2,idx2,<%=dtype%>,x);
                    y = <%=macro%>(x);
                    CUMO_SET_DATA_INDEX(p1,idx1,dtype,y);
                }
            } else {
                for (; i--;) {
                    CUMO_GET_DATA_INDEX(p2,idx2,<%=dtype%>,x);
                    y = <%=macro%>(x);
                    CUMO_SET_DATA_STRIDE(p1,s1,dtype,y);
                }
            }
        } else {
            if (idx1) {
                for (; i--;) {
                    CUMO_GET_DATA_STRIDE(p2,s2,<%=dtype%>,x);
                    y = <%=macro%>(x);
                    CUMO_SET_DATA_INDEX(p1,idx1,dtype,y);
                }
            } else {
                for (; i--;) {
                    CUMO_GET_DATA_STRIDE(p2,s2,<%=dtype%>,x);
                    y = <%=macro%>(x);
                    CUMO_SET_DATA_STRIDE(p1,s1,dtype,y);
                }
            }
        }
    }
    //<% else %>
    {
        cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

        if (cumo_na_loop_has_index(lp)) {
            cumo_na_iarray_stridx_t b1 = cumo_na_make_iarray_stridx(&lp->args[0]);
            cumo_na_iarray_stridx_t b2 = cumo_na_make_iarray_stridx(&lp->args[1]);

            <%="cumo_#{c_iter}_stridx_kernel_launch"%>(&b1,&b2,&indexer);
        } else {
            cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
            cumo_na_iarray_t a2 = cumo_na_make_iarray(&lp->args[1]);

            <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&a2,&indexer);
        }
    }
    //<% end %>
}

//<% if stages_source? %>
static VALUE <%=c_func_of_own_type%>(VALUE self, VALUE obj);

//<% end %>
static VALUE
<%=c_func(:nodef)%>(VALUE self, VALUE obj)
{
    cumo_ndfunc_arg_in_t ain[2] = {{CUMO_OVERWRITE,0},{Qnil,0}};
    //<% if stages_source? %>
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_HOST_READ, 2, 0, ain, 0 };

    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>");
    // Taking the pointer can run a redefined allocate, which may write the
    // source, so it goes before the wait and the copies.
    cumo_na_get_pointer_for_write(self);
    // The copy is ordered after the work of its own stream only, and another
    // one may still be writing the source.
    if (cumo_atomic_size_load(&cumo_cuda_streams_made)) {
        cumo_cuda_runtime_device_synchronize();
    }
    // HOST_READ copies the whole range a view spans, gaps and all.
    obj = cumo_na_as_contiguous_array(obj);
    if (cumo_na_ndloop_stages_rows(self, obj)) {
        return <%=c_func_of_own_type%>(self, cumo_na_dtype_cast(cT, obj));
    }
    //<% elsif c_iter.include? 'robject' %>
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP, 2, 0, ain, 0 };
    <% else %>
    // Without INDEXER_LOOP ndloop walks the outer dimensions itself and the
    // kernel runs once per row. INDEX_LOOP has to stay on too: staging an
    // indexed operand into a contiguous buffer costs a copy in each direction,
    // and the one of the destination is read back over by this very store.
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ANY_ORDER, 2, 0, ain, 0 };
    <% end %>

    cumo_na_ndloop(&ndf, 2, self, obj);
    return self;
}
//<% end %>
