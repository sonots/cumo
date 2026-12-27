<% if type_name == 'robject' || name == 'map' %>
<% else %>
void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_iarray_t* a2, cumo_na_indexer_t* indexer, int* divzero);
<% end %>

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    <% if type_name == 'robject' || name == 'map' %>
    size_t  n;
    char   *p1, *p2;
    ssize_t s1, s2;
    size_t *idx1, *idx2;

    CUMO_INIT_COUNTER(lp, n);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    idx1 = cumo_na_ndloop_host_index(lp, 0);
    idx2 = cumo_na_ndloop_host_index(lp, 1);
    {
        size_t i;
        dtype x;
        <% if name == 'map' %>
        // RObject data is host memory, which no loop stages and no kernel touches.
        int managed = <%= type_name == 'robject' ? '0' : '1' %>;
        int counts = <%= type_name == 'robject' ? '0' : 'cumo_na_ndloop_writes_existing(lp)' %>;
        if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
        <% else %>
        CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>");
        <% end %>
        if (idx1) {
            if (idx2) {
                for (i=0; i<n; i++) {
                    CUMO_GET_DATA_INDEX(p1,idx1,dtype,x);
                    x = m_<%=name%>(x);
                    <% if name == 'map' %>if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }<% end %>
                    CUMO_SET_DATA_INDEX(p2,idx2,dtype,x);
                    <% if name == 'map' %>if (counts) cumo_na_ndloop_wrote(lp);<% end %>
                }
            } else {
                for (i=0; i<n; i++) {
                    CUMO_GET_DATA_INDEX(p1,idx1,dtype,x);
                    x = m_<%=name%>(x);
                    <% if name == 'map' %>if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }<% end %>
                    CUMO_SET_DATA_STRIDE(p2,s2,dtype,x);
                    <% if name == 'map' %>if (counts) cumo_na_ndloop_wrote(lp);<% end %>
                }
            }
        } else {
            if (idx2) {
                for (i=0; i<n; i++) {
                    CUMO_GET_DATA_STRIDE(p1,s1,dtype,x);
                    x = m_<%=name%>(x);
                    <% if name == 'map' %>if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }<% end %>
                    CUMO_SET_DATA_INDEX(p2,idx2,dtype,x);
                    <% if name == 'map' %>if (counts) cumo_na_ndloop_wrote(lp);<% end %>
                }
            } else {
                //<% if need_align %>
                if (cumo_is_aligned(p1,sizeof(dtype)) &&
                    cumo_is_aligned(p2,sizeof(dtype)) ) {
                    if (s1 == sizeof(dtype) &&
                        s2 == sizeof(dtype) ) {
                        for (i=0; i<n; i++) {
                            <% if name == 'map' %>
                            x = m_<%=name%>(((dtype*)p1)[i]);
                            if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
                            ((dtype*)p2)[i] = x;
                            if (counts) cumo_na_ndloop_wrote(lp);
                            <% else %>
                            ((dtype*)p2)[i] = m_<%=name%>(((dtype*)p1)[i]);
                            <% end %>
                        }
                        return;
                    }
                    if (cumo_is_aligned_step(s1,sizeof(dtype)) &&
                        cumo_is_aligned_step(s2,sizeof(dtype)) ) {
                        //<% end %>
                        for (i=0; i<n; i++) {
                            <% if name == 'map' %>
                            x = m_<%=name%>(*(dtype*)p1);
                            if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }
                            *(dtype*)p2 = x;
                            if (counts) cumo_na_ndloop_wrote(lp);
                            <% else %>
                            *(dtype*)p2 = m_<%=name%>(*(dtype*)p1);
                            <% end %>
                            p1 += s1;
                            p2 += s2;
                        }
                        return;
                        //<% if need_align %>
                    }
                }
                for (i=0; i<n; i++) {
                    CUMO_GET_DATA_STRIDE(p1,s1,dtype,x);
                    x = m_<%=name%>(x);
                    <% if name == 'map' %>if (managed && cumo_cuda_runtime_sync_if_busy()) { CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>"); }<% end %>
                    CUMO_SET_DATA_STRIDE(p2,s2,dtype,x);
                    <% if name == 'map' %>if (counts) cumo_na_ndloop_wrote(lp);<% end %>
                }
                //<% end %>
            }
        }
    }
    <% else %>
    {
        cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
        cumo_na_iarray_t a2 = cumo_na_make_iarray(&lp->args[1]);
        cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

        //<% if is_int and name == 'reciprocal' %>
        int *divzero = cumo_cuda_runtime_error_flag_new();
        <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&a2,&indexer,divzero);
        CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>");
        if (cumo_cuda_runtime_error_flag_get(divzero)) {
            lp->err_type = rb_eZeroDivError;
        }
        //<% else %>
        <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&a2,&indexer,0);
        //<% end %>
    }
    <% end %>
}

/*
  <%=description%>
  @overload <%=op_map%>
    @return [Cumo::<%=class_name%>]
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    cumo_ndfunc_arg_in_t ain[1] = {{cT,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{cT,0}};
    //<% if type_name == 'robject' || name == 'map' %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP, 1,1, ain,aout};
    <% else %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_STRIDE_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ANY_ORDER, 1,1, ain,aout};
    <% end %>

    return cumo_na_ndloop(&ndf, 1, self);
}
