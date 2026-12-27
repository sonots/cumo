//<% with_index = name == 'map_with_index' %>
static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    size_t  i;
    char   *p1, *p2;
    ssize_t s1, s2;
    size_t *idx1, *idx2;
    dtype x;
    // In place, a view that visits an element twice reads what it wrote the
    // first time, so the copy the elements are read from takes the write too,
    // after the element read next was copied again.
    int own = lp->args[0].value == lp->args[1].value;
    // An array of its own is written in host memory, and copied after the loop.
    int existing = cumo_na_ndloop_writes_existing(lp);
    //<% if with_index %>
    VALUE *a;
    size_t *c;
    int nd, md;

    c = (size_t*)(lp->opt_ptr);
    cumo_na_with_index_dims(lp->ndim, &nd, &md);
    a = ALLOCA_N(VALUE,md);
    c[nd] = 0;
    //<% end %>

    CUMO_INIT_COUNTER(lp, i);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    idx2 = cumo_na_ndloop_host_index(lp, 1);

    while (i--) {
        char *src = idx1 ? p1 + *idx1++ : p1;
        char *dst = idx2 ? p2 + *idx2++ : p2;

        x = *(dtype*)src;
        //<% if with_index %>
        x = m_num_to_data(cumo_na_yield_with_index(m_data_to_num(x),c,a,nd,md));
        c[nd]++;
        //<% else %>
        x = m_num_to_data(rb_yield(m_data_to_num(x)));
        //<% end %>
        if (!idx1) p1 += s1;
        if (!idx2) p2 += s2;
        //<% if is_object %>
        *(dtype*)dst = x;
        //<% else %>
        if (i) cumo_na_ndloop_refresh_next(lp, idx1 ? p1 + *idx1 : p1, sizeof(dtype));
        if (own) *(dtype*)src = x;
        if (existing) {
            cumo_na_ndloop_write_element(lp, dst, &x, sizeof(dtype));
        } else {
            *(dtype*)dst = x;
        }
        //<% end %>
    }
}

//<% if with_index %>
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
//<% else %>
/*
  <%=description%>
  @overload <%=name%>
    @return [Cumo::<%=class_name%>]
*/
//<% end %>
static VALUE
<%=c_func(0)%>(VALUE self)
{
    cumo_ndfunc_arg_in_t ain[1] = {{Qnil,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{cT,0}};
    //<% if is_object %>
    // The objects stay in the array, where the GC finds them.
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_HOST_READ|CUMO_NDF_HOST_STEPS, 1,1, ain,aout};
    //<% else %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_HOST_READ|CUMO_NDF_HOST_STEPS|CUMO_NDF_HOST_WRITE, 1,1, ain,aout};

    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>");
    //<% end %>
    //<% if with_index %>
    return cumo_na_ndloop_with_index(&ndf, 1, self);
    //<% else %>
    return cumo_na_ndloop(&ndf, 1, self);
    //<% end %>
}
