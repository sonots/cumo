// The items below index an output whose length an earlier scan of the same
// array fixed. Ruby code can run in between, so the bound is rechecked.
static inline void
<%=c_func%>_check_item(size_t x, size_t n)
{
    if (x >= n) {
        rb_raise(rb_eIndexError,
                 "item %"SZF"u is out of range of the output(size:%"SZF"u)", x, n);
    }
}

// ------- Integer count without weights -------
<%
[32,64].each do |bits|
   cnt_cT = "cumo_cUInt#{bits}"
   cnt_type = "u_int#{bits}_t"
%>
void <%="cumo_#{c_iter}_#{bits}_kernel_launch"%>(char *p1, ssize_t s1, size_t *idx1, uint64_t count, char *p2, ssize_t s2, uint64_t n, int *oor, size_t *item);

static void
<%=c_iter%>_<%=bits%>(cumo_na_loop_t *const lp)
{
    size_t   i, n;
    char    *p1, *p2;
    ssize_t  s1, s2;
    size_t  *idx1;
    int     *oor;
    size_t  *item;

    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR(lp, 1, p2, s2);
    i = lp->args[0].shape[0];
    n = lp->args[1].shape[0];

    // The flag is reset before the loop and read after it, so a multi-row input
    // costs one synchronization rather than one per row.
    oor = cumo_cuda_runtime_error_flag_ptr();
    item = cumo_cuda_runtime_error_item_ptr();
    <%="cumo_#{c_iter}_#{bits}_kernel_launch"%>(p1,s1,idx1,i,p2,s2,n,oor,item);
}

static VALUE
<%=c_func%>_<%=bits%>(VALUE self, size_t length)
{
    size_t shape_out[1] = {length};
    cumo_ndfunc_arg_in_t ain[1] = {{cT,1}};
    cumo_ndfunc_arg_out_t aout[1] = {{<%=cnt_cT%>,1,shape_out}};
    cumo_ndfunc_t ndf = {<%=c_iter%>_<%=bits%>, CUMO_NO_LOOP|CUMO_NDF_STRIDE_LOOP|CUMO_NDF_INDEX_LOOP,
                    1, 1, ain, aout};
    int *oor = cumo_cuda_runtime_error_flag_new();
    size_t *item = cumo_cuda_runtime_error_item_new();
    VALUE v = cumo_na_ndloop(&ndf, 1, self);

    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>_<%=bits%>", "<%=type_name%>");
    if (cumo_cuda_runtime_error_flag_get(oor)) {
        <%=c_func%>_check_item(*item, length);
    }
    return v;
}
<% end %>
// ------- end of Integer count without weights -------

// ------- Float count with weights -------
<%
[["SF","float"],
 ["DF","double"]].each do |fn,cnt_type|
  cnt_cT = "cumo_c#{fn}loat"
  fn = fn.downcase
%>
void <%="cumo_#{c_iter}_#{fn}_kernel_launch"%>(char *p1, ssize_t s1, char *p2, ssize_t s2, uint64_t count, char *p3, ssize_t s3, uint64_t n, int *oor, size_t *item);

static void
<%=c_iter%>_<%=fn%>(cumo_na_loop_t *const lp)
{
    size_t   i, n, m;
    char    *p1, *p2, *p3;
    ssize_t  s1, s2, s3;
    int     *oor;
    size_t  *item;

    CUMO_INIT_PTR(lp, 0, p1, s1);
    CUMO_INIT_PTR(lp, 1, p2, s2);
    CUMO_INIT_PTR(lp, 2, p3, s3);
    i = lp->args[0].shape[0];
    m = lp->args[1].shape[0];
    n = lp->args[2].shape[0];

    if (i != m) {
        rb_raise(cumo_na_eShapeError,
                 "size mismatch along last axis between self and weight");
    }

    oor = cumo_cuda_runtime_error_flag_ptr();
    item = cumo_cuda_runtime_error_item_ptr();
    <%="cumo_#{c_iter}_#{fn}_kernel_launch"%>(p1,s1,p2,s2,i,p3,s3,n,oor,item);
}

static VALUE
<%=c_func%>_<%=fn%>(VALUE self, VALUE weight, size_t length)
{
    size_t shape_out[1] = {length};
    cumo_ndfunc_arg_in_t ain[2] = {{cT,1},{<%=cnt_cT%>,1}};
    cumo_ndfunc_arg_out_t aout[1] = {{<%=cnt_cT%>,1,shape_out}};
    cumo_ndfunc_t ndf = {<%=c_iter%>_<%=fn%>, CUMO_NO_LOOP|CUMO_NDF_STRIDE_LOOP,
                    2, 1, ain, aout};
    int *oor = cumo_cuda_runtime_error_flag_new();
    size_t *item = cumo_cuda_runtime_error_item_new();
    VALUE v = cumo_na_ndloop(&ndf, 2, self, weight);

    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>_<%=fn%>", "<%=type_name%>");
    if (cumo_cuda_runtime_error_flag_get(oor)) {
        <%=c_func%>_check_item(*item, length);
    }
    return v;
}
<% end %>
// ------- end of Float count with weights -------

// Reductions hand back the 0-dimensional NArray rather than a Ruby numeric, to
// avoid a device synchronization. The length below has to be a host value.
static VALUE
<%=c_func%>_extract(VALUE v)
{
    if (rb_obj_is_kind_of(v, cT)) {
        return <%=type_name%>_extract_cpu(v);
    }
    return v;
}

/*
  Count the number of occurrences of each non-negative integer value.
  Only Integer-types has this method.

  @overload <%=name%>(weight = nil, minlength: 0)
    @param [Cumo::SFloat,Cumo::DFloat,Array] weight (optional) Array of
      float values. Its size along last axis should be same as that of self.
    @param [Integer] minlength (keyword, optional) Minimum size along
      last axis for the output array. nil is not accepted.
    @return [Cumo::UInt32,Cumo::UInt64,Cumo::SFloat,Cumo::DFloat]
      Returns Float NArray if weight array is supplied. Otherwise it returns
      a UInt64 if the output or the last axis of self is longer than
      2**32 - 1, and a UInt32 otherwise.
  @example
    Cumo::Int32[0..4].bincount
    # => Cumo::UInt32#shape=[5]
    #    [1, 1, 1, 1, 1]

    Cumo::Int32[0, 1, 1, 3, 2, 1, 7].bincount
    # => Cumo::UInt32#shape=[8]
    #    [1, 3, 1, 1, 0, 0, 0, 1]

    x = Cumo::Int32[0, 1, 1, 3, 2, 1, 7, 23]
    x.bincount.size == x.max+1
    # => true

    w = Cumo::DFloat[0.3, 0.5, 0.2, 0.7, 1.0, -0.6]
    x = Cumo::Int32[0, 1, 1, 2, 2, 2]
    x.bincount(w)
    # => Cumo::DFloat#shape=[3]
    #    [0.3, 0.7, 1.1]

*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *argv, VALUE self)
{
    VALUE weight=Qnil, kw=Qnil;
    VALUE opts[1] = {Qundef};
    VALUE v, wclass;
    ID table[1] = {cumo_id_minlength};
    size_t length, minlength;

    rb_scan_args(argc, argv, "01:", &weight, &kw);
    rb_get_kwargs(kw, table, 0, 1, opts);

    // Both conversions run Ruby code that can write to self, so they go before
    // the scan that sizes the output rather than after it.
    minlength = 0;
    if (opts[0] != Qundef) {
        minlength = NUM2SIZET(opts[0]);
    }
    if (!NIL_P(weight) && rb_obj_class(weight) != cumo_cSFloat) {
        weight = rb_funcall(cumo_cDFloat, rb_intern("cast"), 1, weight);
    }

  <% if is_unsigned %>
    v = <%=c_func%>_extract(<%=type_name%>_max(0,0,self));
    length = NUM2SIZET(v);
    if (length == SIZE_MAX) {
        rb_raise(rb_eRangeError,
                 "maximum item %"SZF"u is too large to size the output", length);
    }
    length += 1;
  <% else %>
    v = <%=type_name%>_minmax(0,0,self);
    if (m_num_to_data(<%=c_func%>_extract(RARRAY_AREF(v,0))) < 0) {
        rb_raise(rb_eArgError,"array items must be non-negative");
    }
    v = <%=c_func%>_extract(RARRAY_AREF(v,1));
    length = NUM2SIZET(v) + 1;
  <% end %>

    if (minlength > length) {
        length = minlength;
    }

    if (NIL_P(weight)) {
        // A bin counts at most every element of its row, so a row longer
        // than UINT32_MAX can overflow a UInt32 count even with one bin.
        cumo_narray_t *na;
        size_t row;
        CumoGetNArray(self, na);
        row = CUMO_NA_NDIM(na) > 0 ? CUMO_NA_SHAPE(na)[CUMO_NA_NDIM(na) - 1] : CUMO_NA_SIZE(na);
        if (length > UINT32_MAX || row > UINT32_MAX) {
            return <%=c_func%>_64(self, length);
        } else {
            return <%=c_func%>_32(self, length);
        }
    } else {
        wclass = rb_obj_class(weight);
        if (wclass == cumo_cSFloat) {
            return <%=c_func%>_sf(self, weight, length);
        } else {
            return <%=c_func%>_df(self, weight, length);
        }
    }
}
