void cumo_bit_mask_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, size_t *out, cumo_na_bit_iarray_stridx_t *val, cumo_na_indexer_t *indexer, char *scratch);

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    where_opt_t *g = (where_opt_t*)(lp->opt_ptr);
    CUMO_BIT_DIGIT *a;
    size_t p;
    size_t n = bit_where_bits(&lp->args[0], g, &a, &p);
    // Only positions are taken from it, in bytes unless val is a Bit too.
    cumo_na_bit_iarray_stridx_t val = cumo_na_make_bit_iarray_stridx(&lp->args[1]);
    cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[1]);

    cumo_bit_mask_kernel_launch(a,p,n,(size_t*)g->idx[0],&val,&indexer,g->scratch);
}

#if   SIZEOF_VOIDP == 8
#define cIndex cumo_cInt64
#elif SIZEOF_VOIDP == 4
#define cIndex cumo_cInt32
#endif

/*
  Return subarray of argument masked with self bit array.
  @overload <%=op_map%>(array)
    @param [Cumo::NArray] array  narray to be masked.
    @return [Cumo::NArray]  view of masked array.
*/
static VALUE
<%=c_func(1)%>(VALUE mask, VALUE val)
{
    VALUE view;
    cumo_narray_data_t *nidx;
    cumo_narray_view_t *nv, *nv_val;
    cumo_narray_t      *na;
    size_t n;
    where_run_t r;
    cumo_ndfunc_arg_in_t ain[2] = {{Qnil,0},{Qnil,0}};
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 2, 0, ain, 0};

    // cast val to NArray
    if (!rb_obj_is_kind_of(val, cumo_cNArray)) {
        val = rb_funcall(cumo_cNArray, cumo_id_cast, 1, val);
    }
    // ndloop takes this pointer too, and for a lazily cast scalar taking it runs
    // allocate. Doing it here keeps that Ruby call before the shape check below.
    cumo_na_get_pointer_for_read(val);
    // shapes of mask and val must be same
    CumoGetNArray(val, na);
    bit_where_check_shape(mask, val);

    bit_where_compact(&r, &ndf, bit_where_pack(mask), val, cIndex, 1);
    n = CUMO_RNARRAY_SIZE(r.out[0]);

    view = cumo_na_s_allocate_view(rb_obj_class(val));
    cumo_na_copy_flags(val, view);
    CumoGetNArrayView(view, nv);
    cumo_na_setup_shape((cumo_narray_t*)nv, 1, &n);

    CumoGetNArrayData(r.out[0],nidx);
    nv->stridx = ZALLOC_N(cumo_stridx_t,1);
    // It told the GC of this buffer when it was allocated and, once its
    // pointer is taken, takes nothing back, so the view gives it back instead.
    cumo_na_index_adopt(nv,0,(size_t*)nidx->ptr,n);
    nidx->ptr = NULL;
    RB_GC_GUARD(r.out[0]);

    nv->offset = 0;
    cumo_na_index_check_stray(nv);

    switch(CUMO_NA_TYPE(na)) {
    case CUMO_NARRAY_DATA_T:
        nv->data = val;
        break;
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArrayView(val, nv_val);
        nv->data = nv_val->data;
        break;
    default:
        rb_raise(rb_eRuntimeError,"invalid CUMO_NA_TYPE: %d",CUMO_NA_TYPE(na));
    }

    return view;
}

VALUE
cumo_<%=c_func%>(VALUE mask, VALUE val)
{
    return <%=c_func%>(mask, val);
}
