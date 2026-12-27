static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    where_opt_t *g = (where_opt_t*)(lp->opt_ptr);
    CUMO_BIT_DIGIT *a;
    size_t p;
    size_t n = bit_where_bits(&lp->args[0], &a, &p);

    cumo_bit_where_kernel_launch(a,p,n,0,g->idx1,g->elmsz,g->cap1,g->scratch);
    cumo_bit_where_kernel_launch(a,p,n,1,g->idx0,g->elmsz,g->cap0,g->scratch);
    g->used_kernel = 1;
}

/*
  Returns two index arrays.
  The first array contains index where the bit is one (true).
  The second array contains index where the bit is zero (false).
  @overload <%=op_map%>
    @return [Cumo::Int32,Cumo::Int64]*2 Int64 arrays if self has more than 2**31 elements.
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    volatile VALUE idx_1, idx_0, bits;
    size_t size, n_1, n_0;
    where_opt_t *g;
    where_run_t r;

    cumo_ndfunc_arg_in_t ain[1] = {{cT,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1, 0, ain, 0 };

    bits = bit_where_pack(self);
    n_1 = bit_where_count_true(bits);
    size = CUMO_RNARRAY_SIZE(bits);
    n_0 = size - n_1;
    g = ALLOCA_N(where_opt_t,1);
    if (cumo_na_positions_need_int64(size)) {
        idx_1 = cumo_na_new(cumo_cInt64, 1, &n_1);
        idx_0 = cumo_na_new(cumo_cInt64, 1, &n_0);
        g->elmsz = 8;
    } else {
        idx_1 = cumo_na_new(cumo_cInt32, 1, &n_1);
        idx_0 = cumo_na_new(cumo_cInt32, 1, &n_0);
        g->elmsz = 4;
    }
    g->size = size;
    g->scratch = NULL;
    g->used_kernel = 0;
    r.ndf = &ndf;
    r.g = g;
    r.args[0] = bits;
    r.nargs = 1;
    r.nout = 2;
    r.st = cudaSuccess;
    r.out[0] = idx_1;
    r.out[1] = idx_0;
    r.sized = 1;
    if (size > 0) {
        g->scratch = cumo_bit_where_scratch_new();
    }
    rb_ensure(bit_where_run, (VALUE)&r, bit_where_release, (VALUE)&r);
    cumo_cuda_runtime_check_status(r.st);
    bit_where_check(g->used_kernel ? (size_t)r.total[0] : 0, g->cap1);
    bit_where_check(g->used_kernel ? (size_t)r.total[1] : 0, g->cap0);
    return rb_assoc_new(idx_1,idx_0);
}
