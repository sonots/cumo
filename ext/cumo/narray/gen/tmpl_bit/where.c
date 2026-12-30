typedef struct {
    size_t    size;
    char     *scratch;
    uint64_t *count;
    size_t    elmsz;
    char     *idx[2];
} where_opt_t;

typedef struct {
    cumo_ndfunc_t *ndf;
    where_opt_t    g;
    int            nargs;
    VALUE          args[2];
    VALUE          type;
    int            nout;
    VALUE          out[2];
} where_run_t;

char *cumo_bit_where_scratch_new(void);
uint64_t *cumo_bit_where_count_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, char *scratch);
void cumo_bit_where_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, char *out, size_t elmsz, char *scratch);

// The kernels read the bits end to end, so any other layout is copied first.
static VALUE
bit_where_pack(VALUE self)
{
    // Compatible mode reads what every stream writes, and the kernels are
    // ordered after the work of their own only.
    if (cumo_compatible_mode_enabled_p() && cumo_atomic_size_load(&cumo_cuda_streams_made)) {
        cumo_cuda_runtime_device_synchronize();
    }
    return cumo_na_check_contiguous(self) == Qtrue ? self : <%=find_tmpl("copy").c_func%>(self);
}

static VALUE
bit_where_type(VALUE self)
{
    return cumo_na_positions_need_int64(CUMO_RNARRAY_SIZE(self)) ? cumo_cInt64 : cumo_cInt32;
}

static void
bit_where_check(size_t a, size_t b)
{
    if (a != b) {
        rb_raise(rb_eRuntimeError, "the bit array and its index array no longer agree");
    }
}

static void
bit_where_check_shape(VALUE mask, VALUE val)
{
    if (CUMO_RNARRAY_NDIM(mask) != CUMO_RNARRAY_NDIM(val) ||
        memcmp(CUMO_RNARRAY_SHAPE(mask), CUMO_RNARRAY_SHAPE(val), CUMO_RNARRAY_NDIM(mask) * sizeof(size_t)) != 0) {
        rb_raise(cumo_na_eShapeError, "mask and masked arrays must have the same shape");
    }
}

// The word the bits of arg start in, the bit of it they start at, and how many
// there are. Ruby may have run since they were packed, so how they lie is asked
// again.
static size_t
bit_where_bits(cumo_na_loop_args_t *arg, size_t size, CUMO_BIT_DIGIT **a, size_t *p)
{
    size_t n = 1;
    int i;

    for (i = arg->ndim; --i >= 0;) {
        if (arg->shape[i] != 1) {
            bit_where_check(arg->iter[i].idx ? 0 : (size_t)arg->iter[i].step, n);
        }
        n *= arg->shape[i];
    }
    bit_where_check(n, size);
    *a = (CUMO_BIT_DIGIT*)(arg->ptr) + arg->iter[0].pos / CUMO_NB;
    *p = arg->iter[0].pos % CUMO_NB;
    return n;
}

static void
bit_where_count_iter(cumo_na_loop_t *const lp)
{
    where_opt_t *g = (where_opt_t*)(lp->opt_ptr);
    CUMO_BIT_DIGIT *a;
    size_t p;
    size_t n = bit_where_bits(&lp->args[0], g->size, &a, &p);

    g->count = cumo_bit_where_count_kernel_launch(a,p,n,g->scratch);
}

// The counts size the output and then place what goes into it, so the device is
// waited for only once.
static VALUE
bit_where_run(VALUE arg)
{
    where_run_t *r = (where_run_t*)arg;
    where_opt_t *g = &r->g;
    cumo_ndfunc_arg_in_t ain[1] = {{cT,0}};
    cumo_ndfunc_t count = { bit_where_count_iter, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1, 0, ain, 0 };
    uint64_t ones = 0;
    size_t n[2];
    int k;

    cumo_na_ndloop3(&count, g, 1, r->args[0]);
    if (g->count) {
        cumo_cuda_runtime_check_status(cumo_cuda_runtime_memcpy_to_host(&ones, g->count, sizeof(ones)));
    }
    n[0] = ones;
    n[1] = g->size - ones;
    for (k = 0; k < r->nout; k++) {
        r->out[k] = cumo_na_new(r->type, 1, &n[k]);
    }
    // Taking a pointer runs allocate, which a Ruby class can redefine, so the
    // pointers are read once every allocation has run.
    for (k = 0; k < r->nout; k++) {
        cumo_na_get_pointer_for_write(r->out[k]);
    }
    for (k = 0; k < r->nout; k++) {
        g->idx[k] = cumo_na_get_pointer_for_write(r->out[k]);
        bit_where_check(CUMO_RNARRAY_SIZE(r->out[k]), n[k]);
    }
    bit_where_check(CUMO_RNARRAY_SIZE(r->args[0]), g->size);
    if (r->nargs == 2) {
        bit_where_check_shape(r->args[0], r->args[1]);
        cumo_na_ndloop3(r->ndf, g, 2, r->args[0], r->args[1]);
    } else {
        cumo_na_ndloop3(r->ndf, g, 1, r->args[0]);
    }
    if (g->scratch) {
        char *scratch = g->scratch;
        g->scratch = NULL;
        cumo_cuda_runtime_free(scratch);
    }
    return Qnil;
}

// A launch that is rejected leaves whatever was queued before it still running,
// so the scratch goes back the way an unwinding path has to return one.
static VALUE
bit_where_release(VALUE arg)
{
    where_opt_t *g = &((where_run_t*)arg)->g;

    if (g->scratch) {
        cumo_cuda_runtime_return_scratch(g->scratch, 1, NULL);
        g->scratch = NULL;
    }
    return Qnil;
}

// Fills r->out with nout index arrays of type: where the bits are one, then
// where they are zero. val is what ndf takes besides the bits, or 0. It can
// raise with the scratch held, and rb_raise is a longjmp, so it runs under an
// ensure that owns the scratch.
static void
bit_where_compact(where_run_t *r, cumo_ndfunc_t *ndf, VALUE bits, VALUE val, VALUE type, int nout)
{
    r->ndf = ndf;
    r->g.size = CUMO_RNARRAY_SIZE(bits);
    r->g.count = NULL;
    r->g.elmsz = (type == cumo_cInt64) ? sizeof(int64_t) : sizeof(int32_t);
    r->nargs = val ? 2 : 1;
    r->args[0] = bits;
    r->args[1] = val;
    r->type = type;
    r->nout = nout;
    r->out[0] = r->out[1] = Qnil;
    r->g.scratch = (r->g.size > 0) ? cumo_bit_where_scratch_new() : NULL;
    rb_ensure(bit_where_run, (VALUE)r, bit_where_release, (VALUE)r);
}

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    where_opt_t *g = (where_opt_t*)(lp->opt_ptr);
    CUMO_BIT_DIGIT *a;
    size_t p;
    size_t n = bit_where_bits(&lp->args[0], g->size, &a, &p);

    cumo_bit_where_kernel_launch(a,p,n,0,g->idx[0],g->elmsz,g->scratch);
}

/*
  Returns the array of index where the bit is one (true).
  @overload <%=op_map%>
    @return [Cumo::Int32,Cumo::Int64] an Int64 if self has more than 2**31 elements.
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    VALUE bits;
    where_run_t r;
    cumo_ndfunc_arg_in_t ain[1] = {{cT,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1, 0, ain, 0 };

    bits = bit_where_pack(self);
    bit_where_compact(&r, &ndf, bits, 0, bit_where_type(bits), 1);
    return r.out[0];
}
