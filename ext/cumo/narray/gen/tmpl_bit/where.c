typedef struct {
    char  *idx0;
    char  *idx1;
    size_t cap0;
    size_t cap1;
    size_t elmsz;
    size_t size;
    char  *scratch;
    int    used_kernel;
} where_opt_t;

char *cumo_bit_where_scratch_new(void);
void cumo_bit_where_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, char *out, size_t elmsz, uint64_t cap, char *scratch);

// Taking a pointer runs allocate, which a Ruby class can redefine, so the
// pointers are read once every allocation has run, the scratch's too: a retry
// after the pool runs out calls GC.start, which runs finalizers.
static void
bit_where_take(VALUE idx, char **ptr, size_t *cap)
{
    *ptr = cumo_na_get_pointer_for_write(idx);
    *cap = CUMO_RNARRAY_SIZE(idx);
}

// The scatter keeps counting what it wanted to write after the room ran out, so
// the totals say whether the walk still matched the counts that sized it.
static cudaError_t
bit_where_totals(char *scratch, uint64_t *v, int n)
{
    return cumo_cuda_runtime_memcpy_to_host(v, scratch, n * sizeof(uint64_t));
}

// The kernels read the bits end to end, so any other layout is copied first.
static VALUE
bit_where_pack(VALUE self)
{
    return cumo_na_check_contiguous(self) == Qtrue ? self : <%=find_tmpl("copy").c_func%>(self);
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
bit_where_bits(cumo_na_loop_args_t *arg, CUMO_BIT_DIGIT **a, size_t *p)
{
    size_t n = 1;
    int i;

    for (i = arg->ndim; --i >= 0;) {
        if (arg->shape[i] != 1) {
            bit_where_check(arg->iter[i].idx ? 0 : (size_t)arg->iter[i].step, n);
        }
        n *= arg->shape[i];
    }
    *a = (CUMO_BIT_DIGIT*)(arg->ptr) + arg->iter[0].pos / CUMO_NB;
    *p = arg->iter[0].pos % CUMO_NB;
    return n;
}

typedef struct {
    cumo_ndfunc_t *ndf;
    where_opt_t   *g;
    VALUE          args[2];
    int            nargs;
    int            nout;
    uint64_t       total[2];
    cudaError_t    st;
    VALUE          out[2];
} where_run_t;

// Taking the pointers and ndloop can raise with the scratch held, and rb_raise
// is a longjmp, so they run under an ensure that owns the scratch.
static VALUE
bit_where_run(VALUE arg)
{
    where_run_t *r = (where_run_t*)arg;
    where_opt_t *g = r->g;
    int k;

    for (k = 0; k < r->nout; k++) {
        cumo_na_get_pointer_for_write(r->out[k]);
    }
    bit_where_take(r->out[0], &g->idx1, &g->cap1);
    if (r->nout == 2) {
        bit_where_take(r->out[1], &g->idx0, &g->cap0);
    }
    bit_where_check(CUMO_RNARRAY_SIZE(r->args[0]), g->size);
    if (r->nargs == 2) {
        bit_where_check_shape(r->args[0], r->args[1]);
        cumo_na_ndloop3(r->ndf, r->g, 2, r->args[0], r->args[1]);
    } else {
        cumo_na_ndloop3(r->ndf, r->g, 1, r->args[0]);
    }
    if (r->g->used_kernel) {
        r->st = bit_where_totals(r->g->scratch, r->total, r->nout);
    }
    return Qnil;
}

// A launch that is rejected leaves whatever was queued before it still running,
// so the scratch goes back the way an unwinding path has to return one.
static VALUE
bit_where_release(VALUE arg)
{
    where_run_t *r = (where_run_t*)arg;

    cumo_cuda_runtime_return_scratch(r->g->scratch, 1, NULL);
    r->g->scratch = NULL;
    return Qnil;
}

// The number of ones, read back with a copy of the count rather than through
// the managed pointer, which would fault the whole page. The one sync it costs
// sizes the output; the compaction itself never reads anything back.
static size_t
bit_where_count_true(VALUE self)
{
    VALUE v = <%=find_tmpl("count_true").c_func%>(0, NULL, self);
    uint64_t count;
    char *ptr;

    if (RB_INTEGER_TYPE_P(v)) {
        return NUM2SIZET(v);
    }
    ptr = cumo_na_get_pointer_for_read(v) + cumo_na_get_offset(v);
    cumo_cuda_runtime_check_status(cumo_cuda_runtime_memcpy_to_host(&count, ptr, sizeof(uint64_t)));
    return (size_t)count;
}

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    where_opt_t *g = (where_opt_t*)(lp->opt_ptr);
    CUMO_BIT_DIGIT *a;
    size_t p;
    size_t n = bit_where_bits(&lp->args[0], &a, &p);

    cumo_bit_where_kernel_launch(a,p,n,0,g->idx1,g->elmsz,g->cap1,g->scratch);
    g->used_kernel = 1;
}

/*
  Returns the array of index where the bit is one (true).
  @overload <%=op_map%>
    @return [Cumo::Int32,Cumo::Int64] an Int64 if self has more than 2**31 elements.
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    volatile VALUE idx_1, bits;
    size_t size, n_1;
    where_opt_t *g;
    where_run_t r;

    cumo_ndfunc_arg_in_t ain[1] = {{cT,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1, 0, ain, 0 };

    n_1 = bit_where_count_true(self);
    bits = bit_where_pack(self);
    size = CUMO_RNARRAY_SIZE(bits);
    g = ALLOCA_N(where_opt_t,1);
    if (cumo_na_positions_need_int64(size)) {
        idx_1 = cumo_na_new(cumo_cInt64, 1, &n_1);
        g->elmsz = 8;
    } else {
        idx_1 = cumo_na_new(cumo_cInt32, 1, &n_1);
        g->elmsz = 4;
    }
    g->idx0 = NULL;
    g->cap0 = 0;
    g->size = size;
    g->scratch = NULL;
    g->used_kernel = 0;
    r.ndf = &ndf;
    r.g = g;
    r.args[0] = bits;
    r.nargs = 1;
    r.nout = 1;
    r.st = cudaSuccess;
    r.out[0] = idx_1;
    if (size > 0) {
        g->scratch = cumo_bit_where_scratch_new();
    }
    rb_ensure(bit_where_run, (VALUE)&r, bit_where_release, (VALUE)&r);
    cumo_cuda_runtime_check_status(r.st);
    bit_where_check(g->used_kernel ? (size_t)r.total[0] : 0, g->cap1);
    return idx_1;
}
