<%
  # cublasGemmStridedBatchedEx takes its scalars in the compute type: float or
  # double for the real types, the matching cuComplex for the complex ones,
  # and float for the half types, which accumulate in it. The compute type
  # follows the precision; a dtype that needs another rule needs another line
  # here, and one without a cuBLAS data type is stopped here rather than in C.
  # The half types are on the tensor cores already, so only single precision
  # inputs have a TF32 to opt into.
  raise "gemm needs cublas_dtype for #{type_name}" if get(:cublas_dtype).to_s.empty?
  cublas_compute =
    if is_double_precision
      'CUBLAS_COMPUTE_64F'
    elsif %w[CUDA_R_32F CUDA_C_32F].include?(cublas_dtype)
      '(cumo_allow_tf32_p() ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F)'
    else
      'CUBLAS_COMPUTE_32F'
    end
  scalar_t = acc_type.empty? ? 'dtype' : acc_type
  num_to_scalar = acc_type.empty? ? 'm_num_to_data' : "(#{acc_type})NUM2DBL"
  scalar_one = acc_one
  scalar_zero = acc_zero
  # Whether the scalar cuBLAS receives is zero, which is the one value it reads
  # no c for. The Ruby object it came from cannot answer this: another kind of
  # number rounds to zero on the way in, and == is the caller's to define.
  beta_is_zero = is_complex ? 'c_is_zero(g.beta)' : '(g.beta == 0)'
%>

#define ROW_SIZE(na) ((na)->shape[(na)->ndim-2])
#define COL_SIZE(na) ((na)->shape[(na)->ndim-1])

// Error Class ??
#define CHECK_DIM_GE(na,nd)                                     \
    if ((na)->ndim<(nd)) {                                      \
        rb_raise(cumo_na_eShapeError,                           \
                 "n-dimension=%d, but >=%d is expected",        \
                 (na)->ndim, (nd));                             \
    }

#define CHECK_DIM_EQ(na1,nd)                                    \
    if ((na1)->ndim != (nd)) {                                  \
        rb_raise(cumo_na_eShapeError,                           \
                 "dimension mismatch: %d != %d",                \
                 (na1)->ndim, (nd));                            \
    }

#define CHECK_SQUARE(name,na)                                           \
    if ((na)->shape[(na)->ndim-1] != (na)->shape[(na)->ndim-2]) {       \
        rb_raise(cumo_na_eShapeError,"%s is not square matrix",name);   \
    }

#define CHECK_SIZE_GE(na,sz)                                       \
    if ((na)->size < (size_t)(sz)) {                               \
        rb_raise(cumo_na_eShapeError,                              \
                 "NArray size must be >= %"SZF"u",(size_t)(sz));\
    }
#define CHECK_NON_EMPTY(na)                                     \
    if ((na)->size==0) {                                        \
        rb_raise(cumo_na_eShapeError,"empty NArray");           \
    }

#define CHECK_SIZE_EQ(n,m)                                      \
    if ((n)!=(m)) {                                             \
        rb_raise(cumo_na_eShapeError,                           \
                 "size mismatch: %"SZF"d != %"SZF"d",           \
                 (size_t)(n),(size_t)(m));                      \
    }

#define CHECK_SAME_SHAPE(na1,na2)                                \
    {   int i;                                                   \
        CHECK_DIM_EQ(na1,na2->ndim);                             \
        for (i=0; i<na1->ndim; i++) {                            \
            CHECK_SIZE_EQ(na1->shape[i],na2->shape[i]);          \
        }                                                        \
    }

#define CHECK_INT_EQ(sm,m,sn,n)                          \
    if ((m) != (n)) {                                    \
        rb_raise(cumo_na_eShapeError,                    \
                 "%s must be == %s: %s=%d %s=%d",        \
                 sm,sn,sm,m,sn,n);                       \
    }

// Error Class ??
#define CHECK_LEADING_GE(sld,ld,sn,n)                    \
    if ((ld) < (n)) {                                    \
        rb_raise(cumo_na_eShapeError,                    \
                 "%s must be >= max(%s,1): %s=%d %s=%d", \
                 sld,sn,sld,ld,sn,n);                    \
    }

#define COPY_OR_CAST_TO(a,T)                            \
    {                                                   \
        if (rb_obj_class(a) == (T)) {                       \
            if (!CUMO_TEST_INPLACE(a)) {                     \
                a = cumo_na_copy(a);                    \
            }                                           \
        } else {                                        \
            a = rb_funcall(T,rb_intern("cast"),1,a);    \
        }                                               \
    }

#include <limits.h>

typedef struct {
    <%=scalar_t%> alpha, beta;
    int m, n, k;
} gemm_args_t;

typedef struct {
    int ld;
    long long int stride; // in element count
    cublasOperation_t trans;
    VALUE a;
} gemm_layout_t;

// cuBLAS takes these as int, so a shape that does not fit has to be refused
// rather than wrapped into a smaller or negative one.
static int
gemm_int(size_t v, const char *name)
{
    if (v > INT_MAX) {
        rb_raise(rb_eRangeError, "%s=%"SZF"u is too large for cuBLAS", name, v);
    }
    return (int)v;
}

static bool
is_f_contiguous(VALUE a)
{
    int i;
    ssize_t s0;
    cumo_narray_t *na;

    switch(CUMO_RNARRAY_TYPE(a)) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        return CUMO_TEST_COLUMN_MAJOR(a);
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArray(a, na);

        // not contiguous if it has index
        for (i = 0; i < CUMO_NA_NDIM(na); ++i) {
            if (CUMO_NA_IS_INDEX_AT(na, i)) return false;
        }

        // check f-contiguous
        s0 = cumo_na_element_stride(a);
        for (i = 0; i < CUMO_NA_NDIM(na); ++i) {
            if (CUMO_NA_SHAPE(na)[i] == 1) continue;
            if (CUMO_NA_STRIDE_AT(na, i) != s0) return false;
            s0 *= CUMO_NA_SHAPE(na)[i];
        }
        return true;
    default:
        rb_raise(rb_eArgError, "NArray type : %d is not supported", CUMO_RNARRAY_TYPE(a));
    }
}

static bool
is_c_contiguous(VALUE a)
{
    return cumo_na_check_contiguous(a) == Qtrue;
}

// True when the last two axes make a column-major matrix and the axes before
// them advance by whole matrices, which is what transposing a batch of matrices
// produces. cuBLAS takes it with CUBLAS_OP_T, where is_f_contiguous only covers
// the single-matrix case and everything else pays for a transposed copy.
static bool
is_batched_f_contiguous(VALUE a)
{
    int i, ndim;
    ssize_t stride;
    cumo_narray_t *na;

    if (CUMO_RNARRAY_TYPE(a) != CUMO_NARRAY_VIEW_T) return false;

    CumoGetNArray(a, na);
    ndim = CUMO_NA_NDIM(na);
    if (ndim < 3) return false;

    for (i = 0; i < ndim; ++i) {
        if (CUMO_NA_IS_INDEX_AT(na, i)) return false;
    }

    stride = cumo_na_element_stride(a);
    for (i = ndim - 2; i < ndim; ++i) {
        if (CUMO_NA_SHAPE(na)[i] == 1) continue;
        if (CUMO_NA_STRIDE_AT(na, i) != stride) return false;
        stride *= CUMO_NA_SHAPE(na)[i];
    }
    for (i = ndim - 3; i >= 0; --i) {
        if (CUMO_NA_SHAPE(na)[i] == 1) continue;
        if (CUMO_NA_STRIDE_AT(na, i) != stride) return false;
        stride *= CUMO_NA_SHAPE(na)[i];
    }
    return true;
}

// How many matrices the operand holds, i.e. the product of its batch dimensions.
static int
gemm_batch_count(cumo_narray_t *na)
{
    size_t matrix_size = ROW_SIZE(na) * COL_SIZE(na);
    return matrix_size == 0 ? 0 : gemm_int(CUMO_NA_SIZE(na) / matrix_size, "batch count");
}

// Broadcasts the batch dimensions of a and b against each other, aligned from
// the last, and writes the result's batch dimensions into shape.
static int
gemm_broadcast_batch(cumo_narray_t *na, cumo_narray_t *nb, size_t *shape, int batch_ndim)
{
    int i;
    int a_skip = batch_ndim - (CUMO_NA_NDIM(na) - 2);
    int b_skip = batch_ndim - (CUMO_NA_NDIM(nb) - 2);
    size_t count = 1;

    for (i = 0; i < batch_ndim; i++) {
        size_t da = i < a_skip ? 1 : CUMO_NA_SHAPE(na)[i - a_skip];
        size_t db = i < b_skip ? 1 : CUMO_NA_SHAPE(nb)[i - b_skip];
        if (da != db && da != 1 && db != 1) {
            rb_raise(cumo_na_eShapeError, "batch dimensions of a and b do not broadcast: %"SZF"u against %"SZF"u",
                    da, db);
        }
        shape[i] = da == 1 ? db : da;
        // Every dimension is at least 1, since an empty operand is refused.
        if (count > INT_MAX / shape[i]) {
            rb_raise(rb_eRangeError, "batch count is too large for cuBLAS");
        }
        count *= shape[i];
    }
    return (int)count;
}

// Copies x out to the result's batch dimensions, for an operand whose matrices
// repeat in a pattern that the one stride cuBLAS takes per operand cannot walk.
static VALUE
gemm_expand_batch(VALUE x, const size_t *batch_shape, int batch_ndim)
{
    cumo_narray_t *nx;
    size_t *shape = ALLOCA_N(size_t, batch_ndim + 2);

    CumoGetNArray(x, nx);
    memcpy(shape, batch_shape, sizeof(size_t) * batch_ndim);
    shape[batch_ndim] = ROW_SIZE(nx);
    shape[batch_ndim + 1] = COL_SIZE(nx);
    return <%=find_tmpl("store").c_func%>(cumo_na_new(cT, batch_ndim + 2, shape), x);
}

static gemm_layout_t
make_gemm_layout(VALUE a)
{
    cumo_narray_t *na;
    gemm_layout_t layout;

    CumoGetNArray(a, na);

    if (cumo_na_debug_flag) {
        printf("f_contiguous:%d, batched_f_contiguous:%d, c_contiguous:%d\n",
                CUMO_NA_NDIM(na) == 2 && is_f_contiguous(a),
                is_batched_f_contiguous(a), is_c_contiguous(a));
    }

    if ((CUMO_NA_NDIM(na) == 2 && is_f_contiguous(a)) || is_batched_f_contiguous(a)) {
        layout.ld = (int)ROW_SIZE(na);
        layout.trans = CUBLAS_OP_T;
        layout.a = a;
    } else {
        layout.ld = (int)COL_SIZE(na);
        layout.trans = CUBLAS_OP_N;  // transposed
        // force c-contiguous. cuBLAS is given the dimensions of the operand
        // handed in, so the copy has to hold the same elements.
        layout.a = cumo_na_as_contiguous_array(a);
    }
    // cuBLAS walks the operand by this stride once per batch, so an operand that
    // holds a single matrix has to be re-read rather than advanced past its end.
    layout.stride = gemm_batch_count(na) == 1 ? 0 : (long long int)(ROW_SIZE(na) * COL_SIZE(na));
    return layout;
}

extern int cumo_na_debug_flag;  // narray.c

static void
print_gemm_args(gemm_args_t* g, gemm_layout_t* a_layout, gemm_layout_t* b_layout, long long int stridec, int batch_count)
{
    printf("transb=%d transa=%d, n=%d, m=%d, k=%d, ldb=%d, lda=%d, ldc=n=%d, strideb=%lld, stridea=%lld stridec=%lld batch_count=%d\n",
            (int)b_layout->trans,
            (int)a_layout->trans,
            (int)g->n,
            (int)g->m,
            (int)g->k,
            (int)b_layout->ld,
            (int)a_layout->ld,
            (int)g->n,
            b_layout->stride,
            a_layout->stride,
            stridec,
            (int)batch_count);
}

static void
<%=c_iter%>(VALUE a, VALUE b, VALUE c, gemm_args_t *g)
{
    gemm_layout_t a_layout, b_layout;
    cublasHandle_t handle = 0;
    cublasStatus_t status = 0;
    cumo_narray_t* nc;
    size_t matrix_size;
    long long int stridec = 0;
    int batch_count = 0;

    // Note that cuBLAS uses the column major matrix representation.
    // We use technic which following site describes:
    // https://www.christophlassner.de/using-blas-from-c-with-row-major-data.html
    //
    // b^T = nxk matrix
    // a^T = kxm matrix
    // c^T = nxm matrix
    // c^T = b^T * a^T
    //
    // cublasSgemm(handle,transb,transa,n,m,k,&alpha,b,ldb,a,lda,&beta,c,ldc=n);

    a_layout = make_gemm_layout(a);
    b_layout = make_gemm_layout(b);

    // cuBLAS reads these while it writes c. They are checked as they are handed
    // over, since the layout may have asked Ruby for a dup.
    if (cumo_na_overlaps(c, a_layout.a)) {
        a_layout = make_gemm_layout(cumo_na_copy(a_layout.a));
    }
    if (cumo_na_overlaps(c, b_layout.a)) {
        b_layout = make_gemm_layout(cumo_na_copy(b_layout.a));
    }

    CumoGetNArray(c, nc);
    matrix_size = ROW_SIZE(nc) * COL_SIZE(nc);
    stridec = (long long int)matrix_size;
    batch_count = gemm_int(CUMO_NA_SIZE(nc) / matrix_size, "batch count");

    if (cumo_na_debug_flag) print_gemm_args(g, &a_layout, &b_layout, stridec, batch_count);
    handle = cumo_cuda_cublas_handle();
    status = cublasGemmStridedBatchedEx(
            handle,
            b_layout.trans,
            a_layout.trans,
            g->n,
            g->m,
            g->k,
            &g->alpha,
            (const void*)(cumo_na_get_pointer_for_read(b_layout.a) + cumo_na_get_offset(b_layout.a)),
            <%=cublas_dtype%>,
            b_layout.ld,
            b_layout.stride,
            (const void*)(cumo_na_get_pointer_for_read(a_layout.a) + cumo_na_get_offset(a_layout.a)),
            <%=cublas_dtype%>,
            a_layout.ld,
            a_layout.stride,
            &g->beta,
            (void*)(cumo_na_get_pointer_for_write(c) + cumo_na_get_offset(c)),
            <%=cublas_dtype%>,
            g->n,
            stridec,
            batch_count,
            <%=cublas_compute%>,
            CUBLAS_GEMM_DEFAULT);
    cumo_cuda_cublas_check_status(status);
}

/*
  Returns the matrix product of self and b over their last two axes, computed with cuBLAS.
  Leading axes stack matrices, and broadcast against each other as the axes of an elementwise operation do, so the result's leading axes take their broadcast shape. A given c has to hold as many matrices as the result.
<%
  # ext/numo/linalg/blas/gen/decl.rb

  def mat(v,*a,**h)
    tp = h[:type] || "Cumo::#{class_name}"
    a.map!{|x| x==:inplace ? "inplace allowed" : x}
    a.unshift ">=2-dimensional NArray"
    "@param #{v} [#{tp}]  matrix (#{a.join(', ')})."
  end

  def opt(v,tp=nil,*a)
    tp ||= "String or Symbol"
    case v
    when "alpha"
      "@param #{v} [Numeric]  (default=1)"
    when "beta"
      "@param #{v} [Numeric]  (default=0)"
    else
      "@param #{v} [#{tp}]  #{a[0]}"
    end
  end
%>
<%
 args_v = "b, c = nil, alpha: 1, beta: 0"
 params = [
   mat("b"),
   mat("c","optional",:inplace),
   opt("alpha"),
   opt("beta"),
 ].select{|x| x}.join("\n    ")
%>
  @overload <%=name%>(<%=args_v%>)
    <%=params%>
    @return [Cumo::<%=class_name%>] returns alpha \* self \* b + beta \* c, the matrix product of self and b over their last two axes. An inplace c receives the result, even where it shares memory with self or b, and any other c is left as it is.
    @raise [ArgumentError] when c is not given and beta does not reach cuBLAS as zero, since there is no c for it to scale. A beta too small for <%= %w[hfloat bfloat].include?(type_name) ? 'the C float that cuBLAS takes for this class' : 'this class' %> to hold reaches it as zero, and scales nothing.
<%=description%>
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE argv[], VALUE self)
{
    VALUE a=self, b, c=Qnil, alpha, beta;
    cumo_narray_t *na, *nb;
    int a_batch, b_batch, batch, batch_ndim;
    size_t *shape;

    gemm_args_t g;
    VALUE kw_hash = Qnil;
    ID kw_table[2] = {rb_intern("alpha"), rb_intern("beta")};
    VALUE opts[2] = {Qundef, Qundef};

    rb_scan_args(argc, argv, "11:", &b, &c, &kw_hash);
    rb_get_kwargs(kw_hash, kw_table, 0, 2, opts);
    alpha = cumo_cuda_cublas_option_value(opts[0],Qnil);
    g.alpha = RTEST(alpha) ? <%=num_to_scalar%>(alpha) : <%=scalar_one%>;
    beta = cumo_cuda_cublas_option_value(opts[1],Qnil);
    g.beta = RTEST(beta) ? <%=num_to_scalar%>(beta) : <%=scalar_zero%>;

    // b is handed to cuBLAS as a raw pointer of this dtype, so another dtype would be
    // reinterpreted, and a narrower one read past its end.
    if (rb_obj_class(b) != cT) {
        b = rb_funcall(cT, rb_intern("cast"), 1, b);
    }

    CumoGetNArray(a, na);
    CumoGetNArray(b, nb);
    CHECK_DIM_GE(na, 2);
    CHECK_DIM_GE(nb, 2);
    CHECK_NON_EMPTY(na);
    CHECK_NON_EMPTY(nb);

    if (ROW_SIZE(nb) != COL_SIZE(na)) {
        rb_raise(cumo_na_eShapeError,"ROW_SIZE(b)=%"SZF"u must equal to COL_SIZE(a)=%"SZF"u",
                ROW_SIZE(nb), COL_SIZE(na));
    }

    g.m = gemm_int(ROW_SIZE(na), "row size of a");
    g.k = gemm_int(COL_SIZE(na), "column size of a");
    g.n = gemm_int(COL_SIZE(nb), "column size of b");

    batch_ndim = CUMO_NA_NDIM(na) > CUMO_NA_NDIM(nb) ? CUMO_NA_NDIM(na) - 2 : CUMO_NA_NDIM(nb) - 2;
    shape = ALLOCA_N(size_t, batch_ndim + 2);
    batch = gemm_broadcast_batch(na, nb, shape, batch_ndim);

    // cuBLAS walks each operand with one stride, which reaches an operand
    // holding a single matrix (stride 0) or as many as the result, and a
    // shorter one would be read past its end.
    a_batch = gemm_batch_count(na);
    b_batch = gemm_batch_count(nb);
    if (a_batch != 1 && a_batch != batch) {
        a = gemm_expand_batch(a, shape, batch_ndim);
    }
    if (b_batch != 1 && b_batch != batch) {
        b = gemm_expand_batch(b, shape, batch_ndim);
    }

    // na and nb still point into the operands replaced above, which nothing
    // may hold any longer.
    CumoGetNArray(a, na);
    CumoGetNArray(b, nb);

    if (c == Qnil) { // c is not given.
        // cuBLAS reads c where beta is not zero, and the allocation below does
        // not fill it, so beta would scale whatever the memory pool left there.
        if (!<%=beta_is_zero%>) {
            rb_raise(rb_eArgError, "beta scales c, which is not given");
        }
        // A negative zero compares equal to zero but is another bit pattern, so
        // the scalar handed over is the plain one cuBLAS reads no c for.
        g.beta = <%=scalar_zero%>;
        shape[batch_ndim] = g.m; // ... x m x n
        shape[batch_ndim + 1] = g.n;
        c = cumo_na_new(cT, batch_ndim + 2, shape);
    } else {
        cumo_narray_t *nc;
        COPY_OR_CAST_TO(c, cT);
        CumoGetNArray(c, nc);
        CHECK_DIM_GE(nc, 2);
        if (ROW_SIZE(nc) != ROW_SIZE(na)) {
            rb_raise(cumo_na_eShapeError,"ROW_SIZE(c)=%"SZF"u must equal to ROW_SIZE(a)=%"SZF"u",
                    ROW_SIZE(nc), ROW_SIZE(na));
        }
        if (COL_SIZE(nc) != COL_SIZE(nb)) {
            rb_raise(cumo_na_eShapeError,"COL_SIZE(c)=%"SZF"u must equal to COL_SIZE(b)=%"SZF"u",
                    COL_SIZE(nc), COL_SIZE(nb));
        }
        int c_batch = gemm_batch_count(nc);
        if (c_batch != batch) {
            rb_raise(cumo_na_eShapeError,"batch count of c=%d must equal to %d",
                    c_batch, batch);
        }
        // a and b are duplicated when they are not contiguous, but c is written
        // in place, and cuBLAS writes it as ldc=n stridec=m*n from its offset
        // whatever strides it really has. Only an inplace c reaches here
        // uncopied, so this is the one operand that has to be turned away.
        if (!is_c_contiguous(c)) {
            rb_raise(cumo_na_eShapeError, "c must be contiguous");
        }
    }

    <%=c_iter%>(a, b, c, &g);
    return c;
}

#undef ROW_SIZE
#undef COL_SIZE
#undef CHECK_DIM_GE
#undef CHECK_DIM_EQ
#undef CHECK_SQUARE
#undef CHECK_SIZE_GE
#undef CHECK_NON_EMPTY
#undef CHECK_SIZE_EQ
#undef CHECK_SAME_SHAPE
#undef CHECK_INT_EQ
#undef CHECK_LEADING_GE
#undef COPY_OR_CAST_TO
