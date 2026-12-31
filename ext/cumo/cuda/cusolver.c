#include "cumo/cuda/cusolver.h"

#include <ruby.h>
#include "cumo/narray.h"
#include "cumo/intern.h"
#include "cumo/cuda/memory_pool.h"
#include "cumo/cuda/runtime.h"

VALUE cumo_cuda_eCusolverError;
VALUE cumo_cuda_mCusolver;
#define eCusolverError cumo_cuda_eCusolverError
#define mCusolver cumo_cuda_mCusolver

#ifdef CUSOLVER_FOUND

void cumo_cusolver_find_nan_kernel_launch(const void *a, uint64_t m, uint64_t n, int is_double, int is_complex, char uplo, int mark, int *found);

static const char*
get_cusolver_error_msg(cusolverStatus_t error)
{
    switch (error) {
#define RETURN_MSG(msg) \
    case msg:           \
        return #msg

        RETURN_MSG(CUSOLVER_STATUS_SUCCESS);
        RETURN_MSG(CUSOLVER_STATUS_NOT_INITIALIZED);
        RETURN_MSG(CUSOLVER_STATUS_ALLOC_FAILED);
        RETURN_MSG(CUSOLVER_STATUS_INVALID_VALUE);
        RETURN_MSG(CUSOLVER_STATUS_ARCH_MISMATCH);
        RETURN_MSG(CUSOLVER_STATUS_MAPPING_ERROR);
        RETURN_MSG(CUSOLVER_STATUS_EXECUTION_FAILED);
        RETURN_MSG(CUSOLVER_STATUS_INTERNAL_ERROR);
        RETURN_MSG(CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED);
        RETURN_MSG(CUSOLVER_STATUS_NOT_SUPPORTED);
        RETURN_MSG(CUSOLVER_STATUS_ZERO_PIVOT);
        RETURN_MSG(CUSOLVER_STATUS_INVALID_LICENSE);
        RETURN_MSG(CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED);
        RETURN_MSG(CUSOLVER_STATUS_IRS_PARAMS_INVALID);
        RETURN_MSG(CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC);
        RETURN_MSG(CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE);
        RETURN_MSG(CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER);
        RETURN_MSG(CUSOLVER_STATUS_IRS_INTERNAL_ERROR);
        RETURN_MSG(CUSOLVER_STATUS_IRS_NOT_SUPPORTED);
        RETURN_MSG(CUSOLVER_STATUS_IRS_OUT_OF_RANGE);
        RETURN_MSG(CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES);
        RETURN_MSG(CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED);
        RETURN_MSG(CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED);
        RETURN_MSG(CUSOLVER_STATUS_IRS_MATRIX_SINGULAR);
        RETURN_MSG(CUSOLVER_STATUS_INVALID_WORKSPACE);

#undef RETURN_MSG
    default:
        return "CUSOLVER_STATUS_UNKNOWN";
    }
}

NORETURN(static void raise_cusolver_error(cusolverStatus_t status));

static void
raise_cusolver_error(cusolverStatus_t status)
{
    rb_raise(cumo_cuda_eCusolverError, "%s (error=%d)", get_cusolver_error_msg(status), status);
}

void
cumo_cuda_cusolver_check_status(cusolverStatus_t status)
{
    cumo_cuda_runtime_note_device_write();
    if (status != CUSOLVER_STATUS_SUCCESS) {
        raise_cusolver_error(status);
    }
}

static void
check_call(cusolverStatus_t status)
{
    if (status != CUSOLVER_STATUS_SUCCESS) {
        raise_cusolver_error(status);
    }
}

/*
  Returns the version of the cuSOLVER library cumo is linked with.

  @return [Integer] major * 1000 + minor * 100 + patch
 */
static VALUE
rb_cusolver_version(VALUE self)
{
    int version;
    check_call(cusolverGetVersion(&version));
    return INT2NUM(version);
}

typedef struct {
    char *work;
    size_t size;
    char *host_work;
    size_t host_size;
    int *info; // the info of cuSOLVER, and then the mark of the last find_nan that found one
    int nan_mark;
    cudaEvent_t done;
} cusolver_scratch_t;

typedef struct {
    cusolverDnHandle_t handle;
    cusolverDnParams_t params;
    cusolver_scratch_t *scratch;
} cusolver_context_t;

#define CUSOLVER_KEPT_WORK_MAX ((size_t)32 << 20)
#define CUSOLVER_KEPT_HOST_WORK_MAX ((size_t)256 << 20)

static cumo_cuda_thread_local_t scratches;

static cusolver_scratch_t*
cusolver_scratch(void)
{
    cusolver_scratch_t *s = (cusolver_scratch_t*)cumo_cuda_thread_local_get(&scratches);
    if (s->done == NULL) {
        cumo_cuda_runtime_check_status(cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming));
    }
    if (s->info == NULL) {
        s->info = (int*)cumo_cuda_runtime_malloc(sizeof(int) * 2);
    } else {
        cumo_cuda_runtime_check_status(cudaStreamWaitEvent(cumo_cuda_stream(), s->done, 0));
    }
    return s;
}

static void
cusolver_scratch_release(void *entry)
{
    cusolver_scratch_t *s = (cusolver_scratch_t*)entry;
    if (s->done != NULL) {
        cudaEventSynchronize(s->done);
        cudaEventDestroy(s->done);
    }
    if (s->host_work != NULL) { cudaFreeHost(s->host_work); }
    if (s->work != NULL) { cumo_cuda_runtime_free_no_raise(s->work); }
    if (s->info != NULL) { cumo_cuda_runtime_free_no_raise((char*)s->info); }
    cudaGetLastError();
    memset(s, 0, sizeof(*s));
}

static cumo_cuda_thread_local_t contexts;

// cusolverDnCreate leaves a handle behind when it fails, which the next call
// would take for a good one.
static cusolverStatus_t
create_handle(cusolverDnHandle_t *handle)
{
    cusolverStatus_t status = cusolverDnCreate(handle);

    if (status != CUSOLVER_STATUS_SUCCESS) { *handle = 0; }
    return status;
}

// The handle, the params and the scratch of this thread, with the handle
// pointing at the current stream. Taking the scratch can allocate, and the
// memory pool runs GC.start when it is out of room, so Ruby can run in here:
// a caller takes it before the pointers of its arguments, not after them.
static cusolver_context_t
cusolver_context(void)
{
    cusolver_context_t *c = (cusolver_context_t*)cumo_cuda_thread_local_get(&contexts);
    if (c->handle == 0 && create_handle(&c->handle) != CUSOLVER_STATUS_SUCCESS) {
        // This runs Ruby, which can take the handle of this thread too.
        cumo_cuda_memory_pool_make_room();
        if (c->handle == 0) { check_call(create_handle(&c->handle)); }
    }
    if (c->params == 0) {
        check_call(cusolverDnCreateParams(&c->params));
    }
    check_call(cusolverDnSetStream(c->handle, cumo_cuda_stream()));
    c->scratch = cusolver_scratch();
    return *c;
}

static cudaDataType
cusolver_dtype(VALUE a)
{
    VALUE klass = rb_obj_class(a);
    if (klass == cumo_cSFloat) return CUDA_R_32F;
    if (klass == cumo_cDFloat) return CUDA_R_64F;
    if (klass == cumo_cSComplex) return CUDA_C_32F;
    if (klass == cumo_cDComplex) return CUDA_C_64F;
    rb_raise(rb_eTypeError, "invalid data type for cuSOLVER: %"PRIsVALUE, klass);
}

static cumo_narray_t*
check_contiguous_array(VALUE a, VALUE klass, int ndim, const char *name)
{
    cumo_narray_t *na;
    if (!rb_obj_is_kind_of(a, cumo_cNArray)) {
        rb_raise(rb_eTypeError, "%s must be Cumo::NArray", name);
    }
    if (klass != Qnil && rb_obj_class(a) != klass) {
        rb_raise(rb_eTypeError, "%s must be %"PRIsVALUE, name, klass);
    }
    CumoGetNArray(a, na);
    if (CUMO_NA_NDIM(na) != ndim) {
        rb_raise(cumo_na_eShapeError, "%s must be %d-dimensional", name, ndim);
    }
    if (cumo_na_check_contiguous(a) != Qtrue) {
        rb_raise(rb_eArgError, "%s must be contiguous", name);
    }
    return na;
}

typedef struct {
    cusolver_context_t ctx;
    cudaDataType dtype;
    cublasOperation_t trans;
    cublasFillMode_t uplo;
    cusolverEigMode_t jobz;
    int range;
    int64_t il;
    int64_t iu;
    int64_t meig;
    void *w;
    void *u;
    void *vt;
    signed char job;
    void *tau;
    int64_t k;
    int64_t m;
    int64_t n;
    int64_t nrhs;
    void *a;
    int64_t *ipiv;
    int *ipiv32;
    void *b;
    char *d_work;
    char *loose_work;
    void *h_work;
    bool h_pinned;
    gesvdjInfo_t gesvdj;
    int *d_info;
    int info;
    int allows_nan;
    int nan_mark;
    int has_nan;
    int skip_info;
} cusolver_call_t;

static void*
cusolver_host_work(cusolver_call_t *c, size_t size)
{
    cusolver_scratch_t *s = c->ctx.scratch;

    if (size <= CUSOLVER_KEPT_HOST_WORK_MAX && s->host_size < size) {
        size_t grown = s->host_size * 2 > size ? s->host_size * 2 : size;
        if (grown > CUSOLVER_KEPT_HOST_WORK_MAX) grown = CUSOLVER_KEPT_HOST_WORK_MAX;
        cudaFreeHost(s->host_work);
        s->host_work = NULL;
        s->host_size = 0;
        if (cudaHostAlloc((void**)&s->host_work, grown, cudaHostAllocPortable) == cudaSuccess) {
            s->host_size = grown;
        } else {
            s->host_work = NULL;
            cudaGetLastError();
        }
    }
    if (size <= s->host_size) {
        c->h_pinned = true;
        return s->host_work;
    }
    return ruby_xmalloc(size);
}

static char*
cusolver_work(cusolver_call_t *c, size_t size)
{
    cusolver_scratch_t *s = c->ctx.scratch;

    if (size > CUSOLVER_KEPT_WORK_MAX) {
        c->loose_work = cumo_cuda_runtime_malloc(size);
        return c->loose_work;
    }
    if (size > s->size) {
        char *old = s->work;
        s->work = NULL;
        s->size = 0;
        if (old != NULL) { cumo_cuda_runtime_return_scratch(old, 1, NULL); }
        s->work = cumo_cuda_runtime_malloc(size);
        s->size = size;
    }
    return s->work;
}

// Looks for a NaN in the m by n matrix a before cuSOLVER overwrites it, for
// read_info to read back with the info. The getrf of CUDA 12.9 takes a NaN for
// zero, and the info says nothing of it. Called after the work is taken, since
// that can run Ruby, which can call cuSOLVER on this thread and write its mark.
static void
find_nan(cusolver_call_t *c, int64_t m, int64_t n, char uplo)
{
    cusolver_scratch_t *s = c->ctx.scratch;
    int *found = s->info + 1;

    // Clears what the allocation or an earlier round of the marks has left.
    if (s->nan_mark == 0 || s->nan_mark == INT_MAX) {
        cumo_cuda_runtime_check_status(cudaMemsetAsync(found, 0, sizeof(int), cumo_cuda_stream()));
        s->nan_mark = 0;
    }
    c->nan_mark = ++s->nan_mark;
    cumo_cusolver_find_nan_kernel_launch(
            c->a, (uint64_t)m, (uint64_t)n, c->dtype == CUDA_R_64F || c->dtype == CUDA_C_64F,
            c->dtype == CUDA_C_32F || c->dtype == CUDA_C_64F, uplo, c->nan_mark, found);
}

static void
read_info(cusolver_call_t *c)
{
    int info[2] = {0, 0};
    size_t size = sizeof(int) * (c->nan_mark ? 2 : 1);

    cumo_cuda_runtime_check_status(cumo_cuda_runtime_memcpy_to_host(info, c->ctx.scratch->info, size));
    c->info = info[0];
    c->has_nan = c->nan_mark && info[1] == c->nan_mark;
}

static VALUE
info_value(const cusolver_call_t *c)
{
    return c->has_nan ? ID2SYM(rb_intern("nan")) : INT2NUM(c->info);
}

static char
uplo_letter(cublasFillMode_t uplo)
{
    return uplo == CUBLAS_FILL_MODE_UPPER ? 'U' : 'L';
}

static VALUE
getrf_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    size_t d_size = 0;
    size_t h_size = 0;

    check_call(cusolverDnXgetrf_bufferSize(
            c->ctx.handle, c->ctx.params, c->m, c->n, c->dtype, c->a, c->m, c->dtype, &d_size, &h_size));
    c->d_info = c->ctx.scratch->info;
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    if (!c->allows_nan) find_nan(c, c->m, c->n, 0);
    cumo_cuda_cusolver_check_status(cusolverDnXgetrf(
            c->ctx.handle, c->ctx.params, c->m, c->n, c->dtype, c->a, c->m, c->ipiv,
            c->dtype, c->d_work, d_size, c->h_work, h_size, c->d_info));
    read_info(c);
    return Qnil;
}

static VALUE
getrs_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;

    c->d_info = c->ctx.scratch->info;
    cumo_cuda_cusolver_check_status(cusolverDnXgetrs(
            c->ctx.handle, c->ctx.params, c->trans, c->n, c->nrhs, c->dtype, c->a, c->n, c->ipiv,
            c->dtype, c->b, c->n, c->d_info));
    return Qnil;
}

static VALUE
potrf_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    size_t d_size = 0;
    size_t h_size = 0;

    check_call(cusolverDnXpotrf_bufferSize(
            c->ctx.handle, c->ctx.params, c->uplo, c->n, c->dtype, c->a, c->n, c->dtype, &d_size, &h_size));
    c->d_info = c->ctx.scratch->info;
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    if (!c->skip_info) find_nan(c, c->n, c->n, uplo_letter(c->uplo));
    cumo_cuda_cusolver_check_status(cusolverDnXpotrf(
            c->ctx.handle, c->ctx.params, c->uplo, c->n, c->dtype, c->a, c->n,
            c->dtype, c->d_work, d_size, c->h_work, h_size, c->d_info));
    if (!c->skip_info) {
        read_info(c);
    } else if (h_size > 0) {
        cumo_cuda_runtime_check_status(cudaStreamSynchronize(cumo_cuda_stream()));
    }
    return Qnil;
}

static VALUE
potrs_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;

    c->d_info = c->ctx.scratch->info;
    cumo_cuda_cusolver_check_status(cusolverDnXpotrs(
            c->ctx.handle, c->ctx.params, c->uplo, c->n, c->nrhs, c->dtype, c->a, c->n,
            c->dtype, c->b, c->n, c->d_info));
    return Qnil;
}

static VALUE
potri_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cusolverDnHandle_t h = c->ctx.handle;
    int n = (int)c->n;
    int lwork = 0;

    c->d_info = c->ctx.scratch->info;
    switch (c->dtype) {
#define POTRI(prefix, type)                                                                        \
        check_call(cusolverDn##prefix##potri_bufferSize(h, c->uplo, n, (type*)c->a, n, &lwork));  \
        c->d_work = cusolver_work(c, sizeof(type) * (lwork > 0 ? lwork : 1));                     \
        cumo_cuda_cusolver_check_status(cusolverDn##prefix##potri(                                  \
                h, c->uplo, n, (type*)c->a, n, (type*)c->d_work, lwork, c->d_info));                \
        break
    case CUDA_R_32F: POTRI(S, float);
    case CUDA_R_64F: POTRI(D, double);
    case CUDA_C_32F: POTRI(C, cuComplex);
    default: POTRI(Z, cuDoubleComplex);
#undef POTRI
    }
    read_info(c);
    return Qnil;
}

static VALUE
syevd_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cudaDataType wtype = (c->dtype == CUDA_R_32F || c->dtype == CUDA_C_32F) ? CUDA_R_32F : CUDA_R_64F;
    float zero_f = 0;
    double zero_d = 0;
    void *zero = wtype == CUDA_R_32F ? (void*)&zero_f : (void*)&zero_d;
    size_t d_size = 0;
    size_t h_size = 0;

    c->d_info = c->ctx.scratch->info;
    if (c->range) {
        check_call(cusolverDnXsyevdx_bufferSize(
                c->ctx.handle, c->ctx.params, c->jobz, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_UPPER, c->n,
                c->dtype, c->a, c->n, zero, zero, c->il, c->iu, &c->meig, wtype, c->w, c->dtype,
                &d_size, &h_size));
    } else {
        check_call(cusolverDnXsyevd_bufferSize(
                c->ctx.handle, c->ctx.params, c->jobz, CUBLAS_FILL_MODE_UPPER, c->n,
                c->dtype, c->a, c->n, wtype, c->w, c->dtype, &d_size, &h_size));
    }
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    if (c->range) {
        cumo_cuda_cusolver_check_status(cusolverDnXsyevdx(
                c->ctx.handle, c->ctx.params, c->jobz, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_UPPER, c->n,
                c->dtype, c->a, c->n, zero, zero, c->il, c->iu, &c->meig, wtype, c->w, c->dtype,
                c->d_work, d_size, c->h_work, h_size, c->d_info));
    } else {
        cumo_cuda_cusolver_check_status(cusolverDnXsyevd(
                c->ctx.handle, c->ctx.params, c->jobz, CUBLAS_FILL_MODE_UPPER, c->n,
                c->dtype, c->a, c->n, wtype, c->w, c->dtype, c->d_work, d_size, c->h_work, h_size, c->d_info));
        c->meig = c->n;
    }
    read_info(c);
    return Qnil;
}

static VALUE
sygvd_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cusolverDnHandle_t h = c->ctx.handle;
    cusolverEigType_t itype = CUSOLVER_EIG_TYPE_1;
    cublasFillMode_t uplo = CUBLAS_FILL_MODE_UPPER;
    int n = (int)c->n;
    int il = (int)c->il;
    int iu = (int)c->iu;
    int meig = n;
    int lwork = 0;

    c->d_info = c->ctx.scratch->info;
    switch (c->dtype) {
#define SYGVD(prefix, type, wtype)                                                                          \
        if (c->range) {                                                                                     \
            check_call(cusolverDn##prefix##dx_bufferSize(                                                   \
                    h, itype, c->jobz, CUSOLVER_EIG_RANGE_I, uplo, n, (type*)c->a, n, (type*)c->b, n,        \
                    0, 0, il, iu, &meig, (wtype*)c->w, &lwork));                                              \
            c->d_work = cusolver_work(c, sizeof(type) * (lwork > 0 ? lwork : 1));                             \
            cumo_cuda_cusolver_check_status(cusolverDn##prefix##dx(                                          \
                    h, itype, c->jobz, CUSOLVER_EIG_RANGE_I, uplo, n, (type*)c->a, n, (type*)c->b, n,        \
                    0, 0, il, iu, &meig, (wtype*)c->w, (type*)c->d_work, lwork, c->d_info));                  \
        } else {                                                                                            \
            check_call(cusolverDn##prefix##d_bufferSize(                                                    \
                    h, itype, c->jobz, uplo, n, (type*)c->a, n, (type*)c->b, n, (wtype*)c->w, &lwork));       \
            c->d_work = cusolver_work(c, sizeof(type) * (lwork > 0 ? lwork : 1));                             \
            cumo_cuda_cusolver_check_status(cusolverDn##prefix##d(                                           \
                    h, itype, c->jobz, uplo, n, (type*)c->a, n, (type*)c->b, n, (wtype*)c->w,                  \
                    (type*)c->d_work, lwork, c->d_info));                                                     \
        }                                                                                                   \
        break
    case CUDA_R_32F: SYGVD(Ssygv, float, float);
    case CUDA_R_64F: SYGVD(Dsygv, double, double);
    case CUDA_C_32F: SYGVD(Chegv, cuComplex, float);
    default: SYGVD(Zhegv, cuDoubleComplex, double);
#undef SYGVD
    }
    c->meig = meig;
    read_info(c);
    return Qnil;
}

static VALUE
gesvd_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cudaDataType stype = (c->dtype == CUDA_R_32F || c->dtype == CUDA_C_32F) ? CUDA_R_32F : CUDA_R_64F;
    int64_t ldvt = c->n;
    size_t d_size = 0;
    size_t h_size = 0;

    check_call(cusolverDnXgesvd_bufferSize(
            c->ctx.handle, c->ctx.params, c->job, c->job, c->m, c->n, c->dtype, c->a, c->m,
            stype, c->w, c->dtype, c->u, c->m, c->dtype, c->vt, ldvt, c->dtype, &d_size, &h_size));
    c->d_info = c->ctx.scratch->info;
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    find_nan(c, c->m, c->n, 0);
    cumo_cuda_cusolver_check_status(cusolverDnXgesvd(
            c->ctx.handle, c->ctx.params, c->job, c->job, c->m, c->n, c->dtype, c->a, c->m,
            stype, c->w, c->dtype, c->u, c->m, c->dtype, c->vt, ldvt, c->dtype,
            c->d_work, d_size, c->h_work, h_size, c->d_info));
    read_info(c);
    return Qnil;
}

#define CUSOLVER_BATCHED_SVD_MAX 32
#define CUSOLVER_BATCHED_SVD_UV_MAX ((size_t)64 << 20)

static size_t
align_up(size_t size)
{
    return (size + 255) & ~(size_t)255;
}

static VALUE
gesvdj_batched_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cusolverDnHandle_t h = c->ctx.handle;
    int m = (int)c->m;
    int n = (int)c->n;
    int64_t k = m < n ? m : n;
    int64_t done;
    int chunk;
    int lwork = 0;
    size_t elsize;
    size_t welsize;
    size_t work_bytes;
    size_t u_bytes;
    size_t v_bytes;
    char *buf;
    int *d_infos;
    int *infos;
    int64_t i;

    switch (c->dtype) {
    case CUDA_R_32F: elsize = sizeof(float); welsize = sizeof(float); break;
    case CUDA_R_64F: elsize = sizeof(double); welsize = sizeof(double); break;
    case CUDA_C_32F: elsize = sizeof(cuComplex); welsize = sizeof(float); break;
    default: elsize = sizeof(cuDoubleComplex); welsize = sizeof(double); break;
    }
    chunk = (int)(CUSOLVER_BATCHED_SVD_UV_MAX / (elsize * ((size_t)m * m + (size_t)n * n)));
    if (chunk < 1) chunk = 1;
    if ((int64_t)chunk > c->k) chunk = (int)c->k;

    check_call(cusolverDnCreateGesvdjInfo(&c->gesvdj));
    switch (c->dtype) {
#define GESVDJ_BUFFER_SIZE(fn, type, rtype)                                                          \
        check_call(cusolverDn##fn##_bufferSize(h, CUSOLVER_EIG_MODE_NOVECTOR, m, n, (type*)c->a, m,  \
                (rtype*)c->w, NULL, m, NULL, n, &lwork, c->gesvdj, chunk));                          \
        break
    case CUDA_R_32F: GESVDJ_BUFFER_SIZE(SgesvdjBatched, float, float);
    case CUDA_R_64F: GESVDJ_BUFFER_SIZE(DgesvdjBatched, double, double);
    case CUDA_C_32F: GESVDJ_BUFFER_SIZE(CgesvdjBatched, cuComplex, float);
    default: GESVDJ_BUFFER_SIZE(ZgesvdjBatched, cuDoubleComplex, double);
#undef GESVDJ_BUFFER_SIZE
    }
    work_bytes = align_up(elsize * (size_t)(lwork > 0 ? lwork : 1));
    u_bytes = align_up(elsize * (size_t)m * m * chunk);
    v_bytes = align_up(elsize * (size_t)n * n * chunk);
    buf = cusolver_work(c, work_bytes + u_bytes + v_bytes + sizeof(int) * (size_t)c->k);
    d_infos = (int*)(buf + work_bytes + u_bytes + v_bytes);
    for (done = 0; done < c->k; done += chunk) {
        int batch = (int)(c->k - done < chunk ? c->k - done : chunk);
        char *a = (char*)c->a + elsize * (size_t)m * n * done;
        char *w = (char*)c->w + welsize * (size_t)k * done;
        switch (c->dtype) {
#define GESVDJ_BATCHED(fn, type, rtype)                                                              \
            cumo_cuda_cusolver_check_status(cusolverDn##fn(h, CUSOLVER_EIG_MODE_NOVECTOR, m, n,      \
                    (type*)a, m, (rtype*)w, (type*)(buf + work_bytes), m,                            \
                    (type*)(buf + work_bytes + u_bytes), n, (type*)buf, lwork, d_infos + done,       \
                    c->gesvdj, batch));                                                              \
            break
        case CUDA_R_32F: GESVDJ_BATCHED(SgesvdjBatched, float, float);
        case CUDA_R_64F: GESVDJ_BATCHED(DgesvdjBatched, double, double);
        case CUDA_C_32F: GESVDJ_BATCHED(CgesvdjBatched, cuComplex, float);
        default: GESVDJ_BATCHED(ZgesvdjBatched, cuDoubleComplex, double);
#undef GESVDJ_BATCHED
        }
    }
    infos = ruby_xmalloc(sizeof(int) * (size_t)c->k);
    c->h_work = infos;
    cumo_cuda_runtime_check_status(cumo_cuda_runtime_memcpy_to_host(infos, d_infos, sizeof(int) * (size_t)c->k));
    c->info = 0;
    for (i = 0; i < c->k && c->info == 0; i++) {
        c->info = infos[i];
    }
    return Qnil;
}

static VALUE
geqrf_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    size_t d_size = 0;
    size_t h_size = 0;

    check_call(cusolverDnXgeqrf_bufferSize(
            c->ctx.handle, c->ctx.params, c->m, c->n, c->dtype, c->a, c->m, c->dtype, c->tau, c->dtype,
            &d_size, &h_size));
    c->d_info = c->ctx.scratch->info;
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    cumo_cuda_cusolver_check_status(cusolverDnXgeqrf(
            c->ctx.handle, c->ctx.params, c->m, c->n, c->dtype, c->a, c->m, c->dtype, c->tau, c->dtype,
            c->d_work, d_size, c->h_work, h_size, c->d_info));
    if (h_size > 0) { cumo_cuda_runtime_check_status(cudaStreamSynchronize(cumo_cuda_stream())); }
    return Qnil;
}

static VALUE
orgqr_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cusolverDnHandle_t h = c->ctx.handle;
    int m = (int)c->m;
    int n = (int)c->n;
    int k = (int)c->k;
    int lwork = 0;

    c->d_info = c->ctx.scratch->info;
    switch (c->dtype) {
#define ORGQR(fn, type)                                                                             \
        check_call(cusolverDn##fn##_bufferSize(h, m, n, k, (type*)c->a, m, (type*)c->tau, &lwork));  \
        c->d_work = cusolver_work(c, sizeof(type) * (lwork > 0 ? lwork : 1));                         \
        cumo_cuda_cusolver_check_status(cusolverDn##fn(                                              \
                h, m, n, k, (type*)c->a, m, (type*)c->tau, (type*)c->d_work, lwork, c->d_info));      \
        break
    case CUDA_R_32F: ORGQR(Sorgqr, float);
    case CUDA_R_64F: ORGQR(Dorgqr, double);
    case CUDA_C_32F: ORGQR(Cungqr, cuComplex);
    default: ORGQR(Zungqr, cuDoubleComplex);
#undef ORGQR
    }
    return Qnil;
}

static VALUE
call_ensure(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    if (c->ctx.scratch != NULL) { cudaEventRecord(c->ctx.scratch->done, cumo_cuda_stream_no_raise(NULL)); }
    cumo_cuda_runtime_return_scratch(c->loose_work, c->loose_work != NULL, NULL);
    if (c->h_pinned) {
        cudaStreamSynchronize(cumo_cuda_stream_no_raise(NULL));
        cudaGetLastError();
    } else {
        ruby_xfree(c->h_work);
    }
    if (c->gesvdj != NULL) { cusolverDnDestroyGesvdjInfo(c->gesvdj); }
    return Qnil;
}

static void
check_pivots(const int64_t *d_ipiv, int64_t n)
{
    int64_t *h_ipiv = ALLOC_N(int64_t, n);
    cudaError_t status = cumo_cuda_runtime_memcpy_to_host(h_ipiv, d_ipiv, sizeof(int64_t) * n);
    int64_t i;
    int in_range = 1;

    for (i = 0; status == cudaSuccess && i < n; ++i) {
        if (h_ipiv[i] < 1 || h_ipiv[i] > n) {
            in_range = 0;
            break;
        }
    }
    ruby_xfree(h_ipiv);
    cumo_cuda_runtime_check_status(status);
    if (!in_range) {
        rb_raise(rb_eArgError, "input array ipiv must be in 1..%"PRId64, n);
    }
}

/*
  Factorizes a matrix in place as P A = L U with cusolverDnXgetrf.

  @overload getrf(a, look_for_nan = true)
    @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
      contiguous, of shape [n, m]: the column-major m by n matrix A,
      overwritten with L and U
    @param look_for_nan [Boolean] whether to answer :nan for an a with a NaN,
      true by default
    @return [Array] the pivot indices, 1-based, as a Cumo::Int64 of length
      min(m, n), and the info cuSOLVER reports, or :nan if a has a NaN
  @private
 */
static VALUE
rb_cusolver_getrf(int argc, VALUE *argv, VALUE self)
{
    cusolver_call_t c = {0};
    VALUE a, look_for_nan;
    cumo_narray_t *na;
    size_t k;
    VALUE ipiv;

    rb_scan_args(argc, argv, "11", &a, &look_for_nan);
    c.allows_nan = !NIL_P(look_for_nan) && !RTEST(look_for_nan);
    na = check_contiguous_array(a, Qnil, 2, "a");
    c.dtype = cusolver_dtype(a);
    c.m = (int64_t)CUMO_NA_SHAPE(na)[1];
    c.n = (int64_t)CUMO_NA_SHAPE(na)[0];
    k = (size_t)(c.m < c.n ? c.m : c.n);
    ipiv = cumo_na_new(cumo_cInt64, 1, &k);
    if (k == 0) {
        return rb_assoc_new(ipiv, INT2FIX(0));
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(ipiv, CUMO_NA_ARG_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.m * c.n));
    c.ipiv = (int64_t*)cumo_na_arg_pointer(ipiv, CUMO_NA_ARG_WRITE, "ipiv", k);
    rb_ensure(getrf_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return rb_assoc_new(ipiv, info_value(&c));
}

static int64_t check_square_matrix(VALUE a, const char *name);

/*
  Solves op(A) X = B in place with cusolverDnXgetrs, from the factors getrf
  answered.

  @overload getrs(lu, ipiv, b, trans, check = true)
    @param lu [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
      contiguous, of shape [n, n]: the column-major factors
    @param ipiv [Cumo::Int64] contiguous, of length n, each in 1..n
    @param b [Cumo::NArray] of the class of lu, contiguous, of shape [n] or
      [nrhs, n]: the column-major right-hand sides, overwritten with X
    @param trans [String] "N", "T" or "C"
    @param check [Boolean] whether to read ipiv back and check that each is in
      1..n, true by default; pivots getrf has just answered need not be
    @return [nil]
  @private
 */
static VALUE
rb_cusolver_getrs(int argc, VALUE *argv, VALUE self)
{
    cusolver_call_t c = {0};
    VALUE lu, ipiv, b, trans, check;
    const char *t;
    cumo_narray_t *nipiv;
    cumo_narray_t *nb;

    rb_scan_args(argc, argv, "41", &lu, &ipiv, &b, &trans, &check);
    t = StringValueCStr(trans);

    if (strcmp(t, "N") == 0) {
        c.trans = CUBLAS_OP_N;
    } else if (strcmp(t, "T") == 0) {
        c.trans = CUBLAS_OP_T;
    } else if (strcmp(t, "C") == 0) {
        c.trans = CUBLAS_OP_C;
    } else {
        rb_raise(rb_eArgError, "trans must be \"N\", \"T\", or \"C\"");
    }
    c.n = check_square_matrix(lu, "lu");
    nipiv = check_contiguous_array(ipiv, cumo_cInt64, 1, "ipiv");
    c.dtype = cusolver_dtype(lu);
    if ((int64_t)CUMO_NA_SHAPE(nipiv)[0] != c.n) {
        rb_raise(cumo_na_eShapeError, "ipiv must have %"PRId64" elements", c.n);
    }
    if (!rb_obj_is_kind_of(b, cumo_cNArray)) {
        rb_raise(rb_eTypeError, "b must be Cumo::NArray");
    }
    CumoGetNArray(b, nb);
    nb = check_contiguous_array(b, rb_obj_class(lu), CUMO_NA_NDIM(nb) == 1 ? 1 : 2, "b");
    if ((int64_t)CUMO_NA_SHAPE(nb)[CUMO_NA_NDIM(nb) - 1] != c.n) {
        rb_raise(cumo_na_eShapeError, "b must have %"PRId64" rows", c.n);
    }
    c.nrhs = CUMO_NA_NDIM(nb) == 1 ? 1 : (int64_t)CUMO_NA_SHAPE(nb)[0];
    if (c.n == 0 || c.nrhs == 0) {
        return Qnil;
    }
    cumo_na_arg_ready(ipiv, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(lu, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(b, CUMO_NA_ARG_READ_WRITE);
    c.ctx = cusolver_context();
    // Reading the pivots back takes a host buffer, which can run a finalizer,
    // so it happens before the pointers below rather than between them and
    // the call: what was checked is then what cuSOLVER is handed.
    if (NIL_P(check) || RTEST(check)) {
        check_pivots((const int64_t*)cumo_na_arg_pointer(ipiv, CUMO_NA_ARG_READ, "ipiv", (size_t)c.n), c.n);
    }
    c.ipiv = (int64_t*)cumo_na_arg_pointer(ipiv, CUMO_NA_ARG_READ, "ipiv", (size_t)c.n);
    c.a = cumo_na_arg_pointer(lu, CUMO_NA_ARG_READ, "lu", (size_t)(c.n * c.n));
    c.b = cumo_na_arg_pointer(b, CUMO_NA_ARG_READ_WRITE, "b", (size_t)(c.n * c.nrhs));
    rb_ensure(getrs_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return Qnil;
}

static char
uplo_char(VALUE uplo)
{
    char c = NUM2CHR(uplo);
    if (c != 'U' && c != 'L') {
        rb_raise(rb_eArgError, "uplo must be 'U' or 'L'");
    }
    return c;
}

static cublasFillMode_t
parse_uplo(VALUE uplo)
{
    return uplo_char(uplo) == 'U' ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
}

/*
  Reads uplo as LAPACK does, by NUM2CHR.

  @param uplo [String, Integer]
  @return [String] "U" or "L"
  @private
 */
static VALUE
rb_cusolver_uplo(VALUE self, VALUE uplo)
{
    char c = uplo_char(uplo);
    return rb_str_new(&c, 1);
}

static int64_t
check_square_matrix(VALUE a, const char *name)
{
    cumo_narray_t *na = check_contiguous_array(a, Qnil, 2, name);
    if (CUMO_NA_SHAPE(na)[0] != CUMO_NA_SHAPE(na)[1]) {
        rb_raise(cumo_na_eShapeError, "%s must be square", name);
    }
    return (int64_t)CUMO_NA_SHAPE(na)[0];
}

/*
  Factorizes a Hermitian positive definite matrix in place as A = U^H U or
  A = L L^H with cusolverDnXpotrf.

  @overload potrf(a, uplo, want_info = true)
    @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
      contiguous, of shape [n, n]: the column-major matrix, whose uplo
      triangle is overwritten with the factor
    @param uplo [String] "U" or "L"
    @param want_info [Boolean] whether to wait for the info cuSOLVER reports,
      true by default
    @return [Integer, Symbol, nil] the info cuSOLVER reports, :nan if the
      uplo triangle of a has a NaN, or nil if the info is not read
  @private
 */
static VALUE
rb_cusolver_potrf(int argc, VALUE *argv, VALUE self)
{
    cusolver_call_t c = {0};
    VALUE a, uplo, want_info;

    rb_scan_args(argc, argv, "21", &a, &uplo, &want_info);
    c.skip_info = !NIL_P(want_info) && !RTEST(want_info);
    c.uplo = parse_uplo(uplo);
    c.n = check_square_matrix(a, "a");
    c.dtype = cusolver_dtype(a);
    if (c.n == 0) {
        return c.skip_info ? Qnil : INT2FIX(0);
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.n * c.n));
    rb_ensure(potrf_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return c.skip_info ? Qnil : info_value(&c);
}

/*
  Solves A X = B in place with cusolverDnXpotrs, from the factor potrf
  answered.

  @param a [Cumo::NArray] contiguous, of shape [n, n]: the column-major
    factor in its uplo triangle
  @param b [Cumo::NArray] of the class of a, contiguous, of shape [n] or
    [nrhs, n]: the column-major right-hand sides, overwritten with X
  @param uplo [String] "U" or "L"
  @return [nil]
  @private
 */
static VALUE
rb_cusolver_potrs(VALUE self, VALUE a, VALUE b, VALUE uplo)
{
    cusolver_call_t c = {0};
    cumo_narray_t *nb;

    c.uplo = parse_uplo(uplo);
    c.n = check_square_matrix(a, "a");
    c.dtype = cusolver_dtype(a);
    if (!rb_obj_is_kind_of(b, cumo_cNArray)) {
        rb_raise(rb_eTypeError, "b must be Cumo::NArray");
    }
    CumoGetNArray(b, nb);
    nb = check_contiguous_array(b, rb_obj_class(a), CUMO_NA_NDIM(nb) == 1 ? 1 : 2, "b");
    if ((int64_t)CUMO_NA_SHAPE(nb)[CUMO_NA_NDIM(nb) - 1] != c.n) {
        rb_raise(cumo_na_eShapeError, "b must have %"PRId64" rows", c.n);
    }
    c.nrhs = CUMO_NA_NDIM(nb) == 1 ? 1 : (int64_t)CUMO_NA_SHAPE(nb)[0];
    if (c.n == 0 || c.nrhs == 0) {
        return Qnil;
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(b, CUMO_NA_ARG_READ_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ, "a", (size_t)(c.n * c.n));
    c.b = cumo_na_arg_pointer(b, CUMO_NA_ARG_READ_WRITE, "b", (size_t)(c.n * c.nrhs));
    rb_ensure(potrs_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return Qnil;
}

/*
  Computes the inverse of A in place with cusolverDn<t>potri, from the
  factor potrf answered.

  @param a [Cumo::NArray] contiguous, of shape [n, n]: the column-major
    factor in its uplo triangle, which is overwritten with that triangle of
    the inverse
  @param uplo [String] "U" or "L"
  @return [Integer] the info cuSOLVER reports
  @private
 */
static VALUE
rb_cusolver_potri(VALUE self, VALUE a, VALUE uplo)
{
    cusolver_call_t c = {0};

    c.uplo = parse_uplo(uplo);
    c.n = check_square_matrix(a, "a");
    c.dtype = cusolver_dtype(a);
    if (c.n > INT_MAX) {
        rb_raise(rb_eArgError, "a is too large for potri");
    }
    if (c.n == 0) {
        return INT2FIX(0);
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.n * c.n));
    rb_ensure(potri_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return INT2NUM(c.info);
}

static VALUE
eigen_real_class(cudaDataType dtype)
{
    return (dtype == CUDA_R_32F || dtype == CUDA_C_32F) ? cumo_cSFloat : cumo_cDFloat;
}

static void
parse_eigen_args(cusolver_call_t *c, VALUE a, VALUE w, VALUE vectors, VALUE il, VALUE iu)
{
    cumo_narray_t *nw;

    c->n = check_square_matrix(a, "a");
    c->dtype = cusolver_dtype(a);
    nw = check_contiguous_array(w, eigen_real_class(c->dtype), 1, "w");
    if ((int64_t)CUMO_NA_SHAPE(nw)[0] != c->n) {
        rb_raise(cumo_na_eShapeError, "w must have %"PRId64" elements", c->n);
    }
    c->jobz = RTEST(vectors) ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    c->range = !NIL_P(il);
    if (c->range) {
        c->il = NUM2LL(il);
        c->iu = NUM2LL(iu);
        if (c->il < 1 || c->iu < c->il || c->iu > c->n) {
            rb_raise(rb_eArgError, "il and iu must satisfy 1 <= il <= iu <= n");
        }
    }
}

/*
  Computes the eigenvalues, and the eigenvectors with vectors, of a
  Hermitian matrix in place with cusolverDnXsyevd, or with cusolverDnXsyevdx
  for the il-th to the iu-th eigenvalue. The upper triangle is read.

  @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
    contiguous, of shape [n, n]: the column-major matrix, overwritten with
    the eigenvectors in its first columns
  @param w [Cumo::SFloat, Cumo::DFloat] contiguous, of length n, filled
    with the eigenvalues in ascending order
  @param vectors [Boolean]
  @param il [Integer, nil] 1-based
  @param iu [Integer, nil] 1-based
  @return [Array] the number of eigenvalues found, and the info cuSOLVER
    reports
  @private
 */
static VALUE
rb_cusolver_syevd(VALUE self, VALUE a, VALUE w, VALUE vectors, VALUE il, VALUE iu)
{
    cusolver_call_t c = {0};

    parse_eigen_args(&c, a, w, vectors, il, iu);
    if (c.n == 0) {
        return rb_assoc_new(INT2FIX(0), INT2FIX(0));
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(w, CUMO_NA_ARG_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.n * c.n));
    c.w = cumo_na_arg_pointer(w, CUMO_NA_ARG_WRITE, "w", (size_t)c.n);
    rb_ensure(syevd_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return rb_assoc_new(LL2NUM(c.meig), INT2NUM(c.info));
}

/*
  Computes the eigenvalues, and the eigenvectors with vectors, of
  A x = lambda B x for Hermitian A and Hermitian positive definite B in place
  with cusolverDn<t>sygvd or hegvd, or with sygvdx or hegvdx for the il-th
  to the iu-th eigenvalue. The upper triangles are read.

  @param a [Cumo::NArray] contiguous, of shape [n, n]: the column-major A,
    overwritten with the eigenvectors in its first columns
  @param b [Cumo::NArray] of the class and shape of a: the column-major B,
    overwritten
  @param w [Cumo::SFloat, Cumo::DFloat] contiguous, of length n
  @param vectors [Boolean]
  @param il [Integer, nil] 1-based
  @param iu [Integer, nil] 1-based
  @return [Array] the number of eigenvalues found, and the info cuSOLVER
    reports
  @private
 */
static VALUE
rb_cusolver_sygvd(VALUE self, VALUE a, VALUE b, VALUE w, VALUE vectors, VALUE il, VALUE iu)
{
    cusolver_call_t c = {0};

    parse_eigen_args(&c, a, w, vectors, il, iu);
    check_contiguous_array(b, rb_obj_class(a), 2, "b");
    if (check_square_matrix(b, "b") != c.n) {
        rb_raise(cumo_na_eShapeError, "b must have the shape of a");
    }
    if (c.n > INT_MAX) {
        rb_raise(rb_eArgError, "a is too large for sygvd");
    }
    if (c.n == 0) {
        return rb_assoc_new(INT2FIX(0), INT2FIX(0));
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(b, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(w, CUMO_NA_ARG_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.n * c.n));
    c.b = cumo_na_arg_pointer(b, CUMO_NA_ARG_READ_WRITE, "b", (size_t)(c.n * c.n));
    c.w = cumo_na_arg_pointer(w, CUMO_NA_ARG_WRITE, "w", (size_t)c.n);
    rb_ensure(sygvd_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return rb_assoc_new(LL2NUM(c.meig), INT2NUM(c.info));
}

static void
check_shape(VALUE x, VALUE klass, int64_t rows, int64_t cols, const char *name)
{
    cumo_narray_t *nx = check_contiguous_array(x, klass, 2, name);
    if ((int64_t)CUMO_NA_SHAPE(nx)[0] != rows || (int64_t)CUMO_NA_SHAPE(nx)[1] != cols) {
        rb_raise(cumo_na_eShapeError, "%s must be of shape [%"PRId64", %"PRId64"]", name, rows, cols);
    }
}

/*
  Computes the singular value decomposition A = U S V^H in place with
  cusolverDnXgesvd, for m >= n.

  @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
    contiguous, of shape [n, m]: the column-major m by n matrix, overwritten
  @param s [Cumo::SFloat, Cumo::DFloat] contiguous, of length n, filled with
    the singular values in descending order
  @param u [Cumo::NArray, nil] of the class of a: the column-major U, of
    shape [m, m] for job "A" and [n, m] for "S", or nil for "N"
  @param vt [Cumo::NArray, nil] of the class of a and of shape [n, n]: the
    column-major V^H, or nil for "N"
  @param job [String] "A", "S" or "N", for U and V^H alike
  @return [Integer, Symbol] the info cuSOLVER reports, or :nan if a has a NaN
  @private
 */
static VALUE
rb_cusolver_gesvd(VALUE self, VALUE a, VALUE s, VALUE u, VALUE vt, VALUE job)
{
    cusolver_call_t c = {0};
    cumo_narray_t *na;
    cumo_narray_t *ns;
    const char *j = StringValueCStr(job);

    if (strcmp(j, "A") != 0 && strcmp(j, "S") != 0 && strcmp(j, "N") != 0) {
        rb_raise(rb_eArgError, "job must be \"A\", \"S\" or \"N\"");
    }
    c.job = j[0];
    na = check_contiguous_array(a, Qnil, 2, "a");
    c.dtype = cusolver_dtype(a);
    c.m = (int64_t)CUMO_NA_SHAPE(na)[1];
    c.n = (int64_t)CUMO_NA_SHAPE(na)[0];
    if (c.m < c.n) {
        rb_raise(cumo_na_eShapeError, "a must have at least as many rows as columns");
    }
    ns = check_contiguous_array(s, eigen_real_class(c.dtype), 1, "s");
    if ((int64_t)CUMO_NA_SHAPE(ns)[0] != c.n) {
        rb_raise(cumo_na_eShapeError, "s must have %"PRId64" elements", c.n);
    }
    if (c.job == 'N') {
        if (!NIL_P(u) || !NIL_P(vt)) {
            rb_raise(rb_eArgError, "u and vt must be nil for job \"N\"");
        }
    } else {
        check_shape(u, rb_obj_class(a), c.job == 'A' ? c.m : c.n, c.m, "u");
        check_shape(vt, rb_obj_class(a), c.n, c.n, "vt");
    }
    if (c.n == 0) {
        return INT2FIX(0);
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(s, CUMO_NA_ARG_WRITE);
    if (c.job != 'N') {
        cumo_na_arg_ready(u, CUMO_NA_ARG_WRITE);
        cumo_na_arg_ready(vt, CUMO_NA_ARG_WRITE);
    }
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.m * c.n));
    c.w = cumo_na_arg_pointer(s, CUMO_NA_ARG_WRITE, "s", (size_t)c.n);
    if (c.job != 'N') {
        c.u = cumo_na_arg_pointer(u, CUMO_NA_ARG_WRITE, "u", (size_t)(c.m * (c.job == 'A' ? c.m : c.n)));
        c.vt = cumo_na_arg_pointer(vt, CUMO_NA_ARG_WRITE, "vt", (size_t)(c.n * c.n));
    }
    rb_ensure(gesvd_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return info_value(&c);
}

/*
  @private
 */
static VALUE
rb_cusolver_gesvdj_batched(VALUE self, VALUE a, VALUE s)
{
    cusolver_call_t c = {0};
    cumo_narray_t *na;
    cumo_narray_t *ns;

    na = check_contiguous_array(a, Qnil, 3, "a");
    c.dtype = cusolver_dtype(a);
    c.k = (int64_t)CUMO_NA_SHAPE(na)[0];
    c.n = (int64_t)CUMO_NA_SHAPE(na)[1];
    c.m = (int64_t)CUMO_NA_SHAPE(na)[2];
    if (c.m > CUSOLVER_BATCHED_SVD_MAX || c.n > CUSOLVER_BATCHED_SVD_MAX) {
        rb_raise(cumo_na_eShapeError, "a must have at most %d rows and columns", CUSOLVER_BATCHED_SVD_MAX);
    }
    ns = check_contiguous_array(s, eigen_real_class(c.dtype), 2, "s");
    if ((int64_t)CUMO_NA_SHAPE(ns)[0] != c.k || (int64_t)CUMO_NA_SHAPE(ns)[1] != (c.m < c.n ? c.m : c.n)) {
        rb_raise(cumo_na_eShapeError, "s must have the shape [%"PRId64", %"PRId64"]", c.k, c.m < c.n ? c.m : c.n);
    }
    if (c.k == 0 || c.m == 0 || c.n == 0) {
        return INT2FIX(0);
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(s, CUMO_NA_ARG_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.k * c.n * c.m));
    c.w = cumo_na_arg_pointer(s, CUMO_NA_ARG_WRITE, "s", (size_t)(c.k * (c.m < c.n ? c.m : c.n)));
    rb_ensure(gesvdj_batched_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return INT2NUM(c.info);
}

static int64_t
check_tau(VALUE tau, VALUE a, int64_t k)
{
    cumo_narray_t *nt = check_contiguous_array(tau, rb_obj_class(a), 1, "tau");
    if (k >= 0 && (int64_t)CUMO_NA_SHAPE(nt)[0] != k) {
        rb_raise(cumo_na_eShapeError, "tau must have %"PRId64" elements", k);
    }
    return (int64_t)CUMO_NA_SHAPE(nt)[0];
}

/*
  Computes the QR factorization A = Q R in place with cusolverDnXgeqrf, as
  LAPACK's geqrf does: R in the upper triangle and the Householder vectors
  of Q below it.

  @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
    contiguous, of shape [n, m]: the column-major m by n matrix, overwritten
  @param tau [Cumo::NArray] of the class of a, contiguous, of length
    min(m, n): filled with the scalar factors of the reflectors
  @return [nil]
  @private
 */
static VALUE
rb_cusolver_geqrf(VALUE self, VALUE a, VALUE tau)
{
    cusolver_call_t c = {0};
    cumo_narray_t *na = check_contiguous_array(a, Qnil, 2, "a");

    c.dtype = cusolver_dtype(a);
    c.m = (int64_t)CUMO_NA_SHAPE(na)[1];
    c.n = (int64_t)CUMO_NA_SHAPE(na)[0];
    check_tau(tau, a, c.m < c.n ? c.m : c.n);
    if (c.m == 0 || c.n == 0) {
        return Qnil;
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(tau, CUMO_NA_ARG_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.m * c.n));
    c.tau = cumo_na_arg_pointer(tau, CUMO_NA_ARG_WRITE, "tau", (size_t)(c.m < c.n ? c.m : c.n));
    rb_ensure(geqrf_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return Qnil;
}

/*
  Forms the m by n matrix Q with orthonormal columns from the first k
  reflectors geqrf answered, in place with cusolverDn<t>orgqr or ungqr.

  @param a [Cumo::NArray] contiguous, of shape [n, m] with m >= n: the
    column-major reflectors, overwritten with Q
  @param tau [Cumo::NArray] of the class of a, of length k
  @return [nil]
  @private
 */
static VALUE
rb_cusolver_orgqr(VALUE self, VALUE a, VALUE tau)
{
    cusolver_call_t c = {0};
    cumo_narray_t *na = check_contiguous_array(a, Qnil, 2, "a");

    c.dtype = cusolver_dtype(a);
    c.m = (int64_t)CUMO_NA_SHAPE(na)[1];
    c.n = (int64_t)CUMO_NA_SHAPE(na)[0];
    c.k = check_tau(tau, a, -1);
    if (c.m < c.n || c.n < c.k) {
        rb_raise(cumo_na_eShapeError, "orgqr needs m >= n >= k");
    }
    if (c.m > INT_MAX) {
        rb_raise(rb_eArgError, "a is too large for orgqr");
    }
    if (c.n == 0) {
        return Qnil;
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(tau, CUMO_NA_ARG_READ);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.m * c.n));
    c.tau = cumo_na_arg_pointer(tau, CUMO_NA_ARG_READ, "tau", (size_t)c.k);
    rb_ensure(orgqr_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return Qnil;
}

#ifdef HAVE_CUSOLVERDNXGEEV
static VALUE
geev_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
    cudaDataType wtype = (c->dtype == CUDA_R_32F || c->dtype == CUDA_C_32F) ? CUDA_C_32F : CUDA_C_64F;
    size_t d_size = 0;
    size_t h_size = 0;

    // geev fails with CUSOLVER_STATUS_INTERNAL_ERROR on a NaN.
    find_nan(c, c->n, c->n, 0);
    read_info(c);
    if (c->has_nan) return Qnil;
    check_call(cusolverDnXgeev_bufferSize(
            c->ctx.handle, c->ctx.params, CUSOLVER_EIG_MODE_NOVECTOR, c->jobz, c->n, c->dtype, c->a, c->n,
            wtype, c->w, c->dtype, NULL, c->n, c->dtype, c->u, c->n, c->dtype, &d_size, &h_size));
    c->d_info = c->ctx.scratch->info;
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    cumo_cuda_cusolver_check_status(cusolverDnXgeev(
            c->ctx.handle, c->ctx.params, CUSOLVER_EIG_MODE_NOVECTOR, c->jobz, c->n, c->dtype, c->a, c->n,
            wtype, c->w, c->dtype, NULL, c->n, c->dtype, c->u, c->n, c->dtype,
            c->d_work, d_size, c->h_work, h_size, c->d_info));
    read_info(c);
    return Qnil;
}

/*
  Computes the eigenvalues and the right eigenvectors of a general square
  matrix in place with cusolverDnXgeev, which has no left eigenvectors.

  @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
    contiguous, of shape [n, n]: the column-major matrix, overwritten
  @param w [Cumo::SComplex, Cumo::DComplex] contiguous, of length n, of the
    precision of a: the eigenvalues
  @param vr [Cumo::NArray, nil] of the class of a, contiguous, of shape
    [n, n]: the column-major right eigenvectors, packed as LAPACK packs
    them for a real a, or nil for none
  @return [Integer, Symbol] the info cuSOLVER reports, or :nan if a has a
    NaN, for which cuSOLVER is not called
  @private
 */
static VALUE
rb_cusolver_geev(VALUE self, VALUE a, VALUE w, VALUE vr)
{
    cusolver_call_t c = {0};
    cumo_narray_t *nw;

    c.n = check_square_matrix(a, "a");
    c.dtype = cusolver_dtype(a);
    nw = check_contiguous_array(w, eigen_real_class(c.dtype) == cumo_cSFloat ? cumo_cSComplex : cumo_cDComplex, 1, "w");
    if ((int64_t)CUMO_NA_SHAPE(nw)[0] != c.n) {
        rb_raise(cumo_na_eShapeError, "w must have %"PRId64" elements", c.n);
    }
    c.jobz = NIL_P(vr) ? CUSOLVER_EIG_MODE_NOVECTOR : CUSOLVER_EIG_MODE_VECTOR;
    if (!NIL_P(vr)) {
        check_shape(vr, rb_obj_class(a), c.n, c.n, "vr");
    }
    if (c.n == 0) {
        return INT2FIX(0);
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(w, CUMO_NA_ARG_WRITE);
    if (!NIL_P(vr)) {
        cumo_na_arg_ready(vr, CUMO_NA_ARG_WRITE);
    }
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.n * c.n));
    c.w = cumo_na_arg_pointer(w, CUMO_NA_ARG_WRITE, "w", (size_t)c.n);
    if (!NIL_P(vr)) {
        c.u = cumo_na_arg_pointer(vr, CUMO_NA_ARG_WRITE, "vr", (size_t)(c.n * c.n));
    }
    rb_ensure(geev_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return info_value(&c);
}
#endif // HAVE_CUSOLVERDNXGEEV

#if defined(HAVE_CUSOLVERDNXSYTRF) && defined(HAVE_CUSOLVERDNXHETRF)
#define CUMO_CUSOLVER_HETRF
#endif

static VALUE
sytrf_body(VALUE arg)
{
    cusolver_call_t *c = (cusolver_call_t*)arg;
#ifdef HAVE_CUSOLVERDNXSYTRF
    size_t d_size = 0;
    size_t h_size = 0;
#endif

    c->d_info = c->ctx.scratch->info;
#ifdef CUMO_CUSOLVER_HETRF
    if (c->job == 'H') {
        size_t elsize = c->dtype == CUDA_C_32F ? sizeof(cuComplex) : sizeof(cuDoubleComplex);
        check_call(cusolverDnXhetrf_bufferSize(
                c->ctx.handle, c->ctx.params, c->uplo, c->n, c->dtype, c->a, c->n, c->ipiv, c->dtype,
                &d_size, &h_size));
        if (d_size > 0) c->d_work = cusolver_work(c, d_size);
        if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
        find_nan(c, c->n, c->n, uplo_letter(c->uplo));
        cumo_cuda_runtime_check_status(cudaMemset2DAsync(
                (char*)c->a + elsize / 2, elsize * (size_t)(c->n + 1), 0, elsize / 2, (size_t)c->n,
                cumo_cuda_stream()));
        cumo_cuda_cusolver_check_status(cusolverDnXhetrf(
                c->ctx.handle, c->ctx.params, c->uplo, c->n, c->dtype, c->a, c->n, c->ipiv, c->dtype,
                c->d_work, d_size, c->h_work, h_size, c->d_info));
        read_info(c);
        return Qnil;
    }
#endif
#ifdef HAVE_CUSOLVERDNXSYTRF
    check_call(cusolverDnXsytrf_bufferSize(
            c->ctx.handle, c->ctx.params, c->uplo, c->n, c->dtype, c->a, c->n, c->ipiv, c->dtype,
            &d_size, &h_size));
    if (d_size > 0) c->d_work = cusolver_work(c, d_size);
    if (h_size > 0) c->h_work = cusolver_host_work(c, h_size);
    find_nan(c, c->n, c->n, uplo_letter(c->uplo));
    cumo_cuda_cusolver_check_status(cusolverDnXsytrf(
            c->ctx.handle, c->ctx.params, c->uplo, c->n, c->dtype, c->a, c->n, c->ipiv, c->dtype,
            c->d_work, d_size, c->h_work, h_size, c->d_info));
#else
    {
        cusolverDnHandle_t h = c->ctx.handle;
        int n = (int)c->n;
        int lwork = 0;
        switch (c->dtype) {
#define SYTRF(prefix, type)                                                                         \
            check_call(cusolverDn##prefix##sytrf_bufferSize(h, n, (type*)c->a, n, &lwork));       \
            c->d_work = cusolver_work(c, sizeof(type) * (lwork > 0 ? lwork : 1));                  \
            find_nan(c, c->n, c->n, uplo_letter(c->uplo));                                          \
            cumo_cuda_cusolver_check_status(cusolverDn##prefix##sytrf(                               \
                    h, c->uplo, n, (type*)c->a, n, c->ipiv32, (type*)c->d_work, lwork, c->d_info));  \
            break
        case CUDA_R_32F: SYTRF(S, float);
        case CUDA_R_64F: SYTRF(D, double);
        case CUDA_C_32F: SYTRF(C, cuComplex);
        default: SYTRF(Z, cuDoubleComplex);
#undef SYTRF
        }
    }
#endif
    read_info(c);
    return Qnil;
}

/*
  Factorizes a symmetric or Hermitian matrix in place as A = U D U^T or
  A = L D L^T (U^H and L^H for a Hermitian one) by the Bunch-Kaufman
  diagonal pivoting, with cusolverDnXsytrf or cusolverDnXhetrf, or the
  legacy cusolverDn<t>sytrf where cuSOLVER has no Xsytrf.

  @param a [Cumo::SFloat, Cumo::DFloat, Cumo::SComplex, Cumo::DComplex]
    contiguous, of shape [n, n]: the column-major matrix, whose uplo
    triangle is overwritten with the factors
  @param uplo [String] "U" or "L"
  @param hermitian [Boolean] whether a complex a is Hermitian rather than
    symmetric. The imaginary part of its diagonal, which LAPACK ignores and
    Xhetrf reads, is zeroed first.
  @return [Array] the pivots as LAPACK answers them, a Cumo::Int64, or a
    Cumo::Int32 from the legacy sytrf, and the info cuSOLVER reports, or
    :nan if the uplo triangle of a has a NaN
  @raise [NotImplementedError] for a Hermitian a where cuSOLVER has no
    Xhetrf
  @private
 */
static VALUE
rb_cusolver_sytrf(VALUE self, VALUE a, VALUE uplo, VALUE hermitian)
{
    cusolver_call_t c = {0};
    size_t n;
    VALUE ipiv;

    c.n = check_square_matrix(a, "a");
    c.dtype = cusolver_dtype(a);
    c.uplo = parse_uplo(uplo);
    c.job = RTEST(hermitian) && (c.dtype == CUDA_C_32F || c.dtype == CUDA_C_64F) ? 'H' : 'S';
#ifndef CUMO_CUSOLVER_HETRF
    if (c.job == 'H') {
        rb_raise(rb_eNotImpError, "Cumo is built with a cuSOLVER that has no cusolverDnXhetrf");
    }
#endif
    n = (size_t)c.n;
#ifdef HAVE_CUSOLVERDNXSYTRF
    ipiv = cumo_na_new(cumo_cInt64, 1, &n);
#else
    if (c.n > INT_MAX) {
        rb_raise(rb_eArgError, "a is too large for sytrf");
    }
    ipiv = cumo_na_new(cumo_cInt32, 1, &n);
#endif
    if (c.n == 0) {
        return rb_assoc_new(ipiv, INT2FIX(0));
    }
    cumo_na_arg_ready(a, CUMO_NA_ARG_READ_WRITE);
    cumo_na_arg_ready(ipiv, CUMO_NA_ARG_WRITE);
    c.ctx = cusolver_context();
    c.a = cumo_na_arg_pointer(a, CUMO_NA_ARG_READ_WRITE, "a", (size_t)(c.n * c.n));
#ifdef HAVE_CUSOLVERDNXSYTRF
    c.ipiv = (int64_t*)cumo_na_arg_pointer(ipiv, CUMO_NA_ARG_WRITE, "ipiv", n);
#else
    c.ipiv32 = (int*)cumo_na_arg_pointer(ipiv, CUMO_NA_ARG_WRITE, "ipiv", n);
#endif
    rb_ensure(sytrf_body, (VALUE)&c, call_ensure, (VALUE)&c);
    return rb_assoc_new(ipiv, info_value(&c));
}

#endif // CUSOLVER_FOUND

/*
  Returns availability of cuSOLVER.

  @return [Boolean] Returns true if cuSOLVER is available
 */
static VALUE
rb_cusolver_available_p(VALUE self)
{
#ifdef CUSOLVER_FOUND
    return Qtrue;
#else
    return Qfalse;
#endif
}

void
Init_cumo_cuda_cusolver(void)
{
    VALUE mCumo = rb_define_module("Cumo");
    VALUE mCUDA = rb_define_module_under(mCumo, "CUDA");

    /*
      Document-module: Cumo::CUDA::Cusolver

      cuSOLVER, which the factorizations and the solvers of Cumo::Linalg run on.
    */
    mCusolver = rb_define_module_under(mCUDA, "Cusolver");
    /*
      Document-class: Cumo::CUDA::CusolverError

      Raised when a call to cuSOLVER fails.
    */
    eCusolverError = rb_define_class_under(mCUDA, "CusolverError", rb_eStandardError);

    rb_define_singleton_method(mCusolver, "available?", rb_cusolver_available_p, 0);
#ifdef CUSOLVER_FOUND
    cumo_cuda_thread_local_init(&contexts, sizeof(cusolver_context_t));
    cumo_cuda_thread_local_init(&scratches, sizeof(cusolver_scratch_t));
    cumo_cuda_thread_local_on_exit(&scratches, cusolver_scratch_release);
    rb_define_singleton_method(mCusolver, "version", rb_cusolver_version, 0);
    rb_define_singleton_method(mCusolver, "getrf", rb_cusolver_getrf, -1);
    rb_define_singleton_method(mCusolver, "getrs", rb_cusolver_getrs, -1);
    rb_define_singleton_method(mCusolver, "potrf", rb_cusolver_potrf, -1);
    rb_define_singleton_method(mCusolver, "potrs", rb_cusolver_potrs, 3);
    rb_define_singleton_method(mCusolver, "potri", rb_cusolver_potri, 2);
    rb_define_singleton_method(mCusolver, "uplo", rb_cusolver_uplo, 1);
    rb_define_singleton_method(mCusolver, "syevd", rb_cusolver_syevd, 5);
    rb_define_singleton_method(mCusolver, "sygvd", rb_cusolver_sygvd, 6);
    rb_define_singleton_method(mCusolver, "gesvd", rb_cusolver_gesvd, 5);
    rb_define_singleton_method(mCusolver, "gesvdj_batched", rb_cusolver_gesvdj_batched, 2);
    /* @private */
    rb_define_const(mCusolver, "BATCHED_SVD_MAX", INT2FIX(CUSOLVER_BATCHED_SVD_MAX));
    rb_define_singleton_method(mCusolver, "geqrf", rb_cusolver_geqrf, 2);
    rb_define_singleton_method(mCusolver, "orgqr", rb_cusolver_orgqr, 2);
    rb_define_singleton_method(mCusolver, "sytrf", rb_cusolver_sytrf, 3);
#ifdef HAVE_CUSOLVERDNXGEEV
    rb_define_singleton_method(mCusolver, "geev", rb_cusolver_geev, 3);
    rb_funcall(mCusolver, rb_intern("private_class_method"), 1, ID2SYM(rb_intern("geev")));
#endif
    rb_funcall(mCusolver, rb_intern("private_class_method"), 13,
               ID2SYM(rb_intern("sytrf")), ID2SYM(rb_intern("geqrf")), ID2SYM(rb_intern("orgqr")), ID2SYM(rb_intern("gesvd")),
               ID2SYM(rb_intern("gesvdj_batched")),
               ID2SYM(rb_intern("syevd")), ID2SYM(rb_intern("sygvd")), ID2SYM(rb_intern("uplo")),
               ID2SYM(rb_intern("getrf")), ID2SYM(rb_intern("getrs")),
               ID2SYM(rb_intern("potrf")), ID2SYM(rb_intern("potrs")), ID2SYM(rb_intern("potri")));
#endif // CUSOLVER_FOUND
}
