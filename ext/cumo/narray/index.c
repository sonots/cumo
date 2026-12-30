#include <string.h>
#include <ruby.h>
#include <ruby/st.h>
#include "cumo.h"
#include "cumo/narray.h"
#include "cumo/cuda/runtime.h"
#include "cumo/cuda/memory_pool.h"
#include "cumo/template.h"

#if   SIZEOF_VOIDP == 8
#define cIndex cumo_cInt64
#elif SIZEOF_VOIDP == 4
#define cIndex cumo_cInt32
#endif


// @example
//     a[1..3,1] generates two cumo_na_index_arg_t(s). First is for 1..3, and second is for 1.
typedef struct {
    size_t  n; // the number of elements of the dimesnion
    size_t  beg; // the starting point in the dimension
    ssize_t step; // the step size of the dimension
    size_t *idx; // list of indices
    int     reduce; // true if the dimension is reduced by addition
    int     orig_dim; // the dimension of original array
} cumo_na_index_arg_t;


static void
print_index_arg(cumo_na_index_arg_t *q, int n)
{
    int i;
    printf("cumo_na_index_arg_t = 0x%"SZF"x {\n",(size_t)q);
    for (i=0; i<n; i++) {
        printf("  q[%d].n=%"SZF"d\n",i,q[i].n);
        printf("  q[%d].beg=%"SZF"d\n",i,q[i].beg);
        printf("  q[%d].step=%"SZF"d\n",i,q[i].step);
        printf("  q[%d].idx=0x%"SZF"x (cuda:%d)\n",i,(size_t)q[i].idx, cumo_cuda_runtime_is_device_memory(q[i].idx));
        // printf("  q[%d].idx=0x%"SZF"x\n",i,(size_t)q[i].idx);
        printf("  q[%d].reduce=0x%x\n",i,q[i].reduce);
        printf("  q[%d].orig_dim=%d\n",i,q[i].orig_dim);
    }
    printf("}\n");
}

static VALUE cumo_sym_ast;
static VALUE cumo_sym_all;
//static VALUE cumo_sym_reduce;
static VALUE cumo_sym_minus;
static VALUE cumo_sym_new;
static VALUE cumo_sym_reverse;
static VALUE cumo_sym_plus;
static VALUE cumo_sym_sum;
static VALUE cumo_sym_tilde;
static VALUE cumo_sym_rest;
static ID cumo_id_each;
static ID cumo_id_step;
static ID cumo_id_dup;
static ID cumo_id_bracket;
static ID cumo_id_shift_left;
static ID cumo_id_where;


static void
cumo_na_index_set_step(cumo_na_index_arg_t *q, int i, size_t n, size_t beg, ssize_t step)
{
    q->n    = n;
    q->beg  = n == 0 ? 0 : beg;
    q->step = step;
    q->idx  = NULL;
    q->reduce = 0;
    q->orig_dim = i;
}

static void
cumo_na_index_set_scalar(cumo_na_index_arg_t *q, int i, ssize_t size, ssize_t x)
{
    if (x < -size || x >= size)
        rb_raise(rb_eRangeError,
                  "array index (%"SZF"d) is out of array size (%"SZF"d)",
                  x, size);
    if (x < 0)
        x += size;
    q->n    = 1;
    q->beg  = x;
    q->step = 0;
    q->idx  = NULL;
    q->reduce = 0;
    q->orig_dim = i;
}

static inline ssize_t
cumo_na_range_check(ssize_t pos, ssize_t size, int dim)
{
    ssize_t idx=pos;

    if (idx < 0) idx += size;
    if (idx < 0 || idx >= size) {
        rb_raise(rb_eIndexError, "index=%"SZF"d out of shape[%d]=%"SZF"d",
                 pos, dim, size);
    }
    return idx;
}

// An index array a view holds is freed only through index_owned and kept alive
// only through index_owner, so one that has neither leaks when this view is its
// last reference and dangles when it is not. The free hook cannot tell those
// apart, and never sees a view that is held for the life of the program, so ask
// here instead: every constructor passes through on its way out.
void
cumo_na_index_check_stray(cumo_narray_view_t *nv)
{
    static uint64_t warned = 0;
    uint64_t bit;
    int i;

    for (i = 0; i < nv->base.ndim; i++) {
        bit = (uint64_t)1 << i;
        if ((warned & bit) || !CUMO_SDX_IS_INDEX(nv->stridx[i])) {
            continue;
        }
        if (CUMO_SDX_GET_INDEX(nv->stridx[i]) == NULL) {
            continue;
        }
        if ((nv->index_owned & bit) || RTEST(nv->index_owner)) {
            continue;
        }
        warned |= bit;
        rb_warn("cumo: dimension %d of a view holds an index array it neither "
                "owns nor borrows. Its constructor set stridx without "
                "cumo_na_index_own or cumo_na_index_borrow, so the array leaks "
                "if nothing else holds it, and dangles if something does.", i);
    }
}

// Kernels fill a view's index arrays and read them in device memory, and
// nothing writes one again. The host never reads them there: it takes a copy
// the first time it needs one, which the view that owns the array keeps, so
// only that first time waits for the device.

// Up to this many entries, all of them come over in the time one takes. This is
// a tuning value, not a hard limit.
#define CUMO_NA_INDEX_HOST_WHOLE 2048

// Where the host's copy of idx, an index array of nv, is kept: in the view that
// owns the array, which is nv or the one nv borrows it from. n is how many
// entries idx has.
static cumo_na_index_host_t *
cumo_na_index_host_of(cumo_narray_view_t *nv, const size_t *idx, size_t *n)
{
    int i;

    for (;;) {
        for (i = 0; i < nv->base.ndim; i++) {
            if (CUMO_SDX_GET_INDEX(nv->stridx[i]) == idx) {
                break;
            }
        }
        if (i == nv->base.ndim) {
            rb_bug("cumo_na_index_host_of: the view has no such index array");
        }
        if ((nv->index_owned & ((uint64_t)1 << i)) || !RTEST(nv->index_owner)) {
            break;
        }
        CumoGetNArrayView(nv->index_owner, nv);
    }
    if (nv->index_host == NULL) {
        nv->index_host = ZALLOC_N(cumo_na_index_host_t, nv->base.ndim);
    }
    *n = nv->base.shape[i];
    return &nv->index_host[i];
}

// The fill may have been queued on a stream or a device that is no longer the
// current one, so this waits for the whole device the array was made on.
static void
cumo_na_index_host_wait(cumo_na_index_host_t *host, const size_t *idx)
{
    struct cudaPointerAttributes attrs;
    cudaError_t status;
    int device;

    if (host->waited) {
        return;
    }
    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("index", "any");
    cumo_cuda_runtime_check_status(cudaPointerGetAttributes(&attrs, idx));
    device = cumo_cuda_runtime_get_device();
    if (attrs.device == device) {
        cumo_cuda_runtime_device_synchronize();
    } else {
        cumo_cuda_runtime_check_status(cudaSetDevice(attrs.device));
        status = cudaDeviceSynchronize();
        cumo_cuda_runtime_check_status(cudaSetDevice(device));
        cumo_cuda_runtime_check_status(status);
    }
    host->waited = true;
}

static size_t *
cumo_na_index_host_fill(cumo_na_index_host_t *host, const size_t *idx, size_t n)
{
    if (!host->filled) {
        cumo_na_index_host_wait(host, idx);
        if (host->entries == NULL) {
            host->entries = ALLOC_N(size_t, n);
        }
        cumo_cuda_runtime_check_status(
            cumo_cuda_runtime_memcpy_to_host(host->entries, idx, sizeof(size_t) * n));
        host->filled = true;
    }
    return host->entries;
}

// The host's copy of idx, an index array of nv. A dimension of no elements has
// NULL for its array, and for the copy.
size_t *
cumo_na_index_host(cumo_narray_view_t *nv, size_t *idx)
{
    size_t n;
    cumo_na_index_host_t *host;

    if (idx == NULL) {
        return NULL;
    }
    host = cumo_na_index_host_of(nv, idx, &n);
    return cumo_na_index_host_fill(host, idx, n);
}

// Where each index of an axis is named last, or nil if none is named twice.
static VALUE
na_index_last(const size_t *idx, size_t n)
{
    st_table *seen;
    st_data_t at;
    size_t i;
    VALUE last = Qnil;

    for (i=1; i<n && (ssize_t)idx[i-1] < (ssize_t)idx[i]; i++);
    if (i >= n) {
        return Qnil;
    }
    seen = st_init_numtable_with_size(n);
    for (i=0; i<n; i++) {
        st_insert(seen, idx[i], i);
    }
    if (seen->num_entries < n) {
        last = rb_ary_new_capa(n);
        for (i=0; i<n; i++) {
            st_lookup(seen, idx[i], &at);
            rb_ary_push(last, SIZET2NUM(at));
        }
    }
    st_free_table(seen);
    return last;
}

// A kernel stores in no order, so where self names a place more than once, all
// that goes there has to be the value a loop would leave.
VALUE
cumo_na_last_of_repeated(VALUE self, VALUE values)
{
    cumo_narray_t *na;
    cumo_narray_view_t *nv;
    VALUE *idx;
    int i, repeated = 0;

    CumoGetNArray(self, na);
    if (na->type != CUMO_NARRAY_VIEW_T) {
        return values;
    }
    nv = (cumo_narray_view_t*)na;
    idx = ALLOCA_N(VALUE, na->ndim);
    for (i=0; i<na->ndim; i++) {
        VALUE last = Qnil;
        if (CUMO_SDX_IS_INDEX(nv->stridx[i])) {
            last = na_index_last(cumo_na_index_host(nv, CUMO_SDX_GET_INDEX(nv->stridx[i])), na->shape[i]);
        }
        idx[i] = NIL_P(last) ? Qtrue : last;
        repeated |= !NIL_P(last);
    }
    return repeated ? cumo_na_aref_main(na->ndim, idx, values, 1, na->ndim, 0) : values;
}

// The index array of a dimension, for a kernel to read. Another device may have
// made it, as part of the view.
size_t *
cumo_na_index_to_read(cumo_stridx_t sdx)
{
    size_t *idx = CUMO_SDX_GET_INDEX(sdx);

    cumo_cuda_memory_before_use(idx, false);
    return idx;
}

// Entry k of idx, an index array of nv. A long array gives up the first entry
// asked for on its own, since many a view is only ever asked for one.
size_t
cumo_na_index_host_at(cumo_narray_view_t *nv, size_t *idx, size_t k)
{
    size_t n, entry;
    cumo_na_index_host_t *host = cumo_na_index_host_of(nv, idx, &n);

    if (host->waited || n <= CUMO_NA_INDEX_HOST_WHOLE) {
        return cumo_na_index_host_fill(host, idx, n)[k];
    }
    cumo_na_index_host_wait(host, idx);
    cumo_cuda_runtime_check_status(
        cumo_cuda_runtime_memcpy_to_host(&entry, idx + k, sizeof(entry)));
    return entry;
}

void
cumo_na_index_host_free(cumo_narray_view_t *nv)
{
    int i;

    if (nv->index_host == NULL) {
        return;
    }
    for (i = 0; i < nv->base.ndim; i++) {
        xfree(nv->index_host[i].entries);
    }
    xfree(nv->index_host);
    nv->index_host = NULL;
}

size_t
cumo_na_index_host_memsize(const cumo_narray_view_t *nv)
{
    size_t size = 0;
    int i;

    if (nv->index_host == NULL) {
        return 0;
    }
    for (i = 0; i < nv->base.ndim; i++) {
        size += sizeof(cumo_na_index_host_t);
        if (nv->index_host[i].entries != NULL) {
            size += sizeof(size_t) * nv->base.shape[i];
        }
    }
    return size;
}

// Hands back a nested Array as the NArray it makes, and anything else as it is.
// Only an element with dimensions of its own gives an Array more than one, and
// making an NArray of a flat one to find that out would copy it to the device.
VALUE
cumo_na_index_nested_to_narray(VALUE idx)
{
    long i;

    if (!RB_TYPE_P(idx, T_ARRAY)) {
        return idx;
    }
    for (i = 0; i < RARRAY_LEN(idx); ++i) {
        VALUE e = RARRAY_AREF(idx, i);
        if (RB_TYPE_P(e, T_ARRAY) ||
                (RB_TYPE_P(e, T_DATA) && CumoIsNArray(e) && CUMO_RNARRAY_NDIM(e) > 0)) {
            return rb_apply(cumo_cNArray, cumo_id_bracket, idx);
        }
    }
    return idx;
}

// whether a is an Array of true and false alone
static int
cumo_na_is_mask_array(VALUE a)
{
    long i;

    if (!RB_TYPE_P(a, T_ARRAY)) {
        return 0;
    }
    for (i = 0; i < RARRAY_LEN(a); ++i) {
        VALUE v = RARRAY_AREF(a, i);
        if (v != Qtrue && v != Qfalse) {
            return 0;
        }
    }
    return i > 0;
}

// where the elements of a mask array are true
static VALUE
cumo_na_mask_array_where(VALUE mask)
{
    long i;
    VALUE idx = rb_ary_new();

    for (i = 0; i < RARRAY_LEN(mask); ++i) {
        if (RARRAY_AREF(mask, i) == Qtrue) {
            rb_ary_push(idx, LONG2NUM(i));
        }
    }
    return idx;
}

// copy ruby array to idx
static void
cumo_na_parse_array(VALUE ary, int orig_dim, ssize_t size, cumo_na_index_arg_t *q, int at_mode)
{
    int k;
    VALUE buf;
    cudaError_t status;
    int n;

    // Found here, the places need no wait for the device, which a Cumo::Bit
    // would take to count them.
    if (cumo_na_is_mask_array(ary)) {
        if (RARRAY_LEN(ary) != size) {
            rb_raise(rb_eIndexError, "mask size mismatch");
        }
        ary = cumo_na_mask_array_where(ary);
    }
    n = RARRAY_LEN(ary);

    if (n == 0) {
        cumo_na_index_set_step(q, orig_dim, 0, 0, 1);
        return;
    }

    // A step names the one element a one-element subscript does, without a
    // device allocation, a kernel to fill it, or the synchronize a loop pays
    // to read that one entry back. at() is left out: it gathers through an
    // index array whatever it is given, so a step only moves the same work,
    // and its synchronize, into cumo_na_index_at_nadata.
    if (n == 1 && !at_mode) {
        cumo_na_index_set_step(q, orig_dim, 1,
            cumo_na_range_check(NUM2SSIZET(cumo_na_rary_element(RARRAY_AREF(ary,0))), size, orig_dim), 1);
        return;
    }

    //q->idx = ALLOC_N(size_t, n);
    //for (k=0; k<n; k++) {
    //    q->idx[k] = na_range_check(NUM2SSIZET(RARRAY_AREF(ary,k)), size, orig_dim);
    //}
    // make a contiguous memory on host => copy to device => release it.
    //
    // The host buffer is pageable on purpose. cudaMemcpyAsync only returns once
    // a pageable source has been copied into the driver's staging buffer, so the
    // buffer can be released right away while the DMA to the device carries on.
    // Pinned memory would have to outlive the copy, and there is no way to
    // release it once the copy is done: a stream callback may not call the CUDA
    // API, so cudaFreeHost() there fails with cudaErrorNotPermitted and leaks.
    // The host buffer is a String because the loop below raises on an index
    // out of range, and on one whose to_int leaves nothing to convert: the
    // collector takes the buffer back, where a free placed after the loop is
    // never reached. That same to_int is Ruby, so the address is taken again
    // each time round rather than held across it.
    q->idx = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*n);
    buf = rb_str_tmp_new(cumo_len(sizeof(size_t)*n));
    for (k=0; k<n; k++) {
        VALUE v = cumo_na_rary_element(rb_ary_entry(ary,k));
        size_t i = cumo_na_range_check(NUM2SSIZET(v), size, orig_dim);
        ((size_t*)RSTRING_PTR(buf))[k] = i;
    }
    status = cudaMemcpyAsync(q->idx,RSTRING_PTR(buf),sizeof(size_t)*n,cudaMemcpyHostToDevice,cumo_cuda_stream());
    cumo_cuda_runtime_note_device_write();
    // Hand the bytes back here rather than at the next collection: a subscript
    // is small but every one of them stages a buffer, and waiting for the
    // collector to catch up costs more than the buffer does.
    rb_str_resize(buf, 0);
    RB_GC_GUARD(buf);
    RB_GC_GUARD(ary);
    cumo_cuda_runtime_check_status(status);

    q->n    = n;
    q->beg  = 0;
    q->step = 1;
    q->reduce = 0;
    q->orig_dim = orig_dim;
}

void cumo_na_index_range_check_kernel_launch(size_t *out, const char *in, int elmsz, ssize_t size, uint64_t n, int *oor, size_t *item);

// The width of an Int32 or Int64 index array whose elements sit in a row a
// kernel can read, which is what Bit#where returns, or 0. The stride is checked
// rather than the contiguity, which a Struct field passes with the stride of the
// whole record.
int
cumo_na_index_in_place_width(VALUE a)
{
    VALUE klass = rb_obj_class(a);
    cumo_narray_t *na;
    cumo_narray_view_t *nv;
    int w = (klass == cumo_cInt32) ? 4 : (klass == cumo_cInt64) ? 8 : 0;

    CumoGetNArray(a,na);
    if (w == 0 || CUMO_NA_NDIM(na) != 1) {
        return 0;
    }
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_DATA_T) {
        return w;
    }
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T) {
        nv = (cumo_narray_view_t*)na;
        if (CUMO_SDX_IS_STRIDE(nv->stridx[0]) && CUMO_SDX_GET_STRIDE(nv->stridx[0]) == w) {
            return w;
        }
    }
    return 0;
}

// Hands back indices the host or a kernel can read in a row, with the width of
// each. One that already sits that way is read where it is, since copying it
// cost a launch and a buffer the GC was told about.
static VALUE
cumo_na_index_readable(VALUE a, size_t n, int *elmsz)
{
    VALUE idx;
    int w = cumo_na_index_in_place_width(a);

    if (w != 0) {
        *elmsz = w;
        return a;
    }
    idx = cumo_na_new(cIndex,1,&n);
    cumo_na_store(idx,a);
    *elmsz = (int)sizeof(ssize_t);
    return idx;
}

void cumo_na_index_check_range_kernel_launch(const char *in, int elmsz, ssize_t size, uint64_t n, int *oor, size_t *item);

// A caller that reads the indices where they sit has no copy with the bad ones
// written as zero, so every one is checked before it uses any.
void
cumo_na_index_check_range_in_place(const char *p, int width, uint64_t n, ssize_t size)
{
    int *oor = cumo_cuda_runtime_error_flag_new();
    size_t *item = cumo_cuda_runtime_error_item_new();

    cumo_na_index_check_range_kernel_launch(p, width, size, n, oor, item);
    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_index_check_range_in_place", "any");
    if (cumo_cuda_runtime_error_flag_get(oor)) {
        rb_raise(rb_eIndexError, "index=%"SZF"d out of shape[0]=%"SZF"d", (ssize_t)*item, size);
    }
}

// read an NArray of indices into q
static void
cumo_na_parse_narray_index(VALUE a, int orig_dim, ssize_t size, cumo_na_index_arg_t *q, int at_mode)
{
    VALUE idx;
    cumo_narray_t *na;
    size_t n;
    const char *nidxp;
    int elmsz;
    int *oor;
    size_t *item;

    CumoGetNArray(a,na);
    if (CUMO_NA_NDIM(na) != 1) {
        rb_raise(rb_eIndexError, "should be 1-d NArray");
    }
    if (rb_obj_is_kind_of(a, cumo_cBit)) {
        if (CUMO_NA_SIZE(na) != (size_t)size) {
            rb_raise(rb_eIndexError, "Bit-NArray size mismatch");
        }
        if (size > 0) {
            a = rb_funcall(a, cumo_id_where, 0);
            CumoGetNArray(a,na);
        }
    }
    n = CUMO_NA_SIZE(na);
    if (n == 0) {
        cumo_na_index_set_step(q, orig_dim, 0, 0, 1);
        return;
    }
    // One index names a position rather than a list, so it is read here and
    // the axis is walked by a step. Taking a buffer and a launch to check a
    // single value costs more than reading it.
    if (n == 1 && !at_mode) {
        ssize_t first;
        int32_t first32;
        int64_t first64;
        idx = cumo_na_index_readable(a, n, &elmsz);
        nidxp = cumo_na_get_offset_pointer_for_read(idx); // Cumo::NArray data resides on GPU
        CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_parse_narray_index", "any");
        if (elmsz == 4) {
            cumo_cuda_runtime_check_status(
                cumo_cuda_runtime_memcpy_to_host(&first32,nidxp,sizeof(first32)));
            first = (ssize_t)first32;
        } else {
            cumo_cuda_runtime_check_status(
                cumo_cuda_runtime_memcpy_to_host(&first64,nidxp,sizeof(first64)));
            first = (ssize_t)first64;
        }
        RB_GC_GUARD(idx);
        cumo_na_index_set_step(q, orig_dim, 1,
                               cumo_na_range_check(first, size, orig_dim), 1);
        return;
    }

    // Normalize and range check the rest where they already are. Reading them
    // on the host first, the way cumo_na_parse_array() has to for a Ruby Array,
    // cost a copy each way and a walk over them here. Nothing touches managed
    // memory from the host on this path, which is what breaks under Ractor
    // (sonots/cumo#180), where only the GVL made it atomic. The buffer is taken
    // before the indices are: running short of it runs GC.start, and Ruby code
    // that runs then could free indices that are read where they are.
    q->idx = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*n);
    idx = cumo_na_index_readable(a, n, &elmsz);
    nidxp = cumo_na_get_offset_pointer_for_read(idx); // Cumo::NArray data resides on GPU
    oor = cumo_cuda_runtime_error_flag_new();
    item = cumo_cuda_runtime_error_item_new();
    cumo_na_index_range_check_kernel_launch(q->idx, nidxp, elmsz, size, (uint64_t)n, oor, item);
    RB_GC_GUARD(idx);

    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_parse_narray_index", "any");
    if (cumo_cuda_runtime_error_flag_get(oor)) {
        ssize_t pos = (ssize_t)*item;
        cumo_cuda_runtime_free((char*)q->idx);
        q->idx = NULL;
        rb_raise(rb_eIndexError, "index=%"SZF"d out of shape[%d]=%"SZF"d",
                 pos, orig_dim, size);
    }

    q->n    = n;
    q->beg  = 0;
    q->step = 1;
    q->reduce = 0;
    q->orig_dim = orig_dim;
}

static ssize_t
cumo_na_range_count(ssize_t beg, ssize_t end, int excl, ssize_t step, ssize_t size)
{
    ssize_t last;

    if (step > 0) {
        if (excl ? end <= beg : end < beg) {
            return (beg < 0 || beg > size || end < -1 || end > size) ? -1 : 0;
        }
        last = excl ? end - 1 : end;
    } else {
        if (excl ? end >= beg : end > beg) {
            return (beg < -1 || beg >= size || end < -1 || end > size) ? -1 : 0;
        }
        last = excl ? end + 1 : end;
    }
    if (beg < 0 || beg >= size || last < 0 || last >= size) {
        return -1;
    }
    return (last - beg) / step + 1;
}

static void
cumo_na_parse_range(VALUE range, ssize_t step, int orig_dim, ssize_t size, cumo_na_index_arg_t *q)
{
    // The count is what the subscript names, which an int cannot hold once the
    // dimension is longer than 2**31. The guard below only looked like it
    // caught that: a truncated count came out negative up to 2**32 and was
    // rounded to an empty view, and past that it came out positive and wrong.
    ssize_t n;
    ssize_t beg, end;
    int excl;

    rb_arithmetic_sequence_components_t x;
    rb_arithmetic_sequence_extract(range, &x);
    if (rb_obj_is_kind_of(range, rb_cArithSeq)) {
        if (!RB_INTEGER_TYPE_P(x.step)) {
            rb_raise(rb_eArgError, "step must be an Integer");
        }
        step = NUM2SSIZET(x.step);
    }
    if (step == 0) {
        rb_raise(rb_eArgError, "step must not be zero");
    }

    if (T_NIL == TYPE(x.begin)) { // beginless range
        beg = step > 0 ? 0 : size - 1;
    } else {
        beg = NUM2SSIZET(x.begin);
    }
    if (T_NIL == TYPE(x.end)) { // endless range
        end = step > 0 ? size - 1 : 0;
        excl = 0;
    } else {
        end = NUM2SSIZET(x.end);
        if (end < 0) {
            end += size;
        }
        excl = RTEST(x.exclude_end);
    }
    if (beg < 0) {
        beg += size;
    }
    n = cumo_na_range_count(beg, end, excl, step, size);
    if (n < 0) {
        rb_raise(rb_eRangeError, "%"PRIsVALUE" is out of range for size=%"SZF"d",
                 rb_inspect(range), size);
    }
    cumo_na_index_set_step(q,orig_dim,n,beg,step);
}

void
cumo_na_parse_enumerator_step(VALUE enum_obj, VALUE *pstep)
{
    int len;
    VALUE step;
    cumo_enumerator_t *e;

    if (!RB_TYPE_P(enum_obj, T_DATA)) {
        rb_raise(rb_eTypeError,"wrong argument type (not T_DATA)");
    }
    e = CUMO_RENUMERATOR_PTR(enum_obj);

    if (!rb_obj_is_kind_of(e->obj, rb_cRange)) {
        rb_raise(rb_eTypeError,"not Range object");
    }

    if (e->meth == cumo_id_each) {
        step = INT2NUM(1);
    }
    else if (e->meth == cumo_id_step) {
        if (TYPE(e->args) != T_ARRAY) {
            rb_raise(rb_eArgError,"no argument for step");
        }
        len = RARRAY_LEN(e->args);
        if (len != 1) {
            rb_raise(rb_eArgError,"invalid number of step argument (1 for %d)",len);
        }
        step = RARRAY_AREF(e->args,0);
    } else {
        rb_raise(rb_eTypeError,"unknown Range method: %s",rb_id2name(e->meth));
    }
    if (pstep) *pstep = step;
}

static void
cumo_na_parse_enumerator(VALUE enum_obj, int orig_dim, ssize_t size, cumo_na_index_arg_t *q)
{
    VALUE step;
    cumo_enumerator_t *e;

    if (!RB_TYPE_P(enum_obj, T_DATA)) {
        rb_raise(rb_eTypeError,"wrong argument type (not T_DATA)");
    }
    cumo_na_parse_enumerator_step(enum_obj, &step);
    if (!RB_INTEGER_TYPE_P(step)) {
        rb_raise(rb_eArgError, "step must be an Integer");
    }
    e = CUMO_RENUMERATOR_PTR(enum_obj);
    cumo_na_parse_range(e->obj, NUM2SSIZET(step), orig_dim, size, q); // e->obj : Range Object
}

// Analyze *a* which is *i*-th index object and store the information to q
//
// a: a ruby object of i-th index
// size: size of i-th dimension of original NArray
// i: parse i-th index
// q: parsed information is stored to *q
static void
cumo_na_index_parse_each(volatile VALUE a, ssize_t size, int i, cumo_na_index_arg_t *q, int at_mode)
{
    switch(TYPE(a)) {

    case T_FIXNUM:
        cumo_na_index_set_scalar(q,i,size,FIX2LONG(a));
        break;

    case T_BIGNUM:
        cumo_na_index_set_scalar(q,i,size,NUM2SSIZET(a));
        break;

    case T_FLOAT:
        cumo_na_index_set_scalar(q,i,size,NUM2SSIZET(a));
        break;

    case T_NIL:
    case T_TRUE:
        cumo_na_index_set_step(q,i,size,0,1);
        break;

    case T_SYMBOL:
        if (a==cumo_sym_all || a==cumo_sym_ast) {
            cumo_na_index_set_step(q,i,size,0,1);
        }
        else if (a==cumo_sym_reverse) {
            cumo_na_index_set_step(q,i,size,size-1,-1);
        }
        else if (a==cumo_sym_new) {
            cumo_na_index_set_step(q,i,1,0,1);
        }
        else if (a==cumo_sym_reduce || a==cumo_sym_sum || a==cumo_sym_plus) {
            cumo_na_index_set_step(q,i,size,0,1);
            q->reduce = 1;
        } else {
            rb_raise(rb_eIndexError, "invalid symbol for index");
        }
        break;

    case T_ARRAY:
        cumo_na_parse_array(a, i, size, q, at_mode);
        break;

    default:
        if (rb_obj_is_kind_of(a, rb_cRange)) {
            cumo_na_parse_range(a, 1, i, size, q);
        }
        else if (rb_obj_is_kind_of(a, rb_cArithSeq)) {
            cumo_na_parse_range(a, 1, i, size, q);
        }
        else if (rb_obj_is_kind_of(a, rb_cEnumerator)) {
            cumo_na_parse_enumerator(a, i, size, q);
        }
        // NArray index
        else if (CUMO_NA_CumoIsNArray(a)) {
            cumo_na_parse_narray_index(a, i, size, q, at_mode);
        }
        else {
            rb_raise(rb_eIndexError, "not allowed type");
        }
    }
}


static size_t
cumo_na_index_parse_args(VALUE args, cumo_narray_t *na, cumo_na_index_arg_t *q, int ndim, int at_mode)
{
    int i, j, k, l, nidx;
    size_t total=1;
    VALUE v;

    if (ndim == 0) {
        return /*total*/1;
    }

    nidx = RARRAY_LEN(args);

    for (i=j=k=0; i<nidx; i++) {
        v = RARRAY_AREF(args,i);
        // rest (ellipsis) dimension
        if (v==Qfalse) {
            for (l = ndim - (nidx-1); l>0; l--) {
                //printf("i=%d j=%d k=%d l=%d ndim=%d nidx=%d\n",i,j,k,l,ndim,nidx);
                cumo_na_index_parse_each(Qtrue, na->shape[k], k, &q[j], at_mode);
                if (q[j].n > 1) {
                    total *= q[j].n;
                }
                j++;
                k++;
            }
        }
        // new dimension
        else if (v==cumo_sym_new) {
            // Past the last dimension and with no index array, which is how the
            // aref functions below tell a new axis from a real one.
            cumo_na_index_parse_each(v, 1, na->ndim, &q[j], at_mode);
            j++;
        }
        // other dimension
        else {
            cumo_na_index_parse_each(v, na->shape[k], k, &q[j], at_mode);
            if (q[j].n > 1) {
                total *= q[j].n;
            }
            j++;
            k++;
        }
    }
    return total;
}


static void
cumo_na_get_strides_nadata(const cumo_narray_data_t *na, ssize_t *strides, ssize_t elmsz)
{
    int i = na->base.ndim - 1;
    if (i >= 0) {
        strides[i] = elmsz;
        for (; i>0; i--) {
            strides[i-1] = strides[i] * na->base.shape[i];
        }
    }
}

void cumo_na_index_aref_nadata_index_stride_kernel_launch(size_t *idx, ssize_t s1, uint64_t n);

static void
cumo_na_index_aref_nadata(cumo_narray_data_t *na1, cumo_narray_view_t *na2,
                     cumo_na_index_arg_t *q, ssize_t elmsz, int ndim, int keep_dim)
{
    int i, j;
    ssize_t size, total=1;
    ssize_t stride1;
    ssize_t *strides_na1;
    size_t  *index;
    ssize_t beg, step;
    int *newaxis, n_newaxis=0;
    VALUE m;

    newaxis = ALLOCA_N(int, ndim);
    strides_na1 = ALLOCA_N(ssize_t, na1->base.ndim);
    cumo_na_get_strides_nadata(na1, strides_na1, elmsz);

    for (i=j=0; i<ndim; i++) {
        const int orig_dim = q[i].orig_dim;
        stride1 = 0;

        if (orig_dim < na1->base.ndim) {
            stride1 = strides_na1[orig_dim];

            // numeric index -- trim dimension
            if (!keep_dim && q[i].n==1 && q[i].step==0) {
                beg  = q[i].beg;
                na2->offset += stride1 * beg;
                continue;
            }
        }

        na2->base.shape[j] = size = q[i].n;

        if (q[i].reduce != 0) {
            m = rb_funcall(INT2FIX(1),cumo_id_shift_left,1,INT2FIX(j));
            na2->base.reduce = rb_funcall(m,'|',1,na2->base.reduce);
        }

        // A 0-dim receiver is indexed as one element, so its subscript also
        // lands past the last dimension. :new never brings an index array, and
        // with stride1 left at 0 every entry selects that one element.
        if (orig_dim >= na1->base.ndim && q[i].idx == NULL) {
            // new dimension
            newaxis[n_newaxis++] = j;
            CUMO_SDX_SET_STRIDE(na2->stridx[j], elmsz);
        }
        // array index
        else if (q[i].idx != NULL) {
            index = q[i].idx;
            cumo_na_index_own(na2,j,index,size);
            q[i].idx = NULL;
            cumo_na_index_aref_nadata_index_stride_kernel_launch(index, stride1, size);
        } else {
            beg  = q[i].beg;
            step = q[i].step;
            na2->offset += stride1*beg;
            CUMO_SDX_SET_STRIDE(na2->stridx[j], stride1*step);
        }
        j++;
        total *= size;
    }
    if (total == 0) {
        na2->offset = 0;
    }
    cumo_na_set_newaxis_strides(na2, newaxis, n_newaxis, j, elmsz);
    na2->base.size = total;
}


void cumo_na_index_aref_naview_index_index_kernel_launch(size_t *idx, size_t *idx1, uint64_t n);
void cumo_na_index_aref_naview_index_stride_last_kernel_launch(size_t *idx, ssize_t s1, size_t last, uint64_t n);
void cumo_na_index_aref_naview_index_stride_kernel_launch(size_t *idx, ssize_t s1, uint64_t n);
void cumo_na_index_aref_naview_index_index_beg_step_kernel_launch(size_t *idx, size_t *idx1, size_t beg, ssize_t step, uint64_t n);

static void
cumo_na_index_aref_naview(cumo_narray_view_t *na1, cumo_narray_view_t *na2,
                     cumo_na_index_arg_t *q, ssize_t elmsz, int ndim, int keep_dim)
{
    int i, j;
    ssize_t total=1;
    int *newaxis, n_newaxis=0;

    newaxis = ALLOCA_N(int, ndim);

    for (i=j=0; i<ndim; i++) {
        int orig_dim = q[i].orig_dim;
        cumo_stridx_t sdx1;
        ssize_t size;

        // An index array past the last dimension, as a 0-dim receiver's own
        // subscript is (see cumo_na_index_aref_nadata), reads this. A zero
        // union would read as an index array at NULL.
        CUMO_SDX_SET_STRIDE(sdx1, 0);

        if (orig_dim < na1->base.ndim) {
            sdx1 = na1->stridx[orig_dim];

            // numeric index -- trim dimension
            if (!keep_dim && q[i].n==1 && q[i].step==0) {
                if (CUMO_SDX_IS_INDEX(sdx1)) {
                    na2->offset += cumo_na_index_host_at(na1, CUMO_SDX_GET_INDEX(sdx1), q[i].beg);
                } else {
                    na2->offset += CUMO_SDX_GET_STRIDE(sdx1)*q[i].beg;
                }
                continue;
            }
        }

        na2->base.shape[j] = size = q[i].n;

        if (q[i].reduce != 0) {
            VALUE m = rb_funcall(INT2FIX(1),cumo_id_shift_left,1,INT2FIX(j));
            na2->base.reduce = rb_funcall(m,'|',1,na2->base.reduce);
        }

        if (orig_dim >= na1->base.ndim && q[i].idx == NULL) {
            // new dimension
            newaxis[n_newaxis++] = j;
            CUMO_SDX_SET_STRIDE(na2->stridx[j], elmsz);
        }
        else if (q[i].idx != NULL && CUMO_SDX_IS_INDEX(sdx1)) {
            // index <- index
            size_t *index = q[i].idx;
            size_t *index1 = cumo_na_index_to_read(sdx1);
            cumo_na_index_own(na2,j,index,size);
            q[i].idx = NULL;
            cumo_na_index_aref_naview_index_index_kernel_launch(index, index1, size);
        }
        else if (q[i].idx != NULL && CUMO_SDX_IS_STRIDE(sdx1)) {
            // index <- step
            ssize_t stride1 = CUMO_SDX_GET_STRIDE(sdx1);
            size_t *index = q[i].idx;
            cumo_na_index_own(na2,j,index,size);
            q[i].idx = NULL;

            if (stride1<0) {
                size_t  last;
                stride1 = -stride1;
                last = na1->base.shape[q[i].orig_dim] - 1;
                if (na1->base.size > 0) {
                    if (na2->offset < last * stride1) {
                        rb_raise(rb_eStandardError,"bug: negative offset");
                    }
                    na2->offset -= last * stride1;
                }
                cumo_na_index_aref_naview_index_stride_last_kernel_launch(index, stride1, last, size);
            } else {
                cumo_na_index_aref_naview_index_stride_kernel_launch(index, stride1, size);
            }
        }
        else if (q[i].idx == NULL && CUMO_SDX_IS_INDEX(sdx1)) {
            // step <- index
            size_t beg  = q[i].beg;
            ssize_t step = q[i].step;
            // size_t *index = ALLOC_N(size_t, size);
            size_t *index1 = cumo_na_index_to_read(sdx1);
            size_t *index = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*size);
            cumo_na_index_own(na2,j,index,size);
            cumo_na_index_aref_naview_index_index_beg_step_kernel_launch(index, index1, beg, step, size);
        }
        else if (q[i].idx == NULL && CUMO_SDX_IS_STRIDE(sdx1)) {
            // step <- step
            size_t beg  = q[i].beg;
            ssize_t step = q[i].step;
            ssize_t stride1 = CUMO_SDX_GET_STRIDE(sdx1);
            na2->offset += stride1*beg;
            CUMO_SDX_SET_STRIDE(na2->stridx[j], stride1*step);
        }

        j++;
        total *= size;
    }
    if (total == 0) {
        na2->offset = na1->offset;
    }
    cumo_na_set_newaxis_strides(na2, newaxis, n_newaxis, j, elmsz);
    na2->base.size = total;
}

static size_t
cumo_na_index_at_size(const cumo_na_index_arg_t *q, int ndim)
{
    int i;
    size_t size = q[ndim-1].n;

    for (i=0; i<ndim-1; i++) {
        if (q[i].n != size) {
            rb_raise(cumo_na_eShapeError, "index array sizes mismatch");
        }
    }
    return size;
}

void cumo_na_index_at_nadata_index_stride_add_kernel_launch(size_t *idx, size_t *idx1, ssize_t s1, uint64_t n);
void cumo_na_index_at_nadata_index_beg_step_stride_kernel_launch(size_t *idx, size_t beg, ssize_t step, ssize_t s1, uint64_t n);
void cumo_na_index_at_nadata_index_beg_step_stride_add_kernel_launch(size_t *idx, size_t beg, ssize_t step, ssize_t s1, uint64_t n);

static void
cumo_na_index_at_nadata(cumo_narray_data_t *na1, cumo_narray_view_t *na2,
                     cumo_na_index_arg_t *q, ssize_t elmsz, int ndim, int keep_dim)
{
    int i;
    size_t size = na2->base.size;
    ssize_t stride1;
    ssize_t *strides_na1;
    size_t  *index, *last_idx;
    ssize_t beg, step;

    strides_na1 = ALLOCA_N(ssize_t, na1->base.ndim);
    cumo_na_get_strides_nadata(na1, strides_na1, elmsz);

    last_idx = q[ndim-1].idx;
    if (last_idx != NULL) {
        index = last_idx;
    } else {
        //index = ALLOC_N(size_t, size);
        index = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*size);
    }
    cumo_na_index_own(na2,0,index,size);
    // The view frees it from here on. A launch below may raise, and
    // cumo_na_aref_md_ensure would free it as well.
    q[ndim-1].idx = NULL;

    for (i=ndim-1; i>=0; i--) {
        size_t *idx = (i==ndim-1) ? last_idx : q[i].idx;
        stride1 = strides_na1[q[i].orig_dim];

        if (idx != NULL) {
            if (i==ndim-1) {
                cumo_na_index_aref_nadata_index_stride_kernel_launch(index, stride1, size);
            } else {
                cumo_na_index_at_nadata_index_stride_add_kernel_launch(index, idx, stride1, size);
            }
        } else {
            beg  = q[i].beg;
            step = q[i].step;
            if (i==ndim-1) {
                cumo_na_index_at_nadata_index_beg_step_stride_kernel_launch(index, beg, step, stride1, size);
            } else {
                cumo_na_index_at_nadata_index_beg_step_stride_add_kernel_launch(index, beg, step, stride1, size);
            }
        }

    }
}

void cumo_na_index_at_naview_index_index_index_add_kernel_launch(size_t *idx, size_t *idx1, size_t *idx2, uint64_t n);
void cumo_na_index_at_naview_index_index_beg_step_add_kernel_launch(size_t *idx, size_t *idx1, size_t beg, ssize_t step, uint64_t n);
void cumo_na_index_at_naview_index_stride_last_add_kernel_launch(size_t *idx, size_t *idx1, ssize_t s1, size_t last, uint64_t n);

static void
cumo_na_index_at_naview(cumo_narray_view_t *na1, cumo_narray_view_t *na2,
                     cumo_na_index_arg_t *q, ssize_t elmsz, int ndim, int keep_dim)
{
    int i;
    size_t  *index, *last_idx;
    size_t size = na2->base.size;

    last_idx = q[ndim-1].idx;
    if (last_idx != NULL) {
        index = last_idx;
    } else {
        //index = ALLOC_N(size_t, size);
        index = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*size);
    }
    cumo_na_index_own(na2,0,index,size);
    // The view frees it from here on. A launch below may raise, and
    // cumo_na_aref_md_ensure would free it as well.
    q[ndim-1].idx = NULL;

    for (i=ndim-1; i>=0; i--) {
        size_t *idx = (i==ndim-1) ? last_idx : q[i].idx;
        cumo_stridx_t sdx1 = na1->stridx[q[i].orig_dim];

        if (idx != NULL && CUMO_SDX_IS_INDEX(sdx1)) {
            // index <- index
            size_t *index1 = cumo_na_index_to_read(sdx1);
            if (i==ndim-1) {
                cumo_na_index_aref_naview_index_index_kernel_launch(index, index1, size);
            } else {
                cumo_na_index_at_naview_index_index_index_add_kernel_launch(index, index1, idx, size);
            }
        }
        else if (idx == NULL && CUMO_SDX_IS_INDEX(sdx1)) {
            // step <- index
            size_t beg  = q[i].beg;
            ssize_t step = q[i].step;
            size_t *index1 = cumo_na_index_to_read(sdx1);
            if (i==ndim-1) {
                cumo_na_index_aref_naview_index_index_beg_step_kernel_launch(index, index1, beg, step, size);
            } else {
                cumo_na_index_at_naview_index_index_beg_step_add_kernel_launch(index, index1, beg, step, size);
            }
        }
        else if (idx != NULL && CUMO_SDX_IS_STRIDE(sdx1)) {
            // index <- step
            ssize_t stride1 = CUMO_SDX_GET_STRIDE(sdx1);
            if (stride1<0) {
                size_t  last;
                stride1 = -stride1;
                last = na1->base.shape[q[i].orig_dim] - 1;
                if (na2->offset < last * stride1) {
                    rb_raise(rb_eStandardError,"bug: negative offset");
                }
                na2->offset -= last * stride1;
                if (i==ndim-1) {
                    // index is idx here, so the accumulator still holds the
                    // subscript and is the right thing to read
                    cumo_na_index_aref_naview_index_stride_last_kernel_launch(index, stride1, last, size);
                } else {
                    cumo_na_index_at_naview_index_stride_last_add_kernel_launch(index, idx, stride1, last, size);
                }
            } else {
                if (i==ndim-1) {
                    cumo_na_index_aref_nadata_index_stride_kernel_launch(index, stride1, size);
                } else {
                    cumo_na_index_at_nadata_index_stride_add_kernel_launch(index, idx, stride1, size);
                }
            }
        }
        else if (idx == NULL && CUMO_SDX_IS_STRIDE(sdx1)) {
            // step <- step
            size_t beg  = q[i].beg;
            ssize_t step = q[i].step;
            ssize_t stride1 = CUMO_SDX_GET_STRIDE(sdx1);
            if (stride1<0) {
                size_t  last;
                stride1 = -stride1;
                last = na1->base.shape[q[i].orig_dim] - 1;
                if (na2->offset < last * stride1) {
                    rb_raise(rb_eStandardError,"bug: negative offset");
                }
                na2->offset -= last * stride1;
                if (i==ndim-1) {
                    cumo_na_index_at_nadata_index_beg_step_stride_kernel_launch(index, last - beg, -step, stride1, size);
                } else {
                    cumo_na_index_at_nadata_index_beg_step_stride_add_kernel_launch(index, last - beg, -step, stride1, size);
                }
            } else {
                if (i==ndim-1) {
                    cumo_na_index_at_nadata_index_beg_step_stride_kernel_launch(index, beg, step, stride1, size);
                } else {
                    cumo_na_index_at_nadata_index_beg_step_stride_add_kernel_launch(index, beg, step, stride1, size);
                }
            }
        }
    }
}

static int
cumo_na_ndim_new_narray(int ndim, const cumo_na_index_arg_t *q)
{
    int i, ndim_new=0;
    for (i=0; i<ndim; i++) {
        if (q[i].n>1 || q[i].step!=0) {
            ndim_new++;
        }
    }
    return ndim_new;
}

typedef struct {
    VALUE args, self, store;
    int ndim;
    cumo_na_index_arg_t *q; // multi-dimensional index args
    cumo_narray_t *na1;
    int keep_dim;
    size_t pos; // offset position for 0-dimensional narray. 0-dimensional array does not use q.
    int at_mode; // 0: aref, 1: at
} cumo_na_aref_md_data_t;

static cumo_na_index_arg_t*
cumo_na_allocate_index_args(int ndim)
{
    cumo_na_index_arg_t *q;
    int i;
    if (ndim == 0) return NULL;

    q = ALLOC_N(cumo_na_index_arg_t, ndim);
    for (i=0; i<ndim; i++) {
        q[i].idx = NULL;
    }
    return q;
}

static
VALUE cumo_na_aref_md_protected(VALUE data_value)
{
    cumo_na_aref_md_data_t *data = (cumo_na_aref_md_data_t*)(data_value);
    VALUE self = data->self;
    VALUE args = data->args;
    VALUE store = data->store;
    int ndim = data->ndim;
    cumo_na_index_arg_t *q = data->q;
    cumo_narray_t *na1 = data->na1;
    int keep_dim = data->keep_dim;
    int at_mode = data->at_mode;

    size_t ndim_new;
    VALUE view;
    cumo_narray_view_t *na2;
    ssize_t elmsz;
    cumo_narray_t as_parsed;

    // A subscript's to_int is Ruby and may reshape the receiver, while the
    // strides below come from its shape after the parse. Parse against the
    // shape as it was, and refuse a receiver whose shape moved meanwhile.
    as_parsed = *na1;
    if (na1->ndim > 1) {
        as_parsed.shape = ALLOCA_N(size_t, na1->ndim);
        memcpy(as_parsed.shape, na1->shape, sizeof(size_t) * na1->ndim);
    } else {
        // As cumo_na_alloc_shape lays it out. An array that was only
        // allocated has no shape yet, and its size reads as zero here.
        as_parsed.shape = &as_parsed.size;
    }
    cumo_na_index_parse_args(args, &as_parsed, q, ndim, at_mode);
    if (na1->ndim != as_parsed.ndim || na1->size != as_parsed.size ||
            (na1->ndim > 1 &&
             memcmp(na1->shape, as_parsed.shape, sizeof(size_t) * na1->ndim) != 0)) {
        rb_raise(rb_eRuntimeError, "shape of NArray changed while its index was converted");
    }

    if (cumo_na_debug_flag) print_index_arg(q,ndim);

    if (at_mode) {
        ndim_new = 1;
    } else {
        if (keep_dim) {
            ndim_new = ndim;
        } else {
            ndim_new = cumo_na_ndim_new_narray(ndim, q);
        }
    }
    view = cumo_na_s_allocate_view(rb_obj_class(self));

    cumo_na_copy_flags(self, view);
    CumoGetNArrayView(view,na2);

    cumo_na_alloc_shape((cumo_narray_t*)na2, ndim_new);

    na2->stridx = ZALLOC_N(cumo_stridx_t,ndim_new);

    elmsz = cumo_na_element_stride(self);

    if (at_mode && ndim > 0) {
        size_t size = cumo_na_index_at_size(q, ndim);
        na2->base.size = size;
        na2->base.shape[0] = size;
        CUMO_SDX_SET_STRIDE(na2->stridx[0], elmsz);
    }

    switch(na1->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        if (ndim == 0) {
            na2->offset = data->pos;
            na2->base.size = 1;
        } else {
            if (at_mode) {
                if (na2->base.size > 0) {
                    cumo_na_index_at_nadata((cumo_narray_data_t *)na1,na2,q,elmsz,ndim,keep_dim);
                }
            } else {
                cumo_na_index_aref_nadata((cumo_narray_data_t *)na1,na2,q,elmsz,ndim,keep_dim);
            }
        }
        na2->data = self;
        break;
    case CUMO_NARRAY_VIEW_T:
        if (ndim == 0) {
            na2->offset = ((cumo_narray_view_t *)na1)->offset + data->pos;
            na2->data = ((cumo_narray_view_t *)na1)->data;
            na2->base.size = 1;
        } else {
            na2->offset = ((cumo_narray_view_t *)na1)->offset;
            na2->data = ((cumo_narray_view_t *)na1)->data;
            if (at_mode) {
                if (na2->base.size > 0) {
                    cumo_na_index_at_naview((cumo_narray_view_t *)na1,na2,q,elmsz,ndim,keep_dim);
                }
            } else {
               cumo_na_index_aref_naview((cumo_narray_view_t *)na1,na2,q,elmsz,ndim,keep_dim);
            }
        }
        break;
    }
    cumo_na_index_check_stray(na2);

    if (store) {
        cumo_na_get_pointer_for_write(store); // allocate memory
        cumo_na_store(cumo_na_flatten_dim(store,0),view);
        return store;
    }
    return view;
}

static VALUE
cumo_na_aref_md_ensure(VALUE data_value)
{
    cumo_na_aref_md_data_t *data = (cumo_na_aref_md_data_t*)(data_value);
    int i;
    for (i=0; i<data->ndim; i++) {
        // Only a subscript that is a list of indices allocates one. The rest
        // leave it NULL, and handing NULL over still costs a pool lookup and a
        // driver call for every dimension of every subscript.
        if (data->q[i].idx) {
            // Same handler, same reason as ndloop_release.
            cumo_cuda_runtime_return_scratch((char*)(data->q[i].idx), 0, NULL);
        }
    }
    if (data->q) xfree(data->q);
    return Qnil;
}

static VALUE
cumo_na_aref_md(int argc, VALUE *argv, VALUE self, int keep_dim, int result_nd, size_t pos, int at_mode)
{
    VALUE args; // should be GC protected
    cumo_narray_t *na1;
    cumo_na_aref_md_data_t data;
    VALUE store = 0;
    VALUE idx;
    cumo_narray_t *nidx;

    CumoGetNArray(self,na1);

    args = rb_ary_new4(argc,argv);
    if (at_mode) {
        int i;
        if (na1->ndim == 0) {
            rb_raise(cumo_na_eDimensionError,"argument length does not match dimension size");
        }
        // at() takes one index per existing dimension and returns a 1-d view, so
        // :new has no meaning here. It also leaves q[i].orig_dim == na1->ndim,
        // which would read one element past the end of stridx/strides in
        // cumo_na_index_at_naview()/cumo_na_index_at_nadata().
        for (i=0; i<argc; i++) {
            if (argv[i] == cumo_sym_new || argv[i] == cumo_sym_minus) {
                rb_raise(rb_eIndexError,":new is not allowed for at()");
            }
            // A scalar subscript contributes no entry to the index array that
            // at() walks. With every subscript scalar the result keeps no
            // dimension, and the 1-d view built for at() is left with the
            // zeroed stridx[0] that cumo_na_index_at_nadata() never reaches;
            // a zero stridx reads as an index array at NULL.
            if (FIXNUM_P(argv[i]) || RB_TYPE_P(argv[i], T_BIGNUM) ||
                    RB_TYPE_P(argv[i], T_FLOAT)) {
                rb_raise(rb_eIndexError,"not allowed type");
            }
        }
    }

    if (argc == 1 && result_nd == 1) {
        idx = cumo_na_index_nested_to_narray(argv[0]);
        if (rb_obj_is_kind_of(idx, cumo_cNArray)) {
            CumoGetNArray(idx,nidx);
            if (CUMO_NA_NDIM(nidx)>1) {
                // Flattened, a mask would select fewer places than store has.
                if (rb_obj_is_kind_of(idx, cumo_cBit)) {
                    if (at_mode) {
                        rb_raise(rb_eArgError,"a mask of more than one dimension is not allowed for at()");
                    }
                    return cumo_bit_mask(idx, self);
                }
                store = cumo_na_new(rb_obj_class(self),CUMO_NA_NDIM(nidx),CUMO_NA_SHAPE(nidx));
                idx = cumo_na_flatten(idx);
                RARRAY_ASET(args,0,idx);
            }
        }
        // Checked after NArray[], which can run Ruby that changes the Array.
        idx = RARRAY_AREF(args,0);
        if (!at_mode && cumo_na_is_mask_array(idx) &&
                (na1->ndim != 1 || na1->shape[0] != (size_t)RARRAY_LEN(idx))) {
            rb_raise(cumo_na_eShapeError, "mask and masked arrays must have the same shape");
        }
        // flatten should be done only for narray-view with non-uniform stride.
        if (na1->ndim > 1) {
            self = cumo_na_flatten(self);
            CumoGetNArray(self,na1);
        }
    }

    data.args = args;
    data.self = self;
    data.store = store;
    data.ndim = result_nd;
    data.q = cumo_na_allocate_index_args(result_nd);
    data.na1 = na1;
    data.keep_dim = keep_dim;
    data.at_mode = at_mode;

    switch(na1->type) {
    case CUMO_NARRAY_DATA_T:
        data.pos = pos;
        break;
    case CUMO_NARRAY_FILEMAP_T:
        data.pos = pos; // correct? I have never used..
        break;
    case CUMO_NARRAY_VIEW_T:
        {
            cumo_narray_view_t *nv;
            CumoGetNArrayView(self,nv);
            // pos obtained by cumo_na_get_result_dimension adds view->offset.
            data.pos = pos - nv->offset;
        }
        break;
    }

    return rb_ensure(cumo_na_aref_md_protected, (VALUE)&data, cumo_na_aref_md_ensure, (VALUE)&data);
}


/* method: [](idx1,idx2,...,idxN) */
VALUE
cumo_na_aref_main(int nidx, VALUE *idx, VALUE self, int keep_dim, int result_nd, size_t pos)
{
    cumo_na_index_arg_to_internal_order(nidx, idx, self);

    if (nidx==0) {
        return rb_funcall(self,cumo_id_dup,0);
    }
    if (nidx==1) {
        if (rb_obj_is_kind_of(*idx, cumo_cBit)) {
            return cumo_bit_mask(*idx, self);
        }
    }
    return cumo_na_aref_md(nidx, idx, self, keep_dim, result_nd, pos, 0);
}

/* method: at([idx1,idx2,...,idxN], [idx1,idx2,...,idxN]) */
VALUE
cumo_na_at_main(int nidx, VALUE *idx, VALUE self, int keep_dim, int result_nd, size_t pos)
{
    cumo_na_index_arg_to_internal_order(nidx, idx, self);
    return cumo_na_aref_md(nidx, idx, self, keep_dim, result_nd, pos, 1);
}


/*
  Returns a view selected as [] selects it, except that an Integer index
  keeps its axis with length 1, unless every index is an Integer.

  @overload slice(*indices)
  @return [Cumo::NArray] a view of self. A single integer index array of two
    or more dimensions gives a copy, as [] does, and so does a 0-dimensional
    self.
  @example
    a = Cumo::DFloat.new(2, 3).seq
    a.slice(1, true).shape  # => [1, 3]
    a[1, true].shape        # => [3]
*/
static VALUE cumo_na_slice(int argc, VALUE *argv, VALUE self)
{
    int result_nd;
    size_t pos;

    result_nd = cumo_na_get_result_dimension(self, argc, argv, 0, &pos);
    return cumo_na_aref_main(argc, argv, self, 1, result_nd, pos);
}


static int
check_index_count(int argc, int cumo_na_ndim, int count_new, int count_rest)
{
    int result_nd = cumo_na_ndim + count_new;

    switch(count_rest) {
    case 0:
        if (argc == 1 && count_new == 0) return 1;
        if (argc == result_nd) return result_nd;
        rb_raise(rb_eIndexError,"# of index(=%i) should be "
                 "equal to ndim(=%i) or 1", argc,cumo_na_ndim);
        break;
    case 1:
        if (argc-1 <= result_nd) return result_nd;
        rb_raise(rb_eIndexError,"# of index(=%i) > ndim(=%i) with :rest",
                 argc,cumo_na_ndim);
        break;
    default:
        rb_raise(rb_eIndexError,"multiple rest-dimension is not allowed");
    }
    return -1;
}

int
cumo_na_get_result_dimension(VALUE self, int argc, VALUE *argv, ssize_t stride, size_t *pos_idx)
{
    int i, j;
    int count_new=0;
    int count_rest=0;
    ssize_t x, s, m, pos, *idx;
    cumo_narray_t *na;
    cumo_narray_view_t *nv;
    cumo_stridx_t sdx;
    VALUE a;

    CumoGetNArray(self,na);
    idx = ALLOCA_N(ssize_t, argc);
    for (i=j=0; i<argc; i++) {
        a = argv[i];
        switch(TYPE(a)) {
        case T_FIXNUM:
            idx[j++] = FIX2LONG(a);
            break;
        case T_BIGNUM:
        case T_FLOAT:
            idx[j++] = NUM2SSIZET(a);
            break;
        case T_FALSE:
        case T_SYMBOL:
            if (a==cumo_sym_rest || a==cumo_sym_tilde || a==Qfalse) {
                argv[i] = Qfalse;
                count_rest++;
                break;
            } else if (a==cumo_sym_new || a==cumo_sym_minus) {
                argv[i] = cumo_sym_new;
                count_new++;
            }
        }
    }

    if (j != argc) {
        int nd = check_index_count(argc, na->ndim, count_new, count_rest);
        if (nd != 0) {
            return nd;
        }
    }

    switch(na->type) {
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArrayView(self,nv);
        pos = nv->offset;
        if (j == na->ndim) {
            for (i=j-1; i>=0; i--) {
                idx[i] = cumo_na_range_check(idx[i], na->shape[i], i);
            }
            for (i=j-1; i>=0; i--) {
                sdx = nv->stridx[i];
                if (CUMO_SDX_IS_INDEX(sdx)) {
                    pos += cumo_na_index_host_at(nv, CUMO_SDX_GET_INDEX(sdx), idx[i]);
                } else {
                    pos += CUMO_SDX_GET_STRIDE(sdx)*idx[i];
                }
            }
            *pos_idx = pos;
            return 0;
        }
        if (j == 1) {
            x = cumo_na_range_check(idx[0], na->size, 0);
            for (i=na->ndim-1; i>=0; i--) {
                s = na->shape[i];
                m = x % s;
                x = x / s;
                sdx = nv->stridx[i];
                if (CUMO_SDX_IS_INDEX(sdx)) {
                    pos += cumo_na_index_host_at(nv, CUMO_SDX_GET_INDEX(sdx), m);
                } else {
                    pos += CUMO_SDX_GET_STRIDE(sdx)*m;
                }
            }
            *pos_idx = pos;
            return 0;
        }
        break;
    default:
        if (!stride) {
            stride = cumo_na_element_stride(self);
        }
        if (j == 1) {
            x = cumo_na_range_check(idx[0], na->size, 0);
            *pos_idx = stride * x;
            return 0;
        }
        if (j == na->ndim) {
            pos = 0;
            for (i=j-1; i>=0; i--) {
                x = cumo_na_range_check(idx[i], na->shape[i], i);
                pos += stride * x;
                stride *= na->shape[i];
            }
            *pos_idx = pos;
            return 0;
        }
    }
    rb_raise(rb_eIndexError,"# of index(=%i) should be "
             "equal to ndim(=%i) or 1", argc,na->ndim);
    return -1;
}


void
Init_cumo_na_index()
{
    rb_define_method(cNArray, "slice", cumo_na_slice, -1);

    cumo_sym_ast        = ID2SYM(rb_intern("*"));
    cumo_sym_all        = ID2SYM(rb_intern("all"));
    cumo_sym_minus      = ID2SYM(rb_intern("-"));
    cumo_sym_new        = ID2SYM(rb_intern("new"));
    cumo_sym_reverse    = ID2SYM(rb_intern("reverse"));
    cumo_sym_plus       = ID2SYM(rb_intern("+"));
    //cumo_sym_reduce   = ID2SYM(rb_intern("reduce"));
    cumo_sym_sum        = ID2SYM(rb_intern("sum"));
    cumo_sym_tilde      = ID2SYM(rb_intern("~"));
    cumo_sym_rest       = ID2SYM(rb_intern("rest"));
    cumo_id_each        = rb_intern("each");
    cumo_id_step        = rb_intern("step");
    cumo_id_dup         = rb_intern("dup");
    cumo_id_bracket     = rb_intern("[]");
    cumo_id_shift_left  = rb_intern("<<");
    cumo_id_where       = rb_intern("where");
}
