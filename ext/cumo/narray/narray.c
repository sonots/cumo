#define CUMO_NARRAY_C
#include <ruby.h>
#include <assert.h>
#include "cumo.h"
#include "cumo/narray.h"
#include "cumo/atomic.h"
#include "cumo/cuda/memory_pool.h"
#include "cumo/cuda/runtime.h"

/* global variables within this module */
VALUE cumo_cNArray;
VALUE rb_mCumo;
VALUE cumo_na_eCastError;
VALUE cumo_na_eShapeError;
VALUE cumo_na_eOperationError;
VALUE cumo_na_eDimensionError;
VALUE cumo_na_eValueError;

static void cumo_na_free_data_ptr(VALUE self, void *ptr, size_t byte_size);

static ID cumo_id_contiguous_stride;
static ID cumo_id_allocate;
static ID cumo_id_element_byte_size;
static ID cumo_id_fill;
static ID cumo_id_aref_cpu;
static ID cumo_id_linspace_points;
static ID cumo_id_logspace_points;
static ID cumo_id_eye;
static ID cumo_id_UPCAST;
static ID cumo_id_cast;
static ID cumo_id_pending_scalar;
static ID cumo_id_dup;
static ID cumo_id_to_host;
static ID cumo_id_bracket;
static ID cumo_id_shift_left;
static ID cumo_id_eq;
static ID cumo_id_count_false;
static ID cumo_id_count_false_cpu;
static ID cumo_id_axis;
static ID cumo_id_nan;
static ID cumo_id_keepdims;

VALUE cumo_sym_reduce;
VALUE cumo_sym_option;
VALUE cumo_sym_loop_opt;
VALUE cumo_sym_init;

VALUE rb_cArithSeq;

int cumo_na_inspect_rows_=20;
int cumo_na_inspect_cols_=80;

const rb_data_type_t cumo_na_data_type = {
    "Cumo::NArray",
    {0, 0, 0,}, 0, 0, 0,
};

static void
cumo_na_debug_info_nadata(VALUE self)
{
    cumo_narray_data_t *na;
    CumoGetNArrayData(self,na);

    printf("  ptr    = 0x%"SZF"x\n", (size_t)(na->ptr));
}


static VALUE
cumo_na_debug_info_naview(VALUE self)
{
    int i;
    cumo_narray_view_t *na;
    size_t *idx;
    size_t j;
    CumoGetNArrayView(self,na);

    printf("  data   = 0x%"SZF"x\n", (size_t)na->data);
    printf("  offset = %"SZF"d\n", (size_t)na->offset);
    printf("  stridx = 0x%"SZF"x\n", (size_t)na->stridx);

    if (na->stridx) {
        printf("  stridx = [");
        for (i=0; i<na->base.ndim; i++) {
            if (CUMO_SDX_IS_INDEX(na->stridx[i])) {

                idx = cumo_na_index_host(na, CUMO_SDX_GET_INDEX(na->stridx[i]));
                printf("  index[%d]=[", i);
                for (j=0; j<na->base.shape[i]; j++) {
                    printf(" %"SZF"d", idx[j]);
                }
                printf(" ] ");

            } else {
                printf(" %"SZF"d", CUMO_SDX_GET_STRIDE(na->stridx[i]));
            }
        }
        printf(" ]\n");
    }
    return Qnil;
}


/*
  Prints how self is laid out, such as its class, flags, shape, strides and
  data pointer, to standard output, for debugging.

  @return [nil]
*/
VALUE
cumo_na_debug_info(VALUE self)
{
    int i;
    cumo_narray_t *na;
    CumoGetNArray(self,na);

    printf("%s:\n",rb_class2name(rb_obj_class(self)));
    printf("  id     = 0x%"PRI_VALUE_PREFIX"x\n", self);
    printf("  type   = %d\n", na->type);
    printf("  flag   = [%d,%d]\n", na->flag[0], na->flag[1]);
    printf("  size   = %"SZF"d\n", na->size);
    printf("  ndim   = %d\n", na->ndim);
    printf("  shape  = 0x%"SZF"x\n", (size_t)na->shape);
    if (na->shape) {
        printf("  shape  = [");
        for (i=0;i<na->ndim;i++)
            printf(" %"SZF"d", na->shape[i]);
        printf(" ]\n");
    }

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        cumo_na_debug_info_nadata(self);
        break;
    case CUMO_NARRAY_VIEW_T:
        cumo_na_debug_info_naview(self);
        break;
    }
    return Qnil;
}


static size_t
cumo_na_view_memsize(const void* ptr)
{
    size_t size = sizeof(cumo_narray_view_t);
    const cumo_narray_view_t *na = ptr;

    assert(na->base.type == CUMO_NARRAY_VIEW_T);

    size += na->index_bytes;
    size += cumo_na_index_host_memsize(na);
    if (na->stridx != NULL) {
        size += sizeof(cumo_stridx_t) * na->base.ndim;
    }
    if (na->base.size > 0) {
        if (na->base.shape != NULL && na->base.shape != &(na->base.size)) {
            size += sizeof(size_t) * na->base.ndim;
        }
    }
    return size;
}

static void
cumo_na_view_free(void* ptr)
{
    int i;
    cumo_narray_view_t *na = (cumo_narray_view_t*)ptr;

    assert(na->base.type == CUMO_NARRAY_VIEW_T);

    cumo_na_index_host_free(na);

    // A constructor that raises partway through still reaches here, so stridx
    // is always allocated zeroed, and a fresh index is stored before anything
    // that can raise. A zero reads as an index of NULL, which frees nothing.
    if (na->stridx != NULL) {
        for (i=0; i<na->base.ndim; i++) {
            if (CUMO_SDX_IS_INDEX(na->stridx[i]) && (na->index_owned & ((uint64_t)1 << i))) {
                void *idx = CUMO_SDX_GET_INDEX(na->stridx[i]);
                cumo_cuda_runtime_free_no_raise(idx);
            }
        }
        xfree(na->stridx);
        na->stridx = NULL;
    }
    if (na->index_bytes > 0) {
        rb_gc_adjust_memory_usage(-(ssize_t)na->index_bytes);
    }
    if (na->base.shape != NULL && na->base.shape != &(na->base.size)) {
        xfree(na->base.shape);
        na->base.shape = NULL;
    }
    xfree(na);
}

static void
cumo_na_view_gc_mark(void* na)
{
    if (((cumo_narray_t*)na)->type == CUMO_NARRAY_VIEW_T) {
        rb_gc_mark(((cumo_narray_view_t*)na)->data);
        rb_gc_mark(((cumo_narray_view_t*)na)->index_owner);
    }
}

const rb_data_type_t cumo_na_data_type_view = {
    "Cumo::NArrayView",
    {cumo_na_view_gc_mark, cumo_na_view_free, cumo_na_view_memsize,},
    &cumo_na_data_type, 0, 0,
};

VALUE
cumo_na_s_allocate_view(VALUE klass)
{
    cumo_narray_view_t *na = ALLOC(cumo_narray_view_t);

    na->base.ndim = 0;
    na->base.type = CUMO_NARRAY_VIEW_T;
    na->base.flag[0] = CUMO_NA_FL0_INIT;
    na->base.flag[1] = CUMO_NA_FL1_INIT;
    na->base.lock = 0;
    na->base.size = 0;
    na->base.shape = NULL;
    na->base.reduce = INT2FIX(0);
    na->data = Qnil;
    na->offset = 0;
    na->stridx = NULL;
    na->reach_end = 0;
    na->index_host = NULL;
    na->index_owner = Qnil;
    na->index_owned = 0;
    na->index_bytes = 0;
    return TypedData_Wrap_Struct(klass, &cumo_na_data_type_view, (void*)na);
}


//static const size_t zero=0;

void
cumo_na_array_to_internal_shape(VALUE self, VALUE ary, size_t *shape)
{
    size_t    i, n, c, s;
    ssize_t   x;
    VALUE     v;
    int       flag = 0;

    n = RARRAY_LEN(ary);

    if (RTEST(self)) {
        flag = CUMO_TEST_COLUMN_MAJOR(self);
    }
    if (flag) {
        c = n-1;
        s = -1;
    } else {
        c = 0;
        s = 1;
    }
    for (i=0; i<n; i++) {
        v = rb_ary_entry(ary,i);
        x = NUM2SSIZET(v);
        if (x < 0) {
            rb_raise(rb_eArgError,"size must be non-negative");
        }
        shape[c] = x;
        c += s;
    }
}



static void
cumo_na_check_ndim(int ndim)
{
    if (ndim < 0) {
        rb_raise(cumo_na_eDimensionError,"ndim=%d is negative", ndim);
    }
    if (ndim > CUMO_NA_MAX_DIMENSION) {
        rb_raise(cumo_na_eDimensionError,"ndim=%d is too many", ndim);
    }
}

void
cumo_na_alloc_shape(cumo_narray_t *na, int ndim)
{
    size_t *shape = &(na->size);

    cumo_na_check_ndim(ndim);

    // This can run the GC, which marks the elements of an RObject array by the
    // size it has, so the array is left alone until it returns.
    if (ndim > 1) {
        shape = ALLOC_N(size_t, ndim);
    }
    if (na->shape != NULL && na->shape != &(na->size)) {
        xfree(na->shape);
    }
    na->ndim = ndim;
    na->size = 0;
    na->shape = shape;
}

void
cumo_na_setup_shape(cumo_narray_t *na, int ndim, size_t *shape)
{
    int i;
    size_t size;

    cumo_na_check_ndim(ndim);

    for (i=0, size=1; i<ndim; i++) {
        if (shape[i] != 0 && size > SIZE_MAX / shape[i]) {
            rb_raise(rb_eRangeError, "total number of elements is too large");
        }
        size *= shape[i];
    }

    cumo_na_alloc_shape(na, ndim);

    if (ndim > 1) {
        for (i=0; i<ndim; i++) {
            na->shape[i] = shape[i];
        }
    }
    na->size = (ndim==0) ? 1 : size;
}

static void
cumo_na_setup(VALUE self, int ndim, size_t *shape)
{
    cumo_narray_t *na;
    size_t was;

    CumoGetNArray(self,na);
    was = na->size;
    cumo_na_setup_shape(na, ndim, shape);
    if (na->size < was) {
        CUMO_NA_FL1_SET(self, CUMO_NA_FL1_SHRUNK);
    }
}


// A number a 0-dimensional cast was told to hold belonged to the shape it had.
// Not in cumo_na_setup, where every array ever made would pay for the lookup.
// Above the comment below rather than between it and its function: YARD gives
// a comment to whatever function comes next.
static void
cumo_na_drop_pending_scalar(VALUE self)
{
    if (!NIL_P(rb_attr_get(self, cumo_id_pending_scalar))) {
        rb_ivar_set(self, cumo_id_pending_scalar, Qnil);
    }
}

/*
  @overload initialize(shape)
    @param [Array] shape (array of sizes along each dimension)
    @return [Cumo::NArray] unallocated narray.
  @overload initialize(*sizes)
    @param [Integer] sizes (size along each dimension)
    @return [Cumo::NArray] unallocated narray.
  @return [Cumo::NArray] unallocated narray.

  Constructs an instance of NArray class using the given
  and <i>shape</i> or <i>sizes</i>.
  Note that NArray itself is an abstract super class and
  not suitable to create instances.
  Use Typed Subclasses of NArray (DFloat, Int32, etc) to create instances.
  This method does not allocate memory for array data.
  Memory is allocated on write method such as #fill, #store, #seq, etc.

  @example
    i = Cumo::Int64.new([2,4,3])
    # => Cumo::Int64#shape=[2,4,3](empty)

    f = Cumo::DFloat.new(3,4)
    # => Cumo::DFloat#shape=[3,4](empty)

    f.fill(2)
    # => Cumo::DFloat#shape=[3,4]
    # [[2, 2, 2, 2],
    #  [2, 2, 2, 2],
    #  [2, 2, 2, 2]]

    x = Cumo::NArray.new(5)
    # => in `new': allocator undefined for Cumo::NArray (TypeError)
    #   	from t.rb:9:in `<main>'

*/
static VALUE
cumo_na_initialize(VALUE self, VALUE args)
{
    VALUE v;
    size_t *shape=NULL;
    int ndim;
    cumo_narray_t *na;
    void *old_ptr;
    size_t old_byte_size;

    // Taking a shape lets go of what is held now, which is a write by any
    // other name.
    if (OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }
    CumoGetNArray(self,na);
    // A view reads through strides that were laid out for the shape it has, so
    // giving it another one walks off the end of them. Only an array holding
    // its own data has a buffer that can be sized again.
    if (CUMO_NA_TYPE(na) != CUMO_NARRAY_DATA_T) {
        rb_raise(rb_eArgError,"cannot reinitialize a view");
    }
    if (RARRAY_LEN(args) == 1) {
        v = RARRAY_AREF(args,0);
        if (TYPE(v) != T_ARRAY) {
            v = args;
        }
    } else {
        v = args;
    }
    ndim = RARRAY_LEN(v);
    if (ndim > CUMO_NA_MAX_DIMENSION) {
        rb_raise(rb_eArgError,"ndim=%d exceeds maximum dimension",ndim);
    }
    shape = ALLOCA_N(size_t, ndim);
    // setup size_t shape[] from VALUE shape argument
    cumo_na_array_to_internal_shape(self, v, shape);

    // A loop reads this buffer through a pointer it took before the first
    // element, and the elements of an RObject array run Ruby. Giving the array
    // another shape here lets that buffer go while the loop is still walking
    // it. Asked here and not at the top of the function: the shape's own
    // to_int is Ruby too, and it can put a loop on this array between the two.
    if (cumo_na_locked_p(self)) {
        rb_raise(rb_eRuntimeError,"cannot reinitialize an NArray in use by an operation");
    }
    // That to_int can also freeze the array, and freeing the buffer of a
    // frozen array leaves it one that cannot be read or written again. The
    // check at the top of the function stays, so what a frozen array raises
    // first is unchanged.
    if (OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }

    // Any buffer here was sized for the shape being replaced, and every read
    // that follows goes by the new one. Note it once the conversions above
    // have run, and let it go once the new shape has been accepted: no Ruby
    // runs between the two, and a shape the array refuses leaves it as it was.
    old_ptr = CUMO_NA_DATA_PTR(na);
    old_byte_size = cumo_na_data_byte_size(self);

    cumo_na_setup(self, ndim, shape);
    cumo_na_drop_pending_scalar(self);
    if (old_ptr != NULL) {
        CUMO_NA_DATA_PTR(na) = NULL;
        cumo_na_free_data_ptr(self, old_ptr, old_byte_size);
    }

    return self;
}


// allocate and cast are Ruby methods, and what they answer is read and written
// as elements of klass. Each dtype has an allocator of its own, which its
// subclasses share, so an array of the same dtype in another class passes.
static void
cumo_na_check_dtype_answer(VALUE klass, VALUE answer, const char *method)
{
    if (!CumoIsNArray(answer) ||
            (rb_obj_class(answer) != klass &&
             rb_get_alloc_func(rb_obj_class(answer)) != rb_get_alloc_func(klass))) {
        // rb_class2name, as the class's own to_s is Ruby too.
        rb_raise(rb_eTypeError, "%s did not return a %s", method, rb_class2name(klass));
    }
}

VALUE
cumo_na_dtype_cast(VALUE klass, VALUE obj)
{
    VALUE answer = rb_funcall(klass, cumo_id_cast, 1, obj);

    cumo_na_check_dtype_answer(klass, answer, "cast");
    return answer;
}

VALUE
cumo_na_new(VALUE klass, int ndim, size_t *shape)
{
    volatile VALUE obj;
    size_t shape_copy[CUMO_NA_MAX_DIMENSION];

    // The shape is often the one another array holds, and allocate can give
    // that array a new shape, which frees the old one.
    cumo_na_check_ndim(ndim);
    if (ndim > 0) {
        // gcc 16 copies byte by byte for a memcpy of a few elements.
        memmove(shape_copy, shape, ndim * sizeof(size_t));
    }
    obj = rb_funcall(klass, cumo_id_allocate, 0);
    // allocate is a Ruby method and can hand back an array that already holds
    // data. Taking a shape only rewrites the size, so that one would keep a
    // buffer laid out for the shape it had. An array a loop is walking is
    // refused for the same reason: the loop reads the shape it had.
    if (!CumoIsNArray(obj) || CUMO_RNARRAY_TYPE(obj) != CUMO_NARRAY_DATA_T ||
        CUMO_NA_DATA_PTR(CUMO_RNARRAY(obj)) != NULL || cumo_na_locked_p(obj)) {
        rb_raise(rb_eRuntimeError, "allocate did not return a new NArray");
    }
    cumo_na_check_dtype_answer(klass, obj, "allocate");
    cumo_na_setup(obj, ndim, shape_copy);
    // The third way a shape is replaced, since allocate can answer an array
    // that was lazily given a number.
    cumo_na_drop_pending_scalar(obj);
    return obj;
}


VALUE
cumo_na_view_new(VALUE klass, int ndim, size_t *shape)
{
    volatile VALUE obj;

    obj = cumo_na_s_allocate_view(klass);
    cumo_na_setup(obj, ndim, shape);
    return obj;
}


/*
  Replaces the contents of self with the contents of other narray.
  Used in dup and clone method.
  @overload initialize_copy(other)
    @param [Cumo::NArray] other
    @return [Cumo::NArray] self
 */
static VALUE
cumo_na_initialize_copy(VALUE self, VALUE orig)
{
    cumo_narray_t *na;
    cumo_narray_t *na_self;
    void *old_ptr;
    VALUE src;

    // Taking a shape lets go of what is held now, which is a write by any
    // other name.
    if (OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }
    CumoGetNArray(self,na_self);
    // A view reads through strides laid out for the shape it has, and the
    // store below goes by the new one, so it writes past them. initialize
    // refuses this; this function did not. dup and clone are unaffected: they
    // allocate an array that holds its own data.
    if (CUMO_NA_TYPE(na_self) != CUMO_NARRAY_DATA_T) {
        rb_raise(rb_eArgError,"cannot reinitialize a view");
    }
    // The same as reinitializing: the shape a loop is walking by cannot be
    // replaced while it holds pointers laid out for the old one.
    if (cumo_na_locked_p(self)) {
        rb_raise(rb_eRuntimeError,"cannot reinitialize an NArray in use by an operation");
    }
    // Nothing to do, and the shape read below would be the one the setup lets
    // go of first. Answered after the refusals above, which an array copied
    // onto itself has earned the same as any other.
    if (self == orig) {
        return self;
    }

    src = orig;
    old_ptr = CUMO_NA_DATA_PTR(na_self);
    // Everything the source has to say is read here, while what this array
    // holds is still there to be read: the source can be a view of this
    // buffer, or an RObject array whose elements read one, and a number this
    // array was lazily given is let go of below. A source of another class is
    // read here too, since converting it is what fails halfway and would
    // leave the shape taken and the data not. Taking a copy is Ruby itself,
    // so what it answers is looked at, and what it may have done to this
    // array is asked again. dup, clone and Marshal hand over an array of this
    // one's own class and find no buffer here, so they read nothing twice,
    // bar a lazily cast number, which Ruby copies over before this runs.
    if (CumoIsNArray(orig) &&
            (old_ptr != NULL || cumo_na_has_pending_scalar(self) ||
             rb_obj_class(orig) != rb_obj_class(self))) {
        if (rb_obj_class(orig) == rb_obj_class(self)) {
            src = cumo_na_copy(orig);
        } else {
            src = rb_funcall(rb_obj_class(self), cumo_id_cast, 1, orig);
        }
        // What a cast answers when the dtype already matches is the source
        // itself, which a subclass of that dtype gets.
        if (src == orig) {
            src = cumo_na_copy(orig);
        }
        // Of this array's own dtype, either way round: what answers the cast
        // of a subclass is the class the dtype is named by. Anything else, an
        // RObject most of all, would bring its own Ruby into the store.
        if (!CumoIsNArray(src) ||
                !(RTEST(rb_obj_is_kind_of(src, rb_obj_class(self))) ||
                  RTEST(rb_obj_is_kind_of(self, rb_obj_class(src))))) {
            rb_raise(rb_eRuntimeError,
                     "copying the source answered %s, which this array cannot take",
                     rb_obj_classname(src));
        }
        if (cumo_na_data_holder(src) == na_self) {
            rb_raise(rb_eRuntimeError,
                     "copying the source answered an array of this one's own data");
        }
        if (OBJ_FROZEN(self)) {
            rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
        }
        if (cumo_na_locked_p(self)) {
            rb_raise(rb_eRuntimeError,"cannot reinitialize an NArray in use by an operation");
        }
        // The same Ruby is free to have let this buffer go itself.
        old_ptr = CUMO_NA_DATA_PTR(na_self);
    }
    CumoGetNArray(src,na);
    // The store would take a buffer for this array before finding out it
    // cannot read the source, and leave it holding one nobody has written.
    if ((CUMO_NA_SIZE(na) > 0 || CUMO_NA_NDIM(na) == 0) && cumo_na_get_pointer(src) == NULL &&
            !cumo_na_has_pending_scalar(src)) {
        rb_raise(rb_eRuntimeError, "cannot read unallocated NArray");
    }

    // The buffer here was sized for the shape being replaced, and the store
    // below writes by the new one: letting it go is what makes the store take
    // one that fits. Let go of before the new shape rather than after it,
    // because the copy above is what the store reads and nothing needs this
    // buffer any more: holding all three at once is what the copy would
    // otherwise cost. Its size goes by the shape, which is still the old one.
    // No Ruby runs from here to the store.
    if (old_ptr != NULL) {
        CUMO_NA_DATA_PTR(na_self) = NULL;
        cumo_na_free_data_ptr(self, old_ptr, cumo_na_data_byte_size(self));
    }

    cumo_na_setup(self,CUMO_NA_NDIM(na),CUMO_NA_SHAPE(na));
    cumo_na_drop_pending_scalar(self);
    // From what the caller handed over: a copy of it is laid out the way a new
    // array is, so it carries neither the byte order nor the major. Before the
    // store, whose allocate is Ruby and can freeze this array between the two.
    cumo_na_copy_flags(orig,self);
    cumo_na_store(self,src);
    return self;
}


/*
 *  call-seq:
 *     zeros(shape)  => narray
 *     zeros(size1,size2,...)  => narray
 *
 *  Returns a zero-filled narray with <i>shape</i>.
 *  This singleton method is valid not for NArray class itself
 *  but for typed NArray subclasses, e.g., DFloat, Int64.
 *  @example
 *    a = Cumo::DFloat.zeros(3,5)
 *    # => Cumo::DFloat#shape=[3,5]
 *    # [[0, 0, 0, 0, 0],
 *    #  [0, 0, 0, 0, 0],
 *    #  [0, 0, 0, 0, 0]]
 */
static VALUE
cumo_na_s_zeros(int argc, VALUE *argv, VALUE klass)
{
    VALUE obj;
    obj = rb_class_new_instance(argc, argv, klass);
    return rb_funcall(obj, cumo_id_fill, 1, INT2FIX(0));
}


/*
 *  call-seq:
 *     ones(shape)  => narray
 *     ones(size1,size2,...)  => narray
 *
 *  Returns a one-filled narray with <i>shape</i>.
 *  This singleton method is valid not for NArray class itself
 *  but for typed NArray subclasses, e.g., DFloat, Int64.
 *  @example
 *    a = Cumo::DFloat.ones(3,5)
 *    => Cumo::DFloat#shape=[3,5]
 *    [[1, 1, 1, 1, 1],
 *     [1, 1, 1, 1, 1],
 *     [1, 1, 1, 1, 1]]
 */
static VALUE
cumo_na_s_ones(int argc, VALUE *argv, VALUE klass)
{
    VALUE obj;
    obj = rb_class_new_instance(argc, argv, klass);
    return rb_funcall(obj, cumo_id_fill, 1, INT2FIX(1));
}


// The width of two arrays, such as x.min and x.max, would wrap in a small integer
// type.
VALUE
cumo_na_one_element_to_num(VALUE v)
{
    if (CumoIsNArray(v) && CUMO_RNARRAY_NDIM(v) > 0 && CUMO_RNARRAY_SIZE(v) == 1) {
        return rb_funcall(v, cumo_id_aref_cpu, 1, INT2FIX(0));
    }
    return cumo_na_extract_dim0(v);
}

// Sets bits to an Integer that 64 bits hold. Returns -1 for a negative one, 1 for
// one that int64_t and uint64_t hold, 2 for one that only uint64_t holds, and 0
// for anything else.
int
cumo_na_integer_to_bits(VALUE v, uint64_t *bits)
{
    int sign;

    if (FIXNUM_P(v)) {
        *bits = (uint64_t)(int64_t)FIX2LONG(v);
        return FIX2LONG(v) < 0 ? -1 : 1;
    }
    if (!RB_INTEGER_TYPE_P(v)) {
        return 0;
    }
    sign = rb_integer_pack(v, bits, 1, sizeof(*bits), 0,
        INTEGER_PACK_LSWORD_FIRST|INTEGER_PACK_NATIVE_BYTE_ORDER|INTEGER_PACK_2COMP);
    if (sign < 0) {
        return (sign == -1 && *bits >> 63) ? -1 : 0;
    }
    return (sign == 2) ? 0 : 1 + (int)(*bits >> 63);
}

// An operation on an array marked inplace would write into it.
VALUE
cumo_na_without_inplace(VALUE v)
{
    if (CumoIsNArray(v) && CUMO_TEST_INPLACE(v)) {
        v = cumo_na_make_view(v);
        CUMO_UNCUMO_SET_INPLACE(v);
    }
    return v;
}

/*
  Returns an array of N linearly spaced points between x1 and x2.
  This singleton method is valid not for NArray class itself
  but for typed NArray subclasses, e.g., DFloat, Int64.

  @overload linspace(x1, x2, n = 100)
    @param [Numeric] x1   The start value
    @param [Numeric] x2   The end value
    @param [Integer] n    The number of elements. (default is 100). With 1,
      the result is x1 alone. A fraction is dropped.
    @return [Cumo::NArray]  result array.

  @example
    a = Cumo::DFloat.linspace(-6,6,7)
    # => Cumo::DFloat#shape=[7]
    # [-6, -4, -2, 0, 2, 4, 6]
 */
static VALUE
cumo_na_s_linspace(int argc, VALUE *argv, VALUE klass)
{
    VALUE obj, vx1, vx2, vstep, vsize;
    ssize_t n;
    int narg;

    narg = rb_scan_args(argc,argv,"21",&vx1,&vx2,&vsize);
    n = (narg==3) ? NUM2SSIZET(vsize) : 100;
    vsize = SSIZET2NUM(n);

    vx1 = cumo_na_without_inplace(cumo_na_one_element_to_num(vx1));
    vx2 = cumo_na_without_inplace(cumo_na_one_element_to_num(vx2));
    obj = rb_funcall(vx2, '-', 1, vx1);
    vstep = (n == 1) ? rb_funcall(obj, '*', 1, DBL2NUM(0))
                     : rb_funcall(obj, '/', 1, DBL2NUM((double)n-1));

    obj = rb_class_new_instance(1, &vsize, klass);
    return rb_funcall(obj, cumo_id_linspace_points, 3, vx1, vstep, vx2);
}

/*
  Returns an array of N logarithmically spaced points between base**a and
  base**b.
  This singleton method is valid only for the classes that have a +logseq+
  method, i.e., DFloat, SFloat, HFloat, BFloat, DComplex, SComplex and RObject.

  @overload logspace(a, b, n = 50, base = 10)
    @param [Numeric] a  The start value
    @param [Numeric] b  The end value
    @param [Integer] n  The number of elements. (default is 50). With 1, the
      result is base**a alone. A fraction is dropped.
    @param [Numeric] base  The base of log space. (default is 10)
    @return [Cumo::NArray]  result array.

  @example
    Cumo::DFloat.logspace(4,0,5,2)
    # => Cumo::DFloat#shape=[5]
    #    [16, 8, 4, 2, 1]

    Cumo::DComplex.logspace(0,1i*Math::PI,5,Math::E)
    # => Cumo::DComplex#shape=[5]
    #    [1+0i, 0.707107+0.707107i, 6.12323e-17+1i, -0.707107+0.707107i, ...]
 */
static VALUE
cumo_na_s_logspace(int argc, VALUE *argv, VALUE klass)
{
    VALUE obj, vx1, vx2, vstep, vsize, vbase;
    ssize_t n;

    rb_scan_args(argc,argv,"22",&vx1,&vx2,&vsize,&vbase);
    n = NIL_P(vsize) ? 50 : NUM2SSIZET(vsize);
    vsize = SSIZET2NUM(n);
    if (vbase == Qnil) {
        vbase = DBL2NUM(10);
    }
    vbase = cumo_na_without_inplace(vbase);

    vx1 = cumo_na_without_inplace(cumo_na_one_element_to_num(vx1));
    vx2 = cumo_na_without_inplace(cumo_na_one_element_to_num(vx2));
    obj = rb_funcall(vx2, '-', 1, vx1);
    vstep = (n == 1) ? rb_funcall(obj, '*', 1, DBL2NUM(0))
                     : rb_funcall(obj, '/', 1, DBL2NUM((double)n-1));

    obj = rb_class_new_instance(1, &vsize, klass);
    return rb_funcall(obj, cumo_id_logspace_points, 4, vx1, vstep, vx2, vbase);
}


/*
  Returns a NArray whose last two axes hold 1 on the diagonal and 0 elsewhere.
  With one size n, its shape is (n,n). A last dimension of 0 raises
  ArgumentError. Cumo::Bit answers to this method but has no instance eye to
  reach, so it raises NoMethodError.
  @overload  eye(n)
    @param [Integer] n  Size of NArray. Creates 2-D NArray with shape=(n,n)
    @return [Cumo::NArray]  created NArray.
  @overload  eye(*shape)
    @param [Integer] shape  Two or more sizes. The last two axes hold the
      diagonal, repeated along the others.
    @return [Cumo::NArray]  created NArray.
  @example
    a = Cumo::DFloat.eye(3)
    # => Cumo::DFloat#shape=[3,3]
    # [[1, 0, 0],
    #  [0, 1, 0],
    #  [0, 0, 1]]
*/
static VALUE
cumo_na_s_eye(int argc, VALUE *argv, VALUE klass)
{
    VALUE obj;
    VALUE tmp[2];

    if (argc==0) {
        rb_raise(rb_eArgError,"No argument");
    }
    else if (argc==1) {
        tmp[0] = tmp[1] = argv[0];
        argv = tmp;
        argc = 2;
    }
    obj = rb_class_new_instance(argc, argv, klass);
    return rb_funcall(obj, cumo_id_eye, 0);
}



#define READ 1
#define WRITE 2
// For a caller that has already run the Ruby that gives an array its buffer:
// asking for one again here would run that Ruby a second time.
#define NOALLOC 4
// For a caller that checks CUMO_NA_FL1_FILL_QUEUED itself before its launch.
#define LAUNCH 8

// A view reads through the array it was made from, so that is where its type
// lives.
static const cumo_narray_type_info_t *
cumo_na_type_info(VALUE self)
{
    cumo_narray_t *na;
    VALUE obj = self;

    CumoGetNArray(self,na);
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T) {
        obj = CUMO_NA_VIEW_DATA(na);
    }
    return (const cumo_narray_type_info_t *)(RTYPEDDATA_TYPE(obj)->data);
}

static size_t
cumo_na_alloc_byte_size_with(cumo_narray_t *na, const cumo_narray_type_info_t *info)
{
    if (na->size == 0) {
        return 0;
    }
    if (info->element_bits > 0) {
        return CUMO_BIT_BYTES(na->size);
    }
    if (na->size > SIZE_MAX / info->element_bytes) {
        rb_raise(rb_eRangeError, "total byte size of data is too large");
    }
    return na->size * info->element_bytes;
}

// What was allocated, measured by the type rather than by the class's
// ELEMENT_BYTE_SIZE, which a subclass can define as anything.
static size_t
cumo_na_honest_byte_size(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);
    return cumo_na_alloc_byte_size_with(na, cumo_na_type_info(self));
}

// How many bytes the elements themselves come to, again by the type. Cumo::Bit
// packs its elements, so this is shorter than the digits holding them.
static size_t
cumo_na_type_byte_size(VALUE self)
{
    const cumo_narray_type_info_t *info = cumo_na_type_info(self);
    cumo_narray_t *na;

    CumoGetNArray(self,na);
    if (na->size == 0) {
        return 0;
    }
    if (info->element_bits > 0) {
        if (na->size > (SIZE_MAX - 7) / info->element_bits) {
            rb_raise(rb_eRangeError, "total byte size of data is too large");
        }
        return (na->size * info->element_bits + 7) / 8;
    }
    if (na->size > SIZE_MAX / info->element_bytes) {
        rb_raise(rb_eRangeError, "total byte size of data is too large");
    }
    return na->size * info->element_bytes;
}

// Byte size of the data buffer self owns, the same expression allocate() sized
// it with.
size_t
cumo_na_data_byte_size(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);
    return cumo_na_alloc_byte_size_with(
        na, (const cumo_narray_type_info_t *)(RTYPEDDATA_TYPE(self)->data));
}

// allocate() takes xmalloc for RObject and the CUDA allocator for every other
// type, so the deallocator has to be picked the same way. cudaFree() on host
// memory raises, and xfree() on device memory reads a malloc header that is not
// there.
// The size is passed in rather than measured here: a caller that has already
// taken a new shape can no longer ask the array how large the buffer it is
// letting go was.
static void
cumo_na_free_data_ptr(VALUE self, void *ptr, size_t byte_size)
{
    CUMO_NA_FL1_UNSET(self, CUMO_NA_FL1_FILL_QUEUED);
    if (rb_obj_is_kind_of(self, cumo_cRObject)) {
        xfree(ptr);
    } else {
        cumo_cuda_runtime_free(ptr);
        rb_gc_adjust_memory_usage(-(ssize_t)byte_size);
    }
}

// These return nonzero if the result does not fit. Written out, since MSVC has
// no builtin for them.
static int
na_mul_overflow(size_t count, ssize_t step, ssize_t *product)
{
    size_t limit = step < 0 ? (size_t)SSIZE_MAX + 1 : (size_t)SSIZE_MAX;
    size_t distance = step < 0 ? 0 - (size_t)step : (size_t)step;

    if (distance != 0 && count > limit / distance) {
        return 1;
    }
    distance *= count;
    *product = (ssize_t)(step < 0 ? 0 - distance : distance);
    return 0;
}

static int
na_add_overflow(ssize_t a, ssize_t b, ssize_t *sum)
{
    if (b < 0 ? a < -SSIZE_MAX - 1 - b : a > SSIZE_MAX - b) {
        return 1;
    }
    *sum = a + b;
    return 0;
}

// One past the furthest position self can reach, in the units its offset and
// strides are in. A view is laid out against the shape its base had when it
// was made, and it reads the data through the base's pointer, so a base that
// takes a smaller shape leaves the view reaching past what it gets. What the
// view reaches never changes, so it is worked out once and kept.
//
// A dimension addressed by an index list has to be read to be measured. Those
// indices belong to the view, not to the base, so reading them late still
// gives the right answer.
//
// A view that would also reach before the start of its base, or whose reach
// does not fit, is given SIZE_MAX so that no base holds it. A valid view never
// starts below 0, but a stride too large for its field wraps to a negative one.
static size_t
cumo_na_view_reach_end(cumo_narray_view_t *nv, size_t unit)
{
    int i;
    ssize_t lo, hi;

    if (nv->reach_end != 0 || nv->base.size == 0) {
        return nv->reach_end;
    }

    if (nv->offset > (size_t)SSIZE_MAX) {
        goto unbounded;
    }
    lo = hi = (ssize_t)nv->offset;
    for (i=0; i < nv->base.ndim; i++) {
        size_t n = nv->base.shape[i];
        ssize_t min_step, max_step;

        if (n == 0) {
            return 0;
        }
        if (CUMO_SDX_IS_STRIDE(nv->stridx[i])) {
            ssize_t stride = CUMO_SDX_GET_STRIDE(nv->stridx[i]);
            ssize_t span;

            if (na_mul_overflow(n - 1, stride, &span)) {
                goto unbounded;
            }
            min_step = span < 0 ? span : 0;
            max_step = span > 0 ? span : 0;
        } else {
            // An index is a signed distance from the offset kept in a size_t:
            // flattening a reversed axis leaves some before it, and possibly
            // all of them.
            const ssize_t *host = (const ssize_t*)cumo_na_index_host(nv,
                    CUMO_SDX_GET_INDEX(nv->stridx[i]));
            size_t k;

            min_step = max_step = host[0];
            for (k=1; k<n; k++) {
                if (host[k] < min_step) {
                    min_step = host[k];
                }
                if (host[k] > max_step) {
                    max_step = host[k];
                }
            }
        }
        if (na_add_overflow(lo, min_step, &lo) ||
            na_add_overflow(hi, max_step, &hi)) {
            goto unbounded;
        }
    }
    if (lo < 0 || (size_t)hi > SIZE_MAX - unit) {
        goto unbounded;
    }
    nv->reach_end = (size_t)hi + unit;
    return nv->reach_end;

unbounded:
    nv->reach_end = SIZE_MAX;
    return nv->reach_end;
}

char *
cumo_na_get_pointer_for_rw(VALUE self, int flag)
{
    char *ptr;
    VALUE obj;
    cumo_narray_t *na;
    size_t reach_end, view_size;
    int is_bit;

    if ((flag & WRITE) && OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }

    CumoGetNArray(self,na);

    switch(CUMO_NA_TYPE(na)) {
    case CUMO_NARRAY_DATA_T:
        ptr = CUMO_NA_DATA_PTR(na);
        // With no dimensions a loop takes it for a single element, and it
        // holds none. allocate leaves an array so until initialize runs.
        if (ptr == NULL && CUMO_NA_NDIM(na) == 0 && CUMO_NA_SIZE(na) == 0 &&
                (flag & (READ|WRITE))) {
            rb_raise(rb_eRuntimeError, "cannot read/write uninitialized NArray");
        }
        if (CUMO_NA_SIZE(na) > 0 && ptr == NULL) {
            // A scalar cast lazily holds its value on the Ruby side, so it can
            // still be read: allocating it is what puts the value on the device.
            if ((flag & READ) && NIL_P(rb_attr_get(self, cumo_id_pending_scalar))) {
                rb_raise(rb_eRuntimeError,"cannot read unallocated NArray");
            }
            if ((flag & (READ|WRITE)) && !(flag & NOALLOC)) {
                rb_funcall(self, cumo_id_allocate, 0);
                ptr = CUMO_NA_DATA_PTR(na);
                // allocate is a Ruby method, so it is free to return without
                // taking a buffer. Every caller here goes on to read or write
                // through what it hands back.
                if (ptr == NULL) {
                    rb_raise(rb_eRuntimeError, "allocate left the NArray without data");
                }
            }
        }
        break;
    case CUMO_NARRAY_VIEW_T:
        obj = CUMO_NA_VIEW_DATA(na);
        if ((flag & WRITE) && OBJ_FROZEN(obj)) {
            rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
        }
        // Only a base that has been made smaller can leave a view reaching
        // past it, and measuring a view costs a pass over its index lists, so
        // nothing is measured until that has happened. Measured here because
        // reading the base below replaces na.
        if (CUMO_NA_FL1_TEST(obj, CUMO_NA_FL1_SHRUNK)) {
            is_bit = RTEST(rb_obj_is_kind_of(self, cumo_cBit));
            reach_end = cumo_na_view_reach_end(
                (cumo_narray_view_t*)na,
                is_bit ? 1 : cumo_na_type_info(self)->element_bytes);
        } else {
            is_bit = 0;
            reach_end = 0;
        }
        view_size = CUMO_NA_SIZE(na);
        CumoGetNArray(obj,na);
        switch(CUMO_NA_TYPE(na)) {
        case CUMO_NARRAY_DATA_T:
            if (reach_end > (is_bit ? CUMO_NA_SIZE(na) : cumo_na_data_byte_size(obj))) {
                rb_raise(rb_eRuntimeError,
                         "this view was made when its base was larger and no "
                         "longer fits in it");
            }
            // Only a view of an uninitialized array has an element where its
            // base has none.
            if (view_size > 0 && CUMO_NA_SIZE(na) == 0 && (flag & (READ|WRITE))) {
                rb_raise(rb_eRuntimeError, "cannot read/write uninitialized NArray");
            }
            ptr = CUMO_NA_DATA_PTR(na);
            if ((flag & (READ|WRITE)) && !(flag & NOALLOC)) {
                if (CUMO_NA_SIZE(na) > 0 && ptr == NULL) {
                    if (NIL_P(rb_attr_get(obj, cumo_id_pending_scalar))) {
                        rb_raise(rb_eRuntimeError,"cannot read/write unallocated NArray");
                    }
                    rb_funcall(obj, cumo_id_allocate, 0);
                    ptr = CUMO_NA_DATA_PTR(na);
                    if (ptr == NULL) {
                        rb_raise(rb_eRuntimeError, "allocate left the NArray without data");
                    }
                }
            }
            break;
        default:
            rb_raise(rb_eRuntimeError,"invalid CUMO_NA_TYPE of view: %d",CUMO_NA_TYPE(na));
        }
        break;
    default:
        rb_raise(rb_eRuntimeError,"invalid CUMO_NA_TYPE: %d",CUMO_NA_TYPE(na));
    }

    if (flag & (READ|WRITE)) {
        cumo_cuda_memory_before_use(ptr, (flag & WRITE) != 0);
        if ((na->flag[1] & CUMO_NA_FL1_FILL_QUEUED) && !(flag & LAUNCH)) {
            CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_get_pointer_for_rw", "any");
            cumo_cuda_runtime_device_synchronize();
            na->flag[1] &= ~CUMO_NA_FL1_FILL_QUEUED;
        }
    }
    return ptr;
}

char *
cumo_na_get_pointer_for_read(VALUE self)
{
    return cumo_na_get_pointer_for_rw(self, READ);
}

// For a caller that only hands the pointer to a kernel. It leaves the fill of
// a number queued, so the caller makes sure that its kernel comes after it.
char *
cumo_na_get_pointer_for_launch(VALUE self, bool write)
{
    return cumo_na_get_pointer_for_rw(self, READ|LAUNCH|(write ? WRITE : 0));
}

char *
cumo_na_get_pointer_for_write(VALUE self)
{
    return cumo_na_get_pointer_for_rw(self, WRITE);
}

char *
cumo_na_get_pointer_for_read_write(VALUE self)
{
    return cumo_na_get_pointer_for_rw(self, READ|WRITE);
}

char *
cumo_na_get_pointer(VALUE self)
{
    return cumo_na_get_pointer_for_rw(self, 0);
}

// For a caller that has already run the Ruby that gives an array its buffer
// and must run no more: a NULL return says the buffer went away, and the
// frozen check runs here too because that Ruby is free to freeze the array.
char *
cumo_na_get_pointer_for_write_now(VALUE self)
{
    return cumo_na_get_pointer_for_rw(self, WRITE|NOALLOC);
}

// Gives an array its buffer, which runs allocate and so is Ruby. Every
// argument goes through this before any pointer is taken, because that Ruby
// is free to take the buffer of an array already held, or to reshape it.
void
cumo_na_arg_ready(VALUE a, int mode)
{
    switch (mode) {
    case CUMO_NA_ARG_READ:
        cumo_na_get_offset_pointer_for_read(a);
        break;
    case CUMO_NA_ARG_WRITE:
        cumo_na_get_offset_pointer_for_write(a);
        break;
    default:
        cumo_na_get_offset_pointer_for_read_write(a);
        break;
    }
}

// Refuses an array that no longer has the shape the call was set up with.
// The element count alone does not say, where a call sizes one argument from
// another's shape. Runs no Ruby, so it goes with the pointers.
static void
cumo_na_arg_check_shape(VALUE a, size_t ndim, const size_t *shape, const char *name)
{
    cumo_narray_t *na;
    size_t i;

    CumoGetNArray(a, na);
    if ((size_t)na->ndim != ndim) {
        rb_raise(cumo_na_eShapeError, "%s no longer has the shape the call needs", name);
    }
    for (i = 0; i < ndim; ++i) {
        if (na->shape[i] != shape[i]) {
            rb_raise(cumo_na_eShapeError, "%s no longer has the shape the call needs", name);
        }
    }
}

// The pointer of an array that still holds what the call reads and writes,
// which runs no Ruby. size comes from what the call was checked against, not
// from the array as it is now. One that lost its buffer is refused.
char *
cumo_na_arg_pointer(VALUE a, int mode, const char *name, size_t size)
{
    cumo_narray_t *na;
    char *p = (mode & CUMO_NA_ARG_WRITE) ? cumo_na_get_pointer_for_write_now(a) : cumo_na_get_pointer(a);

    CumoGetNArray(a, na);
    if (CUMO_NA_SIZE(na) != size) {
        rb_raise(cumo_na_eShapeError, "%s no longer holds the %"PRIuSIZE" elements the call needs", name, size);
    }
    // An array of no elements has no buffer to begin with, which is not the
    // same as having lost one.
    if (p == NULL && size > 0) {
        rb_raise(rb_eRuntimeError, "%s lost its buffer before the call", name);
    }
    if (!(mode & CUMO_NA_ARG_WRITE)) {
        cumo_cuda_memory_before_use(p, false);
    }
    return p == NULL ? NULL : p + cumo_na_get_offset(a);
}

// The pointer of an array still shaped the way the call was set up for. ndim
// and shape come from the checks rather than from the array as it is now, and
// the element count follows from them rather than being passed in beside them.
char *
cumo_na_arg_pointer_for_shape(VALUE a, int mode, const char *name, size_t ndim, const size_t *shape)
{
    size_t size = 1;
    size_t i;

    cumo_na_arg_check_shape(a, ndim, shape, name);
    for (i = 0; i < ndim; ++i) {
        size *= shape[i];
    }
    return cumo_na_arg_pointer(a, mode, name, size);
}

int
cumo_na_has_pending_scalar(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T) {
        self = CUMO_NA_VIEW_DATA(na);
    }
    return !NIL_P(rb_attr_get(self, cumo_id_pending_scalar));
}


// The buffer belongs to the array that holds the data, so that is where the
// holds are counted: every view of it reads the same buffer.
cumo_narray_t *
cumo_na_data_holder(VALUE self)
{
    cumo_narray_t *na;

    for (;;) {
        CumoGetNArray(self,na);
        if (CUMO_NA_TYPE(na) != CUMO_NARRAY_VIEW_T) {
            return na;
        }
        self = CUMO_NA_VIEW_DATA(na);
    }
}

// Asked of the array whose buffer or shape is about to be replaced, which can
// be a view: the holds are counted on the array the buffer belongs to.
int
cumo_na_locked_p(VALUE self)
{
    return cumo_atomic_uint_load(&cumo_na_data_holder(self)->lock) > 0;
}

void
cumo_na_lock(cumo_narray_t *na)
{
    cumo_atomic_uint_fetch_add(&na->lock, 1);
}

void
cumo_na_unlock(cumo_narray_t *na)
{
    // Taking a hold and giving it back are one to one by construction, and a
    // hold given back twice is what takes the protection off an array another
    // loop is still walking.
    if (cumo_atomic_uint_fetch_sub(&na->lock, 1) == 0) {
        rb_bug("cumo_na_unlock on an NArray no loop is holding");
    }
}


/*
  Returns the number of elements.

  @return [Integer]
 */
static VALUE
cumo_na_size(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);
    return SIZET2NUM(na->size);
}


/*
  Returns the number of dimensions.

  @return [Integer]
 */
static VALUE
cumo_na_ndim(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);
    return INT2NUM(na->ndim);
}


/*
  Returns true if self.size == 0.
  @overload empty?
*/
static VALUE
cumo_na_empty_p(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);
    if (CUMO_NA_SIZE(na)==0) {
        return Qtrue;
    }
    return Qfalse;
}


/*
  Returns the shape, the size of each dimension.

  @return [Array<Integer>]
 */
static VALUE
 cumo_na_shape(VALUE self)
{
    volatile VALUE v;
    cumo_narray_t *na;
    size_t i, n, c, s;

    CumoGetNArray(self,na);
    n = CUMO_NA_NDIM(na);
    if (CUMO_TEST_COLUMN_MAJOR(self)) {
        c = n-1;
        s = -1;
    } else {
        c = 0;
        s = 1;
    }
    v = rb_ary_new2(n);
    for (i=0; i<n; i++) {
        rb_ary_push(v, SIZET2NUM(na->shape[c]));
        c += s;
    }
    return v;
}


unsigned int
cumo_na_element_stride(VALUE v)
{
    cumo_narray_type_info_t *info;
    cumo_narray_t *na;

    CumoGetNArray(v,na);
    if (na->type == CUMO_NARRAY_VIEW_T) {
        v = CUMO_NA_VIEW_DATA(na);
        CumoGetNArray(v,na);
    }
    assert(na->type == CUMO_NARRAY_DATA_T);

    info = (cumo_narray_type_info_t *)(RTYPEDDATA_TYPE(v)->data);
    return info->element_stride;
}

size_t
cumo_na_dtype_element_stride(VALUE klass)
{
    return NUM2SIZET(rb_const_get(klass, cumo_id_contiguous_stride));
}

size_t
cumo_na_get_offset(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self,na);

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        return 0;
    case CUMO_NARRAY_VIEW_T:
        return CUMO_NA_VIEW_OFFSET(na);
    }
    return 0;
}

char*
cumo_na_get_offset_pointer(VALUE a)
{
    return cumo_na_get_pointer(a) + cumo_na_get_offset(a);
}

char*
cumo_na_get_offset_pointer_for_write(VALUE a)
{
    return cumo_na_get_pointer_for_write(a) + cumo_na_get_offset(a);
}

char*
cumo_na_get_offset_pointer_for_read(VALUE a)
{
    return cumo_na_get_pointer_for_read(a) + cumo_na_get_offset(a);
}

char*
cumo_na_get_offset_pointer_for_read_write(VALUE a)
{
    return cumo_na_get_pointer_for_read_write(a) + cumo_na_get_offset(a);
}

void
cumo_na_index_arg_to_internal_order(int argc, VALUE *argv, VALUE self)
{
    int i,j;
    VALUE tmp;

    if (CUMO_TEST_COLUMN_MAJOR(self)) {
        for (i=0,j=argc-1; i<argc/2; i++,j--) {
            tmp = argv[i];
            argv[i] = argv[j];
            argv[j] = tmp;
        }
    }
}

static VALUE
na_base_data(VALUE v, cumo_narray_t *na)
{
    return (na->type == CUMO_NARRAY_VIEW_T) ? CUMO_NA_VIEW_DATA(na) : v;
}

static int
na_span(VALUE v, cumo_narray_t *na, ssize_t *lo, ssize_t *hi)
{
    ssize_t elmsz = (ssize_t)cumo_na_element_stride(v);
    ssize_t off = (ssize_t)cumo_na_get_offset(v), d;
    int k;

    *lo = *hi = off;
    if (na->size == 0) { return 1; }
    if (na->type != CUMO_NARRAY_VIEW_T) {
        *hi = off + (ssize_t)na->size * elmsz;
        return 1;
    }
    for (k = 0; k < na->ndim; k++) {
        cumo_stridx_t sdx = CUMO_NA_VIEW_STRIDX(na)[k];
        if (CUMO_SDX_IS_INDEX(sdx)) { return 0; }
        d = CUMO_SDX_GET_STRIDE(sdx) * (ssize_t)(na->shape[k] - 1);
        if (d < 0) { *lo += d; } else { *hi += d; }
    }
    *hi += elmsz;
    return 1;
}

static int
na_stride(VALUE v, cumo_narray_t *na, int k, ssize_t *stride)
{
    int i;

    if (na->type == CUMO_NARRAY_VIEW_T) {
        cumo_stridx_t sdx = CUMO_NA_VIEW_STRIDX(na)[k];
        if (CUMO_SDX_IS_INDEX(sdx)) { return 0; }
        *stride = CUMO_SDX_GET_STRIDE(sdx);
        return 1;
    }
    *stride = (ssize_t)cumo_na_element_stride(v);
    for (i = k + 1; i < na->ndim; i++) {
        *stride *= (ssize_t)na->shape[i];
    }
    return 1;
}

static int
na_same_place(VALUE a, cumo_narray_t *na, VALUE b, cumo_narray_t *nb)
{
    ssize_t sa, sb;
    int k;

    if (na->ndim != nb->ndim || cumo_na_get_offset(a) != cumo_na_get_offset(b)) { return 0; }
    for (k = 0; k < na->ndim; k++) {
        if (na->shape[k] != nb->shape[k]) { return 0; }
        if (na->shape[k] == 1) { continue; }
        if (!na_stride(a, na, k, &sa) || !na_stride(b, nb, k, &sb) || sa != sb) { return 0; }
    }
    return 1;
}

typedef struct {
    ssize_t c, lo, hi;
} na_term_t;

static int
na_add_terms(VALUE v, cumo_narray_t *na, int sign, na_term_t *t, int *nt)
{
    ssize_t s, lo, hi;
    int k, i;

    for (k = 0; k < na->ndim; k++) {
        if (na->shape[k] <= 1) { continue; }
        if (!na_stride(v, na, k, &s)) { return 0; }
        s *= sign;
        lo = 0;
        hi = (ssize_t)na->shape[k] - 1;
        if (s < 0) {
            s = -s;
            lo = -hi;
            hi = 0;
        }
        if (s == 0) { continue; }
        for (i = 0; i < *nt && t[i].c != s; i++);
        if (i == *nt) {
            t[i].c = s;
            t[i].lo = t[i].hi = 0;
            (*nt)++;
        }
        t[i].lo += lo;
        t[i].hi += hi;
    }
    return 1;
}

static int
na_term_cmp(const void *a, const void *b)
{
    ssize_t ca = ((const na_term_t *)a)->c, cb = ((const na_term_t *)b)->c;
    return (ca < cb) - (ca > cb);
}

static ssize_t
na_floor_div(ssize_t a, ssize_t b)
{
    return a / b - (a % b != 0 && a < 0);
}

static ssize_t
na_gcd(ssize_t a, ssize_t b)
{
    ssize_t r;

    while (b) {
        r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Running out of budget answers yes, which only costs a copy.
static int
na_terms_reach(const na_term_t *t, int nt, const ssize_t *rmin, const ssize_t *rmax,
               ssize_t lo, ssize_t hi, long *budget)
{
    ssize_t x, x0, x1;

    if (--*budget < 0) { return 1; }
    if (nt == 0) { return lo <= 0 && 0 <= hi; }
    x0 = -na_floor_div(rmax[1] - lo, t->c);
    x1 = na_floor_div(hi - rmin[1], t->c);
    if (x0 < t->lo) { x0 = t->lo; }
    if (x1 > t->hi) { x1 = t->hi; }
    for (x = x0; x <= x1; x++) {
        if (na_terms_reach(t + 1, nt - 1, rmin + 1, rmax + 1,
                           lo - t->c * x, hi - t->c * x, budget)) {
            return 1;
        }
    }
    return 0;
}

// Two blocks of columns, or the even and the odd columns, meet in byte range
// without sharing an element.
static int
na_elements_meet(VALUE dst, cumo_narray_t *nd, VALUE src, cumo_narray_t *ns)
{
    na_term_t t[2 * CUMO_NA_MAX_DIMENSION];
    ssize_t rmin[2 * CUMO_NA_MAX_DIMENSION + 1], rmax[2 * CUMO_NA_MAX_DIMENSION + 1];
    ssize_t diff = (ssize_t)cumo_na_get_offset(src) - (ssize_t)cumo_na_get_offset(dst);
    ssize_t ed = (ssize_t)cumo_na_element_stride(dst);
    ssize_t es = (ssize_t)cumo_na_element_stride(src);
    ssize_t lo = 1 - es - diff, hi = ed - 1 - diff, g = 0;
    long budget = 4096;
    int nt = 0, i;

    if (!na_add_terms(dst, nd, -1, t, &nt) || !na_add_terms(src, ns, 1, t, &nt)) { return 1; }
    for (i = 0; i < nt; i++) {
        g = na_gcd(t[i].c, g);
    }
    if (g > 0 && na_floor_div(hi, g) * g < lo) { return 0; }
    qsort(t, nt, sizeof(na_term_t), na_term_cmp);
    rmin[nt] = rmax[nt] = 0;
    for (i = nt; i--;) {
        rmin[i] = rmin[i + 1] + t[i].c * t[i].lo;
        rmax[i] = rmax[i + 1] + t[i].c * t[i].hi;
    }
    return na_terms_reach(t, nt, rmin, rmax, lo, hi, &budget);
}

// Whether a and b have an element in common. Answers yes where it cannot tell.
int
cumo_na_overlaps(VALUE a, VALUE b)
{
    cumo_narray_t *na, *nb;
    ssize_t alo, ahi, blo, bhi;

    if (a == b) { return 1; }
    CumoGetNArray(a, na);
    CumoGetNArray(b, nb);
    if (na_base_data(a, na) != na_base_data(b, nb)) { return 0; }
    if (!na_span(a, na, &alo, &ahi) || !na_span(b, nb, &blo, &bhi)) { return 1; }
    if (!(alo < bhi && blo < ahi)) { return 0; }
    if (RTEST(rb_obj_is_kind_of(a, cumo_cBit))) { return 1; }
    return na_elements_meet(a, na, b, nb);
}

// An element stored onto itself is safe, so the same place is no overlap here.
int
cumo_na_store_overlaps(VALUE dst, VALUE src)
{
    cumo_narray_t *nd, *ns;

    if (dst == src || !CumoIsNArray(src)) { return 0; }
    CumoGetNArray(dst, nd);
    CumoGetNArray(src, ns);
    if (na_base_data(dst, nd) != na_base_data(src, ns)) { return 0; }
    if (na_same_place(dst, nd, src, ns)) { return 0; }
    return cumo_na_overlaps(dst, src);
}

static VALUE
na_copy_overlapping_rows(VALUE dst, VALUE ary, int ndim)
{
    VALUE v, w, copy = Qnil;
    cumo_narray_t *nv;
    long i;

    for (i = 0; i < RARRAY_LEN(ary); i++) {
        v = RARRAY_AREF(ary, i);
        w = v;
        if (RB_TYPE_P(v, T_ARRAY)) {
            // what lies deeper than dst has dimensions is not stored
            if (ndim > 1) { w = na_copy_overlapping_rows(dst, v, ndim - 1); }
        } else if (RB_TYPE_P(v, T_DATA) && CumoIsNArray(v)) {
            // Only an element or a whole row is read. An RObject keeps any
            // other array as the object it is.
            CumoGetNArray(v, nv);
            if ((nv->ndim == 0 || nv->ndim == ndim - 1) && cumo_na_store_overlaps(dst, v)) {
                w = cumo_na_copy(v);
            }
        }
        if (w != v) {
            if (NIL_P(copy)) { copy = rb_ary_dup(ary); }
            rb_ary_store(copy, i, w);
        }
    }
    return NIL_P(copy) ? ary : copy;
}

// The rows of an Array are stored one after another, so a row that is a part of
// dst would be read after an earlier one was written over it. Answers ary with
// such rows copied, or ary itself when it has none.
VALUE
cumo_na_copy_overlapping_rows(VALUE dst, VALUE ary)
{
    cumo_narray_t *nd;

    CumoGetNArray(dst, nd);
    return na_copy_overlapping_rows(dst, ary, nd->ndim);
}

void
cumo_na_copy_flags(VALUE src, VALUE dst)
{
    cumo_narray_t *na1, *na2;

    CumoGetNArray(src,na1);
    CumoGetNArray(dst,na2);

    na2->flag[0] = na1->flag[0];
    //na2->flag[1] = CUMO_NA_FL1_INIT;

    RBASIC(dst)->flags |= (RBASIC(src)->flags) &
        (FL_USER1|FL_USER2|FL_USER3|FL_USER4|FL_USER5|FL_USER6|FL_USER7);
}


// The last dimension that advances, or -1 when every one of them holds a single
// element. A length-1 dimension never advances, so its stride is free.
int
cumo_na_last_dim_with_elements(const cumo_narray_t *na, int start_dim)
{
    int i;

    for (i=na->ndim; i-- > start_dim; ) {
        if (na->shape[i] != 1) {
            return i;
        }
    }
    return -1;
}

// fix name, ex, allow_stride_for_flatten_view
VALUE
cumo_na_check_ladder(VALUE self, int start_dim)
{
    int i, prev;
    ssize_t st0, st1;
    cumo_narray_t *na;
    CumoGetNArray(self,na);

    if (na->ndim == 0) {
        return Qtrue;
    }
    if (start_dim < -na->ndim || start_dim >= na->ndim) {
        rb_bug("start_dim (%d) out of range",start_dim);
    }

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        return Qtrue;
    case CUMO_NARRAY_VIEW_T:
        // negative dim -> position from last dim
        if (start_dim < 0) {
            start_dim += CUMO_NA_NDIM(na);
        }
        // not ladder if it has index
        for (i=start_dim; i<CUMO_NA_NDIM(na); i++) {
            if (CUMO_NA_IS_INDEX_AT(na,i))
                return Qfalse;
        }
        // check stride. A dimension holding one element never advances, so its
        // stride is free and the chain runs past it.
        prev = -1;
        for (i=start_dim; i<CUMO_NA_NDIM(na); i++) {
            if (CUMO_NA_SHAPE(na)[i] == 1) {
                continue;
            }
            if (prev >= 0) {
                st0 = CUMO_NA_STRIDE_AT(na,prev);
                st1 = CUMO_NA_STRIDE_AT(na,i);
                if (st0 != (ssize_t)(st1 * CUMO_NA_SHAPE(na)[i])) {
                    return Qfalse;
                }
            }
            prev = i;
        }
    }
    return Qtrue;
}

/*
  Returns true if the elements lie in memory one after another in row-major order, as in a newly made array.
  A view made with an index array is never contiguous.
  @return [Boolean]
*/
VALUE
cumo_na_check_contiguous(VALUE self)
{
    int i;
    ssize_t elmsz;
    cumo_narray_t *na;
    CumoGetNArray(self,na);

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        return Qtrue;
    case CUMO_NARRAY_VIEW_T:
        if (CUMO_NA_NDIM(na)==0) {
            return Qtrue;
        }
        if (cumo_na_check_ladder(self,0)==Qtrue) {
            elmsz = cumo_na_element_stride(self);
            i = cumo_na_last_dim_with_elements(na, 0);
            if (i < 0) {
                return Qtrue;
            }
            return (elmsz == CUMO_NA_STRIDE_AT(na,i)) ? Qtrue : Qfalse;
        }
    }
    return Qfalse;
}

/*
  Returns true if the elements lie in memory one after another in column-major order, as in the transpose of a newly made array.
  A view made with an index array is never contiguous.
  @return [Boolean]
*/
VALUE
cumo_na_check_fortran_contiguous(VALUE self)
{
    int i;
    ssize_t st0;
    cumo_narray_t *na;

    switch(CUMO_RNARRAY_TYPE(self)) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        return Qfalse;
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArray(self,na);

        // not contiguous if it has index
        for (i=0; i < CUMO_NA_NDIM(na); i++) {
            if (CUMO_NA_IS_INDEX_AT(na,i))
                return Qfalse;
        }

        // check f-contiguous
        st0 = cumo_na_element_stride(self); // elmsz
        for (i=0; i < CUMO_NA_NDIM(na); i++) {
            if (CUMO_NA_SHAPE(na)[i] == 1)
                continue;
            if (CUMO_NA_STRIDE_AT(na, i) != st0)
                return Qfalse;
            st0 *= CUMO_NA_SHAPE(na)[i];
        }
    }
    return Qtrue;
}

// A length-1 axis addresses the same element whatever its stride, but one that
// breaks the chain cumo_na_check_ladder() walks costs the view contiguous? and
// makes cumo_na_flatten_dim() build an index array instead of taking a stride.
// The value that keeps the chain is the size of the block below the axis, or
// the last real dimension's stride when the axis sits at the end.
void
cumo_na_set_newaxis_strides(cumo_narray_view_t *na2, const int *newaxis,
                            int n_newaxis, int ndim, ssize_t elmsz)
{
    int i, j, last;
    ssize_t tail = elmsz;

    if (n_newaxis == 0) {
        return;
    }
    last = ndim - 1;
    for (i=n_newaxis-1; i>=0 && newaxis[i]==last; i--) {
        last--;
    }
    if (last >= 0 && CUMO_SDX_IS_STRIDE(na2->stridx[last])) {
        tail = CUMO_SDX_GET_STRIDE(na2->stridx[last]);
    }
    for (i=0; i<n_newaxis; i++) {
        CUMO_SDX_SET_STRIDE(na2->stridx[newaxis[i]], tail);
    }
    for (i=n_newaxis-1; i>=0; i--) {
        j = newaxis[i];
        if (j+1 < ndim && CUMO_SDX_IS_STRIDE(na2->stridx[j+1])) {
            CUMO_SDX_SET_STRIDE(na2->stridx[j],
                    CUMO_SDX_GET_STRIDE(na2->stridx[j+1]) * (ssize_t)na2->base.shape[j+1]);
        }
    }
}

// dup is Ruby, so the class is the first thing the answer is free not to have,
// and every caller reads those bytes by the class it asked for.
void
cumo_na_check_dup_class(VALUE a, VALUE b)
{
    if (!CumoIsNArray(b) || rb_obj_class(b) != rb_obj_class(a)) {
        rb_raise(rb_eTypeError, "dup did not answer a %s", rb_obj_classname(a));
    }
}

// The rest of what a caller that walks the answer as one run of elements needs
// settled before the walk rather than trusted.
static void
check_dup_answer(VALUE a, VALUE b)
{
    cumo_narray_t *na, *nb;
    int i;

    cumo_na_check_dup_class(a, b);
    CumoGetNArray(a, na);
    CumoGetNArray(b, nb);
    if (nb->ndim != na->ndim) {
        rb_raise(cumo_na_eShapeError, "dup did not answer an array shaped like the one it was given");
    }
    for (i = 0; i < na->ndim; ++i) {
        if (nb->shape[i] != na->shape[i]) {
            rb_raise(cumo_na_eShapeError, "dup did not answer an array shaped like the one it was given");
        }
    }
}

VALUE
cumo_na_as_contiguous_array(VALUE a)
{
    VALUE b;

    if (cumo_na_check_contiguous(a) == Qtrue) {
        return a;
    }
    b = rb_funcall(a, rb_intern("dup"), 0);
    check_dup_answer(a, b);
    if (cumo_na_check_contiguous(b) != Qtrue) {
        rb_raise(rb_eRuntimeError, "dup did not answer a contiguous array");
    }
    return b;
}

//----------------------------------------------------------------------

/*
 *  call-seq:
 *     narray.view => narray
 *
 *  Returns a view of self, of the same class, that shares its elements.
 */
VALUE
cumo_na_make_view(VALUE self)
{
    int i, nd;
    ssize_t stride;
    cumo_narray_t *na;
    cumo_narray_view_t *na1 = NULL, *na2;
    volatile VALUE view;

    CumoGetNArray(self,na);
    nd = na->ndim;

    view = cumo_na_s_allocate_view(rb_obj_class(self));

    cumo_na_copy_flags(self, view);
    CumoGetNArrayView(view, na2);

    cumo_na_setup_shape((cumo_narray_t*)na2, nd, na->shape);
    na2->stridx = ZALLOC_N(cumo_stridx_t,nd);

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        stride = cumo_na_element_stride(self);
        for (i=nd; i--;) {
            CUMO_SDX_SET_STRIDE(na2->stridx[i],stride);
            stride *= na->shape[i];
        }
        na2->offset = 0;
        na2->data = self;
        break;
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArrayView(self, na1);
        for (i=0; i<nd; i++) {
            na2->stridx[i] = na1->stridx[i];
            if (CUMO_SDX_IS_INDEX(na1->stridx[i])) {
                cumo_na_index_borrow(na2, self);
            }
        }
        na2->offset = na1->offset;
        na2->data = na1->data;
        break;
    }

    cumo_na_index_check_stray(na2);
    return view;
}


//----------------------------------------------------------------------

// The second of the two allocations below runs here, so that shape can be freed
// when it raises instead of being left with nothing pointing to it.
static VALUE
cumo_na_expand_dims_alloc_stridx(VALUE n)
{
    return (VALUE)ZALLOC_N(cumo_stridx_t, (size_t)n);
}

// A view with one more axis at dim. Every index of it reads the same elements.
static VALUE
cumo_na_insert_axis(VALUE self, int dim, size_t length)
{
    int  i, j, nd, state;
    size_t *shape, *na2_shape;
    cumo_stridx_t *stridx, *na2_stridx;
    cumo_narray_t *na;
    cumo_narray_view_t *na2;
    VALUE view;

    CumoGetNArray(self,na);
    nd = na->ndim;
    // The indexer and the iarray a kernel receives carry
    // CUMO_NA_MAX_DIMENSION entries, so a view past that limit is written and
    // read outside those structures.
    cumo_na_check_ndim(nd+1);

    view = cumo_na_make_view(self);
    CumoGetNArrayView(view, na2);

    shape = ALLOC_N(size_t,nd+1);
    stridx = (cumo_stridx_t*)rb_protect(cumo_na_expand_dims_alloc_stridx, (VALUE)(nd+1), &state);
    if (state) {
        xfree(shape);
        rb_jump_tag(state);
    }
    na2_shape = na2->base.shape;
    na2_stridx = na2->stridx;

    for (i=j=0; i<=nd; i++) {
        if (i==dim) {
            shape[i] = length;
            CUMO_SDX_SET_STRIDE(stridx[i],0);
        } else {
            shape[i] = na2_shape[j];
            stridx[i] = na2_stridx[j];
            j++;
        }
    }

    na2->stridx = stridx;
    xfree(na2_stridx);
    na2->base.shape = shape;
    if (na2_shape != &(na2->base.size)) {
        xfree(na2_shape);
    }
    na2->base.ndim++;
    na2->base.size *= length;
    if (length == 1) {
        cumo_na_set_newaxis_strides(na2, &dim, 1, nd+1,
                (ssize_t)cumo_na_element_stride(self));
    }
    return view;
}

/*
 *  Expand the shape of an array. Insert a new axis with size=1
 *  at a given dimension.
 *  @overload expand_dims(dim)
 *    @param [Integer] dim  dimension at which new axis is inserted.
 *    @return [Cumo::NArray]  result narray view.
 */
static VALUE
cumo_na_expand_dims(VALUE self, VALUE vdim)
{
    int nd, dim = NUM2INT(vdim);
    cumo_narray_t *na;

    CumoGetNArray(self,na);
    nd = na->ndim;
    if (dim < -nd-1 || dim > nd) {
        rb_raise(cumo_na_eDimensionError,"invalid axis (%d for %dD NArray)",
                 dim,nd);
    }
    if (dim < 0) {
        dim += nd+1;
    }
    return cumo_na_insert_axis(self, dim, 1);
}

// A view that repeats every element count times along a new axis after the
// given one, or false where repeat has to list the indices.
static VALUE
cumo_na_repeated_view(VALUE self, VALUE vaxis, VALUE vcount)
{
    int axis = NUM2INT(vaxis);
    ssize_t count;
    cumo_narray_t *na;

    CumoGetNArray(self,na);
    if (axis < 0 || axis >= na->ndim) {
        rb_raise(cumo_na_eDimensionError,"invalid axis (%d for %dD NArray)",
                 axis,na->ndim);
    }
    // The copy of an RObject array runs one loop for every row, which a new
    // axis of a few elements would make many of.
    if (na->ndim == CUMO_NA_MAX_DIMENSION || na->shape[axis] == 0 ||
        CUMO_TEST_COLUMN_MAJOR(self) || rb_obj_is_kind_of(self, cumo_cRObject)) {
        return Qfalse;
    }
    count = NUM2SSIZET(vcount);
    if (count < 1) {
        rb_raise(rb_eArgError, "count must be positive");
    }
    if (na->size > SSIZE_MAX / (size_t)count) {
        rb_raise(rb_eRangeError, "total number of elements is too large");
    }
    return cumo_na_insert_axis(self, axis + 1, count);
}

//----------------------------------------------------------------------

void cumo_na_index_reverse_kernel_launch(size_t *idx, size_t *idx1, uint64_t n);

/*
  Returns a view that reverses the order of the elements along the given
  axes, or along every axis when none is given.
  The axes take the forms the reductions take. An Integer counts from the last
  when negative, and a Range or an arithmetic sequence names several. They can
  be given as arguments, or as an Array with the axis keyword. Without axes,
  the axes of self marked with :sum, as in a[:sum, true], are the ones reversed
  if there are any.

  @overload reverse(*axes)
  @overload reverse(axis:)
  @return [Cumo::NArray] a view of self.
  @example
    y = Cumo::DFloat.new(2, 3).seq  # [[0, 1, 2], [3, 4, 5]]
    y.reverse(1)                    # [[2, 1, 0], [5, 4, 3]]
*/
static VALUE
cumo_na_reverse(int argc, VALUE *argv, VALUE self)
{
    int i, nd, borrow;
    size_t  n;
    size_t  offset;
    size_t *idx1, *idx2;
    ssize_t stride;
    ssize_t sign;
    cumo_narray_t *na;
    cumo_narray_view_t *na1 = NULL, *na2;
    VALUE view;
    VALUE reduce;

    reduce = cumo_na_parse_reduce_dimension(argc, argv, 1, &self, 0, 0, 1, 1);

    CumoGetNArray(self,na);
    nd = na->ndim;

    view = cumo_na_s_allocate_view(rb_obj_class(self));

    cumo_na_copy_flags(self, view);
    CumoGetNArrayView(view, na2);

    cumo_na_setup_shape((cumo_narray_t*)na2, nd, na->shape);
    na2->stridx = ZALLOC_N(cumo_stridx_t,nd);

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        stride = cumo_na_element_stride(self);
        offset = 0;
        for (i=nd; i--;) {
            if (cumo_na_test_reduce(reduce,i)) {
                if (na->size > 0) offset += (na->shape[i]-1)*stride;
                sign = -1;
            } else {
                sign = 1;
            }
            CUMO_SDX_SET_STRIDE(na2->stridx[i],stride*sign);
            stride *= na->shape[i];
        }
        na2->offset = offset;
        na2->data = self;
        break;
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArrayView(self, na1);
        offset = na1->offset;
        borrow = 1;
        for (i=0; i<nd; i++) {
            if (CUMO_SDX_IS_INDEX(na1->stridx[i]) && cumo_na_test_reduce(reduce,i)) {
                borrow = 0;
                break;
            }
        }
        for (i=0; i<nd; i++) {
            n = na1->base.shape[i];
            if (CUMO_SDX_IS_INDEX(na1->stridx[i])) {
                if (borrow) {
                    na2->stridx[i] = na1->stridx[i];
                    cumo_na_index_borrow(na2, self);
                } else if (cumo_na_test_reduce(reduce,i)) {
                    idx1 = cumo_na_index_to_read(na1->stridx[i]);
                    idx2 = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*n);
                    cumo_na_index_own(na2,i,idx2,n);
                    cumo_na_index_reverse_kernel_launch(idx2,idx1,n);
                } else {
                    idx1 = cumo_na_index_to_read(na1->stridx[i]);
                    idx2 = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*n);
                    cumo_na_index_own(na2,i,idx2,n);
                    cumo_cuda_runtime_check_status(cudaMemcpyAsync(idx2,idx1,sizeof(size_t)*n,cudaMemcpyDeviceToDevice,cumo_cuda_stream()));
                    cumo_cuda_runtime_note_device_write();
                }
            } else {
                stride = CUMO_SDX_GET_STRIDE(na1->stridx[i]);
                if (cumo_na_test_reduce(reduce,i)) {
                    if (na->size > 0) offset += (n-1)*stride;
                    CUMO_SDX_SET_STRIDE(na2->stridx[i],-stride);
                } else {
                    na2->stridx[i] = na1->stridx[i];
                }
            }
        }
        na2->offset = offset;
        na2->data = na1->data;
        break;
    }

    cumo_na_index_check_stray(na2);
    return view;
}

//----------------------------------------------------------------------

VALUE
cumo_na_upcast(VALUE type1, VALUE type2)
{
    VALUE upcast_hash;
    VALUE result_type;

    if (type1==type2) {
        return type1;
    }
    upcast_hash = rb_const_get(type1, cumo_id_UPCAST);
    result_type = rb_hash_aref(upcast_hash, type2);
    if (NIL_P(result_type)) {
        if (TYPE(type2)==T_CLASS) {
            if (RTEST(rb_class_inherited_p(type2,cNArray))) {
                upcast_hash = rb_const_get(type2, cumo_id_UPCAST);
                result_type = rb_hash_aref(upcast_hash, type1);
            }
            else if (RTEST(rb_class_inherited_p(type2,rb_cNumeric))) {
                // a Rational, a BigDecimal and the like count as a Float
                result_type = rb_hash_aref(upcast_hash, rb_cFloat);
            }
        }
    }
    return result_type;
}

/*
  Returns an array of other, cast to the upcast type of self and other,
  and self as it is.
  Note that NArray has distinct UPCAST mechanism.
  Coerce is used for operation between non-NArray and NArray.
  @overload coerce(other)
    @param [Object] other  numeric object.
    @return [Array]  [other cast to NArray, self]
*/
static VALUE
cumo_na_coerce(VALUE x, VALUE y)
{
    VALUE type;

    type = cumo_na_upcast(rb_obj_class(x), rb_obj_class(y));
    y = rb_funcall(type,cumo_id_cast,1,y);
    return rb_assoc_new(y , x);
}


/*
  Returns total byte size of NArray.
  @return [Integer] byte size.
 */
static VALUE
cumo_na_byte_size(VALUE self)
{
    VALUE velmsz;
    cumo_narray_t *na;

    CumoGetNArray(self,na);
    velmsz = rb_const_get(rb_obj_class(self), cumo_id_element_byte_size);
    if (RB_INTEGER_TYPE_P(velmsz)) {
        size_t elmsz = NUM2SIZET(velmsz);
        if (elmsz != 0 && na->size > SIZE_MAX / elmsz) {
            rb_raise(rb_eRangeError, "total byte size of data is too large");
        }
        return SIZET2NUM(elmsz * na->size);
    }
    return SIZET2NUM(ceil(NUM2DBL(velmsz) * na->size));
}

// For a loop on the host that reads all of a: a view of few elements over an
// array too large to copy over at once is gathered on the device first.
VALUE
cumo_na_gather_sparse_view(VALUE a)
{
    cumo_narray_t *na;

    CumoGetNArray(a, na);
    if (na->type != CUMO_NARRAY_VIEW_T) return a;
    if (cumo_na_type_byte_size(CUMO_NA_VIEW_DATA(na)) <= CUMO_CUDA_STAGE_CACHE_MAX) return a;
    if (cumo_na_type_byte_size(a) > CUMO_CUDA_STAGE_CACHE_MAX) return a;
    return cumo_na_as_contiguous_array(a);
}

/*
  Returns byte size of one element of NArray.
  @return [Numeric] byte size.
 */
static VALUE
cumo_na_s_byte_size(VALUE type)
{
    return rb_const_get(type, cumo_id_element_byte_size);
}


/*
  Returns a new array initialized from binary raw data in a string,
  1-dimensional unless shape is given.
  @overload from_binary(string, shape = nil)
    @param [String] string  Binary raw data.
    @param [Array, Integer] shape  array of integers representing array shape.
      An Integer is the length of a 1-dimensional array.
    @return [Cumo::NArray] NArray containing binary data.
 */
static VALUE
cumo_na_s_from_binary(int argc, VALUE *argv, VALUE type)
{
    size_t len, str_len, byte_size;
    size_t *shape;
    char *ptr;
    int   i, nd, narg;
    VALUE vstr, vshape, vna;
    VALUE velmsz;

    if (RTEST(rb_class_inherited_p(type, cumo_cRObject))) {
        rb_raise(rb_eTypeError, "cannot restore %s from binary data", rb_class2name(type));
    }
    narg = rb_scan_args(argc,argv,"11",&vstr,&vshape);
    Check_Type(vstr,T_STRING);
    str_len = RSTRING_LEN(vstr);
    velmsz = rb_const_get(type, cumo_id_element_byte_size);
    if (narg==2) {
        switch(TYPE(vshape)) {
        case T_FIXNUM:
        case T_BIGNUM:
            nd = 1;
            len = NUM2SIZET(vshape);
            shape = &len;
            break;
        case T_ARRAY:
            nd = RARRAY_LEN(vshape);
            if (nd > CUMO_NA_MAX_DIMENSION) {
              rb_raise(cumo_na_eDimensionError,"shape exceeds max dimension");
            }
            shape = ALLOCA_N(size_t,nd);
            len = 1;
            for (i=0; i<nd; ++i) {
                len *= shape[i] = NUM2SIZET(rb_ary_entry(vshape,i));
            }
            break;
        default:
            rb_raise(rb_eArgError,"second argument must be size or shape");
        }
        if (RB_INTEGER_TYPE_P(velmsz)) {
            size_t elmsz = NUM2SIZET(velmsz);
            if (elmsz != 0 && len > SIZE_MAX / elmsz) {
                rb_raise(rb_eArgError, "specified size is too large");
            }
            byte_size = len * elmsz;
        } else {
            byte_size = ceil(len * NUM2DBL(velmsz));
        }
        // The shape went through to_int, which is Ruby code free to empty
        // the string this length came from.
        str_len = RSTRING_LEN(vstr);
        if (byte_size > str_len) {
            rb_raise(rb_eArgError, "specified size is too large");
        }
    } else {
        nd = 1;
        if (RB_INTEGER_TYPE_P(velmsz)) {
            len = str_len / NUM2SIZET(velmsz);
            byte_size = len * NUM2SIZET(velmsz);
        } else {
            len = floor(str_len / NUM2DBL(velmsz));
            byte_size = str_len;
        }
        if (len == 0) {
            rb_raise(rb_eArgError, "string is empty or too short");
        }
        shape = ALLOCA_N(size_t,nd);
        shape[0] = len;
    }

    vna = cumo_na_new(type, nd, shape);
    ptr = cumo_na_get_pointer_for_write(vna);
    // Taking the pointer runs allocate, which is a Ruby method a subclass can
    // define, and it can give the array another shape or empty the string.
    // Both were measured before it ran.
    if (CUMO_RNARRAY_SIZE(vna) != len || (size_t)RSTRING_LEN(vstr) < byte_size) {
        rb_raise(rb_eRuntimeError, "NArray or string changed while reading binary data");
    }
    if (byte_size > cumo_na_honest_byte_size(vna)) {
        rb_raise(rb_eArgError, "string is too long to store");
    }

    if (byte_size > 0) {
        if (cumo_cuda_runtime_memcpy_from_host(ptr, RSTRING_PTR(vstr), byte_size)) {
            CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_s_from_binary", "any");
        }
    }

    return vna;
}

// A view whose elements are packed measures its offset in bits, so only a zero
// one can be added to a char pointer. By the type, as the byte sizes above are.
static int
cumo_na_view_offset_reaches_bytes(VALUE self)
{
    cumo_narray_t *na;

    CumoGetNArray(self,na);
    if (na->type != CUMO_NARRAY_VIEW_T) {
        return 1;
    }
    return cumo_na_type_info(self)->element_bits == 0 || CUMO_NA_VIEW_OFFSET(na) == 0;
}

/*
  Stores binary raw data from a string into NArray.
  @overload store_binary(string, offset = 0)
    @param [String] string  Binary raw data.
    @param [Integer] offset  Byte offset in string (optional).
    @return [Integer] the number of bytes stored.
 */
static VALUE
cumo_na_store_binary(int argc, VALUE *argv, VALUE self)
{
    size_t size, str_len, byte_size, offset;
    int   narg;
    char *ptr;
    VALUE vstr, voffset;
    VALUE velmsz;
    cumo_narray_t *na;

    if (RTEST(rb_obj_is_kind_of(self, cumo_cRObject))) {
        rb_raise(rb_eTypeError, "cannot store binary data to %s", rb_obj_classname(self));
    }
    narg = rb_scan_args(argc,argv,"11",&vstr,&voffset);
    Check_Type(vstr,T_STRING);
    if (narg==2) {
        offset = NUM2SIZET(voffset);
    } else {
        offset = 0;
    }
    // The offset went through to_int, which is Ruby code free to empty the
    // string, so its length is only known once that has run.
    str_len = RSTRING_LEN(vstr);
    if (str_len < offset) {
        rb_raise(rb_eArgError, "offset is larger than string length");
    }
    str_len -= offset;

    CumoGetNArray(self,na);
    size = CUMO_NA_SIZE(na);
    velmsz = rb_const_get(rb_obj_class(self), cumo_id_element_byte_size);
    if (RB_INTEGER_TYPE_P(velmsz)) {
        size_t elmsz = NUM2SIZET(velmsz);
        if (elmsz != 0 && size > SIZE_MAX / elmsz) {
            rb_raise(rb_eArgError, "string is too short to store");
        }
        byte_size = size * elmsz;
    } else {
        byte_size = ceil(size * NUM2DBL(velmsz));
    }
    if (byte_size > str_len) {
        rb_raise(rb_eArgError, "string is too short to store");
    }

    ptr = cumo_na_get_pointer_for_write(self);
    // Taking the pointer runs allocate, which is a Ruby method a subclass can
    // define, and it can give the array another shape or empty the string.
    // Both were measured before it ran.
    if (CUMO_NA_SIZE(na) != size || (size_t)RSTRING_LEN(vstr) < offset + byte_size) {
        rb_raise(rb_eRuntimeError, "NArray or string changed while storing binary data");
    }
    if (byte_size > cumo_na_honest_byte_size(self)) {
        rb_raise(rb_eArgError, "string is too long to store");
    }

    // Whole bytes from one address reach the view's own elements only if it
    // walks its base in order and, for Bit, begins and ends on a byte. Any
    // other view takes the bytes into an array of its own and lets store walk
    // them into place, which is how every other assignment reaches one, and
    // which an index list that names an element more than once needs anyway.
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T &&
        (cumo_na_check_contiguous(self) != Qtrue ||
         !cumo_na_view_offset_reaches_bytes(self) ||
         (cumo_na_type_info(self)->element_bits > 0 && size % 8 != 0))) {
        VALUE tmp = cumo_na_new(rb_obj_class(self), CUMO_NA_NDIM(na), CUMO_NA_SHAPE(na));
        VALUE args[2];

        args[0] = vstr;
        args[1] = SIZET2NUM(offset);
        cumo_na_store_binary(2, args, tmp);
        cumo_na_store(self, tmp);
        RB_GC_GUARD(tmp);
        return SIZET2NUM(byte_size);
    }

    if (byte_size > 0) {
        if (cumo_cuda_runtime_memcpy_from_host(ptr+cumo_na_get_offset(self), RSTRING_PTR(vstr)+offset, byte_size)) {
            CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_store_binary", "any");
        }
    }

    return SIZET2NUM(byte_size);
}

/*
  Returns string containing the raw data bytes in NArray.
  @overload to_binary()
    @return [String] String object containing binary raw data.
 */
static VALUE
cumo_na_to_binary(VALUE self)
{
    size_t len;
    char *ptr;
    VALUE str;
    cumo_narray_t *na;

    if (RTEST(rb_obj_is_kind_of(self, cumo_cRObject))) {
        rb_raise(rb_eTypeError, "cannot convert %s into binary data", rb_obj_classname(self));
    }
    CumoGetNArray(self,na);
    if (na->type == CUMO_NARRAY_VIEW_T &&
        !(cumo_na_view_offset_reaches_bytes(self) && cumo_na_check_contiguous(self)==Qtrue)) {
        VALUE b = rb_funcall(self,cumo_id_dup,0);

        check_dup_answer(self,b);
        if (!cumo_na_view_offset_reaches_bytes(b) || cumo_na_check_contiguous(b)!=Qtrue) {
            rb_raise(rb_eRuntimeError, "dup did not answer an array that can be read in place");
        }
        self = b;
    }
    // After the dup above, not before it: the copy is a kernel and the string
    // is built by reading its result from the host.
    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_to_binary", "any");

    // Offset through the helper rather than by hand: the branch above leaves
    // either the receiver or the dup here, and only one of those is the array
    // the offset belongs to.
    ptr = cumo_na_get_offset_pointer_for_read(self);
    // Measured after the pointer, since taking one runs allocate, and by the
    // type rather than by byte_size, which asks the class.
    len = cumo_na_type_byte_size(self);
    str = rb_usascii_str_new(NULL,cumo_len(len));
    cumo_cuda_runtime_check_status(cumo_cuda_runtime_memcpy_to_host(RSTRING_PTR(str), ptr, len));
    // Elements narrower than a byte leave the rest of the last one holding
    // whatever lies beside them: the base's bits for a view read in place, the
    // pool's for the copy above. The string is this method's own, so the bits
    // that belong to nobody are cleared here rather than handed out.
    if (len > 0) {
        const cumo_narray_type_info_t *info = cumo_na_type_info(self);

        if (info->element_bits > 0) {
            cumo_narray_t *nb;
            size_t rem;

            // Counted off the array the bytes came from, which the dup above
            // may have replaced, so that the length and the count agree.
            CumoGetNArray(self,nb);
            rem = (nb->size * info->element_bits) % 8;
            if (rem != 0) {
                RSTRING_PTR(str)[len-1] &= (char)((1u << rem) - 1);
            }
        }
    }
    RB_GC_GUARD(self);
    return str;
}

/*
  Returns what Marshal.dump stores for self: a version, the shape, the flags and the elements. A view stores only its own elements.
  @overload marshal_dump()
    @return [Array] Array containing marshal data.
 */
static VALUE
cumo_na_marshal_dump(VALUE self)
{
    VALUE a;

    a = rb_ary_new();
    rb_ary_push(a, INT2FIX(1));     // version
    rb_ary_push(a, cumo_na_shape(self));
    rb_ary_push(a, INT2FIX(CUMO_NA_FLAG0(self)));
    // A subclass holds Ruby objects just as its base does, so it is asked what
    // it is a kind of rather than what it is. The other branch would hand out
    // the buffer as bytes, and those bytes are addresses.
    if (RTEST(rb_obj_is_kind_of(self, cumo_cRObject))) {
        cumo_narray_t *na;
        VALUE *ptr;
        // The words below are handed back as Ruby objects, so what the dup
        // answers decides what they are. A singleton method defined on the
        // object itself reaches here, and the shared check is what says it
        // holds the same elements as one run.
        self = cumo_na_as_contiguous_array(self);
        ptr = (VALUE*)cumo_na_get_offset_pointer_for_read(self);
        // Counted after the pointer, since taking one runs allocate.
        CumoGetNArray(self,na);
        // The elements are in host memory, which a device copy refuses to read
        // where the device cannot access pageable memory.
        rb_ary_push(a, rb_ary_new4(cumo_len(CUMO_NA_SIZE(na)), ptr));
    } else {
        CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("cumo_na_marshal_dump", "any");
        cumo_cuda_runtime_device_synchronize();
        rb_ary_push(a, cumo_na_to_binary(self));
    }
    RB_GC_GUARD(self);
    return a;
}

static VALUE cumo_na_inplace( VALUE self );
/*
  Restores self from what marshal_dump returned. Marshal.load calls it on a newly allocated array. A view raises ArgumentError.
  @overload marshal_load(data)
    @param [Array] data  Array containing marshal data.
    @return [Cumo::NArray] self.
 */
static VALUE
cumo_na_marshal_load(VALUE self, VALUE a)
{
    VALUE v;
    cumo_narray_t *na;

    if (OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }
    if (TYPE(a) != T_ARRAY) {
        rb_raise(rb_eArgError,"marshal argument should be array");
    }
    if (RARRAY_LEN(a) != 4) {
        rb_raise(rb_eArgError,"marshal array size should be 4");
    }
    if (RARRAY_AREF(a,0) != INT2FIX(1)) {
        rb_raise(rb_eArgError,"NArray marshal version %d is not supported "
                 "(only version 1)", NUM2INT(RARRAY_AREF(a,0)));
    }
    if (TYPE(RARRAY_AREF(a,1)) != T_ARRAY) {
        rb_raise(rb_eArgError,"marshal shape should be array");
    }
    CumoGetNArray(self,na);
    // Only an array that holds its own data has a buffer to load into, and the
    // release below reads a flag that is only where it thinks it is on that
    // kind. A view is the one other kind that exists today; a file map would
    // hand back its mapping's protection bits in place of that flag.
    if (CUMO_NA_TYPE(na) != CUMO_NARRAY_DATA_T) {
        rb_raise(rb_eArgError,"cannot load marshal data into a view");
    }

    // Taking a shape means letting go of the buffer sized for the one being
    // replaced, in an order that survives the shape's own to_int reaching back
    // here. initialize is where that is decided, for every way in.
    cumo_na_initialize(self, RARRAY_AREF(a,1));
    CUMO_NA_FL0_SET(self,NUM2INT(rb_ary_entry(a,2)));
    v = rb_ary_entry(a,3);
    // Whatever marshal_dump wrote for this class is what is read back, so the
    // two agree on which branch a subclass takes.
    if (RTEST(rb_obj_is_kind_of(self, cumo_cRObject))) {
        char *ptr;
        if (TYPE(v) != T_ARRAY) {
            rb_raise(rb_eArgError,"RObject content should be array");
        }
        if ((size_t)RARRAY_LEN(v) != CUMO_NA_SIZE(na)) {
            rb_raise(rb_eArgError,"RObject content size mismatch");
        }
        ptr = cumo_na_get_pointer_for_write(self);
        // Again after the pointer: taking one runs allocate, and a singleton
        // method there can reshape the array or empty the content. The check
        // above stays so a payload that never fits is refused before a buffer
        // is taken for it.
        if ((size_t)RARRAY_LEN(v) != CUMO_NA_SIZE(na)) {
            rb_raise(rb_eArgError,"RObject content size mismatch");
        }
        memcpy(ptr, RARRAY_PTR(v), CUMO_NA_SIZE(na)*sizeof(VALUE));
    } else {
        Check_Type(v, T_STRING);
        cumo_na_store_binary(1,&v,self);
        if (CUMO_TEST_BYTE_SWAPPED(self)) {
            rb_funcall(cumo_na_inplace(self),cumo_id_to_host,0);
            CUMO_REVERSE_ENDIAN(self); // correct behavior??
        }
    }
    RB_GC_GUARD(a);
    return self;
}


/*
  Returns self converted to the class given, as its cast does. When self already has that built-in class, self is returned as it is.
  @overload cast_to(datatype)
    @param [Class] datatype NArray datatype.
    @return [Cumo::NArray]
 */
static VALUE
cumo_na_cast_to(VALUE obj, VALUE type)
{
    return rb_funcall(type, cumo_id_cast, 1, obj);
}



// reduce is dimension indicies to reduce in reduction kernel (in bits), e.g., for an array of shape:
// [2,3,4], 111b for sum(), 010b for sum(axis: 1), 110b for sum(axis: [1,2])
bool
cumo_na_test_reduce(VALUE reduce, int dim)
{
    size_t m;

    if (!RTEST(reduce))
        return 0;
    if (FIXNUM_P(reduce)) {
        m = FIX2LONG(reduce);
        if (m==0) return 1;
        return (m & (1u<<dim)) ? 1 : 0;
    } else {
        return (rb_funcall(reduce,cumo_id_bracket,1,INT2FIX(dim))==INT2FIX(1)) ?
            1 : 0 ;
    }
}


// empty_ok says the caller can answer an array with no elements, either from
// an identity or because its answer keeps the receiver's shape, so the check
// that would refuse it is left out. The axes are still read afterwards, which
// is what tells an empty receiver about an axis that does not exist.
static VALUE
cumo_na_get_reduce_flag_from_narray(int naryc, VALUE *naryv, int *max_arg, int empty_ok)
{
    int ndim, ndim0;
    int rowmaj;
    int i;
    size_t j;
    cumo_narray_t *na;
    VALUE reduce;

    if (naryc<1) {
        rb_raise(rb_eRuntimeError,"must be positive: naryc=%d", naryc);
    }
    CumoGetNArray(naryv[0],na);
    if (na->size==0 && !empty_ok) {
        rb_raise(cumo_na_eShapeError,"cannot reduce empty NArray");
    }
    reduce = na->reduce;
    ndim = ndim0 = na->ndim;
    if (max_arg) *max_arg = 0;
    rowmaj = CUMO_TEST_COLUMN_MAJOR(naryv[0]);
    for (i=0; i<naryc; i++) {
        CumoGetNArray(naryv[i],na);
        if (na->size==0 && !empty_ok) {
            rb_raise(cumo_na_eShapeError,"cannot reduce empty NArray");
        }
        if (CUMO_TEST_COLUMN_MAJOR(naryv[i]) != rowmaj) {
            rb_raise(cumo_na_eDimensionError,"dimension order is different");
        }
        if (na->ndim > ndim) { // maximum dimension
            ndim = na->ndim;
            if (max_arg) *max_arg = i;
        }
    }
    if (ndim != ndim0) {
        j = NUM2SIZET(reduce) << (ndim-ndim0);
        reduce = SIZET2NUM(j);
    }
    return reduce;
}


static VALUE
cumo_na_get_reduce_flag_from_axes(VALUE cumo_na_obj, VALUE axes)
{
    int i, r;
    int ndim, rowmaj;
    long narg;
    size_t j;
    size_t len;
    ssize_t beg, step;
    VALUE v;
    size_t m;
    VALUE reduce;
    cumo_narray_t *na;

    CumoGetNArray(cumo_na_obj,na);
    ndim = na->ndim;
    rowmaj = CUMO_TEST_COLUMN_MAJOR(cumo_na_obj);

    m = 0;
    reduce = Qnil;
    narg = RARRAY_LEN(axes);
    for (i=0; i<narg; i++) {
        v = rb_ary_entry(axes,i);
        //printf("argv[%d]=",i);rb_p(v);
        if (RB_INTEGER_TYPE_P(v)) {
            beg = NUM2INT(v);
            if (beg<0) beg+=ndim;
            if (beg>=ndim || beg<0) {
                rb_raise(cumo_na_eDimensionError,"dimension is out of range");
            }
            len = 1;
            step = 0;
            //printf("beg=%d step=%d len=%d\n",beg,step,len);
        } else if (rb_obj_is_kind_of(v,rb_cRange) ||
                   rb_obj_is_kind_of(v,rb_cArithSeq)
                   ) {
            cumo_na_step_array_index( v, ndim, &len, &beg, &step );
        } else {
            rb_raise(cumo_na_eDimensionError, "invalid dimension argument %s",
                     rb_obj_classname(v));
        }
        for (j=0; j<len; j++) {
            r = beg + step*j;
            if (rowmaj) {
                r = ndim-1-r;
            }
            if (reduce==Qnil) {
              if ( r < (ssize_t)sizeof(size_t) ) {
                    m |= ((size_t)1) << r;
                    continue;
                } else {
                    reduce = SIZET2NUM(m);
                }
            }
            v = rb_funcall( INT2FIX(1), cumo_id_shift_left, 1, INT2FIX(r) );
            reduce = rb_funcall( reduce, '|', 1, v );
        }
    }
    if (NIL_P(reduce)) reduce = SIZET2NUM(m);
    return reduce;
}


// The shape a reduction leaves, written into shape when one is given. ndloop
// cannot be asked for it where the array has no elements: it zeroes every
// dimension of an empty loop, so the length of the axes that survive is lost.
static int
cumo_na_reduced_shape(VALUE self, VALUE reduce, int keepdims, size_t *shape)
{
    cumo_narray_t *na;
    int i, ndim = 0;
    size_t n;

    CumoGetNArray(self,na);
    for (i=0; i<na->ndim; i++) {
        if (cumo_na_test_reduce(reduce,i)) {
            if (!keepdims) continue;
            n = 1;
        } else {
            n = na->shape[i];
        }
        if (shape) shape[ndim] = n;
        ndim++;
    }
    return ndim;
}


// How many dimensions the reduction leaves. A caller that answers a plain value
// where nothing is left asks this before building an array it would only read
// one number back out of.
int
cumo_na_reduce_ndim(VALUE self, VALUE reduce, int keepdims)
{
    return cumo_na_reduced_shape(self, reduce, keepdims, NULL);
}


// The array a reduction over an array with no elements answers. The values are
// the caller's to write, since only it knows what it reduces to.
VALUE
cumo_na_reduce_empty(VALUE self, VALUE reduce, VALUE klass, int keepdims)
{
    size_t shape[CUMO_NA_MAX_DIMENSION];
    int ndim = cumo_na_reduced_shape(self, reduce, keepdims, shape);

    return cumo_na_new(klass, ndim, shape);
}


VALUE
cumo_na_reduce_options(VALUE axes, VALUE *opts, int naryc, VALUE *naryv,
                    cumo_ndfunc_t *ndf, int empty_ok)
{
    int  max_arg;
    VALUE reduce;

    // option: axis
    if (opts[0] != Qundef && RTEST(opts[0])) {
        if (!NIL_P(axes)) {
            rb_raise(rb_eArgError,
              "cannot specify axis-arguments and axis-keyword simultaneously");
        }
        if (TYPE(opts[0]) == T_ARRAY) {
            axes = opts[0];
        } else {
            axes = rb_ary_new3(1,opts[0]);
        }
    }
    if (ndf) {
        // option: keepdims
        if (opts[2] != Qundef) {
            if (RTEST(opts[2]))
                ndf->flag |= CUMO_NDF_KEEP_DIM;
        }
    }

    reduce = cumo_na_get_reduce_flag_from_narray(naryc, naryv, &max_arg, empty_ok);

    if (NIL_P(axes)) return reduce;

    // Asked of the reduction the list turned into, rather than of the list: a
    // list that names an axis sets that axis's bit, so a reduction of none of
    // them came from a list that named none.
    reduce = cumo_na_get_reduce_flag_from_axes(naryv[max_arg], axes);
    if (ndf && reduce != INT2FIX(0)) {
        ndf->flag |= CUMO_NDF_AXES_NAMED;
    }
    return reduce;
}


// nkw is how many of axis:, nan: and keepdims:, in that order, the caller
// takes. Any keyword past them raises as an unknown keyword.
VALUE
cumo_na_parse_reduce_dimension(int argc, VALUE *argv, int naryc, VALUE *naryv,
                      cumo_ndfunc_t *ndf, cumo_na_iter_func_t iter_nan, int empty_ok,
                      int nkw)
{
    long narg;
    VALUE axes;
    VALUE kw_hash = Qnil;
    ID kw_table[3] = {cumo_id_axis,cumo_id_nan,cumo_id_keepdims};
    VALUE opts[3] = {Qundef,Qundef,Qundef};

    narg = rb_scan_args(argc, argv, "*:", &axes, &kw_hash);
    rb_get_kwargs(kw_hash, kw_table, 0, nkw, opts);

    if (ndf) {
        // option: nan
        if (iter_nan && opts[1] != Qundef) {
            if (RTEST(opts[1]))
                ndf->func = iter_nan; // replace to nan-aware iterator function
        }
    }

    return cumo_na_reduce_options((narg)?axes:Qnil, opts, naryc, naryv, ndf, empty_ok);
}

VALUE
cumo_na_reduce_dimension(int argc, VALUE *argv, int naryc, VALUE *naryv,
                      cumo_ndfunc_t *ndf, cumo_na_iter_func_t iter_nan)
{
    return cumo_na_parse_reduce_dimension(argc, argv, naryc, naryv, ndf, iter_nan,
                 ndf && CUMO_NDF_TEST(ndf, CUMO_NDF_EMPTY_IDENTITY), 3);
}

// The axes a view marks with :sum, :reduce or :+ live on the narray, and
// cumo_na_reduce_options reads them from the first argument only. A method that
// hands the receiver's place to another array has to carry them over, or the
// reduction it asks for is not the one the caller marked.
VALUE
cumo_na_get_reduce(VALUE v)
{
    cumo_narray_t *na;
    CumoGetNArray(v, na);
    return na->reduce;
}

void
cumo_na_set_reduce(VALUE v, VALUE reduce)
{
    cumo_narray_t *na;
    CumoGetNArray(v, na);
    na->reduce = reduce;
}

/*
  Returns true if self is flagged as column-major. Cumo's operations never set that flag, and a transpose does not change it. Only Marshal.load restores it from the data.
*/
static VALUE cumo_na_column_major_p( VALUE self )
{
    if (CUMO_TEST_COLUMN_MAJOR(self))
	return Qtrue;
    else
	return Qfalse;
}

/*
  Returns true unless self is flagged as column-major. Cumo's operations never set that flag, and a transpose does not change it. Only Marshal.load restores it from the data.
*/
static VALUE cumo_na_row_major_p( VALUE self )
{
    if (CUMO_TEST_ROW_MAJOR(self))
	return Qtrue;
    else
	return Qfalse;
}


/*
  Returns true if self is flagged as holding its elements in the byte order opposite to the host's. Each swap_byte flips the flag.
*/
static VALUE cumo_na_byte_swapped_p( VALUE self )
{
    if (CUMO_TEST_BYTE_SWAPPED(self))
      return Qtrue;
    return Qfalse;
}

/*
  Returns true if self is flagged as holding its elements in the host's byte order, the opposite of byte_swapped?.
*/
static VALUE cumo_na_host_order_p( VALUE self )
{
    if (CUMO_TEST_BYTE_SWAPPED(self))
      return Qfalse;
    return Qtrue;
}


/*
  Returns view of narray with inplace flagged.
  @return [Cumo::NArray] view of narray with inplace flag.
*/
static VALUE cumo_na_inplace( VALUE self )
{
    VALUE view = self;
    view = cumo_na_make_view(self);
    CUMO_SET_INPLACE(view);
    return view;
}

/*
  Flags self so that an operation whose result has the shape and class of self writes it into self, and returns self. Other operations return a new array as usual. The flag stays until out_of_place! clears it.
  @return [Cumo::NArray] self
*/
static VALUE cumo_na_inplace_bang( VALUE self )
{
    CUMO_SET_INPLACE(self);
    return self;
}

/*
  Returns true if self is flagged to receive the results of operations on it.
*/
static VALUE cumo_na_inplace_p( VALUE self )
{
    if (CUMO_TEST_INPLACE(self))
        return Qtrue;
    else
        return Qfalse;
}

/*
  Clears the in-place flag of self and returns self.
  @return [Cumo::NArray] self
*/
static VALUE cumo_na_out_of_place_bang( VALUE self )
{
    CUMO_UNCUMO_SET_INPLACE(self);
    return self;
}

int cumo_na_debug_flag=0;

/*
  Turns on or off the debugging output that Cumo prints for indexing, the
  loops over arrays and gemm.

  @overload debug=(flag)
    @param [Boolean] flag
*/
static VALUE cumo_na_debug_set(VALUE mod, VALUE flag)
{
    cumo_na_debug_flag = RTEST(flag);
    return Qnil;
}

static double cumo_na_profile_value=0;

/*
  A number kept for API compatibility with Numo. Cumo does not use it.

  @return [Float]
*/
static VALUE cumo_na_profile(VALUE mod)
{
    return rb_float_new(cumo_na_profile_value);
}

/*
  Sets the Float that NArray.profile returns. Cumo keeps the value and does not use it.

  @overload profile=(val)
    @param [Numeric] val
*/
static VALUE cumo_na_profile_set(VALUE mod, VALUE val)
{
    cumo_na_profile_value = NUM2DBL(val);
    return val;
}


/*
  Returns the number of rows used for NArray#inspect
  @overload inspect_rows
    @return [Integer or nil]  the number of rows.
*/
static VALUE cumo_na_inspect_rows(VALUE mod)
{
    if (cumo_na_inspect_rows_ > 0) {
        return INT2NUM(cumo_na_inspect_rows_);
    } else {
        return Qnil;
    }
}

/*
  Set the number of rows used for NArray#inspect
  @overload inspect_rows=(rows)
    @param [Integer or nil] rows  the number of rows
    @return [nil]
*/
static VALUE cumo_na_inspect_rows_set(VALUE mod, VALUE num)
{
    if (RTEST(num)) {
        cumo_na_inspect_rows_ = NUM2INT(num);
    } else {
        cumo_na_inspect_rows_ = 0;
    }
    return Qnil;
}

/*
  Returns the number of cols used for NArray#inspect
  @overload inspect_cols
    @return [Integer or nil]  the number of cols.
*/
static VALUE cumo_na_inspect_cols(VALUE mod)
{
    if (cumo_na_inspect_cols_ > 0) {
        return INT2NUM(cumo_na_inspect_cols_);
    } else {
        return Qnil;
    }
}

/*
  Set the number of cols used for NArray#inspect
  @overload inspect_cols=(cols)
    @param [Integer or nil] cols  the number of cols
    @return [nil]
*/
static VALUE cumo_na_inspect_cols_set(VALUE mod, VALUE num)
{
    if (RTEST(num)) {
        cumo_na_inspect_cols_ = NUM2INT(num);
    } else {
        cumo_na_inspect_cols_ = 0;
    }
    return Qnil;
}


/*
  Equality of self and other in view of numerical array.
  i.e., both arrays have same shape and corresponding elements are equal.
  @overload == other
    @param [Object] other
    @return [Boolean] true if self and other is equal.
    @raise [Cumo::NArray::CastError, TypeError] if other cannot be cast to the
      class of self.
*/
static VALUE
cumo_na_equal(VALUE self, volatile VALUE other)
{
    volatile VALUE vbool;
    cumo_narray_t *na1, *na2;
    int i;

    CumoGetNArray(self,na1);

    if (!rb_obj_is_kind_of(other,cNArray)) {
        other = rb_funcall(rb_obj_class(self), cumo_id_cast, 1, other);
    }

    CumoGetNArray(other,na2);
    if (na1->ndim != na2->ndim) {
        return Qfalse;
    }
    for (i=0; i<na1->ndim; i++) {
        if (na1->shape[i] != na2->shape[i]) {
            return Qfalse;
        }
    }
    if (na1->size == 0) {
      return Qtrue;
    }
    // eq would write its answer into a Bit marked inplace.
    if (rb_obj_is_kind_of(self, cumo_cBit)) {
        self = cumo_na_without_inplace(self);
    }
    if (rb_obj_is_kind_of(other, cumo_cBit)) {
        other = cumo_na_without_inplace(other);
    }
    vbool = rb_funcall(self, cumo_id_eq, 1, other);
    return (rb_funcall(vbool, cumo_id_count_false_cpu, 0)==INT2FIX(0)) ? Qtrue : Qfalse;
}

/*
  Free data memory explicitly without waiting GC.

  An operation walking this array holds its buffer, so this frees nothing and
  answers false while one is running. An operation left suspended inside a
  Fiber never ends, so an array it was walking answers false for the rest of
  its life. The GC still collects it.

  @return [Boolean] true if free
*/
VALUE
cumo_na_free_data(VALUE self)
{
    cumo_narray_t *na;
    CumoGetNArray(self, na);

    if (na->type == CUMO_NARRAY_DATA_T) {
        void *ptr = CUMO_NA_DATA_PTR(na);
        if (ptr != NULL) {
            size_t byte_size = cumo_na_data_byte_size(self);

            // Reading what is freed here raises, and writing it back is what a
            // frozen array refuses, so freeing one would leave it unusable.
            if (OBJ_FROZEN(self)) {
                rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
            }
            // A loop holding a pointer into this buffer is still walking it.
            // Answered rather than raised: the array is told to let the memory
            // go, and what a loop of its own, or one abandoned inside a Fiber,
            // leaves behind is a hold nobody can take off.
            if (cumo_na_locked_p(self)) {
                return Qfalse;
            }
            // Let go of the pointer first: releasing it can raise, and the
            // array would keep a buffer the pool has taken back.
            CUMO_NA_DATA_PTR(na) = NULL;
            cumo_na_free_data_ptr(self, ptr, byte_size);
            return Qtrue;
        }
    }

    return Qfalse;
}

/* initialization of NArray Class */
void
Init_cumo_narray()
{
    mCumo = rb_define_module("Cumo");

    /*
      Document-class: Cumo::NArray

      Cumo::NArray is the abstract super class for
      Numerical N-dimensional Array in the Ruby/Cumo module.
      Use Typed Subclasses of NArray (Cumo::DFloat, Int32, etc)
      to create data array instances.
    */
    cNArray = rb_define_class_under(mCumo, "NArray", rb_cObject);

    rb_cArithSeq = rb_path2class("Enumerator::ArithmeticSequence");

    /*
      Document-class: Cumo::NArray::CastError

      Raised when a typed class cannot cast or store an object, as
      Cumo::DFloat.cast("abc") does. Cumo::NArray.cast raises TypeError instead.
    */
    cumo_na_eCastError = rb_define_class_under(cNArray, "CastError", rb_eStandardError);
    /*
      Document-class: Cumo::NArray::ShapeError

      Raised when the shape or the layout of an array does not fit an operation.
    */
    cumo_na_eShapeError = rb_define_class_under(cNArray, "ShapeError", rb_eStandardError);
    /*
      Document-class: Cumo::NArray::OperationError

      Raised when an operation cannot be done with its arguments, such as clip with min greater than max.
    */
    cumo_na_eOperationError = rb_define_class_under(cNArray, "OperationError", rb_eStandardError);
    /*
      Document-class: Cumo::NArray::DimensionError

      Raised when an axis or a number of dimensions is out of range, of a
      wrong type, or does not match another array's.
    */
    cumo_na_eDimensionError = rb_define_class_under(cNArray, "DimensionError", rb_eStandardError);
    /*
      Document-class: Cumo::NArray::ValueError

      Raised when a value cannot be used, such as a negative integer power of an integer.
    */
    cumo_na_eValueError = rb_define_class_under(cNArray, "ValueError", rb_eStandardError);

    rb_define_singleton_method(cNArray, "debug=", cumo_na_debug_set, 1);
    rb_define_singleton_method(cNArray, "profile", cumo_na_profile, 0);
    rb_define_singleton_method(cNArray, "profile=", cumo_na_profile_set, 1);

    rb_define_singleton_method(cNArray, "inspect_rows", cumo_na_inspect_rows, 0);
    rb_define_singleton_method(cNArray, "inspect_rows=", cumo_na_inspect_rows_set, 1);
    rb_define_singleton_method(cNArray, "inspect_cols", cumo_na_inspect_cols, 0);
    rb_define_singleton_method(cNArray, "inspect_cols=", cumo_na_inspect_cols_set, 1);

    /* Ruby allocation framework  */
    rb_undef_alloc_func(cNArray);
    rb_define_method(cNArray, "initialize", cumo_na_initialize, -2);
    rb_define_method(cNArray, "initialize_copy", cumo_na_initialize_copy, 1);

    rb_define_method(cNArray, "free", cumo_na_free_data, 0);

    rb_define_singleton_method(cNArray, "zeros", cumo_na_s_zeros, -1);
    rb_define_singleton_method(cNArray, "ones", cumo_na_s_ones, -1);
    rb_define_singleton_method(cNArray, "linspace", cumo_na_s_linspace, -1);
    rb_define_singleton_method(cNArray, "logspace", cumo_na_s_logspace, -1);
    rb_define_singleton_method(cNArray, "eye", cumo_na_s_eye, -1);

    rb_define_method(cNArray, "size", cumo_na_size, 0);
    rb_define_alias (cNArray, "length","size");
    rb_define_alias (cNArray, "total","size");
    rb_define_method(cNArray, "shape", cumo_na_shape, 0);
    rb_define_method(cNArray, "ndim", cumo_na_ndim,0);
    rb_define_alias (cNArray, "rank","ndim");
    rb_define_method(cNArray, "empty?", cumo_na_empty_p, 0);

    rb_define_method(cNArray, "debug_info", cumo_na_debug_info, 0);

    rb_define_method(cNArray, "contiguous?", cumo_na_check_contiguous, 0);
    rb_define_method(cNArray, "fortran_contiguous?", cumo_na_check_fortran_contiguous, 0);

    rb_define_method(cNArray, "view", cumo_na_make_view, 0);
    rb_define_method(cNArray, "expand_dims", cumo_na_expand_dims, 1);
    rb_define_private_method(cNArray, "repeated_view", cumo_na_repeated_view, 2);
    rb_define_method(cNArray, "reverse", cumo_na_reverse, -1);

    rb_define_singleton_method(cNArray, "upcast", cumo_na_upcast, 1);
    rb_define_singleton_method(cNArray, "byte_size", cumo_na_s_byte_size, 0);

    rb_define_singleton_method(cNArray, "from_binary", cumo_na_s_from_binary, -1);
    rb_define_alias (rb_singleton_class(cNArray), "from_string", "from_binary");
    rb_define_method(cNArray, "store_binary",  cumo_na_store_binary, -1);
    rb_define_method(cNArray, "to_binary",  cumo_na_to_binary, 0);
    rb_define_alias (cNArray, "to_string", "to_binary");
    rb_define_method(cNArray, "marshal_dump",  cumo_na_marshal_dump, 0);
    rb_define_method(cNArray, "marshal_load",  cumo_na_marshal_load, 1);

    rb_define_method(cNArray, "byte_size",  cumo_na_byte_size, 0);

    rb_define_method(cNArray, "cast_to", cumo_na_cast_to, 1);

    rb_define_method(cNArray, "coerce", cumo_na_coerce, 1);

    rb_define_method(cNArray, "column_major?", cumo_na_column_major_p, 0);
    rb_define_method(cNArray, "row_major?", cumo_na_row_major_p, 0);
    rb_define_method(cNArray, "byte_swapped?", cumo_na_byte_swapped_p, 0);
    rb_define_method(cNArray, "host_order?", cumo_na_host_order_p, 0);

    rb_define_method(cNArray, "inplace", cumo_na_inplace, 0);
    rb_define_method(cNArray, "inplace?", cumo_na_inplace_p, 0);
    rb_define_method(cNArray, "inplace!", cumo_na_inplace_bang, 0);
    rb_define_method(cNArray, "out_of_place!", cumo_na_out_of_place_bang, 0);
    rb_define_alias (cNArray, "not_inplace!", "out_of_place!");

    rb_define_method(cNArray, "==", cumo_na_equal, 1);

    cumo_id_allocate = rb_intern("allocate");
    cumo_id_contiguous_stride = rb_intern("CONTIGUOUS_STRIDE");
    //cumo_id_element_bit_size = rb_intern("ELEMENT_BIT_SIZE");
    cumo_id_element_byte_size = rb_intern("ELEMENT_BYTE_SIZE");

    cumo_id_fill            = rb_intern("fill");
    cumo_id_aref_cpu        = rb_intern("aref_cpu");
    cumo_id_linspace_points = rb_intern("linspace_points");
    cumo_id_logspace_points = rb_intern("logspace_points");
    cumo_id_eye             = rb_intern("eye");
    cumo_id_UPCAST          = rb_intern("UPCAST");
    cumo_id_cast            = rb_intern("cast");
    cumo_id_pending_scalar  = rb_intern("_pending_scalar");
    cumo_id_dup             = rb_intern("dup");
    cumo_id_to_host         = rb_intern("to_host");
    cumo_id_bracket         = rb_intern("[]");
    cumo_id_shift_left      = rb_intern("<<");
    cumo_id_eq              = rb_intern("eq");
    cumo_id_count_false     = rb_intern("count_false");
    cumo_id_count_false_cpu = rb_intern("count_false_cpu");
    cumo_id_axis            = rb_intern("axis");
    cumo_id_nan             = rb_intern("nan");
    cumo_id_keepdims        = rb_intern("keepdims");

    cumo_sym_reduce   = ID2SYM(rb_intern("reduce"));
    cumo_sym_option   = ID2SYM(rb_intern("option"));
    cumo_sym_loop_opt = ID2SYM(rb_intern("loop_opt"));
    cumo_sym_init     = ID2SYM(rb_intern("init"));
}
