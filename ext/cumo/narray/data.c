#include <ruby.h>
#include "cumo.h"
#include "cumo/cuda/memory_pool.h"
#include "cumo/cuda/runtime.h"
#include "cumo/narray.h"
#include "cumo/template.h"
#include "cumo/indexer.h"

static ID cumo_id_mulsum;
static ID cumo_id_store;
static ID cumo_id_swap_byte;

// ---------------------------------------------------------------------

#define LOOP_UNARY_PTR(lp,proc)                    \
{                                                  \
    size_t  i;                                     \
    ssize_t s1, s2;                                \
    char   *p1, *p2;                               \
    size_t *idx1, *idx2;                           \
    CUMO_INIT_COUNTER(lp, i);                           \
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);             \
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);             \
    idx1 = cumo_na_ndloop_host_index(lp, 0);       \
    idx2 = cumo_na_ndloop_host_index(lp, 1);       \
    if (idx1) {                                    \
        if (idx2) {                                \
            for (; i--;) {                         \
                proc((p1+*idx1), (p2+*idx2));      \
                idx1++;                            \
                idx2++;                            \
            }                                      \
        } else {                                   \
            for (; i--;) {                         \
                proc((p1+*idx1), p2);              \
                idx1++;                            \
                p2 += s2;                          \
            }                                      \
        }                                          \
    } else {                                       \
        if (idx2) {                                \
            for (; i--;) {                         \
                proc(p1, (p1+*idx2));              \
                p1 += s1;                          \
                idx2++;                            \
            }                                      \
        } else {                                   \
            for (; i--;) {                         \
                proc(p1, p2);                      \
                p1 += s1;                          \
                p2 += s2;                          \
            }                                      \
        }                                          \
    }                                              \
}

void cumo_iter_copy_bytes_kernel_launch(char *p1, char *p2, ssize_t s1, ssize_t s2, size_t *idx1, size_t *idx2, size_t n, int elmsz);
void cumo_iter_copy_bytes_indexer_kernel_launch(cumo_na_iarray_t* a1, cumo_na_iarray_t* a2, cumo_na_indexer_t* indexer, ssize_t elmsz);
void cumo_iter_copy_bytes_stridx_kernel_launch(cumo_na_iarray_stridx_t* a1, cumo_na_iarray_stridx_t* a2, cumo_na_indexer_t* indexer, ssize_t elmsz);
void cumo_iter_swap_byte_indexer_kernel_launch(cumo_na_iarray_t* a1, cumo_na_iarray_t* a2, cumo_na_indexer_t* indexer, ssize_t elmsz);
#define m_memcpy(src,dst) memcpy(dst,src,e)

static void
iter_copy_bytes(cumo_na_loop_t *const lp)
{
    size_t  n;
    ssize_t s1, s2;
    char   *p1, *p2;
    size_t *idx1, *idx2;
    size_t  e;
    CUMO_INIT_COUNTER(lp, n);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    if (cumo_cuda_runtime_is_device_memory(p2)) {
        cumo_iter_copy_bytes_kernel_launch(p1, p2, s1, s2, idx1, idx2, n, lp->args[0].elmsz);
        return;
    }
    // Cumo::RObject data is host memory. A kernel would write it asynchronously
    // with nothing ordering that against the host reading it back.
    e = lp->args[0].elmsz;
    LOOP_UNARY_PTR(lp,m_memcpy);
}

static void
iter_copy_bytes_indexer(cumo_na_loop_t *const lp)
{
    cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

    if (cumo_na_loop_has_index(lp)) {
        cumo_na_iarray_stridx_t b1 = cumo_na_make_iarray_stridx(&lp->args[0]);
        cumo_na_iarray_stridx_t b2 = cumo_na_make_iarray_stridx(&lp->args[1]);

        cumo_iter_copy_bytes_stridx_kernel_launch(&b1, &b2, &indexer, (ssize_t)lp->args[0].elmsz);
    } else {
        cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
        cumo_na_iarray_t a2 = cumo_na_make_iarray(&lp->args[1]);

        cumo_iter_copy_bytes_indexer_kernel_launch(&a1, &a2, &indexer, (ssize_t)lp->args[0].elmsz);
    }
}

/*
  Returns a copy of self that shares no memory with it, as dup does.

  @return [Cumo::NArray]
  @deprecated Use dup.
*/
VALUE
cumo_na_copy(VALUE self)
{
    VALUE v;
    cumo_ndfunc_arg_in_t ain[1] = {{Qnil,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{INT2FIX(0),0}};
    cumo_ndfunc_t ndf = { iter_copy_bytes, CUMO_FULL_LOOP_NIP, 1, 1, ain, aout };

    // The loops below move whole bytes, which is one element of every class but
    // Cumo::Bit, whose element is one bit. Its own copy is the one that can
    // address that.
    if (rb_obj_is_kind_of(self, cumo_cBit)) {
        return cumo_bit_copy(self);
    }

    // Cumo::RObject data is host memory, which the kernel below must not touch.
    // Everything else goes through the indexer so that ndloop hands the whole
    // view over at once: walking the outer dimensions itself costs a
    // launch per step.
    if (!rb_obj_is_kind_of(self, cumo_cRObject)) {
        ndf.func = iter_copy_bytes_indexer;
        ndf.flag = CUMO_FULL_LOOP_NIP|CUMO_NDF_INDEXER_LOOP;
    }

    v = cumo_na_ndloop(&ndf, 1, self);
    return v;
}

VALUE
cumo_na_store(VALUE self, VALUE src)
{
    return rb_funcall(self,cumo_id_store,1,src);
}

// ---------------------------------------------------------------------

static void
iter_swap_byte_indexer(cumo_na_loop_t *const lp)
{
    cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
    cumo_na_iarray_t a2 = cumo_na_make_iarray(&lp->args[1]);
    cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

    cumo_iter_swap_byte_indexer_kernel_launch(&a1, &a2, &indexer, (ssize_t)lp->args[0].elmsz);
}

/*
  Returns a copy with the bytes of each element reversed, or self with its
  own bytes reversed when self is inplace. The byte order flag of the result
  is flipped, so swapping twice returns to the host's order. Elements are
  still read in the host's order, so ones wider than a byte read as other
  numbers until they are swapped back. It makes binary data in the other
  byte order for to_binary. Cumo::RObject does not have it.

  @return [Cumo::NArray]
*/
static VALUE
cumo_na_swap_byte(VALUE self)
{
    VALUE v;
    cumo_ndfunc_arg_in_t ain[1] = {{Qnil,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{INT2FIX(0),0}};
    cumo_ndfunc_t ndf = { iter_swap_byte_indexer,
                          CUMO_STRIDE_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ACCEPT_BYTESWAP,
                          1, 1, ain, aout };

    if (rb_obj_is_kind_of(self, cumo_cRObject)) {
        rb_raise(rb_eTypeError, "cannot swap bytes of %s", rb_obj_classname(self));
    }
    // Cumo::Bit's element is one bit, so swapping the bytes of an element
    // changes nothing, and a loop stepping by the element stride would walk
    // one byte per bit, eight times past the end of the packed buffer. Only
    // the endian flag below needs to move.
    if (rb_obj_is_kind_of(self, cumo_cBit)) {
        v = CUMO_TEST_INPLACE(self) ? self : cumo_bit_copy(self);
    } else {
        v = cumo_na_ndloop(&ndf, 1, self);
    }
    if (self!=v) {
        cumo_na_copy_flags(self, v);
    }
    CUMO_REVERSE_ENDIAN(v);
    return v;
}


/*
  Returns self if its bytes are in network order (big-endian), and swap_byte of self
  otherwise.

  @return [Cumo::NArray]
*/
static VALUE
cumo_na_to_network(VALUE self)
{
    if (CUMO_TEST_BIG_ENDIAN(self)) {
        return self;
    }
    return rb_funcall(self, cumo_id_swap_byte, 0);
}

/*
  Returns self if its bytes are in VAX order (little-endian), and swap_byte of self
  otherwise.

  @return [Cumo::NArray]
*/
static VALUE
cumo_na_to_vacs(VALUE self)
{
    if (CUMO_TEST_LITTLE_ENDIAN(self)) {
        return self;
    }
    return rb_funcall(self, cumo_id_swap_byte, 0);
}

/*
  Returns self if its bytes are in the host's order, and swap_byte of self
  otherwise.

  @return [Cumo::NArray]
*/
static VALUE
cumo_na_to_host(VALUE self)
{
    if (CUMO_TEST_HOST_ORDER(self)) {
        return self;
    }
    return rb_funcall(self, cumo_id_swap_byte, 0);
}

/*
  Returns self if its bytes are swapped from the host's order, and
  swap_byte of self otherwise.

  @return [Cumo::NArray]
*/
static VALUE
cumo_na_to_swapped(VALUE self)
{
    if (CUMO_TEST_BYTE_SWAPPED(self)) {
        return self;
    }
    return rb_funcall(self, cumo_id_swap_byte, 0);
}


//----------------------------------------------------------------------

static inline int
check_axis(int axis, int ndim)
{
    if (axis < -ndim || axis >= ndim) {
        rb_raise(cumo_na_eDimensionError,"invalid axis (%d for %d-dimension)",
                 axis, ndim);
    }
    if (axis < 0) {
        axis += ndim;
    }
    return axis;
}

/*
  Returns a view of self with axis1 and axis2 exchanged.
  @overload  swapaxes(axis1,axis2)
    @param [Integer] axis1
    @param [Integer] axis2
    @return [Cumo::NArray]  view of NArray.
  @example
    x = Cumo::Int32[[1,2,3]]

    x.swapaxes(0,1)
    # => Cumo::Int32(view)#shape=[3,1]
    # [[1],
    #  [2],
    #  [3]]

    x = Cumo::Int32[[[0,1],[2,3]],[[4,5],[6,7]]]
    # => Cumo::Int32#shape=[2,2,2]
    # [[[0, 1],
    #   [2, 3]],
    #  [[4, 5],
    #   [6, 7]]]

    x.swapaxes(0,2)
    # => Cumo::Int32(view)#shape=[2,2,2]
    # [[[0, 4],
    #   [2, 6]],
    #  [[1, 5],
    #   [3, 7]]]
*/
static VALUE
cumo_na_swapaxes(VALUE self, VALUE a1, VALUE a2)
{
    int  i, j, ndim;
    size_t tmp_shape;
    cumo_stridx_t tmp_stridx;
    cumo_narray_view_t *na;
    volatile VALUE view;

    // cumo_na_make_view borrows, so index_owned is zero and the swap below
    // has no ownership bits to carry with the strides.
    view = cumo_na_make_view(self);
    CumoGetNArrayView(view,na);

    ndim = na->base.ndim;
    i = check_axis(NUM2INT(a1), ndim);
    j = check_axis(NUM2INT(a2), ndim);

    tmp_shape = na->base.shape[i];
    tmp_stridx = na->stridx[i];
    na->base.shape[i] = na->base.shape[j];
    na->stridx[i] = na->stridx[j];
    na->base.shape[j] = tmp_shape;
    na->stridx[j] = tmp_stridx;

    return view;
}

static VALUE
cumo_na_transpose_map(VALUE self, int *map)
{
    int  i, ndim;
    size_t *shape;
    cumo_stridx_t *stridx;
    cumo_narray_view_t *na;
    volatile VALUE view;

    view = cumo_na_make_view(self);
    CumoGetNArrayView(view,na);

    ndim = na->base.ndim;
    shape = ALLOCA_N(size_t,ndim);
    stridx = ALLOCA_N(cumo_stridx_t,ndim);

    for (i=0; i<ndim; i++) {
	shape[i] = na->base.shape[i];
	stridx[i] = na->stridx[i];
    }
    for (i=0; i<ndim; i++) {
	na->base.shape[i] = shape[map[i]];
	na->stridx[i] = stridx[map[i]];
    }
    return view;
}


#define SWAP(a,b,tmp) {tmp=a;a=b;b=tmp;}

/*
  Returns a view with the axes in another order. Without arguments it
  reverses the order of the axes. k arguments reorder the first k axes when
  they are all non-negative, so transpose(1, 0) swaps the first two, and the
  last k axes when they are all negative, so transpose(-1, -2) swaps the
  last two.

  @overload transpose(*axes)
    @param [Integer] axes  The new order of the first or the last axes.
  @return [Cumo::NArray] a view of self.
  @example
    x = Cumo::DFloat.new(2, 3, 4).seq
    x.transpose.shape          # => [4, 3, 2]
    x.transpose(1, 0).shape    # => [3, 2, 4]
    x.transpose(-1, -2).shape  # => [2, 4, 3]
*/
static VALUE
cumo_na_transpose(int argc, VALUE *argv, VALUE self)
{
    int ndim, *map, *permute;
    int i, d;
    bool is_positive, is_negative;
    cumo_narray_t *na1;

    CumoGetNArray(self,na1);
    ndim = na1->ndim;
    if (ndim < 2) {
        if (argc > 0) {
            rb_raise(rb_eArgError, "unnecessary argument for 1-d array");
        }
        return cumo_na_make_view(self);
    }
    map = ALLOCA_N(int,ndim);
    if (argc == 0) {
        for (i=0; i < ndim; i++) {
            map[i] = ndim-1-i;
        }
        return cumo_na_transpose_map(self,map);
    }
    // with argument
    if (argc > ndim) {
        rb_raise(rb_eArgError, "more arguments than ndim");
    }
    for (i=0; i < ndim; i++) {
        map[i] = i;
    }
    permute = ALLOCA_N(int,argc);
    for (i=0; i < argc; i++) {
        permute[i] = 0;
    }
    is_positive = is_negative = 0;
    for (i=0; i < argc; i++) {
	if (!RB_INTEGER_TYPE_P(argv[i])) {
            rb_raise(rb_eArgError, "invalid argument");
        }
        d = NUM2INT(argv[i]);
        if (d >= 0) {
            if (d >= argc) {
                rb_raise(rb_eArgError, "out of dimension range");
            }
            if (is_negative) {
                rb_raise(rb_eArgError, "dimension must be non-negative only or negative only");
            }
            if (permute[d]) {
                rb_raise(rb_eArgError, "not permutation");
            }
            map[i] = d;
            permute[d] = 1;
            is_positive = 1;
        } else {
            if (d < -argc) {
                rb_raise(rb_eArgError, "out of dimension range");
            }
            if (is_positive) {
                rb_raise(rb_eArgError, "dimension must be non-negative only or negative only");
            }
            if (permute[argc+d]) {
                rb_raise(rb_eArgError, "not permutation");
            }
            map[ndim-argc+i] = ndim+d;
            permute[argc+d] = 1;
            is_negative = 1;
        }
    }
    return cumo_na_transpose_map(self,map);
}

//----------------------------------------------------------------------

static void
cumo_na_check_reshape(int argc, VALUE *argv, VALUE self, size_t *shape)
{
    int    i, unfixed=-1;
    size_t total=1;
    cumo_narray_t *na;

    if (argc == 0) {
        rb_raise(rb_eArgError, "No argrument");
    }
    CumoGetNArray(self,na);

    /* get shape from argument */
    for (i=0; i<argc; ++i) {
        switch(TYPE(argv[i])) {
        case T_FIXNUM:
        case T_BIGNUM:
            {
                ssize_t x = NUM2SSIZET(argv[i]);
                if (x < 0) {
                    rb_raise(rb_eArgError, "size must be non-negative");
                }
                if (x != 0 && total > SIZE_MAX / (size_t)x) {
                    rb_raise(rb_eArgError, "total size is too large");
                }
                total *= shape[i] = (size_t)x;
            }
            break;
        case T_NIL:
        case T_TRUE:
            if (unfixed >= 0) {
                rb_raise(rb_eArgError,"multiple unfixed dimension");
            }
            unfixed = i;
            break;
        default:
            rb_raise(rb_eArgError,"illegal type");
        }
    }

    if (unfixed>=0) {
        if (total == 0) {
            rb_raise(rb_eArgError, "cannot determine unfixed dimension when total size is zero");
        }
        if (CUMO_NA_SIZE(na) % total != 0) {
            rb_raise(rb_eArgError, "Total size size must be divisor");
        }
        shape[unfixed] = CUMO_NA_SIZE(na) / total;
    }
    else if (total !=  CUMO_NA_SIZE(na)) {
        rb_raise(rb_eArgError, "Total size must be same");
    }

    if (argc > CUMO_NA_MAX_DIMENSION) {
        rb_raise(cumo_na_eDimensionError, "ndim=%d is too many", argc);
    }
}

/*
  Change the shape of self NArray without coping.
  Raise exception if self is non-contiguous.

  @overload  reshape!(*shape)
    @param shape [Integer,nil,true] new shape, at least one size. nil or true
      in one place takes the size the others leave.
    @return [Cumo::NArray] return self.
*/
static VALUE
cumo_na_reshape_bang(int argc, VALUE *argv, VALUE self)
{
    size_t *shape;
    cumo_narray_t *na;
    cumo_narray_view_t *na2;
    ssize_t stride;
    int i;
    VALUE tmp;

    if (OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }
    // A contiguous view has every dimension on a stride, so overwriting them
    // below drops no index array this view owns.
    if (cumo_na_check_contiguous(self)==Qfalse) {
        rb_raise(rb_eStandardError, "cannot change shape of non-contiguous NArray");
    }
    shape = RB_ALLOCV_N(size_t, tmp, argc);
    cumo_na_check_reshape(argc, argv, self, shape);

    // A loop walks by the shape and the strides it read before the first
    // element, and keeps a pointer into the shape itself, so neither can be
    // rewritten while it does. Asked here and not at the top of the function:
    // the shape above is converted by Ruby, which can both start such a loop
    // and freeze this array.
    if (cumo_na_locked_p(self)) {
        rb_raise(rb_eRuntimeError, "cannot reshape an NArray in use by an operation");
    }
    if (OBJ_FROZEN(self)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }

    CumoGetNArray(self, na);
    if (na->type == CUMO_NARRAY_VIEW_T && na->ndim < argc) {
        CumoGetNArrayView(self, na2);
        REALLOC_N(na2->stridx, cumo_stridx_t, argc);
    }
    // The last call that can raise, so the strides are still the old ones if
    // it does.
    cumo_na_setup_shape(na, argc, shape);
    if (na->type == CUMO_NARRAY_VIEW_T) {
        CumoGetNArrayView(self, na2);
        // A contiguous view holds its elements one after another from its
        // offset, so the step between them is the element size whatever the
        // strides say: a length-1 dimension may carry any stride, including a
        // negative one.
        stride = cumo_na_element_stride(self);
        for (i=argc; i--;) {
            CUMO_SDX_SET_STRIDE(na2->stridx[i],stride);
            stride *= shape[i];
        }
    }
    RB_ALLOCV_END(tmp);
    return self;
}

/*
  Copy and change the shape of NArray.
  Returns a copied NArray.

  @overload  reshape(*shape)
    @param shape [Integer,nil,true] new shape, at least one size. nil or true
      in one place takes the size the others leave.
    @return [Cumo::NArray] a copy carrying the new shape.
*/
static VALUE
cumo_na_reshape(int argc, VALUE *argv, VALUE self)
{
    int i;
    size_t *shape, total;
    cumo_narray_t *na;
    VALUE    copy, tmp;

    shape = RB_ALLOCV_N(size_t, tmp, argc);
    cumo_na_check_reshape(argc, argv, self, shape);

    // dup runs Ruby and is free to answer anything, and the shape checked above
    // is written straight over the answer. So the count is taken from the
    // answer rather than from the receiver, which the same Ruby may have left
    // holding something else, and only an array with its own data has a shape
    // that can be rewritten without the strides beside it.
    copy = rb_funcall(self, rb_intern("dup"), 0);
    cumo_na_check_dup_class(self, copy);
    // reshape! refuses to write to a frozen array, and the write below is the
    // same one.
    if (OBJ_FROZEN(copy)) {
        rb_raise(rb_eRuntimeError, "cannot write to frozen NArray.");
    }
    CumoGetNArray(copy, na);
    if (CUMO_NA_TYPE(na) != CUMO_NARRAY_DATA_T) {
        rb_raise(rb_eRuntimeError, "dup did not answer an array holding its own data");
    }
    // dup is free to answer an array a loop is walking, and the shape below is
    // written straight over it.
    if (cumo_na_locked_p(copy)) {
        rb_raise(rb_eRuntimeError, "cannot reshape an NArray in use by an operation");
    }
    for (i=0, total=1; i<argc; ++i) {
        total *= shape[i];
    }
    if (CUMO_NA_SIZE(na) != total) {
        rb_raise(cumo_na_eShapeError,
                 "dup did not answer an array of %"SZF"u elements", total);
    }
    cumo_na_setup_shape(na, argc, shape);
    RB_ALLOCV_END(tmp);
    return copy;
}

//----------------------------------------------------------------------

void cumo_na_flatten_index_kernel_launch(size_t *idx, cumo_na_iarray_stridx_t* iarray, cumo_na_indexer_t* indexer);

VALUE
cumo_na_flatten_dim(VALUE self, int sd)
{
    int i, nd, fd;
    size_t *idx2;
    size_t stride;
    size_t  *shape, size;
    cumo_narray_t *na;
    cumo_narray_view_t *na1 = NULL, *na2;
    volatile VALUE view;

    CumoGetNArray(self,na);
    nd = na->ndim;

    if (nd==0) {
        return cumo_na_make_view(self);
    }
    if (sd<0 || sd>=nd) {
        rb_bug("cumo_na_flaten_dim: start_dim (%d) out of range",sd);
    }

    // new shape
    shape = ALLOCA_N(size_t,sd+1);
    for (i=0; i<sd; i++) {
        shape[i] = na->shape[i];
    }
    size = 1;
    for (i=sd; i<nd; i++) {
        size *= na->shape[i];
    }
    shape[sd] = size;

    // new object
    view = cumo_na_s_allocate_view(rb_obj_class(self));
    cumo_na_copy_flags(self, view);
    CumoGetNArrayView(view, na2);

    // new stride
    cumo_na_setup_shape((cumo_narray_t*)na2, sd+1, shape);
    na2->stridx = ZALLOC_N(cumo_stridx_t,sd+1);

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        stride = cumo_na_element_stride(self);
        for (i=sd+1; i--; ) {
            CUMO_SDX_SET_STRIDE(na2->stridx[i],stride);
            stride *= shape[i];
        }
        na2->offset = 0;
        na2->data = self;
        break;
    case CUMO_NARRAY_VIEW_T:
        CumoGetNArrayView(self, na1);
        na2->data = na1->data;
        na2->offset = na1->offset;
        // Every caller passes sd == 0 today, so this loop does not run.
        for (i=0; i<sd; i++) {
            na2->stridx[i] = na1->stridx[i];
            if (CUMO_SDX_IS_INDEX(na1->stridx[i])) {
                cumo_na_index_borrow(na2, self);
            }
        }
        // flat dimension == last dimension that advances. A length-1 dimension
        // is not part of the chain cumo_na_check_ladder() walks, so the stride
        // at nd-1 may be any value.
        if (RTEST(cumo_na_check_ladder(self,sd))) {
            i = cumo_na_last_dim_with_elements(na, sd);
            if (i < 0) {
                CUMO_SDX_SET_STRIDE(na2->stridx[sd], (ssize_t)cumo_na_element_stride(self));
            } else {
                na2->stridx[sd] = na1->stridx[i];
            }
        } else {
            cumo_na_iarray_stridx_t iarray;
            cumo_na_indexer_t indexer;

            idx2 = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*((shape[sd]==0) ? 1 : shape[sd]));
            cumo_na_index_own(na2,sd,idx2,(shape[sd]==0) ? 1 : shape[sd]);
            fd = nd-sd;
            iarray.ptr = NULL;
            indexer.ndim = fd;
            indexer.total_size = shape[sd];
            for (i=0; i<fd; i++) {
                indexer.shape[i] = na1->base.shape[i+sd];
                iarray.stridx[i] = na1->stridx[i+sd];
                if (CUMO_SDX_IS_INDEX(iarray.stridx[i])) {
                    cumo_na_index_to_read(iarray.stridx[i]);
                }
            }
            cumo_na_flatten_index_kernel_launch(idx2, &iarray, &indexer);
        }
        break;
    }
    cumo_na_index_check_stray(na2);
    return view;
}

/*
  Returns a 1-dimensional view of the elements of self in their order, which
  shares memory with self. A 0-dimensional self gives a 0-dimensional view.

  @return [Cumo::NArray] a view of self.
*/
VALUE
cumo_na_flatten(VALUE self)
{
    return cumo_na_flatten_dim(self,0);
}

//----------------------------------------------------------------------

#define MIN(a,b) (((a)<(b))?(a):(b))

void cumo_na_diagonal_index_index_kernel_launch(size_t *idx, size_t *idx0, size_t *idx1, size_t k0, size_t k1, uint64_t n);
void cumo_na_diagonal_index_stride_kernel_launch(size_t *idx, size_t *idx0, ssize_t s1, size_t k0, size_t k1, uint64_t n);
void cumo_na_diagonal_stride_index_kernel_launch(size_t *idx, ssize_t s0, size_t *idx1, size_t k0, size_t k1, uint64_t n);

/*
  Returns a view of the diagonal at offset over two axes, the last two by default.
  @overload  diagonal(offset = 0, axes = [-2, -1])
    @param [Integer, nil] offset  Diagonal offset from the main diagonal.
      The default is 0. k>0 for diagonals above the main diagonal,
      and k<0 for diagonals below the main diagonal. A fraction is dropped.
    @param [Array, nil] axes  Array of axes to be used as the 2-d sub-arrays
      from which the diagonals should be taken. Defaults to last-two
      axes ([-2,-1]). Each argument is taken for offset or axes by its own
      type, so diagonal(axes) and diagonal(axes, offset) work too.
    @return [Cumo::NArray]  diagonal view of NArray.
  @example
    a = Cumo::DFloat.new(4,5).seq
    # => Cumo::DFloat#shape=[4,5]
    # [[0, 1, 2, 3, 4],
    #  [5, 6, 7, 8, 9],
    #  [10, 11, 12, 13, 14],
    #  [15, 16, 17, 18, 19]]
    b = a.diagonal(1)
    # => Cumo::DFloat(view)#shape=[4]
    # [1, 7, 13, 19]

    b.store(0)
    a
    # => Cumo::DFloat#shape=[4,5]
    # [[0, 0, 2, 3, 4],
    #  [5, 6, 0, 8, 9],
    #  [10, 11, 12, 0, 14],
    #  [15, 16, 17, 18, 0]]

    b.store([1,2,3,4])
    a
    # => Cumo::DFloat#shape=[4,5]
    # [[0, 1, 2, 3, 4],
    #  [5, 6, 2, 8, 9],
    #  [10, 11, 12, 3, 14],
    #  [15, 16, 17, 18, 4]]
 */
static VALUE
cumo_na_diagonal(int argc, VALUE *argv, VALUE self)
{
    int  i, k, nd, borrow;
    size_t *idx0, *idx1, *diag_idx;
    size_t *shape;
    size_t  diag_size;
    ssize_t stride, stride0, stride1;
    cumo_narray_t *na;
    cumo_narray_view_t *na1 = NULL, *na2;
    VALUE view;
    VALUE vofs=Qnil, vaxes=Qnil;
    ssize_t kofs;
    size_t k0, k1;
    int ax[2];

    // check arguments
    if (argc>2) {
        rb_raise(rb_eArgError,"too many arguments (%d for 0..2)",argc);
    }

    for (i=0; i<argc; i++) {
        switch(TYPE(argv[i])) {
        case T_NIL:
            break;
        case T_ARRAY:
            if (!NIL_P(vaxes)) {
                rb_raise(rb_eArgError,"axes-array is given twice");
            }
            vaxes = argv[i];
            break;
        default:
            if (!NIL_P(vofs)) {
                rb_raise(rb_eArgError,"offset is given twice");
            }
            vofs = argv[i];
            break;
        }
    }

    kofs = NIL_P(vofs) ? 0 : NUM2SSIZET(vofs);

    CumoGetNArray(self,na);
    nd = na->ndim;
    if (nd < 2) {
        rb_raise(cumo_na_eDimensionError,"less than 2-d array");
    }

    if (!NIL_P(vaxes)) {
        if (RARRAY_LEN(vaxes) != 2) {
            rb_raise(rb_eArgError,"axes must be 2-element array");
        }
        ax[0] = NUM2INT(rb_ary_entry(vaxes,0));
        ax[1] = NUM2INT(rb_ary_entry(vaxes,1));
        if (ax[0]<-nd || ax[0]>=nd || ax[1]<-nd || ax[1]>=nd) {
            rb_raise(rb_eArgError,"axis out of range:[%d,%d]",ax[0],ax[1]);
        }
        if (ax[0]<0) {ax[0] += nd;}
        if (ax[1]<0) {ax[1] += nd;}
        if (ax[0]==ax[1]) {
            rb_raise(rb_eArgError,"same axes:[%d,%d]",ax[0],ax[1]);
        }
    } else {
        ax[0] = nd-2;
        ax[1] = nd-1;
    }

    // Diagonal offset from the main diagonal.
    if (kofs >= 0) {
        k0 = 0;
        k1 = kofs;
        if (k1 >= na->shape[ax[1]]) {
            rb_raise(rb_eArgError,"invalid diagonal offset(%"SZF"d) for "
                     "last dimension size(%"SZF"d)",kofs,na->shape[ax[1]]);
        }
    } else {
        k0 = 0 - (size_t)kofs;
        k1 = 0;
        if (k0 >= na->shape[ax[0]]) {
            rb_raise(rb_eArgError,"invalid diagonal offset(=%"SZF"d) for "
                     "last-1 dimension size(%"SZF"d)",kofs,na->shape[ax[0]]);
        }
    }

    diag_size = MIN(na->shape[ax[0]]-k0,na->shape[ax[1]]-k1);

    // new shape
    shape = ALLOCA_N(size_t,nd-1);
    for (i=k=0; i<nd; i++) {
        if (i != ax[0] && i != ax[1]) {
            shape[k++] = na->shape[i];
        }
    }
    shape[k] = diag_size;

    // new object
    view = cumo_na_s_allocate_view(rb_obj_class(self));
    cumo_na_copy_flags(self, view);
    CumoGetNArrayView(view, na2);

    // new stride
    cumo_na_setup_shape((cumo_narray_t*)na2, nd-1, shape);
    na2->stridx = ZALLOC_N(cumo_stridx_t, nd-1);

    switch(na->type) {
    case CUMO_NARRAY_DATA_T:
    case CUMO_NARRAY_FILEMAP_T:
        na2->offset = 0;
        na2->data = self;
        stride = stride0 = stride1 = cumo_na_element_stride(self);
        for (i=nd,k=nd-2; i--; ) {
            if (i==ax[1]) {
                stride1 = stride;
                if (kofs > 0) {
                    na2->offset = kofs*stride;
                }
            } else if (i==ax[0]) {
                stride0 = stride;
                if (kofs < 0) {
                    na2->offset = (-kofs)*stride;
                }
            } else {
                CUMO_SDX_SET_STRIDE(na2->stridx[--k],stride);
            }
            stride *= na->shape[i];
        }
        CUMO_SDX_SET_STRIDE(na2->stridx[nd-2],stride0+stride1);
        break;

    case CUMO_NARRAY_VIEW_T:
        CumoGetNArrayView(self, na1);
        na2->data = na1->data;
        na2->offset = na1->offset;
        borrow = !CUMO_SDX_IS_INDEX(na1->stridx[ax[0]]) && !CUMO_SDX_IS_INDEX(na1->stridx[ax[1]]);
        for (i=k=0; i<nd; i++) {
            if (i != ax[0] && i != ax[1]) {
                if (borrow || !CUMO_SDX_IS_INDEX(na1->stridx[i])) {
                    na2->stridx[k] = na1->stridx[i];
                    if (CUMO_SDX_IS_INDEX(na1->stridx[i])) {
                        cumo_na_index_borrow(na2, self);
                    }
                } else {
                    idx0 = cumo_na_index_to_read(na1->stridx[i]);
                    idx1 = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*na->shape[i]);
                    cumo_na_index_own(na2,k,idx1,na->shape[i]);
                    cumo_cuda_runtime_check_status(cudaMemcpyAsync(idx1,idx0,sizeof(size_t)*na->shape[i],cudaMemcpyDeviceToDevice,cumo_cuda_stream()));
                    cumo_cuda_runtime_note_device_write();
                }
                k++;
            }
        }
        if (CUMO_SDX_IS_INDEX(na1->stridx[ax[0]])) {
            idx0 = cumo_na_index_to_read(na1->stridx[ax[0]]);
            // diag_idx = ALLOC_N(size_t, diag_size);
            diag_idx = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*diag_size);
            cumo_na_index_own(na2,nd-2,diag_idx,diag_size);
            if (CUMO_SDX_IS_INDEX(na1->stridx[ax[1]])) {
                idx1 = cumo_na_index_to_read(na1->stridx[ax[1]]);
                cumo_na_diagonal_index_index_kernel_launch(diag_idx, idx0, idx1, k0, k1, diag_size);
            } else {
                stride1 = CUMO_SDX_GET_STRIDE(na1->stridx[ax[1]]);
                cumo_na_diagonal_index_stride_kernel_launch(diag_idx, idx0, stride1, k0, k1, diag_size);
            }
        } else {
            stride0 = CUMO_SDX_GET_STRIDE(na1->stridx[ax[0]]);
            if (CUMO_SDX_IS_INDEX(na1->stridx[ax[1]])) {
                idx1 = cumo_na_index_to_read(na1->stridx[ax[1]]);
                // diag_idx = ALLOC_N(size_t, diag_size);
                diag_idx = (size_t*)cumo_cuda_runtime_malloc(sizeof(size_t)*diag_size);
                cumo_na_index_own(na2,nd-2,diag_idx,diag_size);
                cumo_na_diagonal_stride_index_kernel_launch(diag_idx, stride0, idx1, k0, k1, diag_size);
            } else {
                stride1 = CUMO_SDX_GET_STRIDE(na1->stridx[ax[1]]);
                na2->offset += stride0*k0 + stride1*k1;
                CUMO_SDX_SET_STRIDE(na2->stridx[nd-2],stride0+stride1);
            }
        }
        break;
    }
    cumo_na_index_check_stray(na2);
    return view;
}

//----------------------------------------------------------------------

int cumo_na_concat_kernel_launch(char* dst, char** srcs, size_t* row_bytes, int n, size_t rows);
int cumo_na_zero_triangle_kernel_launch(char* p, size_t elmsz, uint64_t rows, uint64_t m, uint64_t n, int64_t k, int below);
uint64_t cumo_na_triangle_size(uint64_t m, uint64_t n, int64_t k, int upper);
void cumo_na_triangle_indices_kernel_launch(char* idx, int wide, uint64_t m, uint64_t n, int64_t k, int upper);

static int
cumo_na_plain_contiguous_p(VALUE a)
{
    return !CUMO_TEST_COLUMN_MAJOR(a) && !CUMO_TEST_BYTE_SWAPPED(a) && cumo_na_check_contiguous(a) == Qtrue;
}

/*
 * Writes parts into self side by side along axis with one launch, and answers
 * true. Answers false, having written nothing, unless self and every part are
 * contiguous arrays of one class that fit together; concatenate then writes the
 * parts one at a time.
 *
 * Taking a pointer can run allocate, which is Ruby, so every pointer is taken
 * before anything is measured, and taken again afterwards to see that none of
 * them moved.
 */
static VALUE
cumo_na_concat_parts(VALUE self, VALUE parts, VALUE vaxis)
{
    char *srcs[CUMO_CONCAT_MAX_PARTS];
    size_t row_bytes[CUMO_CONCAT_MAX_PARTS];
    char *dst;
    VALUE klass = rb_obj_class(self);
    VALUE a;
    cumo_narray_t *na, *nb;
    long n, k;
    int axis, nd, d, pd, used = 0;
    size_t rows = 1, inner = 1, len, s, sum = 0, elmsz;

    Check_Type(parts, T_ARRAY);
    axis = NUM2INT(vaxis);
    n = RARRAY_LEN(parts);
    if (n > CUMO_CONCAT_MAX_PARTS) { return Qfalse; }
    if (RTEST(rb_obj_is_kind_of(self, cumo_cBit)) || RTEST(rb_obj_is_kind_of(self, cumo_cRObject))) { return Qfalse; }
    for (k = 0; k < n; ++k) {
        if (rb_obj_class(RARRAY_AREF(parts, k)) != klass) { return Qfalse; }
    }

    dst = cumo_na_get_offset_pointer_for_write(self);
    for (k = 0; k < n; ++k) {
        srcs[k] = cumo_na_get_offset_pointer_for_read(RARRAY_AREF(parts, k));
    }

    if (RARRAY_LEN(parts) != n || rb_obj_class(self) != klass || !cumo_na_plain_contiguous_p(self)) { return Qfalse; }
    CumoGetNArray(self, na);
    nd = na->ndim;
    if (axis < 0 || axis >= nd) { return Qfalse; }
    for (d = 0; d < axis; ++d) { rows *= na->shape[d]; }
    for (d = axis + 1; d < nd; ++d) { inner *= na->shape[d]; }
    elmsz = cumo_na_element_stride(self);

    for (k = 0; k < n; ++k) {
        a = RARRAY_AREF(parts, k);
        if (rb_obj_class(a) != klass || !cumo_na_plain_contiguous_p(a)) { return Qfalse; }
        CumoGetNArray(a, nb);
        if (nb->ndim > nd) { return Qfalse; }
        pd = nd - nb->ndim;
        len = 1;
        for (d = 0; d < nd; ++d) {
            s = (d < pd) ? 1 : nb->shape[d - pd];
            if (d == axis) {
                len = s;
            } else if (s != na->shape[d]) {
                return Qfalse;
            }
        }
        sum += len;
        if (len > 0 && rows > 0 && inner > 0) {
            if (cumo_na_get_offset_pointer_for_read(a) != srcs[k]) { return Qfalse; }
            srcs[used] = srcs[k];
            row_bytes[used] = len * inner * elmsz;
            ++used;
        }
    }
    if (sum != na->shape[axis] || cumo_na_get_offset_pointer_for_write(self) != dst) { return Qfalse; }
    if (used == 0) { return Qtrue; }
    return cumo_na_concat_kernel_launch(dst, srcs, row_bytes, used, rows) ? Qtrue : Qfalse;
}

// An array of the class of self, made without initialize, which a subclass can
// give arguments of its own.
static VALUE
cumo_na_new_of_shape(VALUE self, VALUE vshape)
{
    size_t shape[CUMO_NA_MAX_DIMENSION];
    long n;

    Check_Type(vshape, T_ARRAY);
    n = RARRAY_LEN(vshape);
    if (n > CUMO_NA_MAX_DIMENSION) {
        rb_raise(cumo_na_eDimensionError, "ndim=%ld is too many", n);
    }
    cumo_na_array_to_internal_shape(Qnil, vshape, shape);
    return cumo_na_new(rb_obj_class(self), (int)n, shape);
}

static VALUE
cumo_na_zero_triangle(VALUE self, VALUE vk, int below)
{
    char *p;
    cumo_narray_t *na;
    ssize_t k = NUM2SSIZET(vk);
    size_t m, n, limit;

    if (RTEST(rb_obj_is_kind_of(self, cumo_cBit)) || RTEST(rb_obj_is_kind_of(self, cumo_cRObject))) { return Qfalse; }
    p = cumo_na_get_offset_pointer_for_write(self);
    if (!cumo_na_plain_contiguous_p(self)) { return Qfalse; }
    CumoGetNArray(self, na);
    if (na->ndim < 2) { return Qfalse; }
    if (na->size == 0) { return Qtrue; }
    m = na->shape[na->ndim - 2];
    n = na->shape[na->ndim - 1];
    limit = m + n;
    if (k > (ssize_t)limit) { k = (ssize_t)limit; }
    if (k < -(ssize_t)limit) { k = -(ssize_t)limit; }
    return cumo_na_zero_triangle_kernel_launch(p, cumo_na_element_stride(self), na->size / n, m, n, k, below) ? Qtrue : Qfalse;
}

static VALUE
cumo_na_zero_below_diagonal(VALUE self, VALUE vk)
{
    return cumo_na_zero_triangle(self, vk, 1);
}

static VALUE
cumo_na_zero_above_diagonal(VALUE self, VALUE vk)
{
    return cumo_na_zero_triangle(self, vk, 0);
}

typedef struct {
    size_t m, n;
    ssize_t k;
    VALUE type;
} na_diagonal_t;

// k is brought within reach of the matrix, so that the sums below cannot overflow.
static na_diagonal_t
na_diagonal_args(VALUE vm, VALUE vn, VALUE vk)
{
    na_diagonal_t d;
    ssize_t m = NUM2SSIZET(vm);
    ssize_t n = NUM2SSIZET(vn);

    d.k = NUM2SSIZET(vk);
    if (m < 0 || n < 0) {
        rb_raise(rb_eArgError, "size must be non-negative");
    }
    if (n > 0 && m > SSIZE_MAX / n) {
        rb_raise(rb_eRangeError, "total number of elements is too large");
    }
    d.m = m;
    d.n = n;
    if (d.k > n) { d.k = n; }
    if (d.k < -m) { d.k = -m; }
    d.type = cumo_na_positions_need_int64(d.m * d.n) ? cumo_cInt64 : cumo_cInt32;
    return d;
}

// What diag_indices answers for an Integer k.
static VALUE
cumo_na_s_diagonal_positions(VALUE klass, VALUE vm, VALUE vn, VALUE vk)
{
    na_diagonal_t d = na_diagonal_args(vm, vn, vk);
    size_t row = d.k < 0 ? (size_t)-d.k : 0;
    size_t col = d.k > 0 ? (size_t)d.k : 0;
    size_t len = MIN(d.m - row, d.n - col);
    // A single row can be so wide that the step is past Int64, where seq counts in doubles.
    size_t step = len > 1 ? d.n + 1 : 0;

    return rb_funcall(cumo_na_new(d.type, 1, &len), rb_intern("seq"), 2, SIZET2NUM(row * d.n + col), SIZET2NUM(step));
}

// What triu_indices and tril_indices answer for an Integer k.
static VALUE
cumo_na_s_triangle_positions(VALUE klass, VALUE vm, VALUE vn, VALUE vk, VALUE vupper)
{
    na_diagonal_t d = na_diagonal_args(vm, vn, vk);
    int upper = RTEST(vupper);
    size_t len;
    VALUE idx;

    // The lower triangle is what the upper one leaves that starts a diagonal later.
    if (!upper && d.k < (ssize_t)d.n) { ++d.k; }
    len = cumo_na_triangle_size(d.m, d.n, d.k, upper);
    idx = cumo_na_new(d.type, 1, &len);
    if (len > 0) {
        cumo_na_arg_ready(idx, CUMO_NA_ARG_WRITE);
        cumo_na_triangle_indices_kernel_launch(cumo_na_arg_pointer(idx, CUMO_NA_ARG_WRITE, "the index array", len), d.type == cumo_cInt64, d.m, d.n, d.k, upper);
    }
    return idx;
}

//----------------------------------------------------------------------



void
Init_cumo_na_data(void)
{
    rb_define_method(cNArray, "copy", cumo_na_copy, 0);

    rb_define_method(cNArray, "flatten", cumo_na_flatten, 0);
    rb_define_private_method(cNArray, "concatenate_parts", cumo_na_concat_parts, 2);
    rb_define_const(cNArray, "MAX_DIMENSION", INT2FIX(CUMO_NA_MAX_DIMENSION));
    rb_define_private_method(cNArray, "new_of_shape", cumo_na_new_of_shape, 1);
    rb_define_private_method(cNArray, "zero_below_diagonal", cumo_na_zero_below_diagonal, 1);
    rb_define_private_method(cNArray, "zero_above_diagonal", cumo_na_zero_above_diagonal, 1);
    rb_define_private_method(rb_singleton_class(cNArray), "diagonal_positions", cumo_na_s_diagonal_positions, 3);
    rb_define_private_method(rb_singleton_class(cNArray), "triangle_positions", cumo_na_s_triangle_positions, 4);
    rb_define_method(cNArray, "swapaxes", cumo_na_swapaxes, 2);
    rb_define_method(cNArray, "transpose", cumo_na_transpose, -1);

    rb_define_method(cNArray, "reshape", cumo_na_reshape,-1);
    rb_define_method(cNArray, "reshape!", cumo_na_reshape_bang,-1);
    /*
    rb_define_alias(cNArray,  "shape=","reshape!");
    */
    rb_define_method(cNArray, "diagonal", cumo_na_diagonal,-1);

    rb_define_method(cNArray, "swap_byte", cumo_na_swap_byte, 0);
#ifdef DYNAMIC_ENDIAN
#else
#ifdef WORDS_BIGENDIAN
#else // LITTLE_ENDIAN
    rb_define_alias(cNArray, "hton", "swap_byte");
    rb_define_alias(cNArray, "network_order?", "byte_swapped?");
    rb_define_alias(cNArray, "little_endian?", "host_order?");
    rb_define_alias(cNArray, "vacs_order?", "host_order?");
#endif
#endif
    rb_define_method(cNArray, "to_network", cumo_na_to_network, 0);
    rb_define_method(cNArray, "to_vacs", cumo_na_to_vacs, 0);
    rb_define_method(cNArray, "to_host", cumo_na_to_host, 0);
    rb_define_method(cNArray, "to_swapped", cumo_na_to_swapped, 0);


    cumo_id_mulsum       = rb_intern("mulsum");
    cumo_id_store        = rb_intern("store");
    cumo_id_swap_byte    = rb_intern("swap_byte");
}
