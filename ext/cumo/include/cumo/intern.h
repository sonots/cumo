#ifndef CUMO_INTERN_H
#define CUMO_INTERN_H

void cumo_debug_breakpoint(void);

VALUE cumo_na_new(VALUE elem, int ndim, size_t *shape);
VALUE cumo_na_dtype_cast(VALUE klass, VALUE obj);
VALUE cumo_na_view_new(VALUE elem, int ndim, size_t *shape);
VALUE cumo_na_debug_info(VALUE);

VALUE cumo_na_make_view(VALUE self);

VALUE cumo_na_s_allocate(VALUE klass);
VALUE cumo_na_s_allocate_view(VALUE klass);
VALUE cumo_na_s_new_like(VALUE type, VALUE obj);

void cumo_na_alloc_shape(cumo_narray_t *na, int ndim);
void cumo_na_array_to_internal_shape(VALUE self, VALUE ary, size_t *shape);
void cumo_na_index_arg_to_internal_order(int argc, VALUE *argv, VALUE self);
void cumo_na_setup_shape(cumo_narray_t *na, int ndim, size_t *shape);

unsigned int cumo_na_element_stride(VALUE nary);
size_t cumo_na_dtype_element_stride(VALUE klass);

char *cumo_na_get_pointer(VALUE);
int cumo_na_has_pending_scalar(VALUE);
size_t cumo_na_data_byte_size(VALUE self);
char *cumo_na_get_pointer_for_write(VALUE);
char *cumo_na_get_pointer_for_write_now(VALUE);
// What a call to the device does with an argument. See cumo_na_arg_ready.
#define CUMO_NA_ARG_READ 1
#define CUMO_NA_ARG_WRITE 2
#define CUMO_NA_ARG_READ_WRITE (CUMO_NA_ARG_READ|CUMO_NA_ARG_WRITE)
void cumo_na_arg_ready(VALUE a, int mode);
char *cumo_na_arg_pointer(VALUE a, int mode, const char *name, size_t size);
char *cumo_na_arg_pointer_for_shape(VALUE a, int mode, const char *name, size_t ndim, const size_t *shape);
char *cumo_na_get_pointer_for_read(VALUE);
char *cumo_na_get_pointer_for_read_write(VALUE);
size_t cumo_na_get_offset(VALUE self);
char* cumo_na_get_offset_pointer(VALUE);
char* cumo_na_get_offset_pointer_for_write(VALUE);
char* cumo_na_get_offset_pointer_for_read(VALUE);
char* cumo_na_get_offset_pointer_for_read_write(VALUE);

bool cumo_na_is_dim0(VALUE v);
int cumo_na_overlaps(VALUE a, VALUE b);
int cumo_na_store_overlaps(VALUE dst, VALUE src);
VALUE cumo_na_copy_overlapping_rows(VALUE dst, VALUE ary);
void cumo_na_copy_flags(VALUE src, VALUE dst);

int cumo_na_last_dim_with_elements(const cumo_narray_t *na, int start_dim);
VALUE cumo_na_check_ladder(VALUE self, int start_dim);
void cumo_na_set_newaxis_strides(cumo_narray_view_t *na2, const int *newaxis, int n_newaxis, int ndim, ssize_t elmsz);
VALUE cumo_na_check_contiguous(VALUE self);
void cumo_na_check_dup_class(VALUE a, VALUE b);
VALUE cumo_na_as_contiguous_array(VALUE a);
VALUE cumo_na_gather_sparse_view(VALUE a);

VALUE cumo_na_flatten_dim(VALUE self, int sd);

VALUE cumo_na_flatten(VALUE);

VALUE cumo_na_copy(VALUE);

// Called rather than the Ruby methods of the same names, which can be
// overridden to answer an array of another type or size.
VALUE cumo_bit_copy(VALUE self);
VALUE cumo_bit_mask(VALUE mask, VALUE val);

VALUE cumo_na_store(VALUE self, VALUE src);

VALUE cumo_na_upcast(VALUE type1, VALUE type2);

// The lock says a loop is holding raw pointers into the buffer of the array
// that owns it, so the buffer cannot be let go until the loop is done.
int cumo_na_locked_p(VALUE);
// A hold is taken and given back on the array that owns the buffer, and what
// the caller keeps is its struct rather than its VALUE: the wrapper object
// moves under a compacting GC, and a loop's own storage is not a root the GC
// walks.
cumo_narray_t *cumo_na_data_holder(VALUE);
void cumo_na_lock(cumo_narray_t *);
void cumo_na_unlock(cumo_narray_t *); // gives back one hold, not all of them

// used in reduce methods. The axes a [:sum, true] view marks live on the
// receiver and are read from naryv[0] only, so call this before handing the
// receiver's place to another array, or carry them over with
// cumo_na_set_reduce. It parses arguments, so Ruby runs inside it: take any
// flag of the receiver you mean to act on before the call, not after.
VALUE cumo_na_reduce_dimension(int argc, VALUE *argv, int naryc, VALUE *naryv,
                            cumo_ndfunc_t *ndf, cumo_na_iter_func_t nan_iter);
VALUE cumo_na_get_reduce(VALUE v);
void cumo_na_set_reduce(VALUE v, VALUE reduce);

VALUE cumo_na_reduce_options(VALUE axes, VALUE *opts, int naryc, VALUE *naryv,
                          cumo_ndfunc_t *ndf, int empty_ok);
VALUE cumo_na_parse_reduce_dimension(int argc, VALUE *argv, int naryc, VALUE *naryv,
                          cumo_ndfunc_t *ndf, cumo_na_iter_func_t iter_nan, int empty_ok,
                          int nkw);

// ndloop
VALUE cumo_na_ndloop(cumo_ndfunc_t *nf, int argc, ...);
VALUE cumo_na_ndloop2(cumo_ndfunc_t *nf, VALUE args);
VALUE cumo_na_ndloop3(cumo_ndfunc_t *nf, void *ptr, int argc, ...);
VALUE cumo_na_ndloop4(cumo_ndfunc_t *nf, void *ptr, VALUE args);

VALUE cumo_na_ndloop_cast_narray_to_rarray(cumo_ndfunc_t *nf, VALUE nary, VALUE fmt);
VALUE cumo_na_ndloop_store_rarray(cumo_ndfunc_t *nf, VALUE nary, VALUE rary);

// One device buffer for a whole walk, not one per row. A row that gives its
// own back has to wait for the kernel still reading it, and that wait costs
// more than everything else the row does. cumo_na_ndloop_store_rarray owns
// one and hands it over as the loop's opt_ptr.
// Opaque: an iterator asks for a buffer and reads nothing else.
typedef struct cumo_na_stage_pool cumo_na_stage_pool_t;

char *cumo_na_stage_pool_get(cumo_na_stage_pool_t *pool, size_t bytes);
VALUE cumo_na_ndloop_store_rarray2(cumo_ndfunc_t *nf, VALUE nary, VALUE rary, VALUE opt);
VALUE cumo_na_ndloop_inspect(VALUE nary, cumo_na_text_func_t func, VALUE opt);
VALUE cumo_na_ndloop_with_index(cumo_ndfunc_t *nf, int argc, ...);

VALUE cumo_na_info_str(VALUE);

bool cumo_na_test_reduce(VALUE reduce, int dim);
int cumo_na_reduce_ndim(VALUE self, VALUE reduce, int keepdims);
VALUE cumo_na_reduce_empty(VALUE self, VALUE reduce, VALUE klass, int keepdims);

void cumo_na_step_array_index(VALUE self, size_t ary_size, size_t *plen, ssize_t *pbeg, ssize_t *pstep);
void cumo_na_step_sequence(VALUE self, size_t *plen, double *pbeg, double *pend, double *pstep);
void cumo_na_parse_enumerator_step(VALUE enum_obj, VALUE *pstep);

// used in aref, aset
int cumo_na_get_result_dimension(VALUE self, int argc, VALUE *argv, ssize_t stride, size_t *pos_idx);
void cumo_na_index_check_stray(cumo_narray_view_t *nv);
size_t *cumo_na_index_host(cumo_narray_view_t *nv, size_t *idx);
VALUE cumo_na_last_of_repeated(VALUE self, VALUE values);
size_t cumo_na_index_host_at(cumo_narray_view_t *nv, size_t *idx, size_t k);
size_t *cumo_na_index_to_read(cumo_stridx_t sdx);
void cumo_na_index_host_free(cumo_narray_view_t *nv);
size_t cumo_na_index_host_memsize(const cumo_narray_view_t *nv);
VALUE cumo_na_aref_main(int nidx, VALUE *idx, VALUE self, int keep_dim, int result_nd, size_t pos);
VALUE cumo_na_at_main(int nidx, VALUE *idx, VALUE self, int keep_dim, int result_nd, size_t pos);
VALUE cumo_na_index_nested_to_narray(VALUE idx);
int cumo_na_index_in_place_width(VALUE idx);
void cumo_na_index_check_range_in_place(const char *p, int width, uint64_t n, ssize_t size);

// defined in array, used in math
VALUE cumo_na_ary_composition_dtype(VALUE ary);

// defined in rand, used by the generated rand and rand_norm
u_int64_t cumo_cuda_rand_seed(void);
u_int64_t cumo_cuda_rand_reserve_offset(u_int64_t n);

#include "ruby/version.h"

#if RUBY_API_VERSION_CODE == 20100 // 2.1.0
int rb_get_kwargs(VALUE keyword_hash, const ID *table, int required, int optional, VALUE *);
VALUE rb_extract_keywords(VALUE *orighash);
#endif


#endif /* ifndef CUMO_INTERN_H */
