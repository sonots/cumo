#ifndef CUMO_NDLOOP_H
#define CUMO_NDLOOP_H

typedef struct {
    ssize_t    pos; // only iter[0].pos is used in cumo as an offset.
    ssize_t    step;
    size_t    *idx;
} cumo_na_loop_iter_t;

typedef struct {
    VALUE    value;
    ssize_t  elmsz;      // element size in bytes, e.g., 4 for int, 8 for double
    char    *ptr;
    //char    *buf_ptr;  //
    int      ndim;       // required for each argument.
    // ssize_t pos; - not required here.
    size_t  *shape;
    cumo_na_loop_iter_t *iter;  // moved from cumo_na_loop_t
} cumo_na_loop_args_t;

// pass this structure to user iterator
typedef struct {
    int  narg;
    int  ndim;             // n of user dimension used at user function.
    size_t *n;             // n of elements for each dim (=shape)
    cumo_na_loop_args_t *args;  // for each arg
    VALUE  option;
    void  *opt_ptr;
    VALUE  err_type;
    int    reduce_dim;     // number of dimensions to reduce in reduction kernel, e.g., for an array of shape: [2,3,4],
                           // 3 for sum(), 1 for sum(axis: 1), 2 for sum(axis: [1,2])
    VALUE  reduce;         // dimension indicies to reduce in reduction kernel (in bits), e.g., for an array of shape:
                           // [2,3,4], 111b for sum(), 010b for sum(axis: 1), 110b for sum(axis: [1,2])
} cumo_na_loop_t;


// ------------------ ndfunc -------------------------------------------

#define CUMO_NDF_HAS_LOOP            (1<<0) // x[i]
#define CUMO_NDF_STRIDE_LOOP         (1<<1) // *(x+stride*i)
#define CUMO_NDF_INDEX_LOOP          (1<<2) // *(x+idx[i])
#define CUMO_NDF_KEEP_DIM            (1<<3)
#define CUMO_NDF_INPLACE             (1<<4)
#define CUMO_NDF_ACCEPT_BYTESWAP     (1<<5)

#define CUMO_NDF_FLAT_REDUCE         (1<<6)
#define CUMO_NDF_EXTRACT             (1<<7)
#define CUMO_NDF_CUM                 (1<<8)

#define CUMO_NDF_INDEXER_LOOP        (1<<9) // Cumo custom. Use cumo own indexer.
#define CUMO_NDF_ANY_ORDER           (1<<10) // Cumo custom. The elements may be visited in any order, so ndloop may reorder the axes.

// Cumo custom. The reduction has an identity, so cumo_na_reduce_dimension lets
// an array with no elements through rather than refusing it. The axes are still
// read, and the answer is the caller's to build: there is no loop to run, and
// ndloop would lose the shape anyway. cumo_na_reduce_empty builds it.
#define CUMO_NDF_EMPTY_IDENTITY      (1<<11)

// Cumo custom. Set by cumo_na_reduce_options when an argument or the axis
// keyword named at least one axis. A reduction that answers an array for named
// axes and a plain value otherwise reads this. Neither the number of arguments
// nor the presence of the keyword says as much: one counts a keyword that only
// restates a default, and the other is given for an empty list that names
// nothing.
#define CUMO_NDF_AXES_NAMED          (1<<12)
// Cumo custom. The user function reads its inputs on the host, so ndloop
// copies them to host memory first and points the iterators there.
#define CUMO_NDF_HOST_READ           (1<<13)
// Cumo custom. The user function writes its result on the host and may call
// Ruby, which can launch a kernel while it does. The result is gathered in host
// memory and copied once the loop is over. It is one array, and not a view. A
// result that is written in place, inplace, is left to the function.
#define CUMO_NDF_HOST_WRITE          (1<<14)
// Cumo custom, with CUMO_NDF_HOST_READ. The user function calls
// cumo_na_ndloop_refresh_next before it reads any element but the first of a
// row, so what it does not reach is not copied.
#define CUMO_NDF_HOST_STEPS          (1<<15)

#define CUMO_FULL_LOOP       (CUMO_NDF_HAS_LOOP|CUMO_NDF_STRIDE_LOOP|CUMO_NDF_INDEX_LOOP|CUMO_NDF_INPLACE)
#define CUMO_FULL_LOOP_NIP   (CUMO_NDF_HAS_LOOP|CUMO_NDF_STRIDE_LOOP|CUMO_NDF_INDEX_LOOP)
#define CUMO_STRIDE_LOOP     (CUMO_NDF_HAS_LOOP|CUMO_NDF_STRIDE_LOOP|CUMO_NDF_INPLACE)
#define CUMO_STRIDE_LOOP_NIP (CUMO_NDF_HAS_LOOP|CUMO_NDF_STRIDE_LOOP)
#define CUMO_NO_LOOP         0

#define CUMO_OVERWRITE Qtrue // used for CASTABLE(t)

#define CUMO_NDF_TEST(nf,fl)  ((nf)->flag & (fl))
#define CUMO_NDF_SET(nf,fl)  {(nf)->flag |= (fl);}

#define CUMO_NDF_ARG_READ_ONLY   1
#define CUMO_NDF_ARG_WRITE_ONLY  2
#define CUMO_NDF_ARG_READ_WRITE  3

// type of user function
typedef void (*cumo_na_iter_func_t) _((cumo_na_loop_t *const));
typedef VALUE (*cumo_na_text_func_t) _((char *ptr, size_t pos, VALUE opt));
//typedef void (*) void (*loop_func)(cumo_ndfunc_t*, cumo_na_md_loop_t*))


typedef struct {
    VALUE   type;    // argument types
    int     dim;     // # of dimension of argument handled by user function
                     // if dim==-1, reduce dimension
} cumo_ndfunc_arg_in_t;

typedef struct {
    VALUE   type;    // argument types
    int     dim;     // # of dimension of argument handled by user function
    size_t *shape;
} cumo_ndfunc_arg_out_t;

// For a CUMO_NDF_HOST_READ function that yields to Ruby: reads the element
// it will read next again if device memory was written since it was staged.
void cumo_na_ndloop_refresh_next(cumo_na_loop_t *lp, const void *next, size_t bytes);

// For a function that yields to Ruby and writes an array that was there
// before it, which cumo_na_ndloop_writes_existing answers: writes one element
// where the block reads it next. A staged copy of its own has to hold the
// element already.
int cumo_na_ndloop_writes_existing(cumo_na_loop_t *lp);
void cumo_na_ndloop_write_element(cumo_na_loop_t *lp, void *dst, const void *src, size_t bytes);

// For a function that walks argument j on the host: the host's copy of the
// index array iter[0] holds, or NULL if it holds none. The array itself is in
// device memory, which only a kernel may read. An argument
// CUMO_NDF_HOST_READ stages holds the copy already.
size_t *cumo_na_ndloop_host_index(cumo_na_loop_t *lp, int j);

// spec of user function
typedef struct {
    cumo_na_iter_func_t func;    // user function
    unsigned int flag;      // what kind of loop user function supports
    int nin;                // # of arguments
    int nout;               // # of results
    cumo_ndfunc_arg_in_t *ain;   // spec of input arguments
    cumo_ndfunc_arg_out_t *aout; // spec of output result
} cumo_ndfunc_t;

#endif /* CUMO_NDLOOP_H */
