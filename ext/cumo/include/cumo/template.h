#ifndef CUMO_TEMPLATE_H
#define CUMO_TEMPLATE_H

#define CUMO_INIT_COUNTER( lp, c )                   \
    {   c = (lp)->n[0]; }

#define CUMO_NDL_CNT(lp) ((lp)->n[0])
#define CUMO_NDL_ARG(lp,i) ((lp)->args[i])
#define CUMO_NDL_PTR(lp,i) ((lp)->args[i].ptr + (lp)->args[i].iter[0].pos)
#define CUMO_NDL_STEP(lp,i) ((lp)->args[i].iter[0].step)
#define CUMO_NDL_IDX(lp,i) ((lp)->args[i].iter[0].idx)
#define CUMO_NDL_ESZ(lp,i) ((lp)->args[i].elmsz)
#define CUMO_NDL_SHAPE(lp,i) ((lp)->args[i].shape)

#define CUMO_NDL_ARG_STEP(arg,idim) ((arg).iter[idim].step)
#define CUMO_NDL_ARG_IDX(arg,idim) ((arg).iter[idim].idx)
#define CUMO_NDL_ARG_SHAPE(arg,idim) ((arg).shape[idim])

#define CUMO_INIT_PTR( lp, i, pt, st )                               \
    {                                                           \
        pt = ((lp)->args[i]).ptr + ((lp)->args[i].iter[0]).pos;         \
        st = ((lp)->args[i].iter[0]).step;                              \
    }

#define CUMO_INIT_PTR_IDX( lp, i, pt, st, id )                       \
    {                                                           \
        pt = ((lp)->args[i]).ptr + ((lp)->args[i].iter[0]).pos;         \
        st = ((lp)->args[i].iter[0]).step;                              \
        id = ((lp)->args[i].iter[0]).idx;                               \
    }

#define CUMO_INIT_ELMSIZE( lp, i, es )                               \
    {                                                           \
        es = ((lp)->args[i]).elmsz;                             \
    }

// pos is the first position in iteration order, so a step below zero walks down
// from there and rebasing the pointer onto pos would underflow the position of
// every element past the first word. An index holds positions relative to pos
// and one of them is below zero as soon as the view it came from walks an axis
// backwards, so pos + idx is right in unsigned arithmetic only while pos is
// whole. The test reads the iterator rather than the caller's copy of step,
// which is how a template declaring it as size_t used to lose the sign.
#define CUMO_REBASE_BIT_PTR( lp, i, ad, ps )                 \
    if (((lp)->args[i].iter[0]).step >= 0 &&                 \
        ((lp)->args[i].iter[0]).idx == NULL) {               \
        ad += ps/CUMO_NB;                                    \
        ps %= CUMO_NB;                                       \
    }

#define CUMO_INIT_PTR_BIT( lp, i, ad, ps, st )               \
    {                                                   \
        ps = ((lp)->args[i].iter[0]).pos;                       \
        st = ((lp)->args[i].iter[0]).step;                      \
        ad = (CUMO_BIT_DIGIT*)(((lp)->args[i]).ptr);            \
        CUMO_REBASE_BIT_PTR(lp, i, ad, ps);                     \
    }

#define CUMO_INIT_PTR_BIT_IDX( lp, i, ad, ps, st, id )       \
    {                                                   \
        ps = ((lp)->args[i].iter[0]).pos;                       \
        st = ((lp)->args[i].iter[0]).step;                      \
        id = ((lp)->args[i].iter[0]).idx;                       \
        ad = (CUMO_BIT_DIGIT*)(((lp)->args[i]).ptr);            \
        CUMO_REBASE_BIT_PTR(lp, i, ad, ps);                     \
    }

#define CUMO_GET_DATA( ptr, type, val )                 \
    {                                              \
        val = *(type*)(ptr);                       \
    }

#define CUMO_SET_DATA( ptr, type, val )                 \
    {                                              \
        *(type*)(ptr) = val;                       \
    }

#define CUMO_GET_DATA_STRIDE( ptr, step, type, val )    \
    {                                              \
        val = *(type*)(ptr);                       \
        ptr += step;                               \
    }

#define CUMO_GET_DATA_INDEX( ptr, idx, type, val )     \
    {                                           \
        val = *(type*)(ptr + *idx);             \
        idx++;                                  \
    }

#define CUMO_SET_DATA_STRIDE( ptr, step, type, val ) \
    {                                           \
        *(type*)(ptr) = val;                    \
        ptr += step;                            \
    }

#define CUMO_SET_DATA_INDEX( ptr, idx, type, val )   \
    {                                           \
        *(type*)(ptr + *idx) = val;             \
        idx++;                                  \
    }

#define CUMO_LOAD_BIT( adr, pos, val )                       \
    {                                                   \
        size_t dig = (pos) / CUMO_NB;                        \
        int    bit = (pos) % CUMO_NB;                        \
        val = (((CUMO_BIT_DIGIT*)(adr))[dig]>>(bit)) & 1u;   \
    }

#define CUMO_LOAD_BIT_STEP( adr, pos, step, idx, val )       \
    {                                                   \
        size_t dig; int bit;                            \
        if (idx) {                                      \
            dig = ((pos) + *(idx)) / CUMO_NB;                \
            bit = ((pos) + *(idx)) % CUMO_NB;                \
            idx++;                                      \
        } else {                                        \
            dig = (pos) / CUMO_NB;                           \
            bit = (pos) % CUMO_NB;                           \
            pos += step;                                \
        }                                               \
        val = (((CUMO_BIT_DIGIT*)(adr))[dig]>>bit) & 1u;     \
    }

#define CUMO_STORE_BIT(adr,pos,val)                  \
    {                                           \
        size_t dig = (pos) / CUMO_NB;                \
        int    bit = (pos) % CUMO_NB;                \
        ((CUMO_BIT_DIGIT*)(adr))[dig] =              \
            (((CUMO_BIT_DIGIT*)(adr))[dig] & ~(1u<<(bit))) | (((val)&1u)<<(bit)); \
    }

#define CUMO_STORE_BIT_STEP( adr, pos, step, idx, val )\
    {                                           \
        size_t dig; int bit;                    \
        if (idx) {                              \
            dig = ((pos) + *(idx)) / CUMO_NB;        \
            bit = ((pos) + *(idx)) % CUMO_NB;        \
            idx++;                              \
        } else {                                \
            dig = (pos) / CUMO_NB;                   \
            bit = (pos) % CUMO_NB;                   \
            pos += step;                        \
        }                                       \
        ((CUMO_BIT_DIGIT*)(adr))[dig] =              \
            (((CUMO_BIT_DIGIT*)(adr))[dig] & ~(1u<<(bit))) | (((val)&1u)<<(bit)); \
    }

static inline int
cumo_is_aligned(const void *ptr, const size_t alignment)
{
    return ((size_t)(ptr) & ((alignment)-1)) == 0;
}

static inline int
cumo_is_aligned_step(const ssize_t step, const size_t alignment)
{
    return ((step) & ((alignment)-1)) == 0;
}

// Whether the positions of an array of size elements, 0 to size - 1, need an
// Int64: an Int32 holds them only up to INT32_MAX.
static inline bool
cumo_na_positions_need_int64(size_t size)
{
    return size > (size_t)INT32_MAX + 1;
}

VALUE cumo_na_extract_dim0(VALUE v);

// Most elements of an Array are numbers, which are told apart without a call.
static inline VALUE
cumo_na_rary_element(VALUE v)
{
    return RB_TYPE_P(v, T_DATA) ? cumo_na_extract_dim0(v) : v;
}

// The values of a Range or an arithmetic sequence. is_exact tells that they are
// all Integers or Rationals, is_int that they are Integers of 64 bits, and
// rounds that the doubles do not hold all of them.
typedef struct {
    size_t len;
    double beg;
    double end;
    double step;
    bool is_int;
    bool rounds;
    bool is_exact;
    uint64_t int_beg;
    uint64_t int_step;
    VALUE obj_beg;
    VALUE obj_step;
} cumo_na_step_t;

static inline uint64_t
cumo_na_step_bits(const cumo_na_step_t *s, size_t c)
{
    return s->int_beg + s->int_step * c;
}

static inline double
cumo_na_step_value(const cumo_na_step_t *s, size_t c)
{
    double y = s->beg + s->step * c;

    if (!s->is_int) {
        // Rounding can carry the last value past the end, and Ruby answers the end there.
        return (s->step > 0 ? y > s->end : y < s->end) ? s->end : y;
    }
    if (s->rounds) {
        uint64_t v = cumo_na_step_bits(s, c);
        // y is near enough to tell a negative value from one that int64_t cannot hold.
        return y < 4611686018427387904.0 ? (double)(int64_t)v : (double)v;
    }
    return y;
}

// The store_array loops run Ruby code for every element -- m_num_to_data calls
// to_f / to_int, cumo_na_step_sequence calls to_int on a Range's endpoints --
// and that can reallocate or shrink the array being read, so neither its buffer
// nor its length survives one iteration.
//
// single tells that x is the element of a 0-dimensional array. The element of
// an RObject can be an Array or a Range, and is stored whole all the same.
static inline bool
cumo_na_store_rary_fetch(VALUE ary, size_t i, VALUE *x, bool *single)
{
    VALUE v;

    *single = false;
    if (!RB_TYPE_P(ary, T_ARRAY)) {
        *x = ary;
        return true;
    }
    if (i >= (size_t)RARRAY_LEN(ary)) {
        return false;
    }
    v = RARRAY_AREF(ary, (long)i);
    *x = cumo_na_rary_element(v);
    *single = (*x != v);
    return true;
}

// A 0-dimensional walk still yields one index, so the depth floors at 0 rather
// than going negative and writing c[-1].
static inline void
cumo_na_with_index_dims(int ndim, int *nd, int *md)
{
    *nd = (ndim > 0) ? ndim - 1 : ndim;
    *md = *nd + 2;
}

static inline VALUE
cumo_na_yield_with_index(VALUE x, size_t *c, VALUE *a, int nd, int md)
{
    int j;

    a[0] = x;
    for (j=0; j<=nd; j++) {
        a[j+1] = SIZET2NUM(c[j]);
    }
    return rb_yield(rb_ary_new4(md,a));
}

#endif /* ifndef CUMO_TEMPLATE_H */
