#ifndef CUMO_COMPAT_H
#define CUMO_COMPAT_H

#if !defined RSTRING_LEN
#define RSTRING_LEN(a) RSTRING(a)->len
#endif
#if !defined RSTRING_PTR
#define RSTRING_PTR(a) RSTRING(a)->ptr
#endif
#if !defined RARRAY_LEN
#define RARRAY_LEN(a) RARRAY(a)->len
#endif
#if !defined RARRAY_PTR
#define RARRAY_PTR(a) RARRAY(a)->ptr
#endif
#if !defined RARRAY_AREF
#define RARRAY_AREF(a,i) RARRAY_PTR(a)[i]
#endif
#if !defined RARRAY_ASET
#define RARRAY_ASET(a,i,v) (RARRAY_PTR(a)[i] = v)
#endif

// The type Ruby takes the length of a String or an Array in. It is a long up to
// Ruby 4.0, which has 32 bits on Windows.
#ifdef HAVE_RB_LEN_T
typedef rb_len_t cumo_len_t;
# define CUMO_LEN_MAX RB_LEN_MAX
#else
typedef long cumo_len_t;
# define CUMO_LEN_MAX LONG_MAX
#endif

static inline cumo_len_t
cumo_len(size_t n)
{
    if (n > (size_t)CUMO_LEN_MAX) {
        rb_raise(rb_eArgError, "%" PRIuSIZE " is too long for a Ruby object", n);
    }
    return (cumo_len_t)n;
}

// Whether v is a Fixnum where a long has 64 bits. On Windows an Integer of
// 2**30 or more is a Bignum, and has to be taken as it is elsewhere.
static inline int
cumo_fixnum64_p(VALUE v)
{
#if SIZEOF_LONG < 8
    if (RB_TYPE_P(v, T_BIGNUM)) {
        const int64_t limit = (int64_t)1 << 62;
        int64_t x;
        int sign = rb_integer_pack(v, &x, 1, sizeof(x), 0, INTEGER_PACK_NATIVE_BYTE_ORDER | INTEGER_PACK_2COMP);
        return -1 <= sign && sign <= 1 && -limit <= x && x < limit;
    }
#endif
    return FIXNUM_P(v);
}

#endif /* ifndef CUMO_COMPAT_H */
