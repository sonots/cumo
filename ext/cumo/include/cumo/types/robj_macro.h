#include "half_def.h"
#include "bf16_def.h"

#define m_zero INT2FIX(0)
#define m_one  INT2FIX(1)

#define m_num_to_data(x) (x)
#define m_data_to_num(x) (x)

#define m_from_double(x) rb_float_new(x)
#define m_from_real(x)   rb_float_new(x)
#define m_from_half(x) m_from_real(cumo_half2float(x))
#define m_from_bfloat(x) m_from_real(cumo_bfloat2float(x))
#define m_from_sint(x)   INT2FIX(x)
#define m_from_int32(x)  INT322NUM(x)
#define m_from_int64(x)  INT642NUM(x)
#define m_from_uint32(x) UINT322NUM(x)
#define m_from_uint64(x) UINT642NUM(x)
#define m_from_scomplex(x) rb_dbl_complex_new(CUMO_REAL(x), CUMO_IMAG(x))
#define m_from_dcomplex(x) rb_dbl_complex_new(CUMO_REAL(x), CUMO_IMAG(x))

#define m_add(x,y)     rb_funcall(x,'+',1,y)
#define m_sub(x,y)     rb_funcall(x,'-',1,y)
#define m_mul(x,y)     rb_funcall(x,'*',1,y)
#define m_div(x,y)     rb_funcall(x,'/',1,y)
#define m_mod(x,y)     rb_funcall(x,'%',1,y)
// divmod is whatever the element's class defines, so what it answers has to be
// looked at before it is taken apart. Ruby's own time.c takes a pair this way,
// bar the refusal of fewer than two. The local is what holds the pair against
// the GC while the two are read out of it.
#define m_divmod(x,y,a,b)                                               \
    do {                                                                \
        VALUE cumo_divmod_answer = rb_funcall(x,cumo_id_divmod,1,y);    \
        VALUE cumo_divmod_pair = rb_check_array_type(cumo_divmod_answer); \
        if (NIL_P(cumo_divmod_pair)) {                                  \
            rb_raise(rb_eTypeError,                                     \
                     "divmod must return a quotient and a remainder, not %s", \
                     rb_obj_classname(cumo_divmod_answer));             \
        }                                                               \
        if (RARRAY_LEN(cumo_divmod_pair) < 2) {                         \
            rb_raise(rb_eTypeError,                                     \
                     "divmod must return a quotient and a remainder, not %ld of them", \
                     RARRAY_LEN(cumo_divmod_pair));                     \
        }                                                               \
        a = RARRAY_AREF(cumo_divmod_pair,0);                            \
        b = RARRAY_AREF(cumo_divmod_pair,1);                            \
    } while (0)
#define m_pow(x,y)     rb_funcall(x,cumo_id_pow,1,y)

#define m_abs(x)       rb_funcall(x,cumo_id_abs,0)
#define m_conj(x)      rb_funcall(x,cumo_id_conj,0)
#define m_minus(x)     rb_funcall(x,cumo_id_minus,0)
#define m_reciprocal(x) m_div(m_one,x)
#define m_square(x)    rb_funcall(x,'*',1,x)
#define m_floor(x)     rb_funcall(x,cumo_id_floor,0)
#define m_round(x)     rb_funcall(x,cumo_id_round,0)
#define m_ceil(x)      rb_funcall(x,cumo_id_ceil,0)
#define m_trunc(x)     rb_funcall(x,cumo_id_truncate,0)
#define m_sign(x)      rb_funcall(x,cumo_id_ufo,1,INT2FIX(0))

#define m_eq(x,y)      RTEST(rb_funcall(x,cumo_id_eq,1,y))
#define m_ne(x,y)      RTEST(rb_funcall(x,cumo_id_ne,1,y))
#define m_gt(x,y)      RTEST(rb_funcall(x,cumo_id_gt,1,y))
#define m_ge(x,y)      RTEST(rb_funcall(x,cumo_id_ge,1,y))
#define m_lt(x,y)      RTEST(rb_funcall(x,cumo_id_lt,1,y))
#define m_le(x,y)      RTEST(rb_funcall(x,cumo_id_le,1,y))

#define m_bit_and(x,y) rb_funcall(x,cumo_id_bit_and,1,y)
#define m_bit_or(x,y)  rb_funcall(x,cumo_id_bit_or, 1,y)
#define m_bit_xor(x,y) rb_funcall(x,cumo_id_bit_xor,1,y)
#define m_bit_not(x)   rb_funcall(x,cumo_id_bit_not,0)

#define m_left_shift(x,y) rb_funcall(x,cumo_id_left_shift,1,y)
#define m_right_shift(x,y) rb_funcall(x,cumo_id_right_shift,1,y)

#define m_isnan(x)     robj_isnan(x)
#define m_isinf(x)     ((rb_respond_to(x,cumo_id_infinite_p)) ? RTEST(rb_funcall(x,cumo_id_infinite_p,0)) : 0)
#define m_isposinf(x)  ((rb_respond_to(x,cumo_id_infinite_p)) ?        \
                        ((RTEST(rb_funcall(x,cumo_id_infinite_p,0))) ? \
                         m_gt(x,INT2FIX(0)) : 0) : 0)
#define m_isneginf(x)  ((rb_respond_to(x,cumo_id_infinite_p)) ?              \
                        ((RTEST(rb_funcall(x,cumo_id_infinite_p,0))) ?       \
                         m_lt(x,INT2FIX(0)) : 0) : 0)
#define m_isfinite(x)  ((rb_respond_to(x,cumo_id_finite_p)) ? RTEST(rb_funcall(x,cumo_id_finite_p,0)) : 0)

#define not_nan(x)     (!m_isnan(x))

#define m_mulsum_init INT2FIX(0)

static inline int robj_isnan(VALUE x)
{
    if (RB_INTEGER_TYPE_P(x)) { return 0; }
    if (RB_FLOAT_TYPE_P(x)) { return isnan(RFLOAT_VALUE(x)); }
    return rb_respond_to(x,cumo_id_nan_p) && RTEST(rb_funcall(x,cumo_id_nan_p,0));
}

#define m_sqrt(x)                                          \
    rb_funcall(rb_const_get(rb_mKernel,rb_intern("Math")), \
               rb_intern("sqrt"),1,x);

static inline dtype f_seq(dtype x, dtype y, size_t c)
{
    y = m_mul(y,SIZET2NUM(c));
    return m_add(x,y);
}

#include "real_accum.h"
