#ifndef CUMO_FLOAT_MACRO_KERNEL_H
#define CUMO_FLOAT_MACRO_KERNEL_H

#include "float_def_kernel.h"
#include "half_def_kernel.h"
#include "bf16_def_kernel.h"

extern double round(double);
extern double log2(double);
extern double exp2(double);
#ifdef HAVE_EXP10
extern double exp10(double);
#else
extern double pow(double, double);
#endif

#define m_zero 0.0
#define m_one  1.0

//#define m_num_to_data(x) NUM2DBL(x)
//#define m_data_to_num(x) rb_float_new(x)

#define m_from_double(x) (x)
#define m_from_real(x) (x)
#define m_from_half(x) m_from_real(cumo_half2float(x))
#define m_from_bfloat(x) m_from_real(cumo_bfloat2float(x))
#define m_from_sint(x) (x)
#define m_from_int32(x) (x)
#define m_from_int64(x) (x)
#define m_from_uint32(x) (x)
#define m_from_uint64(x) (x)

#define m_add(x,y) ((x)+(y))
#define m_sub(x,y) ((x)-(y))
#define m_mul(x,y) ((x)*(y))
#define m_div(x,y) ((x)/(y))
#define m_div_check(x,y) ((y)==0)
// Ruby floors the quotient and gives the remainder the divisor's sign; C
// truncates toward zero, so the two part company once the signs differ.
__host__ __device__ static inline dtype m_floored_mod(dtype x, dtype y) {
    dtype r = fmod(x,y);
    if (r != 0 && ((r < 0) != (y < 0))) {
        r += y;
    }
    return r;
}

#define m_mod(x,y) m_floored_mod(x,y)
// Rounding is what makes the quotient a whole number: (x-b)/y lands beside one
// often enough that a third of a percent of DFloat pairs and a quarter of
// SFloat pairs come out wrong without it. Ruby rounds in the same place.
#define m_divmod(x,y,a,b) {b=fmod(x,y); a=round(((x)-(b))/(y)); if (b != 0 && ((b < 0) != ((y) < 0))) {b+=(y); a-=1;}}
#define m_pow(x,y) pow(x,y)
#define m_pow_int(x,y) pow_int(x,y)

#define m_abs(x)     fabs(x)
#define m_minus(x)   (-(x))
#define m_reciprocal(x) (1/(x))
#define m_square(x)  ((x)*(x))
#define m_floor(x)   floor(x)
#define m_round(x)   round(x)
#define m_ceil(x)    ceil(x)
#define m_trunc(x)   trunc(x)
#define m_rint(x)    rint(x)
#define m_sign(x)    (((x)==0) ? 0.0:(((x)>0) ? 1.0:(((x)<0) ? -1.0:(x))))
#define m_copysign(x,y) copysign(x,y)
#define m_signbit(x) signbit(x)
#define m_modf(x,y,z) {double d; y=modf(x,&d); z=d;}

#define m_eq(x,y) ((x)==(y))
#define m_ne(x,y) ((x)!=(y))
#define m_gt(x,y) ((x)>(y))
#define m_ge(x,y) ((x)>=(y))
#define m_lt(x,y) ((x)<(y))
#define m_le(x,y) ((x)<=(y))

#define m_isnan(x) isnan(x)
#define m_isinf(x) isinf(x)
#define m_isposinf(x) (isinf(x) && signbit(x)==0)
#define m_isneginf(x) (isinf(x) && signbit(x))
#define m_isfinite(x) isfinite(x)

#define m_mulsum_init 0

#define m_sprintf(s,x) sprintf(s,"%g",x)

#define m_sqrt(x)    sqrt(x)
#define m_cbrt(x)    cbrt(x)
#define m_log(x)     log(x)
#define m_log2(x)    log2(x)
#define m_log10(x)   log10(x)
#define m_exp(x)     exp(x)
#define m_exp2(x)    exp2(x)
#ifdef HAVE_EXP10
#define m_exp10(x)   exp10(x)
#else
#define m_exp10(x)   pow(10, x)
#endif
#define m_expm1(x)   expm1(x)
#define m_log1p(x)   log1p(x)

#define m_sin(x)     sin(x)
#define m_cos(x)     cos(x)
#define m_tan(x)     tan(x)
#define m_asin(x)    asin(x)
#define m_acos(x)    acos(x)
#define m_atan(x)    atan(x)
#define m_sinh(x)    sinh(x)
#define m_cosh(x)    cosh(x)
#define m_tanh(x)    tanh(x)
#define m_asinh(x)   asinh(x)
#define m_acosh(x)   acosh(x)
#define m_atanh(x)   atanh(x)
#define m_atan2(x,y) atan2(x,y)
#define m_hypot(x,y) hypot(x,y)
#define m_sinc(x)    cumo_sinc(x)

#define m_erf(x)     erf(x)
#define m_erfc(x)    erfc(x)
#define m_gelu(x)      cumo_gelu(x)
#define m_gelu_tanh(x) cumo_gelu_tanh(x)
#define m_silu(x)      cumo_silu(x)
#define m_sigmoid(x)   cumo_sigmoid(x)
#define m_softplus(x)  cumo_softplus(x)
#define m_ldexp(x,y) ldexp(x,y)
#define m_frexp(x,exp) frexp(x,exp)

/* only internal use (called by pow_int) */
__host__ __device__ static inline dtype pow_positive_int(dtype x, unsigned int p)
{
    dtype r=1;
    switch(p) {
    case 0: return 1;
    case 1: return x;
    case 2: return x*x;
    case 3: return x*x*x;
    case 4: x=x*x; return x*x;
    }
    if (p>64) return pow(x,(double)p);
    while (p) {
        if (p&1) r *= x;
        x *= x;
        p >>= 1;
    }
    return r;
}

// The magnitude is taken in unsigned, since -p overflows for INT_MIN and the
// wrapped negative would shift down to -1 and loop for ever.
__host__ __device__ static inline dtype pow_int(dtype x, int p)
{
    if (p<0) return 1/pow_positive_int(x, -(unsigned int)p);
    return pow_positive_int(x, (unsigned int)p);
}

__host__ __device__ static inline double f_seq(double x, double y, double c)
{
    return x + y * c;
}

#include "real_accum_kernel.h"

// Typed by the dtype so that a float array reaches erff and tanhf. A helper
// taking double instead widens every element and runs the fp64 routines, which
// this card answers an order of magnitude slower than the fp32 ones.
__host__ __device__ static inline dtype cumo_gelu(dtype x)
{
    return (dtype)0.5 * x * ((dtype)1 + erf(x * (dtype)CUMO_M_SQRT1_2));
}

__host__ __device__ static inline dtype cumo_sinc(dtype x)
{
    return (x == 0) ? (dtype)1 : sin(x) / x;
}

// The approximation GPT-2 and the transformers after it were trained with.
__host__ __device__ static inline dtype cumo_gelu_tanh(dtype x)
{
    return (dtype)0.5 * x * ((dtype)1 + tanh((dtype)CUMO_M_SQRT_2_OVER_PI *
                                             (x + (dtype)CUMO_GELU_TANH_CUBIC * x * x * x)));
}

// x * sigmoid(x) as one division. Going through cumo_sigmoid rounds a second
// time. That moves the last bits, and the two forms disagree about where the
// tail reaches zero, so they are written apart.
__host__ __device__ static inline dtype cumo_silu(dtype x)
{
    return x / ((dtype)1 + exp(-x));
}

// 1 / (1 + exp(-x)) written so the exponent never takes a positive argument,
// which the plain spelling does: it overflows below -89 in single and answers
// a zero where the value is still a number. One exponential either way.
__host__ __device__ static inline dtype cumo_sigmoid(dtype x)
{
    dtype t = exp(-fabs(x));
    return (x < 0 ? t : (dtype)1) / ((dtype)1 + t);
}

// Not log1p(exp(x)): the sum is taken first here, which is a different number
// and the one the implementations this follows answer. Taken that way it
// reaches an infinity once exp does, where softplus is x to the last bit.
__host__ __device__ static inline dtype cumo_softplus(dtype x)
{
    dtype e = exp(x);
    return isinf(e) ? x : log((dtype)1 + e);
}

#endif // CUMO_FLOAT_MACRO_KERNEL_H
