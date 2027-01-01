/*
  step.c
  Numerical Array Extension for Ruby
    (C) Copyright 2007,2013 by Masahiro TANAKA
*/
#include <ruby.h>
#include <math.h>

#include "cumo/narray.h"

#ifdef HAVE_FLOAT_H
#include <float.h>
#endif

#ifdef HAVE_IEEEFP_H
#include <ieeefp.h>
#endif

#ifndef DBL_EPSILON
#define DBL_EPSILON 2.2204460492503131e-16
#endif

void
cumo_na_step_array_index(VALUE obj, size_t ary_size,
                      size_t *plen, ssize_t *pbeg, ssize_t *pstep)
{
    size_t len;
    ssize_t beg=0, step=1;
    VALUE vbeg, vend, vstep;
    ssize_t end=ary_size;

    rb_arithmetic_sequence_components_t x;
    rb_arithmetic_sequence_extract(obj, &x);

    vstep = x.step;
    vbeg = x.begin;
    vend = x.end;

    if (RTEST(vbeg)) {
        beg = NUM2SSIZET(vbeg);
        if (beg<0) {
            beg += ary_size;
        }
    }
    if (RTEST(vend)) {
        end = NUM2SSIZET(vend);
        if (end<0) {
            end += ary_size;
        }
    }

    if (RTEST(vstep)) {
        step = NUM2SSIZET(vstep);
    } else {
        step = 1;
    }
    if (step>0) {
        if (!RTEST(vbeg)) {
            beg = 0;
        }
        if (!RTEST(vend)) {
            end = ary_size-1;
        }
        else if (RTEST(x.exclude_end)) {
            end--;
        }
        if (beg<=end) {
            len = (end-beg)/step+1;
        } else {
            len = 0;
        }
    } else if (step<0) {
        if (!RTEST(vbeg)) {
            beg = ary_size-1;
        }
        if (!RTEST(vend)) {
            end = 0;
        }
        else if (RTEST(x.exclude_end)) {
            end++;
        }
        if (beg>=end) {
            len = (beg-end)/(-step)+1;
        } else {
            len = 0;
        }
    } else {
        rb_raise( rb_eStandardError, "step must be non-zero" );
    }

    if (beg<0 || beg>=(ssize_t)ary_size ||
        end<0 || end>=(ssize_t)ary_size) {
        rb_raise( rb_eRangeError,
                  "beg=%"SZF"d,end=%"SZF"d is out of array size (%"SZF"u)",
                  beg, end, ary_size );
    }
    if (plen) *plen = len;
    if (pbeg) *pbeg = beg;
    if (pstep) *pstep = step;
}

// Arithmetic on these never rounds, which that on a BigDecimal can.
static inline bool
cumo_na_is_exact(VALUE v)
{
    return RB_INTEGER_TYPE_P(v) || RB_TYPE_P(v, T_RATIONAL);
}

// The length in doubles is off where they round a number.
static void
cumo_na_step_exact(VALUE vbeg, VALUE vend, VALUE vstep, bool excl, cumo_na_step_t *s)
{
    VALUE width, index, last;
    uint64_t bits;

    if (FIXNUM_P(vbeg) && FIXNUM_P(vend) && FIXNUM_P(vstep)) {
        int64_t beg = FIX2LONG(vbeg);
        int64_t step = FIX2LONG(vstep);
        int64_t w = FIX2LONG(vend) - beg;

        s->len = (step > 0 ? w < 0 : w > 0) ? 0 : (size_t)(w / step) + !(excl && w % step == 0);
        s->is_int = true;
        s->int_beg = beg;
        s->int_step = step;
        return;
    }
    width = rb_funcall(vend, '-', 1, vbeg);
    index = rb_funcall(width, rb_intern("div"), 1, vstep);
    if (excl && RTEST(rb_equal(rb_funcall(width, '%', 1, vstep), INT2FIX(0)))) {
        index = rb_funcall(index, '-', 1, INT2FIX(1));
    }
    if (RTEST(rb_funcall(index, '<', 1, INT2FIX(0)))) {
        s->len = 0;
        return;
    }
    s->len = NUM2SIZET(rb_funcall(index, '+', 1, INT2FIX(1)));

    if (!RB_INTEGER_TYPE_P(vbeg) || !RB_INTEGER_TYPE_P(vstep)) {
        return;
    }
    last = rb_funcall(rb_funcall(index, '*', 1, vstep), '+', 1, vbeg);
    s->is_int = cumo_na_integer_to_bits(vbeg, &s->int_beg) && cumo_na_integer_to_bits(last, &bits);
    // The low 64 bits of the step are enough, since the sums are in range.
    cumo_na_integer_to_bits(vstep, &s->int_step);
}

cumo_na_step_t
cumo_na_step_sequence(VALUE obj)
{
    cumo_na_step_t s = {0};
    VALUE vend, vstep;
    double dbeg, dend, dstep, dsize, err;

    rb_arithmetic_sequence_components_t x;
    rb_arithmetic_sequence_extract(obj, &x);

    vstep = RTEST(x.step) ? x.step : INT2FIX(1);
    vend = x.end;
    dbeg = NUM2DBL(x.begin);
    dstep = NUM2DBL(vstep);
    if (!RTEST(vend)) {
        rb_raise(rb_eArgError, "cannot determine length argument");
    }
    dend = NUM2DBL(vend);
    // Zero times an infinite step is a NaN, and only the first value is reached.
    if (isinf(dstep)) dstep = copysign(DBL_MAX, dstep);
    s.beg = dbeg;
    s.end = dend;
    s.step = dstep;
    s.rounds = fabs(dbeg) + fabs(dend) >= 9007199254740992.0;

    if (cumo_na_is_exact(x.begin) && cumo_na_is_exact(vstep) && vstep != INT2FIX(0) && isfinite(dend - dbeg)) {
        // Range#each counts from an Integer to any number.
        if (RB_INTEGER_TYPE_P(x.begin) && !RB_INTEGER_TYPE_P(vend) && rb_obj_is_kind_of(obj, rb_cRange)) {
            bool excl = RTEST(x.exclude_end);
            VALUE whole = rb_check_funcall(vend, excl ? rb_intern("ceil") : rb_intern("floor"), 0, NULL);
            vend = RB_INTEGER_TYPE_P(whole) ? whole : rb_dbl2big(excl ? ceil(dend) : floor(dend));
        }
        if (cumo_na_is_exact(vend)) {
            cumo_na_step_exact(x.begin, vend, vstep, RTEST(x.exclude_end), &s);
            s.is_exact = true;
            s.obj_beg = x.begin;
            s.obj_step = vstep;
            return s;
        }
    }

    err = (fabs(dbeg)+fabs(dend)+fabs(dend-dbeg))/fabs(dstep)*DBL_EPSILON;
    if (err>0.5) err=0.5;
    dsize = (dend-dbeg)/dstep;
    if (dsize < 0 || (dsize == 0 && RTEST(x.exclude_end))) {
        dsize = 0;
    } else {
        if (RTEST(x.exclude_end))
            dsize -= err;
        else
            dsize += err;
        dsize = floor(dsize) + 1;
    }
    if (isinf(dsize) || isnan(dsize)) {
        rb_raise(rb_eArgError, "not finite size");
    }
    s.len = dsize;
    return s;
}
