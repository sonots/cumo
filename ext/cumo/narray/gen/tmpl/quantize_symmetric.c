void <%="cumo_#{c_iter}_kernel_launch"%>(char *px, char *pq, char *ps, uint64_t rows, uint64_t cols);

/*
  Quantizes self to 8-bit integers, one scale per row of the last axis.
  Each row is taken on its own: the scale is the largest magnitude in it over
  127, and the row is that scale's multiples, rounded to nearest with ties away
  from zero. A row of zeros gives a scale of zero and a row of zeros, which
  stands for the same values either way. A row holding an infinity or a NaN
  gives that in its scale and a row of zeros, since neither has a value 8 bits
  could stand for.
  @overload quantize_symmetric
  Returns new arrays: inplace! is not honoured.
  @return [Array] returns [quantized, scale], where quantized is a
    Cumo::Int8 shaped like self and scale is shaped like self without its last
    axis. The scale is the class the reduction accumulates in, which is
    Cumo::SFloat for the 16-bit classes and self's own otherwise.
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    VALUE cont, q, s;
    cumo_narray_t *nx;
    char *px, *pq, *ps;
    size_t shape[CUMO_NA_MAX_DIMENSION];
    size_t rows = 1, cols;
    int ndim, i;

    CUMO_CHECK_NARRAY_TYPE(self, cT, "self");
    cont = cumo_na_as_contiguous_array(self);
    // cumo_na_as_contiguous_array answers what dup gave it, which a class is
    // free to define.
    CUMO_CHECK_NARRAY_TYPE(cont, cT, "self");
    CumoGetNArray(cont, nx);
    ndim = nx->ndim;
    if (ndim < 1) {
        rb_raise(cumo_na_eShapeError, "quantize_symmetric needs an axis to run along");
    }
    // Reshaping an array xfrees its shape, and the Ruby below is free to do
    // that, so the shape the kernel is sized by is taken before any of it runs.
    // gcc 16 copies byte by byte for a memcpy of a few elements.
    memmove(shape, nx->shape, ndim * sizeof(size_t));
    cols = shape[ndim - 1];
    for (i = 0; i < ndim - 1; ++i) {
        rows *= shape[i];
    }

    /* The kernel reduces into the accumulator type, which is wider than the
     * element for the 16-bit classes, so the scale is that class and not cT. */
    q = cumo_na_new(cumo_cInt8, ndim, shape);
    s = cumo_na_new(<%=acc_class%>, ndim - 1, shape);
    /* A row with nothing in it is never reduced, so it has no scale of its own
     * to be written, and cumo_na_new does not clear what it hands out. */
    if (cols == 0 && rows > 0) {
        cumo_na_store(s, INT2FIX(0));
    }

    // Giving an array its buffer runs allocate, which is Ruby and free to take
    // the buffer of another or reshape it, so every array has its buffer before
    // any pointer is taken.
    cumo_na_arg_ready(cont, CUMO_NA_ARG_READ);
    cumo_na_arg_ready(q, CUMO_NA_ARG_WRITE);
    cumo_na_arg_ready(s, CUMO_NA_ARG_WRITE);
    px = cumo_na_arg_pointer_for_shape(cont, CUMO_NA_ARG_READ, "self", ndim, shape);
    pq = cumo_na_arg_pointer_for_shape(q, CUMO_NA_ARG_WRITE, "the quantized array", ndim, shape);
    ps = cumo_na_arg_pointer_for_shape(s, CUMO_NA_ARG_WRITE, "the scale", ndim - 1, shape);
    <%="cumo_#{c_iter}_kernel_launch"%>(px, pq, ps, (uint64_t)rows, (uint64_t)cols);
    RB_GC_GUARD(cont);

    return rb_assoc_new(q, s);
}
