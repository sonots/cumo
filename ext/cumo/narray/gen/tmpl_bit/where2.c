static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    where_opt_t *g = (where_opt_t*)(lp->opt_ptr);
    CUMO_BIT_DIGIT *a;
    size_t p;
    size_t n = bit_where_bits(&lp->args[0], g->size, &a, &p);

    cumo_bit_where_kernel_launch(a,p,n,0,g->idx[0],g->elmsz,g->scratch);
    cumo_bit_where_kernel_launch(a,p,n,1,g->idx[1],g->elmsz,g->scratch);
}

/*
  Returns two index arrays.
  The first array contains index where the bit is one (true).
  The second array contains index where the bit is zero (false).
  @overload <%=op_map%>
    @return [Cumo::Int32,Cumo::Int64]*2 Int64 arrays if self has more than 2**31 elements.
*/
static VALUE
<%=c_func(0)%>(VALUE self)
{
    VALUE bits;
    where_run_t r;
    cumo_ndfunc_arg_in_t ain[1] = {{cT,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1, 0, ain, 0 };

    bits = bit_where_pack(self);
    bit_where_compact(&r, &ndf, bits, 0, bit_where_type(bits), 2);
    return rb_assoc_new(r.out[0],r.out[1]);
}
