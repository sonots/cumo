/*
  The points of Cumo::NArray.logspace. The last one is base**b itself, since
  a + step * (n - 1) rounds.
*/
static VALUE
<%=c_func(4)%>(VALUE self, VALUE a, VALUE step, VALUE b, VALUE base)
{
    logseq_opt_t g;

    g.beg = SEQ_NUM_TO_DATA(a);
    g.step = SEQ_NUM_TO_DATA(step);
    g.end = SEQ_NUM_TO_DATA(b);
    g.end_at = SEQ_END_AT(CUMO_RNARRAY_SIZE(self));
    return <%=find_tmpl("logseq").c_func%>_fill(self, &g, base);
}
