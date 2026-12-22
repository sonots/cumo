/*
  The points of Cumo::NArray.linspace. The last one is x2 itself, since
  x1 + step * (n - 1) rounds.
*/
static VALUE
<%=c_func(3)%>(VALUE self, VALUE x1, VALUE step, VALUE x2)
{
    seq_opt_t g;

    g.beg = SEQ_NUM_TO_DATA(x1);
    g.step = SEQ_NUM_TO_DATA(step);
    g.end = SEQ_NUM_TO_DATA(x2);
    g.end_at = SEQ_END_AT(CUMO_RNARRAY_SIZE(self));
    return <%=find_tmpl("seq").c_func%>_fill(self, &g);
}
