<% if is_int && !is_object %>
// A double holds the ends and the points between them up to 2**53. Past that,
// take the step as a quotient and a remainder.
static bool
<%=c_func%>_exact(seq_opt_t *g, VALUE x1, VALUE x2, size_t n)
{
    uint64_t end, width, d = n > 1 ? n-1 : 1;
    int beg_fits, end_fits;
    bool down;

    if (fabs(g->beg) < 9007199254740992.0 && fabs(g->end) < 9007199254740992.0) {
        return false;
    }
    beg_fits = cumo_na_integer_to_bits(x1, &g->int_beg);
    end_fits = cumo_na_integer_to_bits(x2, &end);
    g->is_signed = <%= type_name == "uint64" ? "beg_fits < 0 || end_fits < 0" : "true" %>;
    if (!beg_fits || !end_fits || (g->is_signed && (beg_fits == 2 || end_fits == 2))) {
        return false;
    }
    // rem * i has to stay within 64 bits
    if (d >> 32) {
        return false;
    }
    down = g->is_signed ? (int64_t)end < (int64_t)g->int_beg : end < g->int_beg;
    width = down ? g->int_beg - end : end - g->int_beg;
    g->int_step = width / d;
    g->rem = width % d;
    g->den = d;
    if (down) {
        g->int_step = 0 - g->int_step;
        if (g->rem) {
            g->int_step--;
            g->rem = d - g->rem;
        }
    }
    return true;
}
<% end %>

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
<% if is_int && !is_object %>
    g.exact = <%=c_func%>_exact(&g, x1, x2, CUMO_RNARRAY_SIZE(self));
<% end %>
    return <%=find_tmpl("seq").c_func%>_fill(self, &g);
}
