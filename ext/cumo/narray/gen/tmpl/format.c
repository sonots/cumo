static VALUE
format_<%=type_name%>(VALUE fmt, dtype* x)
{
<% if is_object %>
    if (NIL_P(fmt)) {
        VALUE v = rb_funcall(*x, cumo_id_to_s, 0);
        StringValue(v);
        return rb_str_new(RSTRING_PTR(v), RSTRING_LEN(v));
    }
<% else %>
    // fix-me
    char s[48];
    int n;

    if (NIL_P(fmt)) {
        n = m_sprintf(s,*x);
        return rb_str_new(s,n);
    }
<% end %>
    return rb_funcall(fmt, '%', 1, m_data_to_num(*x));
}

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    size_t  i;
    char   *p1, *p2;
    ssize_t s1, s2;
    size_t *idx1;
    dtype *x;
    VALUE y;
    VALUE fmt = lp->option;
    CUMO_INIT_COUNTER(lp, i);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    CUMO_INIT_PTR(lp, 1, p2, s2);
    //CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>");
    if (idx1) {
        for (; i--;) {
            x = (dtype*)(p1+*idx1); idx1++;
            y = format_<%=type_name%>(fmt, x);
            CUMO_SET_DATA_STRIDE(p2, s2, VALUE, y);
        }
    } else {
        for (; i--;) {
            x = (dtype*)p1;         p1+=s1;
            y = format_<%=type_name%>(fmt, x);
            CUMO_SET_DATA_STRIDE(p2, s2, VALUE, y);
        }
    }
}

/*
  <%=description%>
  @overload <%=name%>(format = nil)
    @param [String,nil] format  a format String#% applies to each element.
      nil, the default, uses the format of the class.
    @return [Cumo::RObject] array of formatted strings.
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *argv, VALUE self)
{
    VALUE fmt=Qnil;

    cumo_ndfunc_arg_in_t ain[2] = {{Qnil,0},{cumo_sym_option}};
    cumo_ndfunc_arg_out_t aout[1] = {{cumo_cRObject,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP_NIP|CUMO_NDF_HOST_READ, 2, 1, ain, aout };

    rb_scan_args(argc, argv, "01", &fmt);
    <% unless is_object %>
    CUMO_SHOW_SYNCHRONIZE_WARNING_ONCE("<%=name%>", "<%=type_name%>");
    <% end %>
    return cumo_na_ndloop(&ndf, 2, self, fmt);
}
