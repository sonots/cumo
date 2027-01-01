// seq rounds its arguments to a float dtype first, as Numo does. linspace keeps
// the step in double, since HFloat cannot hold every width or a small step.
<% if is_complex || is_object %>
typedef dtype seq_data_t;
#define SEQ_NUM_TO_DATA(x)  m_num_to_data(x)
#define SEQ_NUM_TO_DTYPE(x) m_num_to_data(x)
<% else %>
typedef double seq_data_t;
#define SEQ_NUM_TO_DATA(x)  NUM2DBL(x)
#define SEQ_NUM_TO_DTYPE(x) <%= is_int ? "NUM2DBL(x)" : "#{to_acc}(m_num_to_data(x))" %>
<% end %>

typedef struct {
    seq_data_t beg;
    seq_data_t step;
    size_t count;
    seq_data_t end;
    size_t end_at;
<% if is_int && !is_object %>
    bool exact;
    bool is_signed;
    uint64_t int_beg;
    uint64_t int_step;
    uint64_t rem;
    uint64_t den;
<% end %>
} seq_opt_t;

#define SEQ_NO_END SIZE_MAX
#define SEQ_END_AT(n) ((n) > 1 ? (n)-1 : SEQ_NO_END)

<% if is_object %>
static inline VALUE
seq_object_at(VALUE beg, VALUE step, size_t i, VALUE end, size_t end_at)
{
    VALUE x = f_seq(beg,step,i);

    if (i == end_at && !RTEST(rb_equal(x,end))) {
        // end can be an Integer among Floats, so give it their class
        x = f_seq(end,step,0);
        if (!RTEST(rb_equal(x,end))) {
            x = end;
        }
    }
    return x;
}
<% else %>
void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_indexer_t* indexer, seq_data_t beg, seq_data_t step, size_t c, seq_data_t end, uint64_t end_at);
void <%="cumo_#{c_iter}_stridx_kernel_launch"%>(cumo_na_iarray_stridx_t* a1, cumo_na_indexer_t* indexer, seq_data_t beg, seq_data_t step, size_t c, seq_data_t end, uint64_t end_at);
<% if is_int %>
void <%="cumo_#{c_iter}_exact_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_indexer_t* indexer, uint64_t beg, uint64_t step, uint64_t rem, uint64_t den, bool is_signed, size_t c);
void <%="cumo_#{c_iter}_exact_stridx_kernel_launch"%>(cumo_na_iarray_stridx_t* a1, cumo_na_indexer_t* indexer, uint64_t beg, uint64_t step, uint64_t rem, uint64_t den, bool is_signed, size_t c);
<% end %>
<% end %>

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    seq_data_t beg, step;
    size_t c;
    seq_opt_t *g;

    g = (seq_opt_t*)(lp->opt_ptr);
    beg  = g->beg;
    step = g->step;
    c    = g->count;
    <% if is_object %>
    {
        size_t  i;
        char   *p1;
        ssize_t s1;
        size_t *idx1;
        dtype x;

        CUMO_INIT_COUNTER(lp, i);
        CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
        idx1 = cumo_na_ndloop_host_index(lp, 0);
        CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>");
        if (idx1) {
            for (; i--;) {
                x = seq_object_at(beg,step,c++,g->end,g->end_at);
                *(dtype*)(p1+*idx1) = x;
                idx1++;
            }
        } else {
            for (; i--;) {
                x = seq_object_at(beg,step,c++,g->end,g->end_at);
                *(dtype*)(p1) = x;
                p1 += s1;
            }
        }
        g->count = c;
    }
    <% else %>
    {
        cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

        if (cumo_na_loop_has_index(lp)) {
            cumo_na_iarray_stridx_t b1 = cumo_na_make_iarray_stridx(&lp->args[0]);
            <% if is_int %>
            if (g->exact) {
                <%="cumo_#{c_iter}_exact_stridx_kernel_launch"%>(&b1,&indexer,g->int_beg,g->int_step,g->rem,g->den,g->is_signed,c);
            } else
            <% end %>
            <%="cumo_#{c_iter}_stridx_kernel_launch"%>(&b1,&indexer,beg,step,c,g->end,g->end_at-c);
        } else {
            cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
            <% if is_int %>
            if (g->exact) {
                <%="cumo_#{c_iter}_exact_kernel_launch"%>(&a1,&indexer,g->int_beg,g->int_step,g->rem,g->den,g->is_signed,c);
            } else
            <% end %>
            <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&indexer,beg,step,c,g->end,g->end_at-c);
        }
        g->count += indexer.total_size;
    }
    <% end %>
}

static VALUE
<%=c_func%>_fill(VALUE self, seq_opt_t *g)
{
    cumo_ndfunc_arg_in_t ain[1] = {{CUMO_OVERWRITE,0}};
    <% if is_object %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP, 1,0, ain,0};
    <% else %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1,0, ain,0};
    <% end %>

    g->count = 0;
    cumo_na_ndloop3(&ndf, g, 1, self);
    return self;
}

/*
  Set linear sequence of numbers to self. The sequence is obtained from
     beg+i*step
  where i is 1-dimensional index.
  @overload seq(beg = 0, step = 1)
    @param [Numeric] beg  beginning of sequence. (default=0)
    @param [Numeric] step  step of sequence. (default=1)
    @return [Cumo::<%=class_name%>] self.
  @example
    Cumo::DFloat.new(6).seq(1,-0.25)
    # => Cumo::DFloat#shape=[6]
    #    [1, 0.75, 0.5, 0.25, 0, -0.25]

    Cumo::DComplex.new(5).seq(1,-0.25+0.25i)
    # => Cumo::DComplex#shape=[5]
    #    [1+0i, 0.75+0.25i, 0.5+0.5i, 0.25+0.75i, 0+1i]
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *args, VALUE self)
{
    seq_opt_t *g;
    VALUE vbeg=Qnil, vstep=Qnil;

    g = ALLOCA_N(seq_opt_t,1);
<% if is_complex || is_object %>
    g->beg = m_zero;
    g->step = m_one;
<% else %>
    g->beg = 0;
    g->step = 1;
<% end %>
    g->end = g->beg;
    g->end_at = SEQ_NO_END;
    rb_scan_args(argc, args, "02", &vbeg, &vstep);
<% if is_object %>
    vbeg = cumo_na_without_inplace(vbeg);
    vstep = cumo_na_without_inplace(vstep);
<% end %>
<% if is_int && !is_object %>
    {
        VALUE b = NIL_P(vbeg) ? INT2FIX(0) : cumo_na_one_element_to_num(vbeg);
        VALUE s = NIL_P(vstep) ? INT2FIX(1) : cumo_na_one_element_to_num(vstep);
        int beg_fits = cumo_na_integer_to_bits(b, &g->int_beg);
        int step_fits = cumo_na_integer_to_bits(s, &g->int_step);

        g->exact = <%= type_name == "uint64" ? "beg_fits && step_fits" : "abs(beg_fits) == 1 && abs(step_fits) == 1" %>;
        g->is_signed = false;
        g->rem = 0;
        g->den = 1;
    }
    if (g->exact) {
        return <%=c_func%>_fill(self, g);
    }
<% end %>
    if (vbeg!=Qnil) {g->beg = SEQ_NUM_TO_DTYPE(vbeg);}
    if (vstep!=Qnil) {g->step = SEQ_NUM_TO_DTYPE(vstep);}

    return <%=c_func%>_fill(self, g);
}
