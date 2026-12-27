//<% unless c_iter.include? 'robject' %>
void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_bit_iarray_stridx_t* a1, cumo_na_iarray_stridx_t* a2, cumo_na_indexer_t* indexer);
//<% end %>

//<% if from_robject? %>
static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    size_t  i;
    size_t  p1;
    char   *p2;
    ssize_t s1, s2;
    size_t *idx2;
    CUMO_BIT_DIGIT *a1;
    <%=dtype%> x;
    CUMO_BIT_DIGIT y;

    CUMO_INIT_COUNTER(lp, i);
    CUMO_INIT_PTR_BIT(lp, 0, a1, p1, s1);
    CUMO_INIT_PTR_IDX(lp, 1, p2, s2, idx2);
    idx2 = cumo_na_ndloop_host_index(lp, 1);
    if (idx2) {
        for (; i--;) {
            CUMO_GET_DATA_INDEX(p2,idx2,<%=dtype%>,x);
            y = <%=macro%>(x);
            CUMO_STORE_BIT(a1, p1, y); p1+=s1;
        }
    } else {
        for (; i--;) {
            CUMO_GET_DATA_STRIDE(p2,s2,<%=dtype%>,x);
            y = <%=macro%>(x);
            CUMO_STORE_BIT(a1, p1, y); p1+=s1;
        }
    }
}

static VALUE <%=c_func(:nodef)%>(VALUE self, VALUE obj);

// Runs once, with the view held. A view can leave gaps, so a kernel stores the
// values, all of which have been converted by then.
static void
<%=c_iter%>_view(cumo_na_loop_t *const lp)
{
    VALUE *args = (VALUE*)lp->opt_ptr;
    VALUE v;
    cumo_narray_t *na;

    CumoGetNArray(args[0], na);
    v = cumo_na_new(cT, CUMO_NA_NDIM(na), CUMO_NA_SHAPE(na));
    <%=c_func(:nodef)%>(v, args[1]);
    <%=c_func_of_own_type%>(args[0], cumo_na_last_of_repeated(args[0], v));
}

static VALUE
<%=c_func(:nodef)%>(VALUE self, VALUE obj)
{
    cumo_ndfunc_arg_in_t ain[2] = {{CUMO_OVERWRITE,0},{Qnil,0}};
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_FULL_LOOP_NIP|CUMO_NDF_HOST_WRITE, 2, 0, ain, 0 };
    cumo_ndfunc_t ndf_view = { <%=c_iter%>_view, CUMO_FULL_LOOP_NIP|CUMO_NDF_INDEXER_LOOP, 2, 0, ain, 0 };
    VALUE args[2] = {self, obj};
    cumo_narray_t *na;

    CumoGetNArray(self, na);
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T) {
        cumo_na_ndloop3(&ndf_view, args, 2, self, obj);
    } else {
        cumo_na_ndloop(&ndf, 2, self, obj);
    }
    return self;
}
//<% else %>
static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    {
        cumo_na_bit_iarray_stridx_t a1 = cumo_na_make_bit_iarray_stridx(&lp->args[0]);
        cumo_na_iarray_stridx_t a2 = cumo_na_make_iarray_stridx(&lp->args[1]);
        cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

        <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&a2,&indexer);
    }
}


static VALUE
<%=c_func(:nodef)%>(VALUE self, VALUE obj)
{
    cumo_ndfunc_arg_in_t ain[2] = {{CUMO_OVERWRITE,0},{Qnil,0}};
    // The Bit side cannot be staged into a buffer by ndloop — a buffer copy
    // moves whole bytes — so INDEX_LOOP stays on and the kernel walks both
    // operands' own indices.
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ANY_ORDER, 2,0, ain,0};

    cumo_na_ndloop(&ndf, 2, self, obj);
    return self;
}
//<% end %>
