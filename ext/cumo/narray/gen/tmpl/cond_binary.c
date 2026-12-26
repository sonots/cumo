<% unless type_name == 'robject' %>
void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_iarray_t* a2, cumo_na_bit_iarray_t* a3, cumo_na_indexer_t* indexer);
void <%="cumo_#{c_iter}_s_kernel_launch"%>(cumo_na_iarray_t* a1, dtype sv, cumo_na_bit_iarray_t* a3, cumo_na_indexer_t* indexer, int scalar_is_left);
<% end %>

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    <% if type_name == 'robject' %>
    {
        size_t  i;
        char   *p1, *p2;
        CUMO_BIT_DIGIT *a3;
        size_t  p3;
        ssize_t s1, s2, s3;
        dtype x, y;
        CUMO_BIT_DIGIT b;

        CUMO_INIT_COUNTER(lp, i);
        CUMO_INIT_PTR(lp, 0, p1, s1);
        CUMO_INIT_PTR(lp, 1, p2, s2);
        CUMO_INIT_PTR_BIT(lp, 2, a3, p3, s3);
        CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>");
        cumo_cuda_runtime_device_synchronize();
        for (; i--;) {
            CUMO_GET_DATA_STRIDE(p1,s1,dtype,x);
            CUMO_GET_DATA_STRIDE(p2,s2,dtype,y);
            b = (m_<%=name%>(x,y)) ? 1:0;
            CUMO_STORE_BIT(a3,p3,b);
            p3+=s3;
        }
    }
    <% else %>
    {
        cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
        cumo_na_iarray_t a2 = cumo_na_make_iarray(&lp->args[1]);
        cumo_na_bit_iarray_t a3 = cumo_na_make_bit_iarray(&lp->args[2]);
        cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

        <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&a2,&a3,&indexer);
    }
    <% end %>
}

<% unless type_name == 'robject' %>
// A Ruby numeric operand rides in through opt_ptr instead of being cast to a
// 0-dimensional array, which costs a kernel launch to fill. A numeric on the
// left arrives the same way, by way of coerce.
static void
<%=c_iter%>_s(cumo_na_loop_t *const lp)
{
    dtype sv = *(dtype*)(lp->opt_ptr);
    cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
    cumo_na_bit_iarray_t a3 = cumo_na_make_bit_iarray(&lp->args[1]);
    cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

    <%="cumo_#{c_iter}_s_kernel_launch"%>(&a1,sv,&a3,&indexer,0);
}

static void
<%=c_iter%>_s_left(cumo_na_loop_t *const lp)
{
    dtype sv = *(dtype*)(lp->opt_ptr);
    cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
    cumo_na_bit_iarray_t a3 = cumo_na_make_bit_iarray(&lp->args[1]);
    cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);

    <%="cumo_#{c_iter}_s_kernel_launch"%>(&a1,sv,&a3,&indexer,1);
}
<% end %>

static VALUE
<%=c_func%>_self(VALUE self, VALUE other)
{
    cumo_ndfunc_arg_in_t ain[2] = {{cT,0},{cT,0}};
    cumo_ndfunc_arg_out_t aout[1] = {{cumo_cBit,0}};
    <% if type_name == 'robject' %>
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_STRIDE_LOOP, 2, 1, ain, aout };
    <% else %>
    cumo_ndfunc_t ndf = { <%=c_iter%>, CUMO_STRIDE_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ANY_ORDER, 2, 1, ain, aout };

    {
        // coerce hands a numeric on the left over as a 0-dimensional array that
        // has not reached the device yet, so its value is still here to be read.
        // Only such an operand carries it, and looking for it on every array is
        // more than the lookup is worth.
        cumo_narray_t *na_self;
        VALUE num = Qnil;
        CumoGetNArray(self, na_self);
        if (CUMO_NA_NDIM(na_self) == 0) {
            num = rb_attr_get(self, cumo_id_pending_scalar);
        }
        if (!NIL_P(num) && CumoIsNArray(other)) {
            dtype sv = m_num_to_data(num);
            cumo_ndfunc_arg_in_t ain_s[1] = {{cT,0}};
            cumo_ndfunc_t ndf_s = { <%=c_iter%>_s_left, CUMO_STRIDE_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ANY_ORDER, 1, 1, ain_s, aout };
            return cumo_na_ndloop3(&ndf_s, &sv, 1, other);
        }
    }
    if (rb_obj_is_kind_of(other, rb_cNumeric)) {
        dtype sv = m_num_to_data(other);
        cumo_ndfunc_arg_in_t ain_s[1] = {{cT,0}};
        cumo_ndfunc_t ndf_s = { <%=c_iter%>_s, CUMO_STRIDE_LOOP|CUMO_NDF_INDEXER_LOOP|CUMO_NDF_ANY_ORDER, 1, 1, ain_s, aout };
        return cumo_na_ndloop3(&ndf_s, &sv, 1, self);
    }
    <% end %>

    return cumo_na_ndloop(&ndf, 2, self, other);
}

/*
  <%=description%>
  @overload <%=op_map%> other
    @param [Cumo::NArray,Numeric] other
    @return [Cumo::Bit]
*/
static VALUE
<%=c_func(1)%>(VALUE self, VALUE other)
{
    <% if is_object %>
    return <%=c_func%>_self(self, other);
    <% else %>
    VALUE klass, v;
    klass = cumo_na_upcast(rb_obj_class(self),rb_obj_class(other));
    if (klass==cT) {
        return <%=c_func%>_self(self, other);
    } else {
        v = rb_funcall(klass, cumo_id_cast, 1, self);
        return rb_funcall(v, <%=cumo_id_op%>, 1, other);
    }
    <% end %>
}
