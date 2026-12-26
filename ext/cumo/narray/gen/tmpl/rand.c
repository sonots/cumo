<%
if is_int && !is_object
  if /Int64$/ =~ class_name
    rand_bit = 64
  else
    rand_bit = 32
  end
  m_rand = "m_rand(max,shift)"
  shift_def = "int shift;"
  shift_set = "shift = #{rand_bit-1} - msb_pos(max);"
  rand_type = "uint#{rand_bit}_t"
%>

#define HWID (sizeof(dtype)*4)

static int msb_pos(<%=rand_type%> a)
{
    int width = HWID;
    int pos = 0;
    <%=rand_type%> mask = (((dtype)1 << HWID)-1) << HWID;

    if (a==0) {return -1;}

    while (width) {
        if (a & mask) {
            pos += width;
        } else {
            mask >>= width;
        }
        width >>= 1;
        mask &= mask << width;
    }
    return pos;
}

/* generates a random number on [0,max) */
<% if rand_bit == 64 %>
inline static dtype m_rand(uint64_t max, int shift)
{
    uint64_t x;
    do {
        x = gen_rand32();
        x <<= 32;
        x |= gen_rand32();
        x >>= shift;
    } while (x >= max);
    return x;
}
<% else %>
inline static dtype m_rand(uint32_t max, int shift)
{
    uint32_t x;
    do {
        x = gen_rand32();
        x >>= shift;
    } while (x >= max);
    return x;
}
<% end %>
<%
elsif !acc_type.empty?
  m_rand = "m_rand(max)"
  shift_def = ""
  shift_set = ""
  rand_type = acc_type
else
  m_rand = "m_rand(max)"
  shift_def = ""
  shift_set = ""
  rand_type = "dtype"
end
# The type the upper bound is read in, which the kernel needs to keep a draw
# that rounds up to it out of the result.
high_type = acc_type.empty? ? "dtype" : acc_type
%>

typedef struct {
    dtype low;
    <%=rand_type%> max;
    <%=high_type%> high;
    u_int64_t seed;
} rand_opt_t;

<% unless is_object %>
void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_indexer_t* indexer, uint64_t seed, uint64_t offset, dtype low, <%=rand_type%> max, <%=high_type%> high, int shift);
void <%="cumo_#{c_iter}_stridx_kernel_launch"%>(cumo_na_iarray_stridx_t* a1, cumo_na_indexer_t* indexer, uint64_t seed, uint64_t offset, dtype low, <%=rand_type%> max, <%=high_type%> high, int shift);
<% end %>

<% if is_object %>
// Only a Float or an Integer bound can be compared with a draw, which goes
// through a Float, and stepped below without a conversion. A bound of any
// other kind is left as it was.
static inline int
<%=c_iter%>_real_p(dtype v)
{
    return RB_FLOAT_TYPE_P(v) || RB_INTEGER_TYPE_P(v);
}

// A draw that rounds up to the upper bound, which rand does not include,
// takes the largest Float below it instead, or low where even that is out of
// the range. That value carries the weight of every draw that rounded up to
// the bound, as it does on the device.
static dtype
<%=c_iter%>_value(dtype low, dtype max, dtype high, dtype top, int bounded)
{
    dtype x = m_add(<%=m_rand%>,low);

    if (bounded && m_ge(x,high)) {
        return top;
    }
    return x;
}
<% end %>

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    rand_opt_t *g;
    dtype    low;
    <%=rand_type%> max;
    <%=high_type%> high;
    <%=shift_def%>

    g = (rand_opt_t*)(lp->opt_ptr);
    low = g->low;
    max = g->max;
    high = g->high;
    <%=shift_set%>

    <% if is_object %>
    {
        size_t   i;
        char    *p1;
        ssize_t  s1;
        size_t  *idx1;
        dtype x;
        int bounded = <%=c_iter%>_real_p(low) && <%=c_iter%>_real_p(high) && m_lt(low, high);
        dtype top = low;

        if (bounded) {
            top = DBL2NUM(nextafter(NUM2DBL(high), -HUGE_VAL));
            if (m_lt(top, low)) {
                top = low;
            }
        }
        CUMO_INIT_COUNTER(lp, i);
        CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
        idx1 = cumo_na_ndloop_host_index(lp, 0);
        CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("<%=name%>", "<%=type_name%>");
        cumo_cuda_runtime_device_synchronize();
        if (idx1) {
            for (; i--;) {
                x = <%=c_iter%>_value(low, max, high, top, bounded);
                CUMO_SET_DATA_INDEX(p1,idx1,dtype,x);
            }
        } else {
            for (; i--;) {
                x = <%=c_iter%>_value(low, max, high, top, bounded);
                CUMO_SET_DATA_STRIDE(p1,s1,dtype,x);
            }
        }
    }
    <% else %>
    {
        cumo_na_indexer_t indexer = cumo_na_make_indexer(&lp->args[0]);
        int shift_arg = 0;
        <% if is_int %>
        shift_arg = shift;
        <% end %>

        uint64_t offset = cumo_cuda_rand_reserve_offset(indexer.total_size);

        if (cumo_na_loop_has_index(lp)) {
            cumo_na_iarray_stridx_t b1 = cumo_na_make_iarray_stridx(&lp->args[0]);
            <%="cumo_#{c_iter}_stridx_kernel_launch"%>(&b1,&indexer,g->seed,offset,low,max,high,shift_arg);
        } else {
            cumo_na_iarray_t a1 = cumo_na_make_iarray(&lp->args[0]);
            <%="cumo_#{c_iter}_kernel_launch"%>(&a1,&indexer,g->seed,offset,low,max,high,shift_arg);
        }
    }
    <% end %>
}


/*
  Generate uniformly distributed random numbers on self narray.
<% if is_int && !is_object %>
  @overload rand(high)
    @param [Numeric] high  upper exclusive boundary of random numbers.
    @return [Cumo::<%=class_name%>] self.
  @overload rand(low, high)
    @param [Numeric] low  lower inclusive boundary of random numbers.
    @param [Numeric] high  upper exclusive boundary of random numbers.
<% else %>
  @overload rand
    @return [Cumo::<%=class_name%>] self, filled from 0 up to 1, or up to 1+1i for complex types.
  @overload rand(high)
    @param [Numeric] high  upper exclusive boundary of random numbers.
    @return [Cumo::<%=class_name%>] self.
  @overload rand(low, high)
    @param [Numeric] low  lower inclusive boundary of random numbers.
    @param [Numeric] high  upper exclusive boundary of random numbers.
<% end %>
    @return [Cumo::<%=class_name%>] self.
  @example
    Cumo::DFloat.new(6).rand
    # => Cumo::DFloat#shape=[6]
    #    [0.600954, 0.483321, 0.97507, 0.0599206, 0.0541459, 0.203269]

    Cumo::DComplex.new(6).rand(5+5i)
    # => Cumo::DComplex#shape=[6]
    #    [3.00477+0.597399i, 2.4166+0.30171i, 4.87535+1.43536i, 0.299603+4.66121i, ...]

    Cumo::Int32.new(6).rand(2,5)
    # => Cumo::Int32#shape=[6]
    #    [3, 4, 2, 2, 4, 4]
*/
static VALUE
<%=c_func(-1)%>(int argc, VALUE *args, VALUE self)
{
    rand_opt_t g;
    VALUE v1=Qnil, v2=Qnil;
    <% unless acc_type.empty? %>
    // The span is read in float: half cannot hold one wider than 65504, and
    // subtracting the bounds in half would answer infinity for it.
    float high;
    <% else %>
    dtype high;
    <% end %>
    cumo_ndfunc_arg_in_t ain[1] = {{CUMO_OVERWRITE,0}};
    <% if is_object %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP, 1,0, ain,0};
    <% else %>
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP|CUMO_NDF_INDEXER_LOOP, 1,0, ain,0};
    <% end %>

    <% if is_int && !is_object %>
    rb_scan_args(argc, args, "11", &v1, &v2);
    if (v2==Qnil) {
        g.low = m_zero;
        g.max = high = m_num_to_data(v1);
    <% else %>
    rb_scan_args(argc, args, "02", &v1, &v2);
    if (v2==Qnil) {
        g.low = m_zero;
        if (v1==Qnil) {
            <% if is_complex %>
            g.max = high = c_new(1,1);
            <% elsif !acc_type.empty? %>
            g.max = high = <%=acc_one%>;
            <% else %>
            g.max = high = m_one;
            <% end %>
        } else {
            g.max = high = <%= acc_type.empty? ? 'm_num_to_data(v1)' : "(#{acc_type})NUM2DBL(v1)" %>;
        }
    <% end %>
    } else {
        g.low = m_num_to_data(v1);
        <% unless acc_type.empty? %>
        high = (<%=acc_type%>)NUM2DBL(v2);
        g.max = high - <%=to_acc%>(g.low);
        <% else %>
        high = m_num_to_data(v2);
        g.max = m_sub(high,g.low);
        <% end %>
    }
    <% if is_int && !is_object %>
    if (high <= g.low) {
        rb_raise(rb_eArgError,"high must be larger than low");
    }
    <% end %>
    g.high = high;
    g.seed = cumo_cuda_rand_seed();
    cumo_na_ndloop3(&ndf, &g, 1, self);
    return self;
}
