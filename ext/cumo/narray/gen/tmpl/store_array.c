//<% unless c_iter.include? 'robject' %>
void <%="cumo_#{c_iter}_index_kernel_launch"%>(char *p1, size_t *idx1, dtype* z, uint64_t n);
void <%="cumo_#{c_iter}_stride_kernel_launch"%>(char *p1, ssize_t s1, dtype* z, uint64_t n);
void <%="cumo_#{c_iter}_index_scalar_kernel_launch"%>(char *p1, size_t *idx1, dtype z, uint64_t n);
void <%="cumo_#{c_iter}_stride_scalar_kernel_launch"%>(char *p1, ssize_t s1, dtype z, uint64_t n);

//<% end %>

//<% if c_iter.include? 'robject' %>
// COLDFUNC keeps this call from slowing down the loop for the other values.
COLDFUNC static VALUE
store_step_add(VALUE before, VALUE step)
{
    return m_add(before,step);
}

static inline VALUE
store_step_object(const cumo_na_step_t *s, size_t c, VALUE before)
{
    if (!s->is_exact) {
        return m_from_double(cumo_na_step_value(s,c));
    }
    if (s->is_int) {
        uint64_t v = cumo_na_step_bits(s,c);
        return s->beg + s->step * c < 4611686018427387904.0 ? m_from_int64((int64_t)v) : m_from_uint64(v);
    }
    return c == 0 ? s->obj_beg : store_step_add(before,s->obj_step);
}
//<% end %>

static void
<%=c_iter%>(cumo_na_loop_t *const lp)
{
    size_t i, n;
    size_t i1, n1;
    VALUE  v1;
    char   *p1;
    size_t s1, *idx1;
    VALUE  x;
    bool   single;
    //<% unless c_iter.include? 'robject' %>
    double y;
    //<% end %>
    dtype  z;
    size_t c;
    cumo_na_step_t seq;

    CUMO_INIT_COUNTER(lp, n);
    CUMO_INIT_PTR_IDX(lp, 0, p1, s1, idx1);
    //<% if c_iter.include? 'robject' %>
    idx1 = cumo_na_ndloop_host_index(lp, 0);
    //<% end %>
    v1 = lp->args[1].value;
    i = 0;

    if (CumoIsNArray(v1)) {
        // shape[0] is how many elements the sub-narray offers at this row,
        // which is zero where it does not reach. The loop counter is the
        // destination length, so copying more would read past the row's end.
        i = lp->args[1].shape[0];
        if (i > n) {
            i = n;
        }
        if (i > 0) {
            CUMO_NDL_CNT(lp) = i;
            iter_<%=type_name%>_store_<%=type_name%>(lp);
            CUMO_NDL_CNT(lp) = n;
        }
        //<% if c_iter.include? 'robject' %>
        // The zero fill below walks from here. The kernel the other branch
        // launches takes the offset of the first element left to fill as an
        // argument instead, so advancing for it would count i twice.
        if (idx1) {
            idx1 += i;
        } else {
            p1 += s1 * i;
        }
        //<% end %>
        goto loop_end;
    }

    switch(TYPE(v1)) {
    case T_ARRAY:
        n1 = RARRAY_LEN(v1);
        break;
    case T_NIL:
        goto loop_end;
    default:
        n1 = 1;
    }

    //<% if c_iter.include? 'robject' %>
    {
        CUMO_SHOW_SYNCHRONIZE_FIXME_WARNING_ONCE("store_<%=name%>", "<%=type_name%>");
        cumo_cuda_runtime_device_synchronize();

        if (idx1) {
            for (i=i1=0; i1<n1 && i<n; i1++) {
                if (!cumo_na_store_rary_fetch(v1, i1, &x, &single)) break;
                if (!single && (rb_obj_is_kind_of(x, rb_cRange) || rb_obj_is_kind_of(x, rb_cArithSeq)))
                {
                    seq = cumo_na_step_sequence(x);
                    z = Qnil;
                    for (c=0; c<seq.len && i<n; c++,i++) {
                        z = store_step_object(&seq,c,z);
                        CUMO_SET_DATA_INDEX(p1, idx1, dtype, z);
                    }
                }
                else if (single || TYPE(x) != T_ARRAY) {
                    z = m_num_to_data(x);
                    CUMO_SET_DATA_INDEX(p1, idx1, dtype, z);
                    i++;
                }
            }
        } else {
            for (i=i1=0; i1<n1 && i<n; i1++) {
                if (!cumo_na_store_rary_fetch(v1, i1, &x, &single)) break;
                if (!single && (rb_obj_is_kind_of(x, rb_cRange) || rb_obj_is_kind_of(x, rb_cArithSeq)))
                {
                    seq = cumo_na_step_sequence(x);
                    z = Qnil;
                    for (c=0; c<seq.len && i<n; c++,i++) {
                        z = store_step_object(&seq,c,z);
                        CUMO_SET_DATA_STRIDE(p1, s1, dtype, z);
                    }
                }
                else if (single || TYPE(x) != T_ARRAY) {
                    z = m_num_to_data(x);
                    CUMO_SET_DATA_STRIDE(p1, s1, dtype, z);
                    i++;
                }
            }
        }
    }
    //<% else %>
    {
        // To copy ruby non-contiguous array values into cuda memory asynchronously, we do
        // 1. copy to contiguous heap memory
        // 2. copy to contiguous device memory
        // 3. launch kernel to copy the contiguous device memory into strided (or indexed) narray cuda memory
        // 4. free the contiguous device memory
        //
        // The staging buffer is held by a Ruby object rather than a plain local:
        // the conversion loop below raises for a value which is not a number,
        // and ndloop has no way to free a buffer it does not know about.
        VALUE  buf;
        dtype* host_z = RB_ALLOCV_N(dtype, buf, cumo_len(n));
        for (i=i1=0; i1<n1 && i<n; i1++) {
            if (!cumo_na_store_rary_fetch(v1, i1, &x, &single)) break;
            if (!single && (rb_obj_is_kind_of(x, rb_cRange) || rb_obj_is_kind_of(x, rb_cArithSeq)))
            {
                seq = cumo_na_step_sequence(x);
                for (c=0; c<seq.len && i<n; c++,i++) {
                    <% if %w[int64 uint64].include?(type_name) %>
                    if (seq.is_int) {
                        host_z[i] = (dtype)cumo_na_step_bits(&seq,c);
                        continue;
                    }
                    <% end %>
                    y = cumo_na_step_value(&seq,c);
                    host_z[i] = m_from_double(y);
                }
            }
            else if (single || TYPE(x) != T_ARRAY) {
                host_z[i] = m_num_to_data(x);
                i++;
            }
        }

        // Converting a value is Ruby, which can change the device.
        cumo_cuda_memory_before_use(lp->args[0].ptr, true);

        // A run of one element is contiguous too, though its step is zero.
        if (!idx1 && (s1 == sizeof(dtype) || n == 1)) {
            // optimization: Since p1 is contiguous, we skip creating another contiguous device memory
            //
            // host_z is pageable, so cudaMemcpyAsync only returns once it has
            // been copied into the driver's staging buffer and the buffer may
            // be released right away.
            cumo_cuda_runtime_check_status(
                cudaMemcpyAsync(p1,host_z,sizeof(dtype)*i,cudaMemcpyHostToDevice,cumo_cuda_stream()));
            cumo_cuda_runtime_note_device_write();
        } else {
            // n, not i: every row of the walk is n long, and a row that
            // converts fewer would otherwise ask for a size of its own.
            dtype *device_z = (dtype*)cumo_na_stage_pool_get(
                    (cumo_na_stage_pool_t*)(lp->opt_ptr), sizeof(dtype) * (n ? n : 1));
            cudaError_t status =
                cudaMemcpyAsync(device_z,host_z,sizeof(dtype)*i,cudaMemcpyHostToDevice,cumo_cuda_stream());
            if (status == cudaSuccess && i > 0) {
                if (idx1) {
                    <%="cumo_#{c_iter}_index_kernel_launch"%>(p1,idx1,device_z,i);
                } else {
                    <%="cumo_#{c_iter}_stride_kernel_launch"%>(p1,s1,device_z,i);
                }
            }
            cumo_cuda_runtime_check_status(status);
        }
        RB_ALLOCV_END(buf);
    }
    //<% end %>

 loop_end:
    z = m_zero;
    //<% if c_iter.include? 'robject' %>
    {
        if (idx1) {
            for (; i<n; i++) {
                CUMO_SET_DATA_INDEX(p1, idx1, dtype, z);
            }
        } else {
            for (; i<n; i++) {
                CUMO_SET_DATA_STRIDE(p1, s1, dtype, z);
            }
        }
    }
    //<% else %>
    {
        // i may exceed n when the sub-narray is longer than the destination;
        // n-i would then wrap around as size_t. numo's scalar loop is a no-op
        // in that case, so skip the launch instead.
        if (i < n) {
            if (idx1) {
                <%="cumo_#{c_iter}_index_scalar_kernel_launch"%>(p1,idx1+i,z,n-i);
            } else {
                <%="cumo_#{c_iter}_stride_scalar_kernel_launch"%>(p1+s1*i,s1,z,n-i);
            }
        }
    }
    //<% end %>
}

static VALUE
<%=c_func%>(VALUE self, VALUE rary)
{
    cumo_ndfunc_arg_in_t ain[2] = {{CUMO_OVERWRITE,0},{rb_cArray,0}};
    cumo_ndfunc_t ndf = {<%=c_iter%>, CUMO_FULL_LOOP, 2, 0, ain, 0};

    //<% if c_iter.include? 'robject' %>
    cumo_na_ndloop_store_rarray(&ndf, self, rary);
    //<% else %>
    cumo_na_ndloop_store_rarray(&ndf, self, rary);
    //<% end %>
    return self;
}
