<% if is_complex || is_object %>
typedef dtype seq_data_t;
<% else %>
typedef double seq_data_t;
<% end %>

<% unless is_object %>
<% layouts = [["", "cumo_na_iarray_t", "cumo_na_iarray_at_dim"], ["stridx_", "cumo_na_iarray_stridx_t", "cumo_na_iarray_stridx_at_dim"]] %>
<% layouts.each do |pfx, atype, at| %>
<% indexer_dims(pfx.empty?).each do |idim| %>
__global__ void <%="cumo_#{c_iter}_#{pfx}kernel_dim#{idim}"%>(<%=atype%> a1, cumo_na_indexer_t indexer, seq_data_t beg, seq_data_t step, size_t c, seq_data_t end, uint64_t end_at<%=", bool whole_step" if is_int%>)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
        seq_data_t v = i == end_at ? end : f_seq(beg,step,c+i<%=",whole_step" if is_int%>);
<% if type_name == 'uint64' %>
        // UInt64 is the one type the signed 64-bit step cannot carry on its
        // own: it wraps a negative start the way fill and cast do, but clamps
        // everything from 2**63 up, which UInt64 holds exactly.
        *(dtype*)<%=at%><%=idim%>(&a1, &indexer) = v < 0 ? (dtype)(int64_t)v : (dtype)v;
<% elsif is_int %>
        // f_seq answers a double for the integer types, and the device
        // saturates an out-of-range double where fill and cast wrap, so a
        // negative start collapsed to zero. A signed 64-bit step in between
        // keeps seq answering what they answer.
        *(dtype*)<%=at%><%=idim%>(&a1, &indexer) = (dtype)(int64_t)v;
<% else %>
        *(dtype*)<%=at%><%=idim%>(&a1, &indexer) = <%= is_complex ? "v" : "m_from_double(v)" %>;
<% end %>
    }
}
<% end %>
<% end %>

<% layouts.each do |pfx, atype, at| %>
void <%="cumo_#{c_iter}_#{pfx}kernel_launch"%>(<%=atype%>* a1, cumo_na_indexer_t* indexer, seq_data_t beg, seq_data_t step, size_t c, seq_data_t end, uint64_t end_at)
{
    size_t grid_dim = cumo_get_grid_dim(indexer->total_size);
    size_t block_dim = cumo_get_block_dim(indexer->total_size);
    <%= indexer_switch("cumo_#{c_iter}_#{pfx}kernel", "*a1,*indexer,beg,step,c,end,end_at#{",step == floor(step)" if is_int}", narrow: (%w[a1] if pfx.empty?)) %>
    cumo_cuda_runtime_check_kernel_launch();
}
<% end %>

<% if is_int %>
<% layouts.each do |pfx, atype, at| %>
<% indexer_dims(pfx.empty?).each do |idim| %>
__global__ void <%="cumo_#{c_iter}_exact_#{pfx}kernel_dim#{idim}"%>(<%=atype%> a1, cumo_na_indexer_t indexer, uint64_t beg, uint64_t step, uint64_t rem, uint64_t den, bool is_signed, size_t c)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
        uint64_t k = c + i;
        uint64_t v = beg + step * k;
        if (rem != 0) {
            v += rem * k / den;
            // rem and den round down, and the double path rounds toward zero
            if (is_signed && (int64_t)v < 0 && rem * k % den != 0) { ++v; }
        }
        *(dtype*)<%=at%><%=idim%>(&a1, &indexer) = (dtype)v;
    }
}
<% end %>
<% end %>

<% layouts.each do |pfx, atype, at| %>
void <%="cumo_#{c_iter}_exact_#{pfx}kernel_launch"%>(<%=atype%>* a1, cumo_na_indexer_t* indexer, uint64_t beg, uint64_t step, uint64_t rem, uint64_t den, bool is_signed, size_t c)
{
    size_t grid_dim = cumo_get_grid_dim(indexer->total_size);
    size_t block_dim = cumo_get_block_dim(indexer->total_size);
    <%= indexer_switch("cumo_#{c_iter}_exact_#{pfx}kernel", "*a1,*indexer,beg,step,rem,den,is_signed,c", narrow: (%w[a1] if pfx.empty?)) %>
    cumo_cuda_runtime_check_kernel_launch();
}
<% end %>
<% end %>
<% end %>
