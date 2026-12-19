<% unless type_name == 'robject' %>

//<% if is_int and %w[divmod].include? name %>
#define cumo_check_intdivzero(y) \
    if ((y)==0) {                \
        *divzero = 1;            \
        continue;                \
    }
//<% else %>
#define cumo_check_intdivzero(y) {}
//<% end %>

<% indexer_dims(true).each do |idim| %>
__global__ void <%="cumo_#{c_iter}_kernel_dim#{idim}"%>(cumo_na_iarray_t a1, cumo_na_iarray_t a2, cumo_na_iarray_t a3, cumo_na_iarray_t a4, cumo_na_indexer_t indexer, int* divzero)
{
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
        char* p1 = cumo_na_iarray_at_dim<%=idim%>(&a1, &indexer);
        char* p2 = cumo_na_iarray_at_dim<%=idim%>(&a2, &indexer);
        char* p3 = cumo_na_iarray_at_dim<%=idim%>(&a3, &indexer);
        char* p4 = cumo_na_iarray_at_dim<%=idim%>(&a4, &indexer);
        // An operand that is inplace, or was converted for this call, lends its
        // buffer to the first output, so both are read before that is written.
        dtype x = *(dtype*)(p1);
        dtype y = *(dtype*)(p2);
        dtype a, b;
        cumo_check_intdivzero(y);
        m_<%=name%>(x,y,a,b);
        *(dtype*)(p3) = a;
        *(dtype*)(p4) = b;
    }
}
<% end %>

void <%="cumo_#{c_iter}_kernel_launch"%>(cumo_na_iarray_t* a1, cumo_na_iarray_t* a2, cumo_na_iarray_t* a3, cumo_na_iarray_t* a4, cumo_na_indexer_t* indexer, int* divzero)
{
    size_t grid_dim = cumo_get_grid_dim(indexer->total_size);
    size_t block_dim = cumo_get_block_dim(indexer->total_size);
    <%= indexer_switch("cumo_#{c_iter}_kernel", "*a1,*a2,*a3,*a4,*indexer,divzero", narrow: %w[a1 a2 a3 a4]) %>
    cumo_cuda_runtime_check_kernel_launch();
}
#undef cumo_check_intdivzero
<% end %>
