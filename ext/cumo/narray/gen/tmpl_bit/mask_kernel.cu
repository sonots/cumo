// The compaction is where's: the same partial count and block scan put every
// block's output at the right offset. Only the scatter differs -- it writes the
// position of the masked array's element rather than the flat index, so the
// result indexes that array's data.
<% ((0..opt_indexer_ndim).to_a << '').each do |idim| %>
__global__ void <%="cumo_bit_mask_scatter_kernel_dim#{idim}"%>(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, uint64_t cpb, size_t *out, cumo_na_bit_iarray_stridx_t val, cumo_na_indexer_t indexer, uint64_t *block_sums)
{
    cumo_bit_where_share_t s = cumo_bit_where_share(n, 0, cpb, block_sums);
    uint64_t off = s.off;
    uint64_t i0;

    for (i0 = s.start; i0 < s.end; i0 += blockDim.x) {
        uint64_t i = i0 + threadIdx.x;
        CUMO_BIT_DIGIT x = 0;
        uint64_t total;
        uint64_t pre;

        if (i < s.end) {
            CUMO_LOAD_BIT(a, p + i, x);
        }
        pre = cumo_bit_block_exscan(x, &total);
        if (x && off + pre < s.lim) {
            cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
            out[off + pre] = cumo_na_bit_iarray_stridx_at_dim<%=idim%>(&val, &indexer);
        }
        off += total;
        __syncthreads();
    }
    // Position 0 can lie outside of a view, so this is that of its first element.
    cumo_na_indexer_set_dim<%=idim%>(&indexer, 0);
    for (off += threadIdx.x; off < s.lim; off += blockDim.x) {
        out[off] = cumo_na_bit_iarray_stridx_at_dim<%=idim%>(&val, &indexer);
    }
}
<% end %>

void cumo_bit_mask_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, size_t *out, cumo_na_bit_iarray_stridx_t *val, cumo_na_indexer_t *indexer, char *scratch)
{
    uint64_t *block_sums = (uint64_t*)scratch;
    uint64_t nchunks, cpb;
    uint64_t grid_dim = cumo_bit_where_split(n, &nchunks, &cpb);
    size_t block_dim = CUMO_BIT_CHUNK_BLOCK;

    <%= indexer_switch("cumo_bit_mask_scatter_kernel", "a,p,n,cpb,out,*val,*indexer,block_sums") %>
    cumo_cuda_runtime_check_kernel_launch();
}
