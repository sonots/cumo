// The compaction is where's: the same partial count and block scan put every
// block's output at the right offset. Only the scatter differs -- it writes the
// position of the masked array's element rather than the flat index, so the
// result indexes that array's data.
<% ((0..opt_indexer_ndim).to_a << '').each do |idim| %>
__global__ void <%="cumo_bit_mask_scatter_kernel_dim#{idim}"%>(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, uint64_t nchunks, uint64_t cpb, size_t *out, cumo_na_bit_iarray_stridx_t val, cumo_na_indexer_t indexer, uint64_t cap, uint64_t *block_sums)
{
    uint64_t startc = blockIdx.x * cpb;
    uint64_t endc = (nchunks - startc < cpb) ? nchunks : startc + cpb;
    uint64_t off = block_sums[blockIdx.x];
    uint64_t start, end, i0;

    if (startc > nchunks) { startc = endc = nchunks; }
    start = startc * CUMO_NB;
    end = (endc * CUMO_NB < n) ? endc * CUMO_NB : n;
    for (i0 = start; i0 < end; i0 += blockDim.x) {
        uint64_t i = i0 + threadIdx.x;
        CUMO_BIT_DIGIT x = 0;
        uint64_t total;
        uint64_t pre;

        if (i < end) {
            CUMO_LOAD_BIT(a, p + i, x);
        }
        pre = cumo_bit_block_exscan(x, &total);
        if (x && off + pre < cap) {
            cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
            out[off + pre] = cumo_na_bit_iarray_stridx_at_dim<%=idim%>(&val, &indexer);
        }
        off += total;
        __syncthreads();
    }
}
<% end %>

void cumo_bit_mask_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, size_t *out, cumo_na_bit_iarray_stridx_t *val, cumo_na_indexer_t *indexer, uint64_t cap, char *scratch)
{
    uint64_t *block_sums = (uint64_t*)scratch + CUMO_BIT_WHERE_TOTALS;
    uint64_t nchunks, cpb;
    uint64_t grid_dim = cumo_bit_where_count_launch(a, p, n, 0, scratch, &nchunks, &cpb);
    size_t block_dim = CUMO_BIT_CHUNK_BLOCK;

    <%= indexer_switch("cumo_bit_mask_scatter_kernel", "a,p,n,nchunks,cpb,out,*val,*indexer,cap,block_sums") %>
    cumo_cuda_runtime_check_kernel_launch();
}
