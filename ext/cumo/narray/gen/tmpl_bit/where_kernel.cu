// Compacts the indices of the one (or, inverted, zero) bits of the n that start
// at bit p of a, in ascending order: each block counts the hits of a contiguous
// range of chunks, one scan block turns the counts into output positions, and
// each block scatters its range from its position. The scan leaves the total in
// the scratch, and the caller reads it back to see whether the walk filled the
// room it was given.

// The scan kernel is one block, so it bounds the scratch the caller allocates
// and the sequential work it does itself.
#define CUMO_BIT_WHERE_MAX_BLOCKS 1024

// The scratch holds the totals of the ones and of the zeros, then the blocks'.
#define CUMO_BIT_WHERE_TOTALS 2

__global__ void cumo_bit_where_partial_kernel(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, uint64_t nchunks, uint64_t cpb, uint64_t *block_sums)
{
    uint64_t start = blockIdx.x * cpb;
    uint64_t end = (nchunks - start < cpb) ? nchunks : start + cpb;
    uint64_t cnt = 0;
    uint64_t c0, total;

    if (start > nchunks) { start = end = nchunks; }
    for (c0 = start; c0 < end; c0 += blockDim.x) {
        uint64_t c = c0 + threadIdx.x;
        if (c < end) {
            cnt += (uint64_t)__popc(cumo_bit_chunk(a, p, n, c, invert));
        }
    }
    cumo_bit_block_exscan(cnt, &total);
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x] = total;
    }
}

__global__ void cumo_bit_where_scan_kernel(uint64_t *block_sums, uint64_t nblocks, uint64_t *total_out)
{
    uint64_t acc = 0;
    uint64_t t0;

    for (t0 = 0; t0 < nblocks; t0 += blockDim.x) {
        uint64_t t = t0 + threadIdx.x;
        uint64_t v = (t < nblocks) ? block_sums[t] : 0;
        uint64_t total;
        uint64_t pre = cumo_bit_block_exscan(v, &total);
        if (t < nblocks) {
            block_sums[t] = acc + pre;
        }
        acc += total;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *total_out = acc;
    }
}

// The scatter takes an element per lane rather than a chunk, so that the lanes
// that do write land next to each other. A thread that owned a whole chunk wrote
// a run of its own, which put the lanes of a warp a run apart.
__global__ void cumo_bit_where_scatter_kernel(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, uint64_t nchunks, uint64_t cpb, char *out, size_t elmsz, uint64_t cap, uint64_t *block_sums)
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
            if (invert) x = !x;
        }
        pre = cumo_bit_block_exscan(x, &total);
        if (x && off + pre < cap) {
            cumo_bit_store_index(out, elmsz, off + pre, i);
        }
        off += total;
        __syncthreads();
    }
}

char *cumo_bit_where_scratch_new(void)
{
    return cumo_cuda_runtime_malloc((CUMO_BIT_WHERE_TOTALS + CUMO_BIT_WHERE_MAX_BLOCKS) * sizeof(uint64_t));
}

// Launches the count and the scan, and says how the scatter after them has to
// split the bits: into how many blocks, and how many chunks each takes.
static uint64_t
cumo_bit_where_count_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, char *scratch, uint64_t *nchunks, uint64_t *cpb)
{
    uint64_t *totals = (uint64_t*)scratch;
    uint64_t *block_sums = totals + CUMO_BIT_WHERE_TOTALS;
    uint64_t nblocks;

    *nchunks = (n + CUMO_NB - 1) / CUMO_NB;
    nblocks = (*nchunks + CUMO_BIT_CHUNK_BLOCK - 1) / CUMO_BIT_CHUNK_BLOCK;
    if (nblocks > CUMO_BIT_WHERE_MAX_BLOCKS) nblocks = CUMO_BIT_WHERE_MAX_BLOCKS;
    *cpb = (*nchunks + nblocks - 1) / nblocks;
    cumo_bit_where_partial_kernel<<<nblocks, CUMO_BIT_CHUNK_BLOCK, 0, cumo_cuda_stream()>>>(a,p,n,invert,*nchunks,*cpb,block_sums);
    cumo_bit_where_scan_kernel<<<1, CUMO_BIT_CHUNK_BLOCK, 0, cumo_cuda_stream()>>>(block_sums,nblocks,totals+invert);
    return nblocks;
}

void cumo_bit_where_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, char *out, size_t elmsz, uint64_t cap, char *scratch)
{
    uint64_t *block_sums = (uint64_t*)scratch + CUMO_BIT_WHERE_TOTALS;
    uint64_t nchunks, cpb;
    uint64_t nblocks = cumo_bit_where_count_launch(a, p, n, invert, scratch, &nchunks, &cpb);

    cumo_bit_where_scatter_kernel<<<nblocks, CUMO_BIT_CHUNK_BLOCK, 0, cumo_cuda_stream()>>>(a,p,n,invert,nchunks,cpb,out,elmsz,cap,block_sums);
    cumo_cuda_runtime_check_kernel_launch();
}
