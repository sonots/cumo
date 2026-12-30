// Compacts the indices of the one (or, inverted, zero) bits of the n that start
// at bit p of a, in ascending order: each block counts the ones of a contiguous
// range of chunks, one scan block turns the counts into output positions, and
// each block scatters its range from its position. The scan leaves the total
// after the positions, and the caller sizes the output with it in between.

// The scan kernel is one block, so it bounds the scratch the caller allocates
// and the sequential work it does itself.
#define CUMO_BIT_WHERE_MAX_BLOCKS 1024

__global__ void cumo_bit_where_partial_kernel(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, uint64_t nchunks, uint64_t cpb, uint64_t *block_sums)
{
    uint64_t start = blockIdx.x * cpb;
    uint64_t end = (nchunks - start < cpb) ? nchunks : start + cpb;
    uint64_t cnt = 0;
    uint64_t c0, total;

    if (start > nchunks) { start = end = nchunks; }
    for (c0 = start; c0 < end; c0 += blockDim.x) {
        uint64_t c = c0 + threadIdx.x;
        if (c < end) {
            cnt += (uint64_t)__popc(cumo_bit_chunk(a, p, n, c));
        }
    }
    cumo_bit_block_exscan(cnt, &total);
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x] = total;
    }
}

__global__ void cumo_bit_where_scan_kernel(uint64_t *block_sums, uint64_t nblocks)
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
        block_sums[nblocks] = acc;
    }
}

// The bits a block scatters, and the part of the output that is its to fill.
typedef struct {
    uint64_t start;
    uint64_t end;
    uint64_t off;
    uint64_t lim;
} cumo_bit_where_share_t;

__device__ static inline cumo_bit_where_share_t
cumo_bit_where_share(uint64_t n, int invert, uint64_t cpb, const uint64_t *block_sums)
{
    cumo_bit_where_share_t s;
    uint64_t span = cpb * CUMO_NB;

    s.start = blockIdx.x * span;
    if (s.start > n) { s.start = n; }
    s.end = (n - s.start < span) ? n : s.start + span;
    s.off = block_sums[blockIdx.x];
    s.lim = block_sums[blockIdx.x + 1];
    if (invert) {
        s.off = s.start - s.off;
        s.lim = s.end - s.lim;
    }
    return s;
}

// The scatter takes an element per lane rather than a chunk, so that the lanes
// that do write land next to each other. A thread that owned a whole chunk wrote
// a run of its own, which put the lanes of a warp a run apart.
//
// Ruby can have changed the bits since they were counted. The block still fills
// its share and nothing else, so no index is left as the pool had it.
__global__ void cumo_bit_where_scatter_kernel(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, uint64_t cpb, char *out, size_t elmsz, uint64_t *block_sums)
{
    cumo_bit_where_share_t s = cumo_bit_where_share(n, invert, cpb, block_sums);
    uint64_t off = s.off;
    uint64_t i0;

    for (i0 = s.start; i0 < s.end; i0 += blockDim.x) {
        uint64_t i = i0 + threadIdx.x;
        CUMO_BIT_DIGIT x = 0;
        uint64_t total;
        uint64_t pre;

        if (i < s.end) {
            CUMO_LOAD_BIT(a, p + i, x);
            if (invert) x = !x;
        }
        pre = cumo_bit_block_exscan(x, &total);
        if (x && off + pre < s.lim) {
            cumo_bit_store_index(out, elmsz, off + pre, i);
        }
        off += total;
        __syncthreads();
    }
    for (off += threadIdx.x; off < s.lim; off += blockDim.x) {
        cumo_bit_store_index(out, elmsz, off, 0);
    }
}

char *cumo_bit_where_scratch_new(void)
{
    return cumo_cuda_runtime_malloc((CUMO_BIT_WHERE_MAX_BLOCKS + 1) * sizeof(uint64_t));
}

// How many blocks walk n bits, and how many chunks each takes.
static uint64_t
cumo_bit_where_split(uint64_t n, uint64_t *nchunks, uint64_t *cpb)
{
    uint64_t nblocks;

    *nchunks = (n + CUMO_NB - 1) / CUMO_NB;
    nblocks = (*nchunks + CUMO_BIT_CHUNK_BLOCK - 1) / CUMO_BIT_CHUNK_BLOCK;
    if (nblocks > CUMO_BIT_WHERE_MAX_BLOCKS) nblocks = CUMO_BIT_WHERE_MAX_BLOCKS;
    *cpb = (*nchunks + nblocks - 1) / nblocks;
    return nblocks;
}

// Returns where in the scratch the number of ones will be.
uint64_t *cumo_bit_where_count_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, char *scratch)
{
    uint64_t *block_sums = (uint64_t*)scratch;
    uint64_t nchunks, cpb;
    uint64_t nblocks = cumo_bit_where_split(n, &nchunks, &cpb);

    cumo_bit_where_partial_kernel<<<nblocks, CUMO_BIT_CHUNK_BLOCK, 0, cumo_cuda_stream()>>>(a,p,n,nchunks,cpb,block_sums);
    cumo_bit_where_scan_kernel<<<1, CUMO_BIT_CHUNK_BLOCK, 0, cumo_cuda_stream()>>>(block_sums,nblocks);
    cumo_cuda_runtime_check_kernel_launch();
    return block_sums + nblocks;
}

void cumo_bit_where_kernel_launch(CUMO_BIT_DIGIT *a, size_t p, uint64_t n, int invert, char *out, size_t elmsz, char *scratch)
{
    uint64_t nchunks, cpb;
    uint64_t nblocks = cumo_bit_where_split(n, &nchunks, &cpb);

    cumo_bit_where_scatter_kernel<<<nblocks, CUMO_BIT_CHUNK_BLOCK, 0, cumo_cuda_stream()>>>(a,p,n,invert,cpb,out,elmsz,(uint64_t*)scratch);
    cumo_cuda_runtime_check_kernel_launch();
}
