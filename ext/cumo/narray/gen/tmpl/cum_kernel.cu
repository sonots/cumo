<% unless type_name == 'robject' %>
<% widen = !acc_type.empty? && name == 'cumsum' %>
<% cum_t = widen ? acc_type : 'dtype' %>
<% if widen %>

// A running sum in the element type stops moving once the partial outgrows it,
// so the scan carries the accumulator type and each element is rounded as it is
// written.
struct <%="cumo_thrust_#{name}_widen"%>
{
    __host__ __device__ <%=acc_type%> operator()(dtype x) const { return <%=to_acc%>(x); }
};

struct <%="cumo_thrust_#{name}_narrow"%>
{
    __host__ __device__ dtype operator()(<%=acc_type%> x) const { return <%=from_acc%>(x); }
};
<% end %>
<% flagged = is_complex && name == 'cumprod' %>
<% if flagged %>

// (Inf + 0i) * (1 + 0i) has a NaN in it, so instead of a 1 the scan carries
// whether it has met a number. The type is in the name so that the two complex
// types do not define one struct with two sizes.
struct <%="cumo_#{type_name}_#{name}_part"%>
{
    dtype value;
    int met;
};

struct <%="cumo_#{type_name}_#{name}_skip_nan"%>
{
    __host__ __device__ <%="cumo_#{type_name}_#{name}_part"%> operator()(dtype x) const
    {
        <%="cumo_#{type_name}_#{name}_part"%> part = {x, 1};
        if (!not_nan(x)) { part.value = m_one; part.met = 0; }
        return part;
    }
};

struct <%="cumo_#{type_name}_#{name}_value"%>
{
    __host__ __device__ dtype operator()(<%="cumo_#{type_name}_#{name}_part"%> x) const { return x.value; }
};

struct <%="cumo_#{type_name}_#{name}_met"%>
{
    using first_argument_type  = <%="cumo_#{type_name}_#{name}_part"%>;
    using second_argument_type = <%="cumo_#{type_name}_#{name}_part"%>;
    using result_type          = <%="cumo_#{type_name}_#{name}_part"%>;
    __host__ __device__ result_type operator()(result_type x, result_type y) const
    {
        if (!x.met) { return y; }
        if (y.met) { m_<%=name%>(x.value, y.value); }
        return x;
    }
};
<% elsif is_float %>

// A scan writes its first element as it is, and a partial can become NaN on its
// own, as Inf - Inf does. So a NaN is replaced before the scan by the number
// that changes nothing, as sum and prod do, rather than looked for in it.
struct <%="cumo_#{type_name}_#{name}_skip_nan"%>
{
    __host__ __device__ <%=cum_t%> operator()(dtype x) const
    {
        return not_nan(x) ? <%= widen ? "#{to_acc}(x)" : "x" %> : <%= name == 'cumsum' ? acc_zero : 'm_one' %>;
    }
};
<% end %>

<% (is_float ? ["","_nan"] : [""]).each do |j| %>
<% map, op, unmap = nil, "cumo_thrust_#{name}", nil %>
<% map, unmap = "#{op}_widen", "#{op}_narrow" if widen %>
<% map = "cumo_#{type_name}_#{name}_skip_nan" if j == "_nan" %>
<% op, unmap = "cumo_#{type_name}_#{name}_met", "cumo_#{type_name}_#{name}_value" if j == "_nan" && flagged %>
<% src = ->(it) { map ? "thrust::make_transform_iterator(#{it}, #{map}())" : it } %>
<% dst = unmap ? "thrust::make_transform_output_iterator(result, #{unmap}())" : "result" %>

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

<% if j == "" %>
// Which row an element belongs to. A scan by key needs one of these per
// element, and it is what lets every row go in a single launch.
struct <%="cumo_thrust_#{name}_row"%>
{
    uint64_t row_len;
    __host__ __device__ uint64_t operator()(uint64_t i) const { return i / row_len; }
};

// base[i * step] as an iterator, so an operand that walks one stride is scanned
// where it lies however it walks. A flat operand takes the plain pointer
// instead, which is what lets thrust read it wide.
struct <%="cumo_thrust_#{name}_stride"%>
{
    int64_t step;
    __host__ __device__ int64_t operator()(int64_t i) const { return i * step; }
};

typedef thrust::transform_iterator<<%="cumo_thrust_#{name}_stride"%>,
        thrust::counting_iterator<int64_t> > <%="cumo_#{type_name}_#{name}_step_it"%>;
typedef thrust::permutation_iterator<thrust::device_ptr<dtype>,
        <%="cumo_#{type_name}_#{name}_step_it"%> > <%="cumo_#{type_name}_#{name}_strided_it"%>;

static <%="cumo_#{type_name}_#{name}_strided_it"%>
<%="cumo_#{type_name}_#{name}_strided"%>(dtype* base, int64_t step)
{
    <%="cumo_thrust_#{name}_stride"%> at;
    at.step = step;
    return thrust::make_permutation_iterator(
            thrust::device_pointer_cast(base),
            thrust::make_transform_iterator(thrust::make_counting_iterator<int64_t>(0), at));
}

// An operand no single stride reaches is copied into a buffer laid out end to
// end, and put back afterwards, which is two passes over the data against one
// launch a row. The address is taken with the accessor for the rank at hand:
// the general one divides by a run time extent per axis per element, and that
// costs more than the copy it is paying for.
<% ((0..opt_indexer_ndim).to_a << '').each do |idim| %>
__global__ void <%="cumo_#{type_name}_#{name}_gather_kernel_dim#{idim}"%>(cumo_na_iarray_stridx_t a, cumo_na_indexer_t indexer, dtype* buf) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
        buf[i] = *(dtype*)cumo_na_iarray_stridx_at_dim<%=idim%>(&a, &indexer);
    }
}

__global__ void <%="cumo_#{type_name}_#{name}_scatter_kernel_dim#{idim}"%>(cumo_na_iarray_stridx_t a, cumo_na_indexer_t indexer, const dtype* buf) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        cumo_na_indexer_set_dim<%=idim%>(&indexer, i);
        *(dtype*)cumo_na_iarray_stridx_at_dim<%=idim%>(&a, &indexer) = buf[i];
    }
}
<% end %>

// An operand laid out column by column, which a transposed view is and so is
// a contiguous array scanned down axis 0, has each thread a row apart from the
// next when it is walked in the order of the rows, so none of their accesses
// combine. A tile reads or writes it along its columns instead, and the buffer
// along its rows.
__global__ void <%="cumo_#{type_name}_#{name}_gather_transpose_kernel"%>(const char *src, dtype* buf, uint64_t rows, uint64_t cols)
{
    CUMO_TRANSPOSE_TILE_DECL(dtype, tile);

    CUMO_TRANSPOSE_TILE_LOOP(tile, rows, cols,
        *(const dtype*)(src + cumo_tile_src * sizeof(dtype)),
        buf[cumo_tile_dst] = cumo_tile_val;
    );
}

// The same walk the other way round: the buffer is the rows-by-cols array read
// along its columns, and the operand the cols-by-rows one written along its
// rows, so the launch swaps the two extents.
__global__ void <%="cumo_#{type_name}_#{name}_scatter_transpose_kernel"%>(const dtype* buf, char *dst, uint64_t rows, uint64_t cols)
{
    CUMO_TRANSPOSE_TILE_DECL(dtype, tile);

    CUMO_TRANSPOSE_TILE_LOOP(tile, rows, cols,
        buf[cumo_tile_src],
        *(dtype*)(dst + cumo_tile_dst * sizeof(dtype)) = cumo_tile_val;
    );
}

static int
<%="cumo_#{type_name}_#{name}_is_transpose"%>(cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* indexer)
{
    return CUMO_TRANSPOSE_TILE_FITS(indexer) &&
        CUMO_SDX_IS_STRIDE(a->stridx[0]) && CUMO_SDX_IS_STRIDE(a->stridx[1]) &&
        CUMO_SDX_GET_STRIDE(a->stridx[0]) == (ssize_t)sizeof(dtype) &&
        CUMO_SDX_GET_STRIDE(a->stridx[1]) == (ssize_t)(sizeof(dtype) * indexer->shape[0]);
}

static void
<%="cumo_#{type_name}_#{name}_gather_launch"%>(cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* indexer, dtype* buf,
        size_t grid_dim, size_t block_dim)
{
    if (<%="cumo_#{type_name}_#{name}_is_transpose"%>(a, indexer)) {
        CUMO_TRANSPOSE_LAUNCH(<%="cumo_#{type_name}_#{name}_gather_transpose_kernel"%>,
                              indexer->shape[0], indexer->shape[1], (const char*)a->ptr, buf);
        return;
    }
    <%= indexer_switch("cumo_#{type_name}_#{name}_gather_kernel", "*a, *indexer, buf") %>
}

static void
<%="cumo_#{type_name}_#{name}_scatter_launch"%>(cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* indexer, const dtype* buf,
        size_t grid_dim, size_t block_dim)
{
    if (<%="cumo_#{type_name}_#{name}_is_transpose"%>(a, indexer)) {
        CUMO_TRANSPOSE_LAUNCH(<%="cumo_#{type_name}_#{name}_scatter_transpose_kernel"%>,
                              indexer->shape[1], indexer->shape[0], buf, (char*)a->ptr);
        return;
    }
    <%= indexer_switch("cumo_#{type_name}_#{name}_scatter_kernel", "*a, *indexer, buf") %>
}

// Reusing the macro keeps the operator identical to numo's, including how it
// carries a NaN. What does change is the association: a parallel scan
// does not add strictly left to right, so a float result can differ in the
// last ulp, the same way sum already does.
struct <%="cumo_thrust_#{name}"%>
{
    using first_argument_type  = <%=cum_t%>;
    using second_argument_type = <%=cum_t%>;
    using result_type          = <%=cum_t%>;
    __host__ __device__ <%=cum_t%> operator()(<%=cum_t%> x, <%=cum_t%> y) const { m_<%=name%>(x,y); return x; }
};
<% end %>


// Nothing may reach the C caller: it has no handler, so an escaping exception
// is std::terminate. The status goes back instead and the caller raises.
// Every row in one call, so a loop over many rows costs no more launches than
// one row does. The key tells the scan where each row ends.
template<typename Iterator1, typename Iterator2>
static cudaError_t <%="cumo_#{type_name}_#{name}#{j}_scan_by_key"%>(Iterator1 first, Iterator1 last, Iterator2 result, uint64_t row_len)
{
    cumo_cuda_cub_prime_ptx_version();
    cumo_thrust_pool_allocator alloc;
    <%="cumo_thrust_#{name}_row"%> row = {row_len};
    auto keys = thrust::make_transform_iterator(thrust::make_counting_iterator<uint64_t>(0), row);
    try {
        thrust::inclusive_scan_by_key(CUMO_THRUST_PAR(alloc).on(cumo_cuda_stream()),
            keys, keys + (last - first), <%=src.("first")%>, <%=dst%>,
            thrust::equal_to<uint64_t>(), <%=op%>());
    } catch (const thrust::system_error& e) {
        return (cudaError_t)e.code().value();
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    } catch (...) {
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}

template<typename Iterator1, typename Iterator2>
static cudaError_t <%="cumo_#{type_name}_#{name}#{j}_scan"%>(Iterator1 first, Iterator1 last, Iterator2 result)
{
    cumo_cuda_cub_prime_ptx_version();
    cumo_thrust_pool_allocator alloc;
    try {
        thrust::inclusive_scan(CUMO_THRUST_PAR(alloc).on(cumo_cuda_stream()),
            <%=src.("first")%>, <%=src.("last")%>, <%=dst%>, <%=op%>());
    } catch (const thrust::system_error& e) {
        return (cudaError_t)e.code().value();
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    } catch (...) {
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}

// One row needs no key, and the key costs a division an element.
template<typename Iterator1, typename Iterator2>
static cudaError_t <%="cumo_#{type_name}_#{name}#{j}_scan_rows"%>(Iterator1 first, Iterator2 result, uint64_t total, uint64_t row_len)
{
    if (row_len == total) {
        return <%="cumo_#{type_name}_#{name}#{j}_scan"%>(first, first + total, result);
    }
    return <%="cumo_#{type_name}_#{name}#{j}_scan_by_key"%>(first, first + total, result, row_len);
}

template<typename Iterator1>
static cudaError_t <%="cumo_#{type_name}_#{name}#{j}_scan_into"%>(Iterator1 first, dtype* out, int64_t step_out, uint64_t total, uint64_t row_len)
{
    if (step_out == 1) {
        return <%="cumo_#{type_name}_#{name}#{j}_scan_rows"%>(first, thrust::device_pointer_cast(out), total, row_len);
    }
    return <%="cumo_#{type_name}_#{name}#{j}_scan_rows"%>(first, <%="cumo_#{type_name}_#{name}_strided"%>(out, step_out), total, row_len);
}

#if defined(__cplusplus)
extern "C" {
#if 0
} /* satisfy cc-mode */
#endif
#endif

cudaError_t <%="cumo_#{type_name}_#{name}#{j}_batched_kernel_launch"%>(
        cumo_na_iarray_stridx_t* a_in, cumo_na_iarray_stridx_t* a_out,
        cumo_na_indexer_t* indexer, uint64_t row_len, ssize_t step_in, ssize_t step_out)
{
    uint64_t total = indexer->total_size;
    size_t grid_dim, block_dim;
    dtype *buf_in, *buf_out, *tmp = 0;
    int scatter_back = (step_out == 0);
    cudaError_t status;

    if (total == 0) { return cudaSuccess; }
    grid_dim = cumo_get_grid_dim(total);
    block_dim = cumo_get_block_dim(total);

    // One buffer covers whichever side no single stride reaches: the gather
    // fills it, the scan may read and write it in place, and the scatter empties
    // it. Two of them would put three copies of the array on the device where
    // the loop this replaces held one row.
    buf_in = (dtype*)a_in->ptr;
    buf_out = (dtype*)a_out->ptr;
    if (step_in == 0 || scatter_back) {
        tmp = (dtype*)cumo_cuda_runtime_malloc(sizeof(dtype) * total);
        if (step_in == 0) {
            <%="cumo_#{type_name}_#{name}_gather_launch"%>(a_in, indexer, tmp, grid_dim, block_dim);
            cumo_check_launch_holding(tmp);
            buf_in = tmp;
            step_in = 1;
        }
        if (scatter_back) { buf_out = tmp; step_out = 1; }
    }

    if (step_in == 1) {
        status = <%="cumo_#{type_name}_#{name}#{j}_scan_into"%>(
                thrust::device_pointer_cast(buf_in), buf_out, step_out, total, row_len);
    } else {
        status = <%="cumo_#{type_name}_#{name}#{j}_scan_into"%>(
                <%="cumo_#{type_name}_#{name}_strided"%>(buf_in, step_in), buf_out, step_out, total, row_len);
    }
    cumo_check_status_holding(status, tmp);

    if (scatter_back) {
        <%="cumo_#{type_name}_#{name}_scatter_launch"%>(a_out, indexer, tmp, grid_dim, block_dim);
        cumo_check_launch_holding(tmp);
    }
    if (tmp) { cumo_cuda_runtime_free((char*)tmp); }
    return cudaGetLastError();
}

<% end %>
<% end %>
