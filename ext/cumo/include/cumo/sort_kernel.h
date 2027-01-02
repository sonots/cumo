#ifndef CUMO_SORT_KERNEL_H
#define CUMO_SORT_KERNEL_H

#include "cumo/narray_kernel.h"
#include "cumo/indexer.h"
#include "cumo/template_kernel.h"
#include <string.h>
#include <type_traits>
#include "cumo/types/half_def_kernel.h"
#include "cumo/types/bf16_def_kernel.h"

#include <cub/cub.cuh>
#include <cuda/std/tuple>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace {

// Where each row starts, so that the segmented sort needs no offsets array.
struct row_offset {
    int64_t row_len;
    __host__ __device__ __forceinline__ int64_t operator()(int64_t i) const { return i * row_len; }
};

inline auto row_begins(int64_t row_len) {
    return thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(0), row_offset{row_len});
}

inline auto row_ends(int64_t row_len) {
    return thrust::make_transform_iterator(thrust::counting_iterator<int64_t>(1), row_offset{row_len});
}

// The unsigned integer whose ascending order is the order sort wants for the
// float it comes from: negatives reversed and below the positives, -0.0 below
// +0.0, and every NaN above everything else whatever its sign. That last part
// is why a float cannot be its own key -- a radix sort puts a negative NaN
// first, and numo puts every NaN last.
template <typename Float> struct float_key;

// The same construction at three widths: a NaN takes the largest key, a
// negative value reverses, and a positive one has its sign bit set.
template <typename U>
__device__ static inline U order_key(U bits, U inf_bits) {
    const U sign = (U)1 << (sizeof(U) * 8 - 1);
    if ((U)(bits & (U)~sign) > inf_bits) return (U)~(U)0;
    return (bits & sign) ? (U)~bits : (U)(bits | sign);
}

template <> struct float_key<float> {
    typedef uint32_t type;
    __device__ static type of(float x) { return order_key<type>(__float_as_uint(x), 0x7f800000u); }
};

template <> struct float_key<cumo_half> {
    typedef uint16_t type;
    __device__ static type of(cumo_half x) { return order_key<type>(__half_as_ushort(x), 0x7c00u); }
};

// Below sm_80, __bfloat16_as_ushort is there only from CUDA 12.2 on, so the bits
// come out through memcpy.
template <> struct float_key<cumo_bfloat> {
    typedef uint16_t type;
    __device__ static type of(cumo_bfloat x) {
        uint16_t bits;
        memcpy(&bits, &x, sizeof(bits));
        return order_key<type>(bits, 0x7f80u);
    }
};

template <> struct float_key<double> {
    typedef uint64_t type;
    __device__ static type of(double x) { return order_key<type>((type)__double_as_longlong(x), 0x7ff0000000000000ull); }
};

template <typename Float>
__global__ void float_key_kernel(const Float* in, typename float_key<Float>::type* out, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = float_key<Float>::of(in[i]);
    }
}

// A key that also gives the float back, so that sort and median can sort the
// keys alone instead of the keys with the values. The usual order of the bits
// puts a negative NaN first; rotating every key down by the number of negative
// NaNs wraps them round to follow the positive ones, so every NaN is last.
template <typename U>
__device__ static inline U rotated_key(U bits, U inf_bits) {
    const U sign = (U)1 << (sizeof(U) * 8 - 1);
    const U neg_nans = (U)((U)(sign - 1) - inf_bits);
    return (U)(((bits & sign) ? (U)~bits : (U)(bits | sign)) - neg_nans);
}

template <typename U>
__device__ static inline U rotated_bits(U key, U inf_bits) {
    const U sign = (U)1 << (sizeof(U) * 8 - 1);
    const U neg_nans = (U)((U)(sign - 1) - inf_bits);
    const U k = (U)(key + neg_nans);
    return (k & sign) ? (U)(k & (U)~sign) : (U)~k;
}

template <typename Float> struct float_order;

template <> struct float_order<float> {
    typedef uint32_t type;
    __device__ static type key(float x) { return rotated_key<type>(__float_as_uint(x), 0x7f800000u); }
    __device__ static float value(type k) { return __uint_as_float(rotated_bits<type>(k, 0x7f800000u)); }
};

template <> struct float_order<cumo_half> {
    typedef uint16_t type;
    __device__ static type key(cumo_half x) { return rotated_key<type>(__half_as_ushort(x), 0x7c00u); }
    __device__ static cumo_half value(type k) { return __ushort_as_half(rotated_bits<type>(k, 0x7c00u)); }
};

template <> struct float_order<cumo_bfloat> {
    typedef uint16_t type;
    __device__ static type key(cumo_bfloat x) {
        uint16_t bits;
        memcpy(&bits, &x, sizeof(bits));
        return rotated_key<type>(bits, 0x7f80u);
    }
    __device__ static cumo_bfloat value(type k) {
        uint16_t bits = rotated_bits<type>(k, 0x7f80u);
        cumo_bfloat x;
        memcpy(&x, &bits, sizeof(bits));
        return x;
    }
};

template <> struct float_order<double> {
    typedef uint64_t type;
    __device__ static type key(double x) { return rotated_key<type>((type)__double_as_longlong(x), 0x7ff0000000000000ull); }
    __device__ static double value(type k) {
        type bits = rotated_bits<type>(k, 0x7ff0000000000000ull);
        double x;
        memcpy(&x, &bits, sizeof(bits));
        return x;
    }
};

template <typename Float>
__global__ void order_key_kernel(const Float* in, typename float_order<Float>::type* out, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = float_order<Float>::key(in[i]);
    }
}

template <typename Float>
__global__ void order_value_kernel(const typename float_order<Float>::type* in, Float* out, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = float_order<Float>::value(in[i]);
    }
}

// sort writes its answer back where it read it, so an in-place sort of a view
// backed by an index array has to address that array; the other two callers
// hand over an array they copied themselves and never do.
//
// The rank is a template argument rather than a field the kernel reads, so the
// address is a fixed number of multiplies instead of a divide by a run time
// extent per axis per element. rank_at<-1> is the one for ranks past those
// named here, which nothing reaches: the indexer stops at CUMO_NA_MAX_DIMENSION.
template <int NDIM> struct rank_at {
    __device__ static void set(cumo_na_indexer_t* ix, uint64_t i) { cumo_na_indexer_set_dim(ix, i); }
    __device__ static char* at(cumo_na_iarray_t* a, cumo_na_indexer_t* ix) { return cumo_na_iarray_at_dim(a, ix); }
    __device__ static char* at(cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* ix) { return cumo_na_iarray_stridx_at_dim(a, ix); }
};

#define CUMO_SORT_RANK_AT(NDIM) \
template <> struct rank_at<NDIM> { \
    __device__ static void set(cumo_na_indexer_t* ix, uint64_t i) { cumo_na_indexer_set_dim##NDIM(ix, i); } \
    __device__ static char* at(cumo_na_iarray_t* a, cumo_na_indexer_t* ix) { return cumo_na_iarray_at_dim##NDIM(a, ix); } \
    __device__ static char* at(cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* ix) { return cumo_na_iarray_stridx_at_dim##NDIM(a, ix); } \
};
CUMO_SORT_RANK_AT(0)
CUMO_SORT_RANK_AT(1)
CUMO_SORT_RANK_AT(2)
CUMO_SORT_RANK_AT(3)
CUMO_SORT_RANK_AT(4)
CUMO_SORT_RANK_AT(5)
CUMO_SORT_RANK_AT(6)
CUMO_SORT_RANK_AT(7)
CUMO_SORT_RANK_AT(8)
#undef CUMO_SORT_RANK_AT

// LAUNCH names the kernel with the rank filled in, so the switch is written
// once rather than at each of the four calls.
#define CUMO_SORT_BY_RANK(NDIM_OF, LAUNCH) \
    switch (NDIM_OF) { \
    case 0: LAUNCH(0); break; \
    case 1: LAUNCH(1); break; \
    case 2: LAUNCH(2); break; \
    case 3: LAUNCH(3); break; \
    case 4: LAUNCH(4); break; \
    case 5: LAUNCH(5); break; \
    case 6: LAUNCH(6); break; \
    case 7: LAUNCH(7); break; \
    case 8: LAUNCH(8); break; \
    default: LAUNCH(-1); break; \
    }

// Rows that are not laid out end to end are gathered into a buffer of their
// own, sorted there and put back, which is two passes over the data against
// one launch per row.
template <int NDIM, typename T, typename Iarray>
__global__ void gather_kernel(Iarray a, cumo_na_indexer_t indexer, T* buf) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        rank_at<NDIM>::set(&indexer, i);
        buf[i] = *(T*)rank_at<NDIM>::at(&a, &indexer);
    }
}

template <int NDIM, typename T, typename Iarray>
__global__ void scatter_kernel(Iarray a, cumo_na_indexer_t indexer, const T* buf) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        rank_at<NDIM>::set(&indexer, i);
        *(T*)rank_at<NDIM>::at(&a, &indexer) = buf[i];
    }
}

// CUB's segmented radix sort takes its passes one row at a time, so with short
// rows its time follows the number of rows, whatever they hold. Such rows are
// sorted in shared memory instead, as many to a block as its threads can hold.
constexpr int SHORT_ROW_THREADS = 512;
constexpr int SHORT_ROW_ITEMS = 4;
constexpr int SHORT_ROW_MAX = SHORT_ROW_THREADS * SHORT_ROW_ITEMS;

// A single row goes to CUB's other radix sort, which is the faster one sooner
// when narrow keys leave it few passes.
template <typename T>
bool is_short_row(int64_t n_rows, int64_t row_len) {
    return row_len <= (n_rows == 1 && sizeof(T) <= 2 ? 128 * (int64_t)sizeof(T) : SHORT_ROW_MAX);
}

__host__ __device__ inline int short_rows_per_block(int row_len) {
    return SHORT_ROW_THREADS / ((row_len + SHORT_ROW_ITEMS - 1) / SHORT_ROW_ITEMS);
}

template <typename T> struct integer_order {
    typedef T type;
    __device__ static type key(T x) { return x; }
    __device__ static T value(type k) { return k; }
};

// What a block keeps of its rows, for a sort that answers the values.
template <typename T, bool IS_FLOAT> struct value_cells {
    typedef typename std::conditional<IS_FLOAT, float_order<T>, integer_order<T>>::type order;
    typedef typename order::type item;
    item keys[SHORT_ROW_MAX];
    __device__ static item load(T x, int) { return order::key(x); }
    __device__ static bool less(item a, item b) { return a < b; }
    __device__ static T answer(item x, int64_t) { return order::value(x); }
    __device__ item get(int i) const { return keys[i]; }
    __device__ void set(int i, item x) { keys[i] = x; }
};

template <typename T> struct integer_key {
    typedef T type;
    __device__ static type of(T x) { return x; }
};

// The same for one that answers where the values were. The places are kept
// apart from the keys, since a pair of the two would be padded.
template <typename T, bool IS_FLOAT, typename I> struct place_cells {
    typedef typename std::conditional<IS_FLOAT, float_key<T>, integer_key<T>>::type order;
    typedef typename order::type key_t;
    struct item { key_t key; uint16_t place; };
    key_t keys[SHORT_ROW_MAX];
    uint16_t places[SHORT_ROW_MAX];
    __device__ static item load(T x, int place) { return {order::of(x), (uint16_t)place}; }
    __device__ static bool less(item a, item b) { return a.key < b.key; }
    __device__ static I answer(item x, int64_t row_begin) { return (I)(row_begin + x.place); }
    __device__ item get(int i) const { return {keys[i], places[i]}; }
    __device__ void set(int i, item x) { keys[i] = x.key; places[i] = x.place; }
};

// A stable merge sort. A thread sorts the few places of a row that are its own,
// and then takes, as the sorted runs double, the part of each merge that lands
// on them. A block reads all of its rows before it writes, so out may be in.
template <typename Cells, typename T, typename Out>
__global__ void short_rows_kernel(const T* in, Out* out, int64_t n_rows, int row_len) {
    __shared__ Cells cells;
    typedef typename Cells::item item;
    const int rows = short_rows_per_block(row_len);
    const int row_threads = (row_len + SHORT_ROW_ITEMS - 1) / SHORT_ROW_ITEMS;
    const int slot = threadIdx.x / row_threads;
    const int first = (threadIdx.x - slot * row_threads) * SHORT_ROW_ITEMS;
    const int base = slot * row_len;
    const int64_t row = (int64_t)blockIdx.x * rows + slot;
    const int64_t row_begin = row * row_len;
    const int count = slot < rows && row < n_rows ? min(SHORT_ROW_ITEMS, row_len - first) : 0;
    item v[SHORT_ROW_ITEMS];

    #pragma unroll
    for (int i = 0; i < SHORT_ROW_ITEMS; ++i) {
        if (i < count) v[i] = Cells::load(in[row_begin + first + i], first + i);
    }
    #pragma unroll
    for (int pass = 0; pass < SHORT_ROW_ITEMS; ++pass) {
        #pragma unroll
        for (int i = pass & 1; i + 1 < SHORT_ROW_ITEMS; i += 2) {
            if (i + 1 < count && Cells::less(v[i + 1], v[i])) {
                item t = v[i];
                v[i] = v[i + 1];
                v[i + 1] = t;
            }
        }
    }

    for (int run = SHORT_ROW_ITEMS; run < row_len; run *= 2) {
        #pragma unroll
        for (int i = 0; i < SHORT_ROW_ITEMS; ++i) {
            if (i < count) cells.set(base + first + i, v[i]);
        }
        __syncthreads();
        if (count > 0) {
            const int begin = first & ~(2 * run - 1);
            const int a_end = min(begin + run, row_len);
            const int b_end = min(begin + 2 * run, row_len);
            const int ahead = first - begin;
            int lo = max(0, ahead - (b_end - a_end));
            int hi = min(ahead, a_end - begin);
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (Cells::less(cells.get(base + a_end + ahead - 1 - mid), cells.get(base + begin + mid))) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            int a = begin + lo;
            int b = a_end + ahead - lo;
            item next_a, next_b;
            if (a < a_end) next_a = cells.get(base + a);
            if (b < b_end) next_b = cells.get(base + b);
            #pragma unroll
            for (int i = 0; i < SHORT_ROW_ITEMS; ++i) {
                if (i >= count) break;
                if (b < b_end && (a >= a_end || Cells::less(next_b, next_a))) {
                    v[i] = next_b;
                    if (++b < b_end) next_b = cells.get(base + b);
                } else {
                    v[i] = next_a;
                    if (++a < a_end) next_a = cells.get(base + a);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < SHORT_ROW_ITEMS; ++i) {
        if (i < count) out[row_begin + first + i] = Cells::answer(v[i], row_begin);
    }
}

template <typename Cells, typename T, typename Out>
void sort_short_rows(const T* in, Out* out, int64_t n_rows, int64_t row_len) {
    const int64_t rows = short_rows_per_block((int)row_len);
    short_rows_kernel<Cells><<<(n_rows + rows - 1) / rows, SHORT_ROW_THREADS, 0, cumo_cuda_stream()>>>(
        in, out, n_rows, (int)row_len);
}

// One CUB call covers the whole array, whatever the number of rows.
template <typename Key, typename Value>
cudaError_t sort_pairs(const Key* kin, Key* kout, const Value* vin, Value* vout,
                       int64_t total, int64_t n_rows, int64_t row_len) {
    size_t bytes = 0;
    cudaError_t st = cudaSuccess;
    cumo_cuda_cub_prime_ptx_version();
    if (n_rows == 1) {
        st = cub::DeviceRadixSort::SortPairs(nullptr, bytes, kin, kout, vin, vout, total, 0, sizeof(Key) * 8, cumo_cuda_stream());
        if (st != cudaSuccess) { return st; }
        char* tmp = cumo_cuda_runtime_malloc(bytes);
        st = cub::DeviceRadixSort::SortPairs(tmp, bytes, kin, kout, vin, vout, total, 0, sizeof(Key) * 8, cumo_cuda_stream());
        cumo_cuda_runtime_free(tmp);
    } else {
        st = cub::DeviceSegmentedRadixSort::SortPairs(nullptr, bytes, kin, kout, vin, vout, total, n_rows,
                                                     row_begins(row_len), row_ends(row_len), 0, sizeof(Key) * 8, cumo_cuda_stream());
        if (st != cudaSuccess) { return st; }
        char* tmp = cumo_cuda_runtime_malloc(bytes);
        st = cub::DeviceSegmentedRadixSort::SortPairs(tmp, bytes, kin, kout, vin, vout, total, n_rows,
                                                 row_begins(row_len), row_ends(row_len), 0, sizeof(Key) * 8, cumo_cuda_stream());
        cumo_cuda_runtime_free(tmp);
    }
    return st;
}

template <typename Key>
cudaError_t sort_keys(const Key* kin, Key* kout, int64_t total, int64_t n_rows, int64_t row_len) {
    size_t bytes = 0;
    cudaError_t st = cudaSuccess;
    cumo_cuda_cub_prime_ptx_version();
    if (n_rows == 1) {
        st = cub::DeviceRadixSort::SortKeys(nullptr, bytes, kin, kout, total, 0, sizeof(Key) * 8, cumo_cuda_stream());
        if (st != cudaSuccess) { return st; }
        char* tmp = cumo_cuda_runtime_malloc(bytes);
        st = cub::DeviceRadixSort::SortKeys(tmp, bytes, kin, kout, total, 0, sizeof(Key) * 8, cumo_cuda_stream());
        cumo_cuda_runtime_free(tmp);
    } else {
        st = cub::DeviceSegmentedRadixSort::SortKeys(nullptr, bytes, kin, kout, total, n_rows,
                                                    row_begins(row_len), row_ends(row_len), 0, sizeof(Key) * 8, cumo_cuda_stream());
        if (st != cudaSuccess) { return st; }
        char* tmp = cumo_cuda_runtime_malloc(bytes);
        st = cub::DeviceSegmentedRadixSort::SortKeys(tmp, bytes, kin, kout, total, n_rows,
                                               row_begins(row_len), row_ends(row_len), 0, sizeof(Key) * 8, cumo_cuda_stream());
        cumo_cuda_runtime_free(tmp);
    }
    return st;
}

// A bare uint32_t key makes SortKeys the same function as the UInt32 sort's,
// and the link keeps one, so SFloat would launch the kernels of the UInt32
// module. Wrapped in a type of this file, as position below does for sort_index.
template <typename U> struct order_bits { U bits; };
template <typename U> struct order_bits_decomposer {
    __host__ __device__ ::cuda::std::tuple<U&> operator()(order_bits<U>& k) const { return {k.bits}; }
};

// The segmented sort takes iterators of this file already. A CUB without the
// decomposer, before 2.2, is left sharing the function.
template <typename U>
cudaError_t sort_order_keys(const U* kin, U* kout, int64_t total, int64_t n_rows, int64_t row_len) {
#if CUB_VERSION >= 200200
    if (n_rows == 1) {
        size_t bytes = 0;
        cudaError_t st;
        const order_bits<U>* in = (const order_bits<U>*)kin;
        order_bits<U>* out = (order_bits<U>*)kout;
        cumo_cuda_cub_prime_ptx_version();
        st = cub::DeviceRadixSort::SortKeys(nullptr, bytes, in, out, total, order_bits_decomposer<U>{}, 0, (int)sizeof(U) * 8, cumo_cuda_stream());
        if (st != cudaSuccess) { return st; }
        char* tmp = cumo_cuda_runtime_malloc(bytes);
        st = cub::DeviceRadixSort::SortKeys(tmp, bytes, in, out, total, order_bits_decomposer<U>{}, 0, (int)sizeof(U) * 8, cumo_cuda_stream());
        cumo_cuda_runtime_free(tmp);
        return st;
    }
#endif
    return sort_keys(kin, kout, total, n_rows, row_len);
}

template <typename T, bool IS_FLOAT>
void sort_rows(cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* indexer, int64_t n_rows, int64_t row_len, int flat) {
    int64_t total = (int64_t)indexer->total_size;
    if (total == 0) return;

    size_t grid_dim = cumo_get_grid_dim(total);
    size_t block_dim = cumo_get_block_dim(total);

    T* data = (T*)a->ptr;
    T* gathered = 0;
    if (!flat) {
        gathered = (T*)cumo_cuda_runtime_malloc(sizeof(T) * total);
#define CUMO_SORT_L(N) gather_kernel<N><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(*a, *indexer, gathered)
        CUMO_SORT_BY_RANK(indexer->ndim, CUMO_SORT_L);
#undef CUMO_SORT_L
        cumo_check_launch_holding(gathered);
        data = gathered;
    }

    // Short rows are sorted in place, and rows laid out end to end take their
    // floats back in place, so neither needs a buffer for the answer.
    const bool is_short = is_short_row<T>(n_rows, row_len);
    T* out = is_short || (IS_FLOAT && flat) ? 0 : (T*)cumo_cuda_runtime_malloc(sizeof(T) * total);
    if (is_short) {
        sort_short_rows<value_cells<T, IS_FLOAT>>(data, data, n_rows, row_len);
        cumo_check_launch_holding(gathered);
    } else if constexpr (IS_FLOAT) {
        typedef typename float_order<T>::type key_t;
        key_t* kin = (key_t*)cumo_cuda_runtime_malloc(sizeof(key_t) * total);
        key_t* kout = (key_t*)cumo_cuda_runtime_malloc(sizeof(key_t) * total);
        order_key_kernel<T><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(data, kin, total);
        cumo_check_launch_holding(kin, kout, out, gathered);
        cumo_check_status_holding(sort_order_keys(kin, kout, total, n_rows, row_len), kin, kout, out, gathered);
        order_value_kernel<T><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(kout, flat ? data : out, total);
        cumo_check_launch_holding(kin, kout, out, gathered);
        cumo_cuda_runtime_free((char*)kout);
        cumo_cuda_runtime_free((char*)kin);
    } else {
        cumo_check_status_holding(sort_keys(data, out, total, n_rows, row_len), out, gathered);
        if (flat) {
            cudaMemcpyAsync(data, out, sizeof(T) * total, cudaMemcpyDeviceToDevice, cumo_cuda_stream());
        }
    }

    if (!flat) {
#define CUMO_SORT_L(N) scatter_kernel<N><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(*a, *indexer, out ? out : gathered)
        CUMO_SORT_BY_RANK(indexer->ndim, CUMO_SORT_L);
#undef CUMO_SORT_L
        cumo_check_launch_holding(out, gathered);
    }
    if (gathered) cumo_cuda_runtime_free((char*)gathered);
    if (out) cumo_cuda_runtime_free((char*)out);
}

// The rows are already sorted, so the middle of each is the answer. Trailing
// NaNs are dropped first, which is what the host loop this replaces does and
// what numo 0.9 does; numo-narray-alt lost that in a rewrite.
// A half carries no operator of its own below sm_53 and a bfloat16 none below
// sm_80, and isnan takes neither at all, so both go through float.
template <typename T> __device__ static inline bool sorted_isnan(T x) { return isnan(x); }
template <> __device__ inline bool sorted_isnan<cumo_half>(cumo_half x) { return isnan(cumo_half2float(x)); }
template <> __device__ inline bool sorted_isnan<cumo_bfloat>(cumo_bfloat x) { return isnan(cumo_bfloat2float(x)); }

// The sum of the two may not fit in T. Integers of one sign go by the distance
// between them instead, and still round toward zero. Floats are halved first,
// but only when the sum overflows, since halving a subnormal loses its last bit.
template <typename T> __device__ static inline T sorted_midpoint(T a, T b) {
    if constexpr (std::is_floating_point<T>::value) {
        T sum = a + b;
        return isinf(sum) ? a / 2 + b / 2 : sum / 2;
    } else if constexpr (std::is_signed<T>::value) {
        if (a < 0) return b < 0 ? b - (b - a) / 2 : (a + b) / 2;
    }
    return a + (b - a) / 2;
}
template <> __device__ inline cumo_half sorted_midpoint<cumo_half>(cumo_half a, cumo_half b) {
    return cumo_float2half(sorted_midpoint(cumo_half2float(a), cumo_half2float(b)));
}
template <> __device__ inline cumo_bfloat sorted_midpoint<cumo_bfloat>(cumo_bfloat a, cumo_bfloat b) {
    return cumo_float2bfloat(sorted_midpoint(cumo_bfloat2float(a), cumo_bfloat2float(b)));
}

template <int NDIM, typename T, bool IS_FLOAT>
__global__ void median_kernel(const T* sorted, int64_t row_len, int prnan, cumo_na_iarray_t out, cumo_na_indexer_t out_indexer) {
    for (uint64_t r = blockIdx.x * blockDim.x + threadIdx.x; r < out_indexer.total_size; r += blockDim.x * gridDim.x) {
        const T* row = sorted + (int64_t)r * row_len;
        int64_t n = row_len;
        T v;
        if constexpr (IS_FLOAT) {
            while (n > 0 && sorted_isnan(row[n - 1])) --n;
        }
        if (prnan && n < row_len) {
            v = row[row_len - 1];
        } else if (n == 0) {
            v = row[0];
        } else if (n % 2 == 0) {
            v = sorted_midpoint(row[n / 2 - 1], row[n / 2]);
        } else {
            v = row[(n - 1) / 2];
        }
        rank_at<NDIM>::set(&out_indexer, r);
        *(T*)rank_at<NDIM>::at(&out, &out_indexer) = v;
    }
}

// median throws the sorted rows away, so unlike sort it never has to put them
// back where they came from.
template <typename T, bool IS_FLOAT>
void median_rows(cumo_na_reduction_arg_t* arg, int flat, int prnan) {
    int64_t total = (int64_t)arg->in_indexer.total_size;
    int64_t n_rows = (int64_t)arg->out_indexer.total_size;
    if (total == 0 || n_rows == 0) return;
    int64_t row_len = total / n_rows;

    size_t grid_dim = cumo_get_grid_dim(total);
    size_t block_dim = cumo_get_block_dim(total);

    T* data = (T*)arg->in.ptr;
    T* gathered = 0;
    if (!flat) {
        gathered = (T*)cumo_cuda_runtime_malloc(sizeof(T) * total);
#define CUMO_SORT_L(N) gather_kernel<N><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(arg->in, arg->in_indexer, gathered)
        CUMO_SORT_BY_RANK(arg->in_indexer.ndim, CUMO_SORT_L);
#undef CUMO_SORT_L
        cumo_check_launch_holding(gathered);
        data = gathered;
    }

    // Short rows are sorted in the buffer they were gathered in, if they were.
    const bool is_short = is_short_row<T>(n_rows, row_len);
    T* sorted = is_short ? gathered : 0;
    if (sorted) {
        gathered = 0;
    } else {
        sorted = (T*)cumo_cuda_runtime_malloc(sizeof(T) * total);
    }
    if (is_short) {
        sort_short_rows<value_cells<T, IS_FLOAT>>(data, sorted, n_rows, row_len);
        cumo_check_launch_holding(sorted, gathered);
    } else if constexpr (IS_FLOAT) {
        typedef typename float_order<T>::type key_t;
        key_t* kin = (key_t*)cumo_cuda_runtime_malloc(sizeof(key_t) * total);
        key_t* kout = (key_t*)cumo_cuda_runtime_malloc(sizeof(key_t) * total);
        order_key_kernel<T><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(data, kin, total);
        cumo_check_launch_holding(kin, kout, sorted, gathered);
        cumo_check_status_holding(sort_order_keys(kin, kout, total, n_rows, row_len), kin, kout, sorted, gathered);
        order_value_kernel<T><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(kout, sorted, total);
        cumo_check_launch_holding(kin, kout, sorted, gathered);
        cumo_cuda_runtime_free((char*)kout);
        cumo_cuda_runtime_free((char*)kin);
    } else {
        cumo_check_status_holding(sort_keys(data, sorted, total, n_rows, row_len), sorted, gathered);
    }

#define CUMO_SORT_L(N) median_kernel<N, T, IS_FLOAT><<<cumo_get_grid_dim(n_rows), cumo_get_block_dim(n_rows), 0, cumo_cuda_stream()>>>( \
        sorted, row_len, prnan, arg->out, arg->out_indexer)
    CUMO_SORT_BY_RANK(arg->out_indexer.ndim, CUMO_SORT_L);
#undef CUMO_SORT_L
    cumo_check_launch_holding(sorted, gathered);

    cumo_cuda_runtime_free((char*)sorted);
    if (gathered) cumo_cuda_runtime_free((char*)gathered);
}

// sort_index answers where each element came from, so the sort carries the
// position along and the values it sorts are thrown away.
template <typename I>
__global__ void iota_kernel(I* out, int64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < (uint64_t)n; i += blockDim.x * gridDim.x) {
        out[i] = (I)i;
    }
}

// The positions go to CUB as this rather than as a bare integer, so that
// SortPairs is a function of this file alone. With a bare integer it is the
// same function for every type whose key has the same width, and the link
// keeps one, so SFloat would launch the kernels of the UInt32 module.
template <typename I> struct position { I value; };

// perm[i] is the position the i-th smallest element sat at, and the index
// array holds the number to answer for that position.
template <int NDIM, typename I>
__global__ void sort_index_scatter_kernel(cumo_na_iarray_t idx, cumo_na_iarray_t out,
                                          cumo_na_indexer_t indexer, const I* perm) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < indexer.total_size; i += blockDim.x * gridDim.x) {
        rank_at<NDIM>::set(&indexer, (uint64_t)perm[i]);
        I v = *(I*)rank_at<NDIM>::at(&idx, &indexer);
        rank_at<NDIM>::set(&indexer, i);
        *(I*)rank_at<NDIM>::at(&out, &indexer) = v;
    }
}

template <typename T, bool IS_FLOAT, typename I>
void sort_index_rows(cumo_na_iarray_t* a, cumo_na_indexer_t* indexer, cumo_na_iarray_t* idx,
                     cumo_na_iarray_t* out, int64_t n_rows, int64_t row_len, int flat) {
    int64_t total = (int64_t)indexer->total_size;
    if (total == 0) return;

    size_t grid_dim = cumo_get_grid_dim(total);
    size_t block_dim = cumo_get_block_dim(total);

    T* data = (T*)a->ptr;
    T* gathered = 0;
    if (!flat) {
        gathered = (T*)cumo_cuda_runtime_malloc(sizeof(T) * total);
#define CUMO_SORT_L(N) gather_kernel<N><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(*a, *indexer, gathered)
        CUMO_SORT_BY_RANK(indexer->ndim, CUMO_SORT_L);
#undef CUMO_SORT_L
        cumo_check_launch_holding(gathered);
        data = gathered;
    }

    const bool is_short = is_short_row<T>(n_rows, row_len);
    I* pin = is_short ? 0 : (I*)cumo_cuda_runtime_malloc(sizeof(I) * total);
    I* pout = (I*)cumo_cuda_runtime_malloc(sizeof(I) * total);
    if (!is_short) {
        iota_kernel<I><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(pin, total);
        cumo_check_launch_holding(pin, pout, gathered);
    }

    if (is_short) {
        sort_short_rows<place_cells<T, IS_FLOAT, I>>(data, pout, n_rows, row_len);
        cumo_check_launch_holding(pout, gathered);
    } else if constexpr (IS_FLOAT) {
        typedef typename float_key<T>::type key_t;
        key_t* kin = (key_t*)cumo_cuda_runtime_malloc(sizeof(key_t) * total);
        key_t* kout = (key_t*)cumo_cuda_runtime_malloc(sizeof(key_t) * total);
        float_key_kernel<T><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(data, kin, total);
        cumo_check_launch_holding(kin, kout, pin, pout, gathered);
        cumo_check_status_holding(sort_pairs(kin, kout, (const position<I>*)pin, (position<I>*)pout, total, n_rows, row_len),
                             kin, kout, pin, pout, gathered);
        cumo_cuda_runtime_free((char*)kout);
        cumo_cuda_runtime_free((char*)kin);
    } else {
        T* kout = (T*)cumo_cuda_runtime_malloc(sizeof(T) * total);
        cumo_check_status_holding(sort_pairs(data, kout, (const position<I>*)pin, (position<I>*)pout, total, n_rows, row_len),
                             kout, pin, pout, gathered);
        cumo_cuda_runtime_free((char*)kout);
    }

#define CUMO_SORT_L(N) sort_index_scatter_kernel<N><<<grid_dim, block_dim, 0, cumo_cuda_stream()>>>(*idx, *out, *indexer, pout)
    CUMO_SORT_BY_RANK(indexer->ndim, CUMO_SORT_L);
#undef CUMO_SORT_L
    cumo_check_launch_holding(pin, pout, gathered);

    cumo_cuda_runtime_free((char*)pout);
    if (pin) cumo_cuda_runtime_free((char*)pin);
    if (gathered) cumo_cuda_runtime_free((char*)gathered);
}

} // namespace

// float_key is only defined for the float types, so the integer entry
// points must not instantiate it; the bool picks the branch at compile time.
#define CUMO_DEF_SORT(name, type, is_float)                                                     \
    extern "C" void cumo_##name##_sort_kernel_launch(                                           \
        cumo_na_iarray_stridx_t* a, cumo_na_indexer_t* indexer, int64_t n_rows, int64_t row_len, int flat) \
    {                                                                                           \
        sort_rows<type, is_float>(a, indexer, n_rows, row_len, flat);                           \
    }                                                                                           \
    extern "C" void cumo_##name##_median_kernel_launch(                                         \
        cumo_na_reduction_arg_t* arg, int flat, int prnan)                                       \
    {                                                                                           \
        median_rows<type, is_float>(arg, flat, prnan);                                          \
    }                                                                                           \
    extern "C" void cumo_##name##_sort_index_kernel_launch(                                     \
        cumo_na_iarray_t* a, cumo_na_indexer_t* indexer, cumo_na_iarray_t* idx,                 \
        cumo_na_iarray_t* out, int64_t n_rows, int64_t row_len, int flat, int idx_bytes)        \
    {                                                                                           \
        if (idx_bytes == 4) {                                                                   \
            sort_index_rows<type, is_float, int32_t>(a, indexer, idx, out, n_rows, row_len, flat); \
        } else {                                                                                \
            sort_index_rows<type, is_float, int64_t>(a, indexer, idx, out, n_rows, row_len, flat); \
        }                                                                                       \
    }

#endif /* ifndef CUMO_SORT_KERNEL_H */
