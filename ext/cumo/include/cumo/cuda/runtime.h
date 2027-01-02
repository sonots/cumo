#ifndef CUMO_CUDA_RUNTIME_H
#define CUMO_CUDA_RUNTIME_H

#include "cumo/narray.h"
#include "cumo/atomic.h"
#include "cumo/thread.h"
#include "cumo/cuda/memory_pool.h"
#include <cuda_runtime.h>

#if defined(__cplusplus)
extern "C" {
#if 0
} /* satisfy cc-mode */
#endif
#endif

extern VALUE cumo_cuda_eRuntimeError;

// The stream every launch and copy of this thread goes to. It raises
// ArgumentError for a stream that has been destroyed, which only a thread of
// another Ractor can be left holding. The raise leaves through longjmp from
// wherever the stream is read, which for a launch is while its arguments are
// being evaluated, so it is ahead of the forms that free what a caller holds.
cudaStream_t cumo_cuda_stream(void);
// The same for a wait or a copy on a path that must not raise, such as a
// handler that may be unwinding. See the definition. status, when it is given,
// is handed what the wait for a stream that is gone answered.
cudaStream_t cumo_cuda_stream_no_raise(cudaError_t *status);
void cumo_cuda_stream_set(cudaStream_t stream);
// The stream an Integer handle names: 0, or one this process created.
cudaStream_t cumo_cuda_stream_get(VALUE stream);
// The same from a handle already converted, for a caller that must run no
// more Ruby, such as one holding a pointer or another handle.
cudaStream_t cumo_cuda_stream_get_now(size_t handle);
// Orders a stream after what the current one has queued. For an array that was
// given its memory just now and is written on another stream: that memory can be
// what kernels queued on the current stream still use.
void cumo_cuda_stream_follow_current(cudaStream_t stream);

// How many times device memory was written from here: every kernel launch,
// copy into it and library call counts. A host loop reads a staged copy,
// and reads again once the count moves.
extern size_t cumo_cuda_launch_epoch;

// Answers the count before the write.
static inline size_t
cumo_cuda_runtime_note_device_write(void)
{
    return cumo_atomic_size_fetch_add(&cumo_cuda_launch_epoch, 1);
}

// A pinned host buffer for reading device memory back: a copy into pinned
// memory reads a block where it is, where the host reading managed memory
// faults its page over. Two are kept per thread, one that grows to the
// size below and a small one for a read nested in another.
#define CUMO_CUDA_STAGE_CACHE_MAX (64u << 20)

typedef struct {
    char  *ptr;
    size_t size;
    struct cumo_cuda_stage_slot *slot; // the kept one it is, or NULL
} cumo_cuda_stage_t;

void cumo_cuda_runtime_stage_alloc(cumo_cuda_stage_t *stage, size_t bytes);
// On any thread, also after the one that asked for it has ended.
void cumo_cuda_runtime_stage_free(cumo_cuda_stage_t *stage);

// A failure stays as the runtime's last error until something reads it,
// and the next kernel launch would read it as its own, so it is cleared
// before it is raised.
static inline void
cumo_cuda_runtime_check_status(cudaError_t status)
{
    if (status != 0) {
        cudaGetLastError();
        rb_raise(cumo_cuda_eRuntimeError, "%s (error=%d)", cudaGetErrorString(status), status);
    }
}

void cumo_cuda_runtime_return_scratch(char *ptr, int wait_for_stream, cudaError_t *status);

static inline size_t
cumo_cuda_launch_epoch_now(void)
{
    return cumo_atomic_size_load(&cumo_cuda_launch_epoch);
}

static inline void
cumo_cuda_runtime_device_synchronize(void)
{
    // Read before the wait: what the wait answers for is what had been queued
    // when it began.
    size_t writes = cumo_cuda_launch_epoch_now();

    cumo_cuda_runtime_check_status(cudaDeviceSynchronize());
    cumo_cuda_memory_pool_device_waited(writes);
}

// Asking costs less than half of waiting, and there is nothing to wait for
// whenever the block stayed off the device.
// Under a stream of the caller's, what the host is about to read may have
// been written on the null stream as well, and nothing records which, so
// unless both are idle the whole device is waited for. The idle check is what
// keeps an each, which asks per element, from waiting per element.
static inline int
cumo_cuda_runtime_streams_idle_on(cudaStream_t stream)
{
    return cudaStreamQuery(0) == cudaSuccess && cudaStreamQuery(stream) == cudaSuccess;
}

static inline int
cumo_cuda_runtime_streams_idle(void)
{
    return cumo_cuda_runtime_streams_idle_on(cumo_cuda_stream_no_raise(NULL));
}

// Set once a stream is made. Until then all work is on the null stream.
extern size_t cumo_cuda_streams_made;

// Set once a stream is made on a device whose managed memory the host must
// not touch while a kernel runs, whichever stream it runs on.
extern size_t cumo_cuda_streams_bar_host;

static inline int
cumo_cuda_runtime_sync_if_busy(void)
{
    // Every stream would have to be asked, and one that was destroyed with work
    // left cannot be. Waiting for an idle device costs about what two queries do.
    if (cumo_atomic_size_load(&cumo_cuda_streams_bar_host)) {
        cumo_cuda_runtime_device_synchronize();
        return 1;
    }
    cudaStream_t stream = cumo_cuda_stream_no_raise(NULL);
    if (stream != 0) {
        if (cumo_cuda_runtime_streams_idle_on(stream)) {
            return 0;
        }
        cumo_cuda_runtime_device_synchronize();
        return 1;
    }
    if (cudaStreamQuery(0) == cudaSuccess) {
        return 0;
    }
    cumo_cuda_runtime_check_status(cudaStreamSynchronize(0));
    return 1;
}

// A host read of device memory has to come after the work queued on the
// current stream, which a plain cudaMemcpy only does for the legacy one, and
// under a stream of the caller's after every stream, as above. The
// destination is pinned, so the copy reads the source where it is.
static inline cudaError_t
cumo_cuda_runtime_memcpy_to_pinned(void *dst, const void *src, size_t bytes)
{
    cudaError_t status = cudaSuccess;
    cudaStream_t stream = cumo_cuda_stream_no_raise(&status);
    if (status != cudaSuccess) { return status; }
    // The one read above throughout: another Ractor can let the stream go
    // while this runs, and a wait put in for it belongs with the copy.
    if (stream != 0 && !cumo_cuda_runtime_streams_idle_on(stream)) {
        size_t writes = cumo_cuda_launch_epoch_now();

        status = cudaDeviceSynchronize();
        if (status != cudaSuccess) { return status; }
        cumo_cuda_memory_pool_device_waited(writes);
    }
    status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) { return status; }
    return cudaStreamSynchronize(stream);
}

// The same into pageable memory, through the staging buffer above.
cudaError_t cumo_cuda_runtime_memcpy_to_host(void *dst, const void *src, size_t bytes);

// The other way, from memory the caller may write or free as soon as this
// returns. It comes after the work of every stream, and before any later work.
// It raises what fails, and answers whether it waited for the device.
bool cumo_cuda_runtime_memcpy_from_host(void *dst, const void *src, size_t bytes);

// The same on the current stream only, in order with what is queued there. It
// returns what fails.
cudaError_t cumo_cuda_runtime_memcpy_from_host_async(void *dst, const void *src, size_t bytes);

// Whether the host may write managed memory of the device while a kernel runs.
int cumo_cuda_runtime_host_shares_memory(void);

typedef struct {
    cumo_thread_key_t key;
    size_t entry_size;
    cumo_mutex_t lock;
    void *spare;
    void (*release)(void *entry);
} cumo_cuda_thread_local_t;

void cumo_cuda_thread_local_init(cumo_cuda_thread_local_t *local, size_t entry_size);
// Called on each filled entry of a thread that ends, without the GVL. An
// entry it empties is dropped instead of being kept for the next thread.
void cumo_cuda_thread_local_on_exit(cumo_cuda_thread_local_t *local, void (*release)(void *entry));
void *cumo_cuda_thread_local_get(cumo_cuda_thread_local_t *local);

static inline int
cumo_cuda_runtime_get_device_count()
{
    int device_count;
    cumo_cuda_runtime_check_status(cudaGetDeviceCount(&device_count));
    return device_count;
}

static inline int
cumo_cuda_runtime_get_device()
{
    int device;
    cumo_cuda_runtime_check_status(cudaGetDevice(&device));
    return device;
}

static inline bool
cumo_cuda_runtime_is_device_memory(void* ptr)
{
    struct cudaPointerAttributes attrs;
    cudaError_t status;
    if (!ptr) { return false; }
    status = cudaPointerGetAttributes(&attrs, ptr);
    cudaGetLastError(); // reset last error to success
    // This succeeds for host memory as well and reports the kind in attrs.type,
    // so the status alone does not tell the two apart.
    if (status != cudaSuccess) { return false; }
    return (attrs.type != cudaMemoryTypeUnregistered);
}

// A kernel cannot raise, so it reports a bad argument through this flag and the
// caller turns it into an exception. The buffer is pinned host memory the device
// writes through, not pool memory: a four-byte pool allocation lands in the same
// bin as a small output array, and the managed page then migrates back and forth
// once per operation.
int* cumo_cuda_runtime_error_flag_new(void);
bool cumo_cuda_runtime_error_flag_get(int *flag);
size_t* cumo_cuda_runtime_error_item_new(void);
// The same buffers without the reset, so a loop that launches once per row can
// reset before it and read after it rather than synchronizing every row.
int* cumo_cuda_runtime_error_flag_ptr(void);
size_t* cumo_cuda_runtime_error_item_ptr(void);

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

#endif /* ifndef CUMO_CUDA_RUNTIME_H */
