#include <ruby.h>
#include <cuda_runtime.h>
#include "device_uses.hpp"
#include "memory_pool_impl.hpp"
#include "cumo.h"
#include "cumo/cuda/cufft.h"
#include "cumo/cuda/memory_pool.h"
#include "cumo/cuda/runtime.h"

#include <atomic>
#include <cstdio>

#if defined(__cplusplus)
extern "C" {
#if 0
} /* satisfy cc-mode */
#endif
#endif

static cumo::internal::MemoryPool pool{};
static bool memory_pool_enabled;
// Whether any stream has been destroyed while the pool held something for it,
// which is what the wait of a whole device has to answer for.
static std::atomic<bool> pool_has_retired{false};

// Kept only with more than one device. The count is 0 until the first
// allocation asks for it.
static cumo::internal::DeviceUses device_uses{};
static std::atomic<int> device_count{0};

VALUE cumo_cuda_eOutOfMemoryError;

// How a call into the pool ended, so that the raise can wait until the handler
// has been left. rb_raise longjmps, and a longjmp out of an active handler
// skips __cxa_end_catch: the exception object is never destroyed and leaks for
// the life of the process.
enum pool_outcome {
    POOL_OK,
    POOL_CUDA_ERROR,
    POOL_OUT_OF_MEMORY,
    POOL_UNKNOWN_ERROR,
};

struct pool_error {
    cudaError_t status;
    char message[256];
};

static enum pool_outcome
pool_malloc(size_t size, bool may_spill, char **ptr, struct pool_error *err)
{
    try {
        *ptr = reinterpret_cast<char*>(pool.Malloc(size, cumo_cuda_stream(), may_spill));
        return POOL_OK;
    } catch (const cumo::internal::CUDARuntimeError& e) {
        err->status = e.status();
        return POOL_CUDA_ERROR;
    } catch (const cumo::internal::OutOfMemoryError& e) {
        // A std::string here would in turn be leaked by the raise.
        std::snprintf(err->message, sizeof(err->message), "%s", e.what());
        return POOL_OUT_OF_MEMORY;
    } catch (const std::exception& e) {
        // Nothing may reach the C caller: it has no handler, so an escaping
        // exception is std::terminate.
        std::snprintf(err->message, sizeof(err->message), "%s", e.what());
        return POOL_UNKNOWN_ERROR;
    } catch (...) {
        std::snprintf(err->message, sizeof(err->message), "unknown C++ exception");
        return POOL_UNKNOWN_ERROR;
    }
}

// With the pool off. Which kind of memory it is has to be what the pool of the
// device would hand out, since that is what the callers go by.
static cudaError_t
malloc_without_pool(size_t size, void **ptr)
{
    int device_id;
    cudaError_t status = cudaGetDevice(&device_id);

    if (status != cudaSuccess) {
        return status;
    }
    try {
        if (cumo::internal::UsesDriverPool(device_id)) {
            return cudaMalloc(ptr, size);
        }
    } catch (const cumo::internal::CUDARuntimeError& e) {
        return e.status();
    } catch (...) {
        return cudaErrorUnknown;
    }
    return cudaMallocManaged(ptr, size, cudaMemAttachGlobal);
}

static cudaError_t
wait_for_devices(const cumo::internal::DeviceSet& devices)
{
    int current;

    if (devices.none()) {
        return cudaSuccess;
    }
    cudaError_t failed = cudaGetDevice(&current);
    if (failed != cudaSuccess) {
        return failed;
    }
    // One that fails does not answer for the others, so they are waited for too.
    auto check = [&failed](cudaError_t status) {
        if (failed == cudaSuccess) { failed = status; }
        return status == cudaSuccess;
    };
    for (int id = 0; id < device_count.load(std::memory_order_relaxed); ++id) {
        if (devices.test(id) && check(cudaSetDevice(id))) {
            check(cudaDeviceSynchronize());
        }
    }
    check(cudaSetDevice(current));
    return failed;
}

static cudaError_t
note_allocation(const char *ptr)
{
    int device, count = device_count.load(std::memory_order_relaxed);
    cudaError_t status;

    if (count == 0) {
        status = cudaGetDeviceCount(&count);
        if (status != cudaSuccess) {
            return status;
        }
        device_count.store(count, std::memory_order_relaxed);
    }
    if (count < 2 || ptr == NULL) {
        return cudaSuccess;
    }
    status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    try {
        device_uses.Allocated(reinterpret_cast<intptr_t>(ptr), device);
    } catch (...) {
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}

static cudaError_t
before_use(intptr_t ptr, bool write)
{
    int device;
    cudaError_t status = cudaGetDevice(&device);

    if (status != cudaSuccess) {
        return status;
    }
    try {
        cumo::internal::DeviceSet pending = device_uses.Pending(ptr, device, write);
        status = wait_for_devices(pending);
        if (status == cudaSuccess) {
            device_uses.Used(ptr, device, write, pending);
        }
        return status;
    } catch (...) {
        return cudaErrorUnknown;
    }
}

void
cumo_cuda_memory_before_use(const void *ptr, bool write)
{
    if (device_count.load(std::memory_order_relaxed) > 1 && ptr != NULL) {
        cumo_cuda_runtime_check_status(before_use(reinterpret_cast<intptr_t>(ptr), write));
    }
}

static cudaError_t runtime_free(char *ptr);

static char*
allocated(char *ptr)
{
    cudaError_t status = note_allocation(ptr);

    if (status != cudaSuccess) {
        runtime_free(ptr);
        cumo_cuda_runtime_check_status(status);
    }
    return ptr;
}

char*
cumo_cuda_runtime_malloc(size_t size)
{
    char *ptr = 0;
    struct pool_error err;
    enum pool_outcome outcome;

    if (!memory_pool_enabled) {
        void *raw = 0;
        cudaError_t status = malloc_without_pool(size, &raw);
        if (status == cudaErrorMemoryAllocation) {
            cumo_cuda_memory_pool_make_room();
            status = malloc_without_pool(size, &raw);
        }
        cumo_cuda_runtime_check_status(status);
        return allocated(reinterpret_cast<char*>(raw));
    }

    outcome = pool_malloc(size, false, &ptr, &err);
    if (outcome == POOL_OUT_OF_MEMORY) {
        cumo_cuda_cufft_drop_plans();
        // retry after GC
        rb_funcall(rb_define_module("GC"), rb_intern("start"), 0);
        outcome = pool_malloc(size, true, &ptr, &err);
    }

    switch (outcome) {
    case POOL_OK:
        return allocated(ptr);
    case POOL_CUDA_ERROR:
        cumo_cuda_runtime_check_status(err.status);
        break;
    case POOL_OUT_OF_MEMORY:
        rb_raise(cumo_cuda_eOutOfMemoryError, "%s", err.message);
    case POOL_UNKNOWN_ERROR:
        rb_raise(rb_eRuntimeError, "%s", err.message);
    }
    return 0; // should not reach here
}

static cudaError_t
wait_for_other_users(char *ptr)
{
    if (device_count.load(std::memory_order_relaxed) < 2) {
        return cudaSuccess;
    }
    try {
        return wait_for_devices(device_uses.Freed(reinterpret_cast<intptr_t>(ptr)));
    } catch (...) {
        return cudaErrorUnknown;
    }
}

static cudaError_t
return_to_pool(char *ptr)
{
    // Always offer the pointer to the pool first, whatever memory_pool_enabled
    // says now: MemoryPool.enable/disable is public, so the state can differ
    // from what it was at allocation time. Handing a pooled chunk to cudaFree
    // releases memory the pool still hands out, and fails outright for a chunk
    // which is not at the head of its buffer.
    size_t writes = cumo_atomic_size_load(&cumo_cuda_streams_made) ? cumo_cuda_launch_epoch_now() : 0;

    try {
        if (pool.Free(reinterpret_cast<intptr_t>(ptr), writes)) {
            return cudaSuccess;
        }
    } catch (const cumo::internal::CUDARuntimeError& e) {
        return e.status();
    } catch (...) {
        return cudaErrorUnknown;
    }
    // No pool owns it, so it came from malloc_without_pool.
    return cudaFree((void*)ptr);
}

static cudaError_t
runtime_free(char *ptr)
{
    cudaError_t waited = wait_for_other_users(ptr);
    cudaError_t status = return_to_pool(ptr);
    return waited == cudaSuccess ? status : waited;
}

void
cumo_cuda_runtime_free(char *ptr)
{
    cumo_cuda_runtime_check_status(runtime_free(ptr));
}

void
cumo_cuda_runtime_free_no_raise(char *ptr)
{
    cudaError_t status = runtime_free(ptr);
    // rb_raise from a GC free hook longjmps out of the sweep, so report the
    // failure the way ~Memory does. cudaFree only fails once the context is
    // unusable, and the next runtime call reports the same status anyway.
    if (status == cudaSuccess || status == cudaErrorCudartUnloading) {
        return;
    }
    std::fprintf(stderr, "cumo: failed to free device memory: %s (error=%d)\n",
                 cudaGetErrorString(status), static_cast<int>(status));
}

// Of the arena of one stream, or of them all for NULL.
static cudaError_t
free_all_blocks(const cudaStream_t *stream_ptr)
{
    try {
        if (stream_ptr == NULL) {
            pool.FreeAllBlocks();
        } else {
            pool.FreeAllBlocks(*stream_ptr);
        }
    } catch (const cumo::internal::CUDARuntimeError& e) {
        return e.status();
    } catch (...) {
        return cudaErrorUnknown;
    }
    return cudaSuccess;
}

void
cumo_cuda_memory_pool_make_room(void)
{
    cudaGetLastError();
    cumo_cuda_cufft_drop_plans();
    rb_funcall(rb_define_module("GC"), rb_intern("start"), 0);
    cumo_cuda_runtime_check_status(free_all_blocks(NULL));
}

void
cumo_cuda_memory_pool_retire_stream(cudaStream_t stream_ptr)
{
    // Nothing may reach the C caller, which has no handler, so an escaping
    // exception would be std::terminate. Only the bookkeeping is done here,
    // with no CUDA call to fail, which leaves running out of memory. The
    // chunks of the stream then stay in the arena of its handle, which is what
    // this was to prevent, so it is said rather than passed over.
    try {
        pool.RetireStream(stream_ptr, cumo_cuda_launch_epoch_now());
        pool_has_retired.store(true, std::memory_order_relaxed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cumo: failed to retire the memory of a stream: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "cumo: failed to retire the memory of a stream\n");
    }
}

void
cumo_cuda_memory_pool_device_waited(size_t writes)
{
    // Nothing is retired in the usual run, and this is called from every
    // whole-device wait, among them the host read of a busy stream. The pool
    // CUDA keeps, which is where cumo_cuda_streams_bar_host is set, waits for
    // one with every chunk.
    if (!pool_has_retired.load(std::memory_order_relaxed) && !cumo_atomic_size_load(&cumo_cuda_streams_bar_host)) {
        return;
    }
    // Reached from a path that reports by a status and from one that may be
    // unwinding, so nothing may be raised or thrown out of here.
    try {
        pool.DeviceWaited(writes);
    } catch (...) {
        // Only costs the reuse of what the pool keeps for a destroyed stream.
    }
}

void
cumo_cuda_memory_pool_free_retired_blocks(void)
{
    try {
        pool.FreeRetiredBlocks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cumo: failed to free the memory of the destroyed streams: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "cumo: failed to free the memory of the destroyed streams\n");
    }
}

/*
  Enable memory pool.

  @return [Boolean] Returns previous state (true if enabled)
 */
static VALUE
rb_memory_pool_enable(VALUE self)
{
    VALUE ret = (memory_pool_enabled ? Qtrue : Qfalse);
    memory_pool_enabled = true;
    return ret;
}

/*
  Disable memory pool.

  @return [Boolean] Returns previous state (true if enabled)
 */
static VALUE
rb_memory_pool_disable(VALUE self)
{
    VALUE ret = (memory_pool_enabled ? Qtrue : Qfalse);
    memory_pool_enabled = false;
    return ret;
}

/*
  Returns whether memory pool is enabled or not.

  @return [Boolean] Returns the state (true if enabled)
 */
static VALUE
rb_memory_pool_enabled_p(VALUE self)
{
    return (memory_pool_enabled ? Qtrue : Qfalse);
}

/*
  Free all **non-split** free chunks of the current device, in all its arenas
  or in the arena of one stream. Without a stream, it visits what the pool kept
  for the streams that have been destroyed as well. Where CUDA keeps the pool,
  it frees what no array uses, whichever stream is given.

  @overload free_all_blocks
  @overload free_all_blocks(stream)
    @param [Integer] stream  the handle of a stream, as Stream#handle returns.
  @return [nil]
 */
static VALUE
rb_memory_pool_free_all_blocks(int argc, VALUE* argv, VALUE self)
{
    // TODO(sonots): FIX if we create a Stream object
    cudaStream_t stream_ptr = (argc < 1) ? 0 : (cudaStream_t)NUM2SIZET(argv[0]);

    cumo_cuda_runtime_check_status(free_all_blocks(argc < 1 ? NULL : &stream_ptr));
    return Qnil;
}

/*
  Free what the pool keeps for the streams that have been destroyed, bar the
  chunks of a buffer that is still partly in use.

  @return [nil]
  @private
 */
static VALUE
rb_memory_pool_free_retired_blocks(VALUE self)
{
    cumo_cuda_memory_pool_free_retired_blocks();
    return Qnil;
}

// What a count of the pool answers. CUDA is asked for some, which can fail, and
// nothing may be thrown into Ruby.
static VALUE
pool_count(size_t (cumo::internal::MemoryPool::*count)())
{
    cudaError_t status;

    try {
        return SIZET2NUM((pool.*count)());
    } catch (const cumo::internal::CUDARuntimeError& e) {
        status = e.status();
    } catch (...) {
        status = cudaErrorUnknown;
    }
    cumo_cuda_runtime_check_status(status);
    return Qnil; // should not reach here
}

/*
  Count the total number of free blocks. It counts what the pool keeps for the
  streams that have been destroyed as well, which no stream can be handed
  before a wait for the whole device has come back. Where CUDA keeps the pool,
  it is 1 if there is any free memory and 0 if not.

  @return [Integer] The total number of free blocks.
 */
static VALUE
rb_memory_pool_n_free_blocks(VALUE self)
{
    return pool_count(&cumo::internal::MemoryPool::GetNumFreeBlocks);
}

/*
  Get the total number of bytes handed out and not taken back.

  A block counts until Ruby's garbage collector frees the array that holds it,
  so an array whose last reference is gone still counts until the collector
  reaches it. Read this after GC.start for the arrays that are alive. Python
  frees an array when its last reference goes, so CuPy's used_bytes and
  PyTorch's memory_allocated drop at once where this waits for the collector.

  @return [Integer] The total number of bytes handed out and not taken back.
 */
static VALUE
rb_memory_pool_used_bytes(VALUE self)
{
    return pool_count(&cumo::internal::MemoryPool::GetUsedBytes);
}

/*
  Get the total number of bytes acquired but not used in the pool. It counts
  what the pool keeps for the streams that have been destroyed as well, which
  no stream can be handed before a wait for the whole device has come back.

  @return [Integer] The total number of bytes acquired but not used in the pool.
 */
static VALUE
rb_memory_pool_free_bytes(VALUE self)
{
    return pool_count(&cumo::internal::MemoryPool::GetFreeBytes);
}

/*
  Get the total number of bytes acquired in the pool.

  It counts the free blocks the pool keeps as well as the ones handed out, so
  it tells how much the program took rather than how much is alive. It falls
  when free blocks go back to CUDA, which free_all_blocks and Stream#destroy
  do, and so does an allocation when the GPU is short of room. The destroy of
  a raw handle does not: the pool keeps what it held for the stream, for an
  allocation to take once nothing can be writing it. It counts the pool of the
  current device.

  @return [Integer] The total number of bytes acquired in the pool.
 */
static VALUE
rb_memory_pool_total_bytes(VALUE self)
{
    return pool_count(&cumo::internal::MemoryPool::GetTotalBytes);
}

void
Init_cumo_cuda_memory_pool()
{
    VALUE mCumo = rb_define_module("Cumo");
    VALUE mCUDA = rb_define_module_under(mCumo, "CUDA");
    /*
      Document-module: Cumo::CUDA::MemoryPool

      The pool Cumo allocates device memory from. Memory that arrays let go of
      stays in the pool and is handed out again. It is enabled by default, and
      CUMO_MEMORY_POOL=OFF or disable turns it off.

      Arrays are in managed memory, except on Windows and WSL2, where the CPU
      cannot touch it while the GPU is running. There they are in memory of the
      GPU alone, and CUDA keeps the pool: total_bytes moves in larger steps
      than one array, and free_all_blocks is not for one stream.
    */
    VALUE mMemoryPool = rb_define_module_under(mCUDA, "MemoryPool");
    /*
      Document-class: Cumo::CUDA::OutOfMemoryError

      Raised when the memory pool cannot allocate device memory, even after
      it runs the GC and lets go of what it holds. Without the pool, a failed
      allocation raises Cumo::CUDA::RuntimeError.
    */
    cumo_cuda_eOutOfMemoryError = rb_define_class_under(mCUDA, "OutOfMemoryError", rb_eStandardError);
    
    rb_define_singleton_method(mMemoryPool, "enable", RUBY_METHOD_FUNC(rb_memory_pool_enable), 0);
    rb_define_singleton_method(mMemoryPool, "disable", RUBY_METHOD_FUNC(rb_memory_pool_disable), 0);
    rb_define_singleton_method(mMemoryPool, "enabled?", RUBY_METHOD_FUNC(rb_memory_pool_enabled_p), 0);
    rb_define_singleton_method(mMemoryPool, "free_all_blocks", RUBY_METHOD_FUNC(rb_memory_pool_free_all_blocks), -1);
    rb_define_singleton_method(mMemoryPool, "free_retired_blocks", RUBY_METHOD_FUNC(rb_memory_pool_free_retired_blocks), 0);
    rb_define_singleton_method(mMemoryPool, "n_free_blocks", RUBY_METHOD_FUNC(rb_memory_pool_n_free_blocks), 0);
    rb_define_singleton_method(mMemoryPool, "used_bytes", RUBY_METHOD_FUNC(rb_memory_pool_used_bytes), 0);
    rb_define_singleton_method(mMemoryPool, "free_bytes", RUBY_METHOD_FUNC(rb_memory_pool_free_bytes), 0);
    rb_define_singleton_method(mMemoryPool, "total_bytes", RUBY_METHOD_FUNC(rb_memory_pool_total_bytes), 0);

    memory_pool_enabled = cumo_env_truth("CUMO_MEMORY_POOL", 1);
}

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif
