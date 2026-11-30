#ifndef CUMO_CUDA_MEMORY_POOL_H
#define CUMO_CUDA_MEMORY_POOL_H

#include "cumo/narray.h"
#include <cuda_runtime.h>

#if defined(__cplusplus)
extern "C" {
#if 0
} /* satisfy cc-mode */
#endif
#endif

extern VALUE cumo_cuda_eOutOfMemoryError;

char*
cumo_cuda_runtime_malloc(size_t size);

void
cumo_cuda_runtime_free(char *ptr);

// For GC free hooks, which cannot take a raise: reports a failed free on stderr
// instead of raising.
void
cumo_cuda_runtime_free_no_raise(char *ptr);

// Takes what the pool holds for a stream out of the arena of its handle, which
// the destroy of a stream has to do before the driver can hand the address out
// again. See SingleDeviceMemoryPool::RetireStream. The memory is kept, for an
// allocation to take once the device has settled.
void
cumo_cuda_memory_pool_retire_stream(cudaStream_t stream_ptr);

// Says that a wait for the whole device which began when `writes` writes had
// been queued has come back, so everything queued before then has finished.
// That is what lets the chunks of a destroyed stream go to another stream.
// Only from where a wait for the whole device has come back: a wait for one
// stream does not answer for the others. The count comes from
// cumo_cuda_launch_epoch_now, read before the wait.
void
cumo_cuda_memory_pool_device_waited(size_t writes);

// Frees what the pool keeps for the streams that have been destroyed, bar the
// chunks of a buffer that is still partly in use.
void
cumo_cuda_memory_pool_free_retired_blocks(void);

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

#endif /* ifndef CUMO_CUDA_MEMORY_POOL_H */
