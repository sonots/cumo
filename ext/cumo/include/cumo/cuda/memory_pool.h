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

// Says that the device has finished everything issued before now, which is
// what lets the chunks of a destroyed stream go to another stream. Called
// where a whole-device wait has just come back.
void
cumo_cuda_memory_pool_device_settled(void);

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

#endif /* ifndef CUMO_CUDA_MEMORY_POOL_H */
