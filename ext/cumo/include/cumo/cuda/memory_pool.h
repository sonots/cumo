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
// the destroy of a stream has to do before the address can be handed out
// again: a free chunk belongs to the arena of the stream it was allocated on,
// and the stream which takes the address next has no order with the work that
// was queued on this one. The memory itself is kept, and
// MemoryPool.free_all_blocks is what hands it back to CUDA.
void
cumo_cuda_memory_pool_retire_stream(cudaStream_t stream_ptr);

#if defined(__cplusplus)
#if 0
{ /* satisfy cc-mode */
#endif
}  /* extern "C" { */
#endif

#endif /* ifndef CUMO_CUDA_MEMORY_POOL_H */
