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

// Says that the current device is about to read or write the memory, which is
// the start of what cumo_cuda_runtime_malloc gave. Devices do not wait for each
// other, so this waits for one that may still be writing it, or reading it when
// it is to be written. Runs no Ruby, and raises what fails.
void
cumo_cuda_memory_before_use(const void *ptr, bool write);

// Runs GC.start and hands back what the pool keeps that no array uses, for a
// library that could not get memory of its own. Ruby can run in here.
void
cumo_cuda_memory_pool_make_room(void);

// Takes what the pool holds for a stream out of the arena of its handle, which
// the destroy of a stream has to do before the driver can hand the address out
// again. See SingleDeviceMemoryPool::RetireStream.
void
cumo_cuda_memory_pool_retire_stream(cudaStream_t stream_ptr);

// Says that a wait for the whole device which began when `writes` writes had
// been queued has come back. See SingleDeviceMemoryPool::DeviceWaited. Only
// from where a wait for the whole device has come back, since a wait for one
// stream does not answer for the others, and with the count read before it.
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
