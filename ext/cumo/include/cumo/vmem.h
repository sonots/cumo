#ifndef CUMO_VMEM_H
#define CUMO_VMEM_H

// A range of addresses that takes up memory only where it is used. The part to
// be used has to be committed first, or touching it crashes on Windows.

#include <stddef.h>

#ifdef _WIN32

// The order ruby.h needs, whichever of the two is read first.
#include <winsock2.h>
#include <windows.h>

// NULL if there is no such range.
static inline void *
cumo_vmem_reserve(size_t size)
{
    return VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_READWRITE);
}

// Returns nonzero if there is no memory for it. What is committed already
// keeps its contents.
static inline int
cumo_vmem_commit(void *ptr, size_t size)
{
    return VirtualAlloc(ptr, size, MEM_COMMIT, PAGE_READWRITE) == NULL;
}

static inline void
cumo_vmem_release(void *ptr, size_t size)
{
    (void)size;
    VirtualFree(ptr, 0, MEM_RELEASE);
}

#else

#include <sys/mman.h>

static inline void *
cumo_vmem_reserve(size_t size)
{
    void *ptr = mmap(NULL, size, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE, -1, 0);
    return ptr == MAP_FAILED ? NULL : ptr;
}

static inline int
cumo_vmem_commit(void *ptr, size_t size)
{
    (void)ptr;
    (void)size;
    return 0;
}

static inline void
cumo_vmem_release(void *ptr, size_t size)
{
    munmap(ptr, size);
}

#endif

#endif /* ifndef CUMO_VMEM_H */
