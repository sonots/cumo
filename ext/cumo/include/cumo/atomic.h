#ifndef CUMO_ATOMIC_H
#define CUMO_ATOMIC_H

#include <stddef.h>

// The compiler builtins rather than ruby/atomic.h: the size_t fetch-add
// there arrived after the oldest Ruby cumo builds with, and this header is
// read without ruby.h as well.

#ifdef _WIN32

#include <intrin.h>

static inline size_t
cumo_atomic_size_fetch_add(size_t *var, size_t n)
{
    return (size_t)_InterlockedExchangeAdd64((volatile __int64*)var, (__int64)n);
}

static inline size_t
cumo_atomic_size_load(const size_t *var)
{
    return (size_t)_InterlockedOr64((volatile __int64*)var, 0);
}

static inline void
cumo_atomic_size_store(size_t *var, size_t value)
{
    _InterlockedExchange64((volatile __int64*)var, (__int64)value);
}

static inline unsigned int
cumo_atomic_uint_fetch_add(unsigned int *var, unsigned int n)
{
    return (unsigned int)_InterlockedExchangeAdd((volatile long*)var, (long)n);
}

static inline unsigned int
cumo_atomic_uint_fetch_sub(unsigned int *var, unsigned int n)
{
    return (unsigned int)_InterlockedExchangeAdd((volatile long*)var, (long)(0 - n));
}

static inline unsigned int
cumo_atomic_uint_load(const unsigned int *var)
{
    return (unsigned int)_InterlockedOr((volatile long*)var, 0);
}

#else

static inline size_t
cumo_atomic_size_fetch_add(size_t *var, size_t n)
{
    return __atomic_fetch_add(var, n, __ATOMIC_SEQ_CST);
}

static inline size_t
cumo_atomic_size_load(const size_t *var)
{
    return __atomic_load_n(var, __ATOMIC_SEQ_CST);
}

static inline void
cumo_atomic_size_store(size_t *var, size_t value)
{
    __atomic_store_n(var, value, __ATOMIC_SEQ_CST);
}

static inline unsigned int
cumo_atomic_uint_fetch_add(unsigned int *var, unsigned int n)
{
    return __atomic_fetch_add(var, n, __ATOMIC_SEQ_CST);
}

static inline unsigned int
cumo_atomic_uint_fetch_sub(unsigned int *var, unsigned int n)
{
    return __atomic_fetch_sub(var, n, __ATOMIC_SEQ_CST);
}

static inline unsigned int
cumo_atomic_uint_load(const unsigned int *var)
{
    return __atomic_load_n(var, __ATOMIC_SEQ_CST);
}

#endif

#endif /* ifndef CUMO_ATOMIC_H */
