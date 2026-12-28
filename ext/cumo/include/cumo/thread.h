#ifndef CUMO_THREAD_H
#define CUMO_THREAD_H

// What cumo uses of native threads, over pthread or Win32. A call that can
// fail returns 0 on success.

#ifdef _MSC_VER
#define CUMO_THREAD_LOCAL __declspec(thread)
#else
#define CUMO_THREAD_LOCAL __thread
#endif

#ifdef _WIN32

// The order ruby.h needs, whichever of the two is read first.
#include <winsock2.h>
#include <windows.h>

typedef SRWLOCK cumo_mutex_t;
typedef INIT_ONCE cumo_once_t;
typedef DWORD cumo_thread_key_t;
#define CUMO_ONCE_INIT INIT_ONCE_STATIC_INIT

static inline int
cumo_mutex_init(cumo_mutex_t *mutex)
{
    InitializeSRWLock(mutex);
    return 0;
}

static inline void
cumo_mutex_lock(cumo_mutex_t *mutex)
{
    AcquireSRWLockExclusive(mutex);
}

static inline void
cumo_mutex_unlock(cumo_mutex_t *mutex)
{
    ReleaseSRWLockExclusive(mutex);
}

static inline BOOL CALLBACK
cumo_once_call(PINIT_ONCE once, PVOID func, PVOID *context)
{
    (void)once;
    (void)context;
    (*(void (**)(void))func)();
    return TRUE;
}

static inline void
cumo_once(cumo_once_t *once, void (*func)(void))
{
    InitOnceExecuteOnce(once, cumo_once_call, (PVOID)&func, NULL);
}

// Fiber local storage, since a plain TLS index has no function to call when a
// thread ends. The fibers of Ruby are not fibers to Windows. The cast is
// safe, since 64-bit Windows has a single calling convention.
static inline int
cumo_thread_key_create(cumo_thread_key_t *key, void (*on_exit)(void *value))
{
    *key = FlsAlloc((PFLS_CALLBACK_FUNCTION)on_exit);
    return *key == FLS_OUT_OF_INDEXES;
}

static inline int
cumo_thread_key_set(cumo_thread_key_t key, void *value)
{
    return !FlsSetValue(key, value);
}

static inline void *
cumo_thread_key_get(cumo_thread_key_t key)
{
    return FlsGetValue(key);
}

// Whether the function of a key is called because the process ends. Windows
// calls it then for the thread that ends the process, and pthread does not.
static inline int
cumo_thread_process_exiting(void)
{
    typedef BOOLEAN (NTAPI *in_progress_t)(void);
    in_progress_t in_progress = (in_progress_t)(void (*)(void))GetProcAddress(GetModuleHandleA("ntdll.dll"), "RtlDllShutdownInProgress");
    return in_progress != NULL && in_progress();
}

#else

#include <pthread.h>

typedef pthread_mutex_t cumo_mutex_t;
typedef pthread_once_t cumo_once_t;
typedef pthread_key_t cumo_thread_key_t;
#define CUMO_ONCE_INIT PTHREAD_ONCE_INIT

static inline int
cumo_mutex_init(cumo_mutex_t *mutex)
{
    return pthread_mutex_init(mutex, NULL);
}

static inline void
cumo_mutex_lock(cumo_mutex_t *mutex)
{
    pthread_mutex_lock(mutex);
}

static inline void
cumo_mutex_unlock(cumo_mutex_t *mutex)
{
    pthread_mutex_unlock(mutex);
}

static inline void
cumo_once(cumo_once_t *once, void (*func)(void))
{
    pthread_once(once, func);
}

static inline int
cumo_thread_key_create(cumo_thread_key_t *key, void (*on_exit)(void *value))
{
    return pthread_key_create(key, on_exit);
}

static inline int
cumo_thread_key_set(cumo_thread_key_t key, void *value)
{
    return pthread_setspecific(key, value);
}

static inline void *
cumo_thread_key_get(cumo_thread_key_t key)
{
    return pthread_getspecific(key);
}

static inline int
cumo_thread_process_exiting(void)
{
    return 0;
}

#endif

#endif /* ifndef CUMO_THREAD_H */
