#ifndef CUMO_DL_H
#define CUMO_DL_H

// Opens a shared library by its file name, over dlopen or LoadLibrary.

#include "cumo/thread.h"

#ifdef _WIN32

#include <stdio.h>

static inline void *
cumo_dl_open(const char *name)
{
    return (void*)LoadLibraryA(name);
}

static inline void *
cumo_dl_symbol(void *lib, const char *name)
{
    return (void*)GetProcAddress((HMODULE)lib, name);
}

static inline void
cumo_dl_close(void *lib)
{
    FreeLibrary((HMODULE)lib);
}

// The number alone, since the text of Windows comes in the language and the
// encoding of the system.
static inline const char *
cumo_dl_error(void)
{
    static CUMO_THREAD_LOCAL char message[32];
    snprintf(message, sizeof(message), "Windows error %lu", GetLastError());
    return message;
}

#else

#include <dlfcn.h>

static inline void *
cumo_dl_open(const char *name)
{
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
}

static inline void *
cumo_dl_symbol(void *lib, const char *name)
{
    return dlsym(lib, name);
}

static inline void
cumo_dl_close(void *lib)
{
    dlclose(lib);
}

static inline const char *
cumo_dl_error(void)
{
    const char *message = dlerror();
    return message ? message : "unknown error";
}

#endif

#endif /* ifndef CUMO_DL_H */
