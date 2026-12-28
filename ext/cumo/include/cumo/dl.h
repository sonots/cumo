#ifndef CUMO_DL_H
#define CUMO_DL_H

// Opens a shared library by its file name, over dlopen or LoadLibrary.

#include "cumo/thread.h"

#ifdef _WIN32

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Looks in PATH by itself. LoadLibrary would take a file of that name from the
// current directory first, and what is there need not come from the user.
static inline void *
cumo_dl_open(const char *name)
{
    DWORD size = GetEnvironmentVariableA("PATH", NULL, 0);
    char *path = (char*)calloc((size_t)size + 1, 1);
    char *dir;
    HMODULE lib = NULL;
    DWORD error = ERROR_MOD_NOT_FOUND;

    if (path == NULL) {
        SetLastError(ERROR_NOT_ENOUGH_MEMORY);
        return NULL;
    }
    GetEnvironmentVariableA("PATH", path, size);
    for (dir = strtok(path, ";"); dir != NULL && lib == NULL; dir = strtok(NULL, ";")) {
        char file[MAX_PATH];
        int absolute = strncmp(dir, "\\\\", 2) == 0 || (dir[1] == ':' && (dir[2] == '\\' || dir[2] == '/'));

        if (!absolute || snprintf(file, sizeof(file), "%s\\%s", dir, name) >= (int)sizeof(file)) { continue; }
        if (GetFileAttributesA(file) == INVALID_FILE_ATTRIBUTES) { continue; }
        lib = LoadLibraryExA(file, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (lib == NULL) { error = GetLastError(); }
    }
    free(path);
    SetLastError(error);
    return (void*)lib;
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
