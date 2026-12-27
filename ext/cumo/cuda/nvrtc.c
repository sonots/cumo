#include <ruby.h>
#include <ruby/thread.h>
#include <assert.h>
#include <limits.h>
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <nvrtc.h>
#include "cumo/cuda/nvrtc.h"
#include "cumo/cuda/handle.h"

VALUE cumo_cuda_eNVRTCError;
VALUE cumo_cuda_mNVRTC;
#define eNVRTCError cumo_cuda_eNVRTCError
#define mNVRTC cumo_cuda_mNVRTC

static cumo_cuda_handle_set_t programs;

#define NVRTC_FUNCTIONS(X) \
    X(nvrtcGetErrorString) X(nvrtcVersion) X(nvrtcCreateProgram) X(nvrtcDestroyProgram) \
    X(nvrtcCompileProgram) X(nvrtcGetPTXSize) X(nvrtcGetPTX) X(nvrtcAddNameExpression) \
    X(nvrtcGetLoweredName) X(nvrtcGetProgramLogSize) X(nvrtcGetProgramLog)

static struct {
#define NVRTC_POINTER(f) __typeof__(&f) f;
    NVRTC_FUNCTIONS(NVRTC_POINTER)
#undef NVRTC_POINTER
} nvrtc_functions;
static pthread_once_t nvrtc_once = PTHREAD_ONCE_INIT;
static char nvrtc_error[256];

static const char*
dl_error(void)
{
    const char *e = dlerror();
    return e ? e : "unknown error";
}

static void
load_nvrtc(void)
{
    char soname[32];
    void *lib;

#ifdef _WIN32
    if (CUDA_VERSION >= 12000) {
        snprintf(soname, sizeof(soname), "nvrtc64_%d0_0.dll", CUDA_VERSION / 1000);
    } else if (CUDA_VERSION >= 11020) {
        snprintf(soname, sizeof(soname), "nvrtc64_112_0.dll");
    } else {
        snprintf(soname, sizeof(soname), "nvrtc64_%d%d_0.dll", CUDA_VERSION / 1000, CUDA_VERSION % 1000 / 10);
    }
#else
    if (CUDA_VERSION >= 12000) {
        snprintf(soname, sizeof(soname), "libnvrtc.so.%d", CUDA_VERSION / 1000);
    } else if (CUDA_VERSION >= 11020) {
        snprintf(soname, sizeof(soname), "libnvrtc.so.11.2");
    } else {
        snprintf(soname, sizeof(soname), "libnvrtc.so.%d.%d", CUDA_VERSION / 1000, CUDA_VERSION % 1000 / 10);
    }
#endif
    lib = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        snprintf(nvrtc_error, sizeof(nvrtc_error), "cannot load %s: %s", soname, dl_error());
        return;
    }
#define NVRTC_RESOLVE(f)                                                                      \
    nvrtc_functions.f = (__typeof__(&f))dlsym(lib, #f);                                        \
    if (nvrtc_functions.f == NULL) {                                                           \
        snprintf(nvrtc_error, sizeof(nvrtc_error), "%s has no %s: %s", soname, #f, dl_error()); \
        dlclose(lib);                                                                          \
        return;                                                                                \
    }
    NVRTC_FUNCTIONS(NVRTC_RESOLVE)
#undef NVRTC_RESOLVE
}

static const __typeof__(nvrtc_functions)*
nvrtc(void)
{
    pthread_once(&nvrtc_once, load_nvrtc);
    if (nvrtc_error[0] != '\0') {
        rb_raise(cumo_cuda_eNVRTCError, "%s", nvrtc_error);
    }
    return &nvrtc_functions;
}

static void
check_status(nvrtcResult status)
{
    if (status != 0) {
        rb_raise(cumo_cuda_eNVRTCError, "%s (error=%d)", nvrtc()->nvrtcGetErrorString(status), status);
    }
}

/*
  The version of NVRTC.

  @return [Array<Integer>] [major, minor]
 */
static VALUE
rb_nvrtcVersion(VALUE self)
{
    int _major, _minor;
    nvrtcResult status;
    VALUE major, minor;

    status = nvrtc()->nvrtcVersion(&_major, &_minor);

    check_status(status);
    major = INT2NUM(_major);
    minor = INT2NUM(_minor);
    return rb_ary_new3(2, major, minor);
}

// NVRTC counts its string vectors with an int, so reject anything longer
// before the length is truncated into one.
static int
ary_len(VALUE ary, const char *name)
{
    long len;

    Check_Type(ary, T_ARRAY);
    len = RARRAY_LEN(ary);
    if (len > INT_MAX) {
        rb_raise(rb_eArgError, "%s is too long (%ld elements)", name, len);
    }
    return (int)len;
}

// Convert every element of ary to a String and stash the results in strings.
//
// Everything that can raise -- a non-String element, or a String holding an
// embedded NUL -- happens here, before the caller allocates its vector, so a
// bad argument cannot leak it. Holding the results in strings also keeps a
// String that came out of to_str alive while the caller uses its char*.
static void
push_strings(VALUE strings, VALUE ary, int n)
{
    int i;

    for (i = 0; i < n; i++) {
        VALUE str = rb_str_to_str(rb_ary_entry(ary, i));
        StringValueCStr(str);
        rb_ary_push(strings, str);
    }
}

// Check every element again, which push_strings did as it went: converting a
// later element is Ruby, and Ruby is free to put a NUL in one already checked.
static void
check_cstrs(VALUE strings)
{
    long i;

    for (i = 0; i < RARRAY_LEN(strings); i++) {
        VALUE s = RARRAY_AREF(strings, i);
        StringValueCStr(s);
    }
}

// Fill buf from strings[from, n]. Cannot raise: push_strings converted and
// NUL-terminated every element already.
static void
fill_cstrs(const char **buf, VALUE strings, int from, int n)
{
    int i;

    for (i = 0; i < n; i++) {
        buf[i] = RSTRING_PTR(RARRAY_AREF(strings, (long)from + i));
    }
}

static const char **
alloc_cstrs(long n)
{
    const char **buf = (const char **)malloc((size_t)n * sizeof(char *));
    if (buf == NULL) {
        rb_raise(rb_eNoMemError, "failed to allocate %ld string pointers", n);
    }
    return buf;
}

struct nvrtcCreateProgramParam {
    nvrtcProgram *prog;
    const char* src;
    const char *name;
    int numHeaders;
    const char** headers;
    const char** includeNames;
};

static void*
nvrtcCreateProgram_without_gvl_cb(void *param)
{
    struct nvrtcCreateProgramParam *p = param;
    nvrtcResult status;
    status = nvrtc_functions.nvrtcCreateProgram(p->prog, p->src, p->name, p->numHeaders, p->headers, p->includeNames);
    return (void *)status;
}

/*
  Creates a program from CUDA source, which NVRTCProgram wraps.

  @param src [String] the CUDA source.
  @param name [String] the name of the source, for messages.
  @param headers [Array<String>] the sources of headers.
  @param includeNames [Array<String>] the name that #include uses for each of headers, as many as headers.
  @return [Integer] the program handle.
  @raise [ArgumentError] when headers and includeNames differ in length.
 */
static VALUE
rb_nvrtcCreateProgram(
        VALUE self,
        VALUE src,
        VALUE name,
        VALUE headers,
        VALUE includeNames)
{
    nvrtcResult status;
    nvrtcProgram _prog;
    const char* _src;
    const char* _name;
    int _numHeaders;

    // Converting is Ruby, and Ruby is free to replace the string another
    // pointer was taken from, so every conversion happens before any pointer
    // is taken. The pointers are read at the bottom, with nothing between
    // them and the call.
    StringValue(src);
    StringValue(name);
    _numHeaders = ary_len(headers, "headers");
    const char** _headers = NULL;
    const char** _includeNames = NULL;
    VALUE strings;

    nvrtc();
    // nvrtcCreateProgram reads numHeaders entries out of includeNames as well,
    // so a shorter array would be read past its end.
    if (ary_len(includeNames, "include_names") != _numHeaders) {
        rb_raise(rb_eArgError,
                 "headers and include_names must have the same length (%d vs %ld)",
                 _numHeaders, RARRAY_LEN(includeNames));
    }

    strings = rb_ary_new_capa((long)_numHeaders * 2);
    push_strings(strings, headers, _numHeaders);
    push_strings(strings, includeNames, _numHeaders);
    check_cstrs(strings);

    // Before the allocation below, which nothing frees on the way out of a
    // raise, and these two are the last thing here that can raise.
    _src = StringValueCStr(src);
    _name = StringValueCStr(name);

    if (_numHeaders > 0) {
        // Both vectors come out of one allocation, so there is one pointer to
        // free rather than two.
        _headers = alloc_cstrs((long)_numHeaders * 2);
        _includeNames = _headers + _numHeaders;
        fill_cstrs(_headers, strings, 0, _numHeaders);
        fill_cstrs(_includeNames, strings, _numHeaders, _numHeaders);
    }
    {
        struct nvrtcCreateProgramParam param = {&_prog, _src, _name, _numHeaders, _headers, _includeNames};
        status = (nvrtcResult)rb_thread_call_without_gvl(nvrtcCreateProgram_without_gvl_cb, &param, NULL, NULL);
    }

    free(_headers);
    RB_GC_GUARD(src);
    RB_GC_GUARD(name);
    RB_GC_GUARD(strings);
    check_status(status);
    cumo_cuda_handle_set_add(&programs, (size_t)_prog);
    return SIZET2NUM((size_t)_prog);
}

struct nvrtcDestroyProgramParam {
    nvrtcProgram *prog;
};

static void*
nvrtcDestroyProgram_without_gvl_cb(void *param)
{
    struct nvrtcDestroyProgramParam *p = param;
    nvrtcResult status;
    status = nvrtc_functions.nvrtcDestroyProgram(p->prog);
    return (void *)status;
}

/*
  Destroys a program.

  @param prog [Integer] a program handle.
  @return [nil]
 */
static VALUE
rb_nvrtcDestroyProgram(VALUE self, VALUE prog)
{
    nvrtcResult status;
    nvrtcProgram _prog = (nvrtcProgram)cumo_cuda_handle_take(&programs, prog, "nvrtcProgram");

    struct nvrtcDestroyProgramParam param = {&_prog};
    nvrtc();
    status = (nvrtcResult)rb_thread_call_without_gvl(nvrtcDestroyProgram_without_gvl_cb, &param, NULL, NULL);

    check_status(status);
    return Qnil;
}

struct nvrtcCompileProgramParam {
    nvrtcProgram prog;
    int numOptions;
    const char** options;
};

static void*
nvrtcCompileProgram_without_gvl_cb(void *param)
{
    struct nvrtcCompileProgramParam *p = param;
    nvrtcResult status;
    status = nvrtc_functions.nvrtcCompileProgram(p->prog, p->numOptions, p->options);
    return (void *)status;
}

/*
  Compiles a program.

  @param prog [Integer] a program handle.
  @param options [Array<String>] NVRTC options.
  @return [nil]
  @raise [Cumo::CUDA::NVRTCError] when the compile fails, whose log nvrtcGetProgramLog gives.
 */
static VALUE
rb_nvrtcCompileProgram(VALUE self, VALUE prog, VALUE options)
{
    nvrtcResult status;
    nvrtcProgram _prog;
    // Converted where Ruby still runs and looked up below, where it no longer
    // does: resolving it is to_int, and that Ruby can both destroy the program
    // and put a NUL in an option that has been checked for one.
    size_t given = NUM2SIZET(prog);
    int _numOptions = ary_len(options, "options");
    const char** _options = NULL;
    VALUE strings;

    nvrtc();
    strings = rb_ary_new_capa(_numOptions);
    push_strings(strings, options, _numOptions);
    check_cstrs(strings);
    _prog = (nvrtcProgram)cumo_cuda_handle_get_now(&programs, given, "nvrtcProgram");

    if (_numOptions > 0) {
        _options = alloc_cstrs(_numOptions);
        fill_cstrs(_options, strings, 0, _numOptions);
    }

    {
        struct nvrtcCompileProgramParam param = {_prog, _numOptions, _options};
        status = (nvrtcResult)rb_thread_call_without_gvl(nvrtcCompileProgram_without_gvl_cb, &param, NULL, NULL);
    }

    free(_options);
    RB_GC_GUARD(strings);
    check_status(status);
    return Qnil;
}

/*
  The PTX of a compiled program, with the NUL that ends it, as cuLinkAddData
  takes PTX.

  @param prog [Integer] a program handle.
  @return [String]
 */
static VALUE
rb_nvrtcGetPTX(VALUE self, VALUE prog)
{
    nvrtcResult status;
    nvrtcProgram _prog = (nvrtcProgram)cumo_cuda_handle_get(&programs, prog, "nvrtcProgram");
    size_t _ptxSizeRet;
    char *_ptx;
    VALUE ptx;

    status = nvrtc()->nvrtcGetPTXSize(_prog, &_ptxSizeRet);
    check_status(status);

    ptx = rb_str_new(NULL, _ptxSizeRet);
    _ptx = RSTRING_PTR(ptx);
    status = nvrtc()->nvrtcGetPTX(_prog, _ptx);
    check_status(status);

    return ptx;
}

/*
  Names a template instantiation or other C++ entity whose mangled name the
  program is to report after it is compiled.

  @param [Integer] prog
  @param [String] name_expression such as "kernel<float>"
  @raise [Cumo::CUDA::NVRTCError]
 */
static VALUE
rb_nvrtcAddNameExpression(VALUE self, VALUE prog, VALUE name_expression)
{
    nvrtcProgram _prog;

    // The handle between the two conversions: resolving it is to_int, which
    // is Ruby, and the NUL a String is checked for here can be put in there.
    StringValue(name_expression);
    _prog = (nvrtcProgram)cumo_cuda_handle_get(&programs, prog, "nvrtcProgram");
    check_status(nvrtc()->nvrtcAddNameExpression(_prog, StringValueCStr(name_expression)));
    RB_GC_GUARD(name_expression);
    return Qnil;
}

/*
  Returns the mangled name of a name expression given before the program
  was compiled, which is the name cuModuleGetFunction takes.

  @param [Integer] prog
  @param [String] name_expression
  @return [String]
  @raise [Cumo::CUDA::NVRTCError]
 */
static VALUE
rb_nvrtcGetLoweredName(VALUE self, VALUE prog, VALUE name_expression)
{
    nvrtcProgram _prog;
    const char *lowered = NULL;

    StringValue(name_expression);
    _prog = (nvrtcProgram)cumo_cuda_handle_get(&programs, prog, "nvrtcProgram");
    check_status(nvrtc()->nvrtcGetLoweredName(_prog, StringValueCStr(name_expression), &lowered));
    RB_GC_GUARD(name_expression);
    return rb_str_new_cstr(lowered);
}

/*
  The log of the last compile of a program, which ends with a NUL.

  @param prog [Integer] a program handle.
  @return [String]
 */
static VALUE
rb_nvrtcGetProgramLog(VALUE self, VALUE prog)
{
    nvrtcResult status;
    nvrtcProgram _prog = (nvrtcProgram)cumo_cuda_handle_get(&programs, prog, "nvrtcProgram");
    size_t _logSizeRet;
    char *_log;
    VALUE log;

    status = nvrtc()->nvrtcGetProgramLogSize(_prog, &_logSizeRet);
    check_status(status);

    log = rb_str_new(NULL, _logSizeRet);
    _log = RSTRING_PTR(log);
    status = nvrtc()->nvrtcGetProgramLog(_prog, _log);
    check_status(status);

    return log;
}

void
Init_cumo_cuda_nvrtc()
{
    VALUE mCumo = rb_define_module("Cumo");
    VALUE mCUDA = rb_define_module_under(mCumo, "CUDA");
    /*
      Document-module: Cumo::CUDA::NVRTC

      The functions of NVRTC under their own names, with program handles as
      Integers. NVRTCProgram and Compiler wrap them.
    */
    mNVRTC = rb_define_module_under(mCUDA, "NVRTC");
    /*
      Document-class: Cumo::CUDA::NVRTCError

      Raised when a call to NVRTC fails. NVRTCProgram#compile turns a failed
      compile into Cumo::CUDA::CompileError.
    */
    eNVRTCError = rb_define_class_under(mCUDA, "NVRTCError", rb_eStandardError);

    cumo_cuda_handle_set_init(&programs);

    rb_define_singleton_method(mNVRTC, "nvrtcVersion", rb_nvrtcVersion, 0);
    rb_define_singleton_method(mNVRTC, "nvrtcCreateProgram", rb_nvrtcCreateProgram, 4);
    rb_define_singleton_method(mNVRTC, "nvrtcDestroyProgram", rb_nvrtcDestroyProgram, 1);
    rb_define_singleton_method(mNVRTC, "nvrtcCompileProgram", rb_nvrtcCompileProgram, 2);
    rb_define_singleton_method(mNVRTC, "nvrtcGetPTX", rb_nvrtcGetPTX, 1);
    rb_define_singleton_method(mNVRTC, "nvrtcAddNameExpression", rb_nvrtcAddNameExpression, 2);
    rb_define_singleton_method(mNVRTC, "nvrtcGetLoweredName", rb_nvrtcGetLoweredName, 2);
    rb_define_singleton_method(mNVRTC, "nvrtcGetProgramLog", rb_nvrtcGetProgramLog, 1);
}
