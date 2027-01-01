#include <ruby.h>
#include <ruby/thread.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "cumo/cuda/driver.h"
#include "cumo/cuda/handle.h"
#include "cumo/narray.h"
#include "cumo/intern.h"
#include "cumo/cuda/runtime.h"

VALUE cumo_cuda_eDriverError;
VALUE cumo_cuda_mDriver;
#define eDriverError cumo_cuda_eDriverError
#define mDriver cumo_cuda_mDriver

static cumo_cuda_handle_set_t link_states;
static cumo_cuda_handle_set_t modules;
// A function is only as live as the module it came from, so the table keeps
// the owning module against each CUfunction.
static cumo_cuda_handle_set_t functions;

static void
check_status(CUresult status)
{
    if (status != 0) {
        const char *errname = NULL;
        const char *errstring = NULL;
        CUresult named = cuGetErrorName(status, &errname);
        cuGetErrorString(status, &errstring);
        // cuGetErrorName is the driver's as well. Without one, cuda.lib on Windows
        // and the stub of libcuda on Linux answer it with an error of their own.
        // A driver that does not know the number gives CUDA_ERROR_INVALID_VALUE.
        if (named != CUDA_SUCCESS && named != CUDA_ERROR_INVALID_VALUE) {
            rb_raise(cumo_cuda_eDriverError, "the NVIDIA driver was not loaded. Install it if it is missing. The CUDA Toolkit may not include it (error=%d)", status);
        }
        // bind_context_if_none gives the errors only the runtime has as well, such
        // as a driver too old for it.
        if (errname == NULL) {
            errname = cudaGetErrorName((cudaError_t)status);
            errstring = cudaGetErrorString((cudaError_t)status);
        }
        rb_raise(cumo_cuda_eDriverError, "%s %s (error=%d)", errname, errstring, status);
    }
}

// The runtime API binds the primary context to a thread at its first call that
// needs one. The driver API never does, and answers CUDA_ERROR_INVALID_CONTEXT.
static CUresult
bind_context_if_none(void)
{
    CUcontext context;
    int device;
    CUresult status = cuCtxGetCurrent(&context);
    cudaError_t failed;

    if (status != CUDA_SUCCESS || context != NULL) { return status; }
    failed = cudaGetDevice(&device);
    if (failed == cudaSuccess) { failed = cudaSetDevice(device); }
    // The next kernel launch would raise the error the runtime keeps.
    if (failed != cudaSuccess) { cudaGetLastError(); }
    // An error that both APIs have has the same number in them.
    return (CUresult)failed;
}

///////////////////////////////////////////////
// Context Management
//////////////////////////////////////////////

/*
  Creates a context on the device and makes it current in the calling
  thread. Cumo runs on the primary context of the device, so kernels it
  loaded before fail in this thread with CUDA_ERROR_INVALID_HANDLE, and
  nothing here makes the primary context current again.

  @param flags [Integer]
  @param dev [Integer] a device handle from cuDeviceGet.
  @return [Integer] the context handle.
 */
static VALUE
rb_cuCtxCreate(VALUE self, VALUE flags, VALUE dev)
{
    unsigned int _flags = NUM2INT(flags);
    CUdevice _dev = (CUdevice)NUM2INT(dev);
    CUcontext _pctx;
    CUresult status;

#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
    status = cuCtxCreate(&_pctx, NULL, _flags, _dev);
#else
    status = cuCtxCreate(&_pctx, _flags, _dev);
#endif

    check_status(status);
    return SIZET2NUM((size_t)_pctx);
}

/*
  The context current in the calling thread.

  @return [Integer] the context handle, 0 when there is none.
 */
static VALUE
rb_cuCtxGetCurrent(VALUE self)
{
    CUcontext ctx;
    CUresult status;

    status = cuCtxGetCurrent(&ctx);
    check_status(status);

    return SIZET2NUM((size_t)ctx);
}

///////////////////////////////////////////////
// Device Management
//////////////////////////////////////////////

/*
  The device handle of the device with that ordinal.

  @param ordinal [Integer]
  @return [Integer]
 */
static VALUE
rb_cuDeviceGet(VALUE self, VALUE ordinal)
{
    int _ordinal = NUM2INT(ordinal);
    CUdevice _device;
    CUresult status;

    status = cuDeviceGet(&_device, _ordinal);

    check_status(status);
    return INT2NUM(_device);
}

///////////////////////////////////////////////
// Module Load and Kernel Execution
//////////////////////////////////////////////

struct cuLinkAddDataParam {
    CUlinkState state;
    CUjitInputType type;
    void* data;
    size_t size;
    const char* name;
    unsigned int numOptions;
    CUjit_option* options;
    void ** optionValues;
};

static void *
cuLinkAddData_without_gvl_cb(void *param)
{
    struct cuLinkAddDataParam *p = param;
    CUresult status;
    status = cuLinkAddData(p->state, p->type, p->data, p->size, p->name, p->numOptions, p->options, p->optionValues);
    return (void *)status;
}

/*
  Adds data to a link.

  @param state [Integer] a link state handle.
  @param type [Integer] one of the CU_JIT_INPUT_* constants.
  @param data [String] for PTX, text that ends with a NUL, as nvrtcGetPTX returns it.
  @param name [String]
  @return [nil]
 */
static VALUE
rb_cuLinkAddData(VALUE self, VALUE state, VALUE type, VALUE data, VALUE name)
{
    // TODO(sonots): Support options.
    CUjitInputType _type = (CUjitInputType)NUM2INT(type);
    void* _data;
    size_t _size;
    const char* _name;
    CUlinkState _state;
    CUresult status;

    // Resolving the handle is Ruby, and Ruby is free to replace a string a
    // pointer was taken from, so the pointers are taken after it.
    StringValue(data);
    StringValue(name);
    _state = (CUlinkState)cumo_cuda_handle_get(&link_states, state, "CUlinkState");
    // The name is a plain C string cuLinkAddData reports errors with, and
    // terminating it can take another buffer when it is the image's string as
    // well, so it goes first. The image may be a cubin, so it is taken by
    // length and allowed to hold NUL bytes.
    _name = StringValueCStr(name);
    _data = (void *)StringValuePtr(data);
    _size = RSTRING_LEN(data);

    struct cuLinkAddDataParam param = {_state, _type, _data, _size, _name, 0, (CUjit_option*)0, (void**)0};
    status = (CUresult)rb_thread_call_without_gvl(cuLinkAddData_without_gvl_cb, &param, NULL, NULL);
    //status = cuLinkAddData(_state, _type, _data, _size, _name, 0, (CUjit_option*)0, (void**)0);

    RB_GC_GUARD(data);
    RB_GC_GUARD(name);
    check_status(status);
    return Qnil;
}

struct cuLinkAddFileParam {
    CUlinkState state;
    CUjitInputType type;
    const char* path;
    unsigned int numOptions;
    CUjit_option* options;
    void ** optionValues;
};

static void *
cuLinkAddFile_without_gvl_cb(void *param)
{
    struct cuLinkAddFileParam *p = param;
    CUresult status;
    status = cuLinkAddFile(p->state, p->type, p->path, p->numOptions, p->options, p->optionValues);
    return (void *)status;
}

/*
  Adds a file to a link.

  @param state [Integer] a link state handle.
  @param type [Integer] one of the CU_JIT_INPUT_* constants.
  @param path [String]
  @return [nil]
 */
static VALUE
rb_cuLinkAddFile(VALUE self, VALUE state, VALUE type, VALUE path)
{
    // TODO(sonots): Support options.
    CUjitInputType _type = (CUjitInputType)NUM2INT(type);
    const char* _path;
    CUlinkState _state;
    CUresult status;

    // The handle first: resolving it is Ruby, which can replace the path.
    StringValue(path);
    _state = (CUlinkState)cumo_cuda_handle_get(&link_states, state, "CUlinkState");
    _path = StringValueCStr(path);

    struct cuLinkAddFileParam param = {_state, _type, _path, 0, (CUjit_option*)0, (void **)0};
    status = (CUresult)rb_thread_call_without_gvl(cuLinkAddFile_without_gvl_cb, &param, NULL, NULL);
    //status = cuLinkAddFile(_state, _type, _path, 0, (CUjit_option*)0, (void **)0);

    RB_GC_GUARD(path);
    check_status(status);
    return Qnil;
}

struct cuLinkCompleteParam {
    CUlinkState state;
    void** cubinOut;
    size_t* sizeOut;
};

static void *
cuLinkComplete_without_gvl_cb(void *param)
{
    struct cuLinkCompleteParam *p = param;
    CUresult status;
    status = cuLinkComplete(p->state, p->cubinOut, p->sizeOut);
    return (void *)status;
}

/*
  Links what was added.

  @param state [Integer] a link state handle.
  @return [String] the cubin.
 */
static VALUE
rb_cuLinkComplete(VALUE self, VALUE state)
{
    CUlinkState _state = (CUlinkState)cumo_cuda_handle_get(&link_states, state, "CUlinkState");
    void* _cubinOut;
    size_t _sizeOut;
    CUresult status;

    struct cuLinkCompleteParam param = {_state, &_cubinOut, &_sizeOut};
    status = (CUresult)rb_thread_call_without_gvl(cuLinkComplete_without_gvl_cb, &param, NULL, NULL);
    //status = cuLinkComplete(_state, &_cubinOut, &_sizeOut);

    check_status(status);
    return rb_str_new((char *)_cubinOut, cumo_len(_sizeOut));
}

struct cuLinkCreateParam {
    unsigned int numOptions;
    CUjit_option* options;
    void** optionValues;
    CUlinkState* state;
};

static void *
cuLinkCreate_without_gvl_cb(void *param)
{
    struct cuLinkCreateParam *p = param;
    CUresult status;
    status = bind_context_if_none();
    if (status == CUDA_SUCCESS) { status = cuLinkCreate(p->numOptions, p->options, p->optionValues, p->state); }
    return (void *)status;
}

/*
  Creates a link state, which LinkState wraps.

  @return [Integer] the link state handle.
 */
static VALUE
rb_cuLinkCreate(VALUE self)
{
    // TODO(sonots): Support options.
    CUlinkState state;
    CUresult status;

    struct cuLinkCreateParam param = {0, (CUjit_option*)0, (void**)0, &state};
    status = (CUresult)rb_thread_call_without_gvl(cuLinkCreate_without_gvl_cb, &param, NULL, NULL);
    //status = cuLinkCreate(0, (CUjit_option*)0, (void**)0, &state);

    check_status(status);
    cumo_cuda_handle_set_add(&link_states, (size_t)state);
    return SIZET2NUM((size_t)state);
}

struct cuLinkDestroyParam {
    CUlinkState state;
};

static void *
cuLinkDestroy_without_gvl_cb(void *param)
{
    struct cuLinkDestroyParam *p = param;
    CUresult status;
    status = cuLinkDestroy(p->state);
    return (void *)status;
}

/*
  Destroys a link state.

  @param state [Integer] a link state handle.
  @return [nil]
 */
static VALUE
rb_cuLinkDestroy(VALUE self, VALUE state)
{
    CUlinkState _state = (CUlinkState)cumo_cuda_handle_take(&link_states, state, "CUlinkState");
    CUresult status;

    struct cuLinkDestroyParam param = {_state};
    status = (CUresult)rb_thread_call_without_gvl(cuLinkDestroy_without_gvl_cb, &param, NULL, NULL);
    //status = cuLinkDestroy(_state);

    check_status(status);
    return Qnil;
}

struct cuModuleGetFunctionParam {
    CUfunction* hfunc;
    CUmodule hmod;
    const char* name;
};

static void *
cuModuleGetFunction_without_gvl_cb(void *param)
{
    struct cuModuleGetFunctionParam *p = param;
    CUresult status;
    status = cuModuleGetFunction(p->hfunc, p->hmod, p->name);
    return (void *)status;
}

/*
  The function handle of the kernel of that name in a module. A kernel
  declared extern "C" is found by its name, and any other C++ kernel by
  its mangled name.

  @param hmod [Integer] a module handle.
  @param name [String]
  @return [Integer]
 */
static VALUE
rb_cuModuleGetFunction(VALUE self, VALUE hmod, VALUE name)
{
    CUfunction _hfunc;
    const char* _name;
    CUmodule _hmod;
    CUresult status;

    // The handle first: resolving it is Ruby, which can replace the name.
    StringValue(name);
    _hmod = (CUmodule)cumo_cuda_handle_get(&modules, hmod, "CUmodule");
    _name = StringValueCStr(name);

    struct cuModuleGetFunctionParam param = {&_hfunc, _hmod, _name};
    status = (CUresult)rb_thread_call_without_gvl(cuModuleGetFunction_without_gvl_cb, &param, NULL, NULL);
    //status = cuModuleGetFunction(&_hfunc, _hmod, _name);

    RB_GC_GUARD(name);
    check_status(status);

    rb_nativethread_lock_lock(&functions.lock);
    st_insert(functions.table, (st_data_t)_hfunc, (st_data_t)_hmod);
    rb_nativethread_lock_unlock(&functions.lock);
    return SIZET2NUM((size_t)_hfunc);
}

struct cuModuleGetGlobalParam {
    CUdeviceptr* dptr;
    size_t* bytes;
    CUmodule hmod;
    const char* name;
};

static void *
cuModuleGetGlobal_without_gvl_cb(void *param)
{
    struct cuModuleGetGlobalParam *p = param;
    CUresult status;
    status = cuModuleGetGlobal(p->dptr, p->bytes, p->hmod, p->name);
    return (void *)status;
}

/*
  The bytes of the global variable of that name in a module, read from the
  device, where the CUDA function gives its address and size.

  @param hmod [Integer] a module handle.
  @param name [String]
  @return [String]
 */
static VALUE
rb_cuModuleGetGlobal(VALUE self, VALUE hmod, VALUE name)
{
    CUdeviceptr _dptr;
    size_t _bytes;
    const char* _name;
    CUmodule _hmod;
    CUresult status;
    VALUE ret;

    // The handle first: resolving it is Ruby, which can replace the name.
    StringValue(name);
    _hmod = (CUmodule)cumo_cuda_handle_get(&modules, hmod, "CUmodule");
    _name = StringValueCStr(name);

    struct cuModuleGetGlobalParam param = {&_dptr, &_bytes, _hmod, _name};
    status = (CUresult)rb_thread_call_without_gvl(cuModuleGetGlobal_without_gvl_cb, &param, NULL, NULL);
    //status = cuModuleGetGlobal(&_dptr, &_bytes, _hmod, _name);

    RB_GC_GUARD(name);
    check_status(status);

    // _dptr addresses device memory, which the host cannot read directly.
    ret = rb_str_new(NULL, cumo_len(_bytes));
    cumo_cuda_runtime_check_status(cumo_cuda_runtime_memcpy_to_host(RSTRING_PTR(ret), (const void*)_dptr, _bytes));
    return ret;
}

struct cuModuleLoadParam {
    CUmodule* module;
    const char* fname;
};

static void *
cuModuleLoad_without_gvl_cb(void *param)
{
    struct cuModuleLoadParam *p = param;
    CUresult status;
    status = bind_context_if_none();
    if (status == CUDA_SUCCESS) { status = cuModuleLoad(p->module, p->fname); }
    return (void *)status;
}

/*
  Loads a module from a file, such as a cubin or a PTX file.

  @param fname [String]
  @return [Integer] the module handle.
 */
static VALUE
rb_cuModuleLoad(VALUE self, VALUE fname)
{
    CUmodule _module;
    const char* _fname = StringValueCStr(fname);
    CUresult status;

    struct cuModuleLoadParam param = {&_module, _fname};
    status = (CUresult)rb_thread_call_without_gvl(cuModuleLoad_without_gvl_cb, &param, NULL, NULL);
    //status = cuModuleLoad(&_module, _fname);

    RB_GC_GUARD(fname);
    check_status(status);
    cumo_cuda_handle_set_add(&modules, (size_t)_module);
    return SIZET2NUM((size_t)_module);
}

struct cuModuleLoadDataParam {
    CUmodule* module;
    const void* image;
};

static void *
cuModuleLoadData_without_gvl_cb(void *param)
{
    struct cuModuleLoadDataParam *p = param;
    CUresult status;
    status = bind_context_if_none();
    if (status == CUDA_SUCCESS) { status = cuModuleLoadData(p->module, p->image); }
    return (void *)status;
}

/*
  Loads a module from a cubin, fatbin or PTX image held in a String.

  @param image [String]
  @return [Integer] the module handle.
 */
static VALUE
rb_cuModuleLoadData(VALUE self, VALUE image)
{
    CUmodule _module;
    // A cubin is binary, so the image is not required to be NUL-free.
    const void* _image = (void*)StringValuePtr(image);
    CUresult status;

    struct cuModuleLoadDataParam param = {&_module, _image};
    status = (CUresult)rb_thread_call_without_gvl(cuModuleLoadData_without_gvl_cb, &param, NULL, NULL);
    //status = cuModuleLoadData(&_module, _image);

    RB_GC_GUARD(image);
    check_status(status);
    cumo_cuda_handle_set_add(&modules, (size_t)_module);
    return SIZET2NUM((size_t)_module);
}

struct cuModuleUnloadParam {
    CUmodule hmod;
};

static void *
cuModuleUnload_without_gvl_cb(void *param)
{
    struct cuModuleUnloadParam *p = param;
    CUresult status;
    status = cuModuleUnload(p->hmod);
    return (void *)status;
}

static int
forget_function(st_data_t key, st_data_t owner, st_data_t hmod)
{
    return owner == hmod ? ST_DELETE : ST_CONTINUE;
}

/*
  Unloads a module.

  @param hmod [Integer] a module handle.
  @return [nil]
 */
static VALUE
rb_cuModuleUnload(VALUE self, VALUE hmod)
{
    CUmodule _hmod = (CUmodule)cumo_cuda_handle_take(&modules, hmod, "CUmodule");
    CUresult status;

    // The driver hands the address out again for the next module, so a
    // function of this one must not pass as live once that happens.
    rb_nativethread_lock_lock(&functions.lock);
    st_foreach(functions.table, forget_function, (st_data_t)_hmod);
    rb_nativethread_lock_unlock(&functions.lock);

    struct cuModuleUnloadParam param = {_hmod};
    status = (CUresult)rb_thread_call_without_gvl(cuModuleUnload_without_gvl_cb, &param, NULL, NULL);
    //status = cuModuleUnload(_hmod);

    check_status(status);
    return Qnil;
}

///////////////////////////////////////////////
// Execution Control
//////////////////////////////////////////////

// Runs no Ruby, for a caller that has converted what Ruby handed it already.
static CUfunction
function_get_now(size_t handle)
{
    int found;

    rb_nativethread_lock_lock(&functions.lock);
    found = st_lookup(functions.table, (st_data_t)handle, 0);
    rb_nativethread_lock_unlock(&functions.lock);
    if (!found) {
        rb_raise(rb_eArgError, "not a live CUfunction");
    }
    return (CUfunction)handle;
}

typedef union {
    void *ptr;
    long long ll;
    double d;
} kernel_arg_t;

static int
kernel_arg_is_typed_narray(VALUE v)
{
    if (!rb_obj_is_kind_of(v, cumo_cNArray)) return 0;
    if (rb_obj_is_kind_of(v, cumo_cBit) || rb_obj_is_kind_of(v, cumo_cRObject)) {
        rb_raise(rb_eTypeError, "a %s cannot be handed to a kernel", rb_obj_classname(v));
    }
    return 1;
}

static int
kernel_arg_is_narray(VALUE v)
{
    if (!kernel_arg_is_typed_narray(v)) return 0;
    if (cumo_na_check_contiguous(v) != Qtrue) {
        rb_raise(rb_eArgError, "a kernel takes a contiguous NArray, and this one is a view with a stride or an index");
    }
    return 1;
}

/*
  @param [Cumo::NArray] narray
  @return [Array, nil] [address, strides in elements, first byte, last byte + 1], nil for an index view
  @private
 */
static VALUE
rb_narray_view_layout(VALUE self, VALUE narray)
{
    cumo_narray_t *na;
    VALUE strides;
    ssize_t elmsz, s, lo = 0, hi = 0;
    int k;
    char *ptr;

    if (!kernel_arg_is_typed_narray(narray)) {
        rb_raise(rb_eTypeError, "a %s has no layout to hand to a kernel", rb_obj_classname(narray));
    }
    CumoGetNArray(narray, na);
    // allocate is a Ruby method and can give this array another shape, and
    // taking the pointer of a view runs it as well, so both of them happen
    // before the shape and the strides are read rather than between reading
    // them and using them. An array that has no buffer yet is given one,
    // which a read on its own refuses to do.
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_DATA_T && CUMO_NA_DATA_PTR(na) == NULL && na->size > 0) {
        rb_funcall(narray, rb_intern("allocate"), 0);
    }
    ptr = cumo_na_get_offset_pointer_for_read(narray);
    elmsz = (ssize_t)cumo_na_element_stride(narray);
    strides = rb_ary_new_capa(na->ndim);
    if (CUMO_NA_TYPE(na) == CUMO_NARRAY_VIEW_T) {
        for (k = 0; k < na->ndim; k++) {
            cumo_stridx_t sdx = CUMO_NA_VIEW_STRIDX(na)[k];
            if (CUMO_SDX_IS_INDEX(sdx)) return Qnil;
            s = CUMO_SDX_GET_STRIDE(sdx);
            if (s % elmsz != 0) return Qnil;
            rb_ary_push(strides, SSIZET2NUM(na->shape[k] == 1 ? 0 : s / elmsz));
        }
    } else {
        s = 1;
        for (k = na->ndim; k--;) {
            rb_ary_store(strides, k, SSIZET2NUM(na->shape[k] == 1 ? 0 : s));
            s *= (ssize_t)na->shape[k];
        }
    }
    for (k = 0; k < na->ndim; k++) {
        ssize_t d = NUM2SSIZET(RARRAY_AREF(strides, k)) * (ssize_t)(na->shape[k] - 1);
        if (d < 0) lo += d; else hi += d;
    }
    RB_GC_GUARD(narray);
    return rb_ary_new_from_args(4, ULL2NUM((unsigned long long)(uintptr_t)ptr), strides,
        ULL2NUM((unsigned long long)(uintptr_t)(ptr + lo * elmsz)),
        ULL2NUM((unsigned long long)(uintptr_t)(na->size == 0 ? ptr : ptr + (hi + 1) * elmsz)));
}

static size_t
kernel_arg_set(VALUE v, kernel_arg_t *slot, void **param)
{
    if (RB_FLOAT_TYPE_P(v)) {
        slot->d = NUM2DBL(v);
        *param = &slot->d;
        return sizeof(double);
    } else if (RB_INTEGER_TYPE_P(v)) {
        slot->ll = NUM2LL(v);
        *param = &slot->ll;
        return sizeof(long long);
    }
    rb_raise(rb_eTypeError, "a kernel argument is an NArray, an Integer, a Float or a String of packed bytes, not a %s", rb_obj_classname(v));
}

#if CUDA_VERSION >= 12040
// The driver knows the kernel's parameters from 12.4 on, so a count or a
// size that does not match is refused here rather than read past.
static void
check_params(CUfunction f, long n, const size_t *given)
{
    size_t offset, size;
    long i;

    for (i = 0; i < n; i++) {
        if (cuFuncGetParamInfo(f, (size_t)i, &offset, &size) != CUDA_SUCCESS) {
            rb_raise(rb_eArgError, "the kernel takes %ld arguments, %ld were given", i, n);
        }
        if (size != given[i]) {
            rb_raise(rb_eArgError, "argument %ld is %"PRIuSIZE" bytes where the kernel takes %"PRIuSIZE, i, given[i], size);
        }
    }
    if (cuFuncGetParamInfo(f, (size_t)n, &offset, &size) == CUDA_SUCCESS) {
        rb_raise(rb_eArgError, "the kernel takes more than %ld arguments", n);
    }
}
#endif

/*
  Launches a kernel, as {Cumo::CUDA::Function#launch} does.

  @param hfunc [Integer] a function handle from cuModuleGetFunction.
  @param grid_x [Integer] the number of blocks along x.
  @param grid_y [Integer] the number of blocks along y.
  @param grid_z [Integer] the number of blocks along z.
  @param block_x [Integer] the number of threads in a block along x.
  @param block_y [Integer] the number of threads in a block along y.
  @param block_z [Integer] the number of threads in a block along z.
  @param shared_mem [Integer] the dynamic shared memory of a block, in bytes.
  @param stream [Integer, nil] a stream handle that Cumo created, or nil for the current stream.
  @param args [Array] the arguments of the kernel. A contiguous, writable NArray other than Bit and RObject is passed as its device pointer, an Integer as a 64-bit integer, a Float as a double, and a String as its bytes, which any other type takes.
  @return [nil]
 */
static VALUE
rb_cuLaunchKernel(VALUE self, VALUE hfunc,
                  VALUE grid_x, VALUE grid_y, VALUE grid_z,
                  VALUE block_x, VALUE block_y, VALUE block_z,
                  VALUE shared_mem, VALUE stream, VALUE args)
{
    CUfunction f;
    long i, n;
    VALUE argv;
    VALUE slots_buf, params_buf, sizes_buf;
    kernel_arg_t *slots;
    void **params;
    size_t *sizes;
    unsigned int gx, gy, gz, bx, by, bz, shmem;
    size_t given_func, given_stream = 0;
    int given_memory = 0;
    CUstream _stream;
    CUresult status;

    Check_Type(args, T_ARRAY);
    // Walked through a copy nobody else holds: giving an argument its buffer
    // runs Ruby, and the array handed over can be emptied from in there,
    // which this loop would then read past the end of.
    argv = rb_ary_dup(args);
    n = RARRAY_LEN(argv);
    slots = ALLOCV_N(kernel_arg_t, slots_buf, n);
    params = ALLOCV_N(void*, params_buf, n);
    sizes = ALLOCV_N(size_t, sizes_buf, n);

    // Every array is given its buffer first, and nothing is held while that
    // happens: it is Ruby, and Ruby can unload the module this is about to
    // launch from, or take the buffer of another argument.
    for (i = 0; i < n; i++) {
        VALUE v = RARRAY_AREF(argv, i);
        if (kernel_arg_is_narray(v)) {
            slots[i].ptr = cumo_na_get_pointer(v);
            cumo_na_get_offset_pointer_for_write(v);
        }
    }
    // Then the rest of the Ruby: the numbers, and the two handles, which are
    // converted here and looked up below, where Ruby no longer runs.
    gx = NUM2UINT(grid_x); gy = NUM2UINT(grid_y); gz = NUM2UINT(grid_z);
    bx = NUM2UINT(block_x); by = NUM2UINT(block_y); bz = NUM2UINT(block_z);
    shmem = NUM2UINT(shared_mem);
    given_func = NUM2SIZET(hfunc);
    if (!NIL_P(stream)) { given_stream = NUM2SIZET(stream); }

    // Then the arguments themselves, which runs no Ruby: a String's bytes and
    // an array's buffer are the argument, so those pointers are read here
    // rather than above, and the rest is copied by value. An array the Ruby
    // above left without a buffer, or froze, is refused rather than written to.
    for (i = 0; i < n; i++) {
        VALUE v = RARRAY_AREF(argv, i);
        if (kernel_arg_is_narray(v)) {
            cumo_narray_t *na;
            char *p = cumo_na_get_pointer_for_write_now(v);
            CumoGetNArray(v, na);
            // An array of no elements has no buffer to begin with, and a
            // kernel that is handed one reads nothing out of it.
            if (p == NULL && CUMO_NA_SIZE(na) > 0) {
                rb_raise(rb_eRuntimeError, "argument %ld lost its buffer before the launch", i);
            }
            given_memory |= p != slots[i].ptr;
            slots[i].ptr = p == NULL ? NULL : p + cumo_na_get_offset(v);
            params[i] = &slots[i].ptr;
            sizes[i] = sizeof(void*);
        } else if (RB_TYPE_P(v, T_STRING)) {
            params[i] = RSTRING_PTR(v);
            sizes[i] = (size_t)RSTRING_LEN(v);
        } else {
            sizes[i] = kernel_arg_set(v, &slots[i], &params[i]);
        }
    }
    // Both handles are looked up here, which runs no Ruby: the function and
    // the stream the Ruby above destroyed are refused, and neither is held
    // while another conversion can destroy it.
    f = function_get_now(given_func);
    _stream = NIL_P(stream) ? (CUstream)cumo_cuda_stream() : (CUstream)cumo_cuda_stream_get_now(given_stream);
#if CUDA_VERSION >= 12040
    check_params(f, n, sizes);
#endif
    check_status(bind_context_if_none());
    if (given_memory) {
        cumo_cuda_stream_follow_current((cudaStream_t)_stream);
    }
    status = cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, _stream, params, NULL);
    ALLOCV_END(sizes_buf);
    ALLOCV_END(params_buf);
    ALLOCV_END(slots_buf);
    RB_GC_GUARD(argv);
    RB_GC_GUARD(args);
    check_status(status);
    cumo_cuda_runtime_note_device_write();
    return Qnil;
}

void
Init_cumo_cuda_driver()
{
    CUdevice cuDevice;
    CUcontext context;

    VALUE mCumo = rb_define_module("Cumo");
    VALUE mCUDA = rb_define_module_under(mCumo, "CUDA");
    /*
      Document-module: Cumo::CUDA::Driver

      The functions of the CUDA driver API under their own names, with handles
      as Integers. Module, Function and LinkState wrap them.
    */
    mDriver = rb_define_module_under(mCUDA, "Driver");
    /*
      Document-class: Cumo::CUDA::DriverError

      Raised when a call to the CUDA driver fails.
    */
    eDriverError = rb_define_class_under(mCUDA, "DriverError", rb_eStandardError);

    cumo_cuda_handle_set_init(&link_states);
    cumo_cuda_handle_set_init(&modules);
    cumo_cuda_handle_set_init(&functions);

    rb_define_singleton_method(mDriver, "cuCtxGetCurrent", rb_cuCtxGetCurrent, 0);
    rb_define_singleton_method(mDriver, "cuLinkAddData",   rb_cuLinkAddData,   4);
    rb_define_singleton_method(mDriver, "cuLinkAddFile", rb_cuLinkAddFile, 3);
    rb_define_singleton_method(mDriver, "cuLinkComplete", rb_cuLinkComplete, 1);
    rb_define_singleton_method(mDriver, "cuLinkCreate", rb_cuLinkCreate, 0);
    rb_define_singleton_method(mDriver, "cuLinkDestroy", rb_cuLinkDestroy, 1);
    rb_define_singleton_method(mDriver, "cuModuleGetFunction", rb_cuModuleGetFunction, 2);
    rb_define_singleton_method(mDriver, "cuModuleGetGlobal", rb_cuModuleGetGlobal, 2);
    rb_define_singleton_method(mDriver, "cuModuleLoad", rb_cuModuleLoad, 1);
    rb_define_singleton_method(mDriver, "cuModuleLoadData", rb_cuModuleLoadData, 1);
    rb_define_singleton_method(mDriver, "cuModuleUnload", rb_cuModuleUnload, 1);
    rb_define_singleton_method(mDriver, "cuLaunchKernel", rb_cuLaunchKernel, 10);
    rb_define_singleton_method(mDriver, "narray_view_layout", rb_narray_view_layout, 1);

    rb_define_singleton_method(mDriver, "cuDeviceGet", rb_cuDeviceGet, 1);
    rb_define_singleton_method(mDriver, "cuCtxCreate", rb_cuCtxCreate, 2);

    /* 0: A cubin, for cuLinkAddData and cuLinkAddFile. */
    rb_define_const(mDriver, "CU_JIT_INPUT_CUBIN", INT2NUM(CU_JIT_INPUT_CUBIN));
    /* 2: A fat binary, for cuLinkAddData and cuLinkAddFile. */
    rb_define_const(mDriver, "CU_JIT_INPUT_FATBINARY", INT2NUM(CU_JIT_INPUT_FATBINARY));
    /* 4: An archive of host objects with embedded device code, for cuLinkAddData and cuLinkAddFile. */
    rb_define_const(mDriver, "CU_JIT_INPUT_LIBRARY", INT2NUM(CU_JIT_INPUT_LIBRARY));
    /* 3: A host object with embedded device code, for cuLinkAddData and cuLinkAddFile. */
    rb_define_const(mDriver, "CU_JIT_INPUT_OBJECT", INT2NUM(CU_JIT_INPUT_OBJECT));
    /* 1: PTX, for cuLinkAddData and cuLinkAddFile. */
    rb_define_const(mDriver, "CU_JIT_INPUT_PTX", INT2NUM(CU_JIT_INPUT_PTX));

    check_status(cuInit(0));

    // A driver API call needs a current context, and the runtime API only
    // creates its primary one once an array operation happens, so this covers
    // the gap in between, as bind_context_if_none does in the other threads.
    // It has to be the primary context and not one of our own: cudaSetDevice
    // binds the primary one, so anything built in a different context stops
    // working the moment a caller sets the device, including the events a
    // cuBLAS handle keeps inside itself.
    // Losing it is not fatal -- the next call tries again -- so a device that
    // refuses a context is left for that call to report. cuDeviceGet leaves
    // cuDevice untouched when it fails, hence the guard.
    if (cuDeviceGet(&cuDevice, 0) == CUDA_SUCCESS) {
        if (cuDevicePrimaryCtxRetain(&context, cuDevice) == CUDA_SUCCESS) {
            cuCtxSetCurrent(context);
        }
    }
}
