#include <ruby.h>
#include <string.h>
#include <assert.h>
#include <cuda_runtime.h>
#include "cumo/thread.h"
#include "cumo/cuda/runtime.h"
#include "cumo/cuda/memory_pool.h"
#include "cumo/template_kernel.h"
#include "cumo/cuda/handle.h"
#include "cumo/intern.h"

VALUE cumo_cuda_eRuntimeError;
VALUE cumo_cuda_mRuntime;
// Not from 0, which is what the pool is told on a free while no stream was made.
size_t cumo_cuda_launch_epoch = 1;
size_t cumo_cuda_streams_made = 0;
size_t cumo_cuda_streams_bar_host = 0;
// By device, whether the wait ahead of its first stream is over. The pool knows
// no device past these either (DeviceSet).
static size_t first_stream_waited[256];

// The two ivars a thread's current stream is: the handle, and the number the
// live set gave it. Both are interned at init, since two Ractors reaching a
// lazy one at once would race for it.
static ID id_current_stream;
static ID id_current_stream_serial;

static cumo_cuda_handle_set_t streams;
static cumo_cuda_handle_set_t events;
// What a pinned host buffer is: how large it is, and what it was numbered
// when it joined, since its address goes back to the driver on a free.
typedef struct {
    size_t bytes;
    size_t serial;
} pinned_entry_t;

// Not a cumo_cuda_handle_set_t: an entry of its own is the value here, where
// that set holds a serial, so its helpers would read this pointer as one.
static struct {
    st_table *table;
    rb_nativethread_lock_t lock;
    size_t serials;
} pinned;

// Whether a live thread of the calling Ractor has this stream current, which is
// all Thread.list answers for. Scanning it needs nothing kept at thread exit,
// which counting the holders would, to not refuse a stream a dead one held.
static int
stream_in_use_p(cudaStream_t stream, size_t serial)
{
    VALUE threads = rb_funcall(rb_cThread, rb_intern("list"), 0);
    long i;
    for (i = 0; i < RARRAY_LEN(threads); ++i) {
        VALUE t = RARRAY_AREF(threads, i);
        VALUE v = rb_ivar_get(t, id_current_stream);
        VALUE n = rb_ivar_get(t, id_current_stream_serial);
        if (NIL_P(v) || (cudaStream_t)NUM2SIZET(v) != stream) { continue; }
        if (!NIL_P(n) && NUM2SIZET(n) == serial) { return 1; }
    }
    return 0;
}

// A destroy reaches the live set, but not the threads of another Ractor that
// have the handle current, and the driver reads freed memory from a launch on
// it. Asking the set on every launch would take its lock, so a launch asks
// only when it has no answer for the binding in front of it: the thread whose
// binding was asked about is part of the answer, since two Ruby threads share
// a native thread under M:N scheduling and one of them may hold an address the
// other has bound anew. A bind counts toward the epoch for the same reason.
static size_t stream_bind_epoch = 0;
static CUMO_THREAD_LOCAL cudaStream_t stream_seen_live = 0;
static CUMO_THREAD_LOCAL size_t stream_seen_live_epoch = 0;
// Compared, never followed, so there is nothing here for the GC to mark: a
// thread that is gone cannot match a binding, which only a bind can set.
static CUMO_THREAD_LOCAL VALUE stream_seen_live_thread = Qnil;

static cudaStream_t
current_stream_of(VALUE thread)
{
    VALUE v = rb_ivar_get(thread, id_current_stream);
    return NIL_P(v) ? 0 : (cudaStream_t)NUM2SIZET(v);
}

// Whether the thread's stream is the one it bound, rather than another that
// the driver gave the same address after a destroy.
static int
current_stream_live_p(VALUE thread, cudaStream_t stream)
{
    VALUE n = rb_ivar_get(thread, id_current_stream_serial);
    size_t serial = cumo_cuda_handle_set_serial(&streams, (size_t)stream);

    return serial != 0 && !NIL_P(n) && NUM2SIZET(n) == serial;
}

// The same, asking the set only where this native thread has no answer for
// the binding in front of it.
static int
current_stream_live_cached_p(VALUE thread, cudaStream_t stream)
{
    size_t epoch = cumo_atomic_size_load(&stream_bind_epoch);

    if (stream == stream_seen_live && epoch == stream_seen_live_epoch
            && thread == stream_seen_live_thread) {
        return 1;
    }
    if (!current_stream_live_p(thread, stream)) { return 0; }
    stream_seen_live = stream;
    stream_seen_live_epoch = epoch;
    stream_seen_live_thread = thread;
    return 1;
}

cudaStream_t
cumo_cuda_stream(void)
{
    VALUE thread = rb_thread_current();
    cudaStream_t stream = current_stream_of(thread);

    if (stream == 0) { return 0; }
    if (!current_stream_live_cached_p(thread, stream)) {
        rb_raise(rb_eArgError, "the current stream has been destroyed");
    }
    return stream;
}

// The thread's stream for a wait or a copy, which a handler that is unwinding
// asks for as well: raising there would replace the exception it carries and
// leave the frees below it unrun. A stream that is gone can be neither waited
// on nor recorded into, so the device is brought to rest instead and the null
// stream stands in for it. A caller that reports a status of its own is handed
// what that wait answered, rather than losing it here.
cudaStream_t
cumo_cuda_stream_no_raise(cudaError_t *status)
{
    VALUE thread = rb_thread_current();
    cudaStream_t stream = current_stream_of(thread);

    if (stream != 0 && !current_stream_live_cached_p(thread, stream)) {
        size_t writes = cumo_cuda_launch_epoch_now();
        cudaError_t wait = cudaDeviceSynchronize();
        if (wait == cudaSuccess) { cumo_cuda_memory_pool_device_waited(writes); }
        if (status != NULL && *status == cudaSuccess) { *status = wait; }
        cudaGetLastError();
        return 0;
    }
    return stream;
}

static void
bind_stream(size_t stream, size_t serial)
{
    VALUE thread = rb_thread_current();

    rb_ivar_set(thread, id_current_stream_serial, SIZET2NUM(serial));
    rb_ivar_set(thread, id_current_stream, stream ? SIZET2NUM(stream) : Qnil);
    cumo_atomic_size_fetch_add(&stream_bind_epoch, 1);
}

void
cumo_cuda_stream_set(cudaStream_t stream)
{
    bind_stream((size_t)stream, cumo_cuda_handle_set_serial(&streams, (size_t)stream));
}
#define eRuntimeError cumo_cuda_eRuntimeError
#define mRuntime cumo_cuda_mRuntime

#define check_status(status) (cumo_cuda_runtime_check_status((status)))

// Called right after a <<<>>> launch. cudaGetLastError() reports errors the
// launch itself was rejected for; a fault while the kernel runs is asynchronous
// and still surfaces at a later call.
void
cumo_cuda_runtime_check_kernel_launch(void)
{
    cumo_atomic_size_fetch_add(&cumo_cuda_launch_epoch, 1);
    check_status(cudaGetLastError());
}

typedef struct cumo_cuda_stage_slot {
    char  *ptr;
    size_t size;
    size_t refs; // one for the thread that keeps it, one while it is in use
} stage_slot_t;

// Slot 0 grows up to CUMO_CUDA_STAGE_CACHE_MAX, slot 1 stays small for a
// read nested inside another. The thread lets both go when it ends.
static CUMO_THREAD_LOCAL stage_slot_t *stage_slots[2];
static cumo_thread_key_t stage_key;
static cumo_once_t stage_key_once = CUMO_ONCE_INIT;

#define STAGE_SMALL (64u << 10)
#define STAGE_CHUNK (8u << 20)

static void
stage_slot_release(stage_slot_t *slot)
{
    if (cumo_atomic_size_fetch_add(&slot->refs, (size_t)-1) != 1) { return; }
    if (slot->ptr) {
        cudaFreeHost(slot->ptr);
        cudaGetLastError();
    }
    free(slot);
}

static void
stage_thread_exit(void *slots)
{
    stage_slot_t **s = (stage_slot_t**)slots;
    int i;
    // CUDA may be gone by then.
    if (cumo_thread_process_exiting()) { return; }
    for (i=0; i<2; i++) {
        if (s[i]) { stage_slot_release(s[i]); s[i] = NULL; }
    }
}

static void
stage_key_make(void)
{
    cumo_thread_key_create(&stage_key, stage_thread_exit);
}

static bool
stage_slot_idle(int i)
{
    if (stage_slots[i] == NULL) {
        stage_slots[i] = calloc(1, sizeof(stage_slot_t));
        if (stage_slots[i] == NULL) { rb_memerror(); }
        stage_slots[i]->refs = 1;
        cumo_once(&stage_key_once, stage_key_make);
        cumo_thread_key_set(stage_key, stage_slots);
    }
    return cumo_atomic_size_load(&stage_slots[i]->refs) == 1;
}

static void
stage_slot_grow(stage_slot_t *slot, size_t bytes)
{
    size_t size = (bytes + 4095) & ~(size_t)4095;
    if (slot->ptr) {
        check_status(cudaFreeHost(slot->ptr));
        slot->ptr = NULL;
        slot->size = 0;
    }
    check_status(cudaHostAlloc((void**)&slot->ptr, size, cudaHostAllocPortable));
    slot->size = size;
}

void
cumo_cuda_runtime_stage_alloc(cumo_cuda_stage_t *stage, size_t bytes)
{
    stage_slot_t *slot = NULL;

    stage->ptr = NULL;
    stage->size = 0;
    stage->slot = NULL;
    if (bytes == 0) { return; }
    if (bytes <= CUMO_CUDA_STAGE_CACHE_MAX && stage_slot_idle(0)) {
        slot = stage_slots[0];
    } else if (bytes <= STAGE_SMALL && stage_slot_idle(1)) {
        slot = stage_slots[1];
        bytes = STAGE_SMALL;
    }
    if (slot) {
        if (slot->size < bytes) { stage_slot_grow(slot, bytes); }
        cumo_atomic_size_fetch_add(&slot->refs, 1);
        stage->ptr = slot->ptr;
        stage->size = slot->size;
        stage->slot = slot;
        return;
    }
    check_status(cudaHostAlloc((void**)&stage->ptr, bytes, cudaHostAllocPortable));
    stage->size = bytes;
}

// Called where an exception may be unwinding, so a failure is dropped.
void
cumo_cuda_runtime_stage_free(cumo_cuda_stage_t *stage)
{
    if (stage->ptr == NULL) { return; }
    if (stage->slot) {
        stage_slot_release(stage->slot);
    } else {
        cudaFreeHost(stage->ptr);
        cudaGetLastError();
    }
    stage->ptr = NULL;
    stage->size = 0;
    stage->slot = NULL;
}

cudaError_t
cumo_cuda_runtime_memcpy_to_host(void *dst, const void *src, size_t bytes)
{
    cumo_cuda_stage_t stage;
    size_t chunk = bytes < STAGE_CHUNK ? bytes : STAGE_CHUNK;
    size_t off;
    cudaError_t status = cudaSuccess;

    if (bytes == 0) { return cudaSuccess; }
    cumo_cuda_runtime_stage_alloc(&stage, chunk);
    for (off = 0; off < bytes; off += chunk) {
        size_t n = bytes - off < chunk ? bytes - off : chunk;
        status = cumo_cuda_runtime_memcpy_to_pinned(stage.ptr, (const char*)src + off, n);
        if (status != cudaSuccess) { break; }
        memcpy((char*)dst + off, stage.ptr, n);
    }
    cumo_cuda_runtime_stage_free(&stage);
    return status;
}

int
cumo_cuda_runtime_host_shares_memory(void)
{
    int concurrent;

    check_status(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess,
                                        cumo_cuda_runtime_get_device()));
    return concurrent;
}

#define SEND_SEGMENTS 4
#define SEND_SEGMENT_SIZE ((size_t)1 << 20)
#define SEND_SMALL ((size_t)16 << 10)

typedef struct {
    char *ptr;
    size_t used;
    cudaEvent_t done;
} send_segment_t;

// Pinned memory for copies to a device that are still queued on its null
// stream. A segment is filled from front to back by one copy after another, and
// is filled again once the last of them is done.
typedef struct {
    send_segment_t segments[SEND_SEGMENTS];
    size_t at;
    rb_nativethread_lock_t lock;
} send_ring_t;

// By device, as first_stream_waited is.
static send_ring_t send_rings[256];

static cudaError_t
send_segment(send_ring_t *ring, void *dst, const void *src, size_t bytes, bool *waited)
{
    send_segment_t *seg = &ring->segments[ring->at];
    cudaError_t status;

    if (seg->used + bytes > SEND_SEGMENT_SIZE) {
        size_t next = (ring->at + 1) % SEND_SEGMENTS;
        seg = &ring->segments[next];
        if (seg->used > 0 && cudaEventQuery(seg->done) != cudaSuccess) {
            status = cudaEventSynchronize(seg->done);
            if (status != cudaSuccess) { return status; }
            *waited = true;
        }
        seg->used = 0;
        ring->at = next;
    }
    if (seg->done == NULL) {
        status = cudaEventCreateWithFlags(&seg->done, cudaEventDisableTiming);
        if (status != cudaSuccess) { return status; }
    }
    // Never replaced by a larger one, since freeing it waits for the device.
    if (seg->ptr == NULL) {
        status = cudaHostAlloc((void**)&seg->ptr, SEND_SEGMENT_SIZE, cudaHostAllocDefault);
        if (status != cudaSuccess) { return status; }
    }
    memcpy(seg->ptr + seg->used, src, bytes);
    status = cudaMemcpyAsync(dst, seg->ptr + seg->used, bytes, cudaMemcpyHostToDevice, 0);
    if (status != cudaSuccess) { return status; }
    seg->used += (bytes + 63) & ~(size_t)63;
    status = cudaEventRecord(seg->done, 0);
    // Nothing else would say when the segment can be filled again.
    if (status != cudaSuccess) { cudaStreamSynchronize(0); }
    return status;
}

// A copy from pageable memory waits for the kernels ahead of it, and one from
// pinned memory is queued behind them. Going through the ring costs the host a
// copy of its own, so a large one does it only while the device works. Answers
// false when the bytes still have to be sent.
static bool
send_through_ring(void *dst, const void *src, size_t bytes, bool *waited)
{
    send_ring_t *ring;
    cudaError_t status = cudaSuccess;
    size_t off, n;

    if (bytes > SEND_SEGMENT_SIZE * SEND_SEGMENTS || cumo_atomic_size_load(&cumo_cuda_streams_made)) { return false; }
    if (bytes > SEND_SMALL && cudaStreamQuery(0) != cudaErrorNotReady) { return false; }
    ring = &send_rings[cumo_cuda_runtime_get_device()];
    rb_nativethread_lock_lock(&ring->lock);
    for (off = 0; off < bytes && status == cudaSuccess; off += n) {
        n = bytes - off < SEND_SEGMENT_SIZE ? bytes - off : SEND_SEGMENT_SIZE;
        status = send_segment(ring, (char*)dst + off, (const char*)src + off, n, waited);
    }
    rb_nativethread_lock_unlock(&ring->lock);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cumo_cuda_runtime_note_device_write();
    return true;
}

cudaError_t
cumo_cuda_runtime_memcpy_from_host_async(void *dst, const void *src, size_t bytes)
{
    cudaError_t status;
    bool waited;

    if (send_through_ring(dst, src, bytes, &waited)) { return cudaSuccess; }
    // The driver has taken the bytes of pageable memory when this returns.
    status = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cumo_cuda_stream());
    cumo_cuda_runtime_note_device_write();
    return status;
}

bool
cumo_cuda_runtime_memcpy_from_host(void *dst, const void *src, size_t bytes)
{
    bool waited = false;

    if (send_through_ring(dst, src, bytes, &waited)) {
        // Another Ractor can have made the first stream since the ring looked,
        // and that one waited only for what had been queued by then.
        if (!cumo_atomic_size_load(&cumo_cuda_streams_made)) { return waited; }
        check_status(cudaStreamSynchronize(0));
        return true;
    }
    // The copy goes through the null stream, which does not wait for a
    // non-blocking one.
    if (cumo_atomic_size_load(&cumo_cuda_streams_made)) {
        cumo_cuda_runtime_device_synchronize();
    }
    // Not cudaMemcpyAsync, which does not promise to have read pageable memory
    // by the time it returns.
    check_status(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    cumo_cuda_runtime_note_device_write();
    // The bytes can still be on their way to the device, and a non-blocking
    // stream, even one made after this, would not wait for them.
    check_status(cudaStreamSynchronize(0));
    return true;
}

// A pointer given twice would be freed twice, and the second free would reach
// past the pool to a block it still owns, so each one goes back once.
static void
release_held(char *p[5])
{
    int i, j;
    for (i = 0; i < 5; ++i) {
        if (p[i] == NULL) { continue; }
        for (j = 0; j < i; ++j) {
            if (p[j] == p[i]) { break; }
        }
        if (j == i) { cumo_cuda_runtime_free_no_raise(p[i]); }
    }
}

// What a launcher holding scratch has to call instead of the plain check, for a
// status it already took out of the slot: a library call in the window takes it
// first otherwise, and whoever reads it first is the only one who sees it.
// Raising is a longjmp, so the frees written below the check never run, and
// unwinding frees through the form that cannot raise so one failure cannot hide
// another.
void
cumo_cuda_runtime_check_taken_status_holding(int status, char *p0, char *p1, char *p2, char *p3, char *p4)
{
    if ((cudaError_t)status != cudaSuccess) {
        char *held[5];
        held[0] = p0; held[1] = p1; held[2] = p2; held[3] = p3; held[4] = p4;
        release_held(held);
    }
    check_status((cudaError_t)status);
}

// The slot is read once here rather than peeked and read again: the frees below
// can put a status of their own in it, and the launch is the one to report.
void
cumo_cuda_runtime_check_kernel_launch_holding(char *p0, char *p1, char *p2, char *p3, char *p4)
{
    cumo_atomic_size_fetch_add(&cumo_cuda_launch_epoch, 1);
    cumo_cuda_runtime_check_taken_status_holding((int)cudaGetLastError(), p0, p1, p2, p3, p4);
}

// How scratch goes back from a handler that may be unwinding: a free that
// raises there replaces the exception being carried, and leaves every free
// below it unrun. wait_for_stream asks for the wait a caller needs when the
// buffer is still being read, since the pool hands a freed chunk straight out.
void
cumo_cuda_runtime_return_scratch(char *ptr, int wait_for_stream, cudaError_t *status)
{
    if (wait_for_stream) {
        cudaError_t wait = cudaStreamSynchronize(cumo_cuda_stream_no_raise(status));
        if (status != NULL && *status == cudaSuccess) { *status = wait; }
    }
    if (ptr != NULL) { cumo_cuda_runtime_free_no_raise(ptr); }
}

int*
cumo_cuda_runtime_error_flag_ptr(void)
{
    static int *flag = NULL;

    if (flag == NULL) {
        check_status(cudaHostAlloc((void**)&flag, sizeof(int),
                                   cudaHostAllocMapped | cudaHostAllocPortable));
    }
    return flag;
}

int*
cumo_cuda_runtime_error_flag_new(void)
{
    int *flag = cumo_cuda_runtime_error_flag_ptr();
    *flag = 0;
    return flag;
}

bool
cumo_cuda_runtime_error_flag_get(int *flag)
{
    cumo_cuda_runtime_device_synchronize();
    return (*flag != 0);
}

// The value a kernel is rejecting, so the message the caller raises can name it.
// Read it only once the flag says there was one; the flag's read synchronizes.
size_t*
cumo_cuda_runtime_error_item_ptr(void)
{
    static size_t *item = NULL;

    if (item == NULL) {
        check_status(cudaHostAlloc((void**)&item, sizeof(size_t),
                                   cudaHostAllocMapped | cudaHostAllocPortable));
    }
    return item;
}

size_t*
cumo_cuda_runtime_error_item_new(void)
{
    size_t *item = cumo_cuda_runtime_error_item_ptr();
    *item = 0;
    return item;
}

///////////////////////////////////////////
// Version Management
///////////////////////////////////////////

/*
  Returns the CUDA driver version.

  @return [Integer] Returns the CUDA driver version.
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART____VERSION.html#group__CUDART____VERSION_1g8a06ee14a0551606b7c780084d5564ab
 */
static VALUE
rb_cudaDriverGetVersion(VALUE self)
{
    int _version;
    cudaError_t status;

    status = cudaDriverGetVersion(&_version);

    check_status(status);
    return INT2NUM(_version);
}

/*
  Returns the CUDA Runtime version.

  @return [Integer] Returns the CUDA Runtime version.
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART____VERSION.html#group__CUDART____VERSION_1g0e3952c7802fd730432180f1f4a6cdc6
 */
static VALUE
rb_cudaRuntimeGetVersion(VALUE self)
{
    int _version;
    cudaError_t status;

    status = cudaRuntimeGetVersion(&_version);

    check_status(status);
    return INT2NUM(_version);
}

/////////////////////////////////////////
// Device and context operations
/////////////////////////////////////////

/*
  Returns which device is currently being used.

  @return [Integer] Returns the device on which the active host thread executes the device code.
  @raise [Cumo::CUDA::RuntimeError]
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g80861db2ce7c29b6e8055af8ae01bc78
 */
static VALUE
rb_cudaGetDevice(VALUE self)
{
    return INT2NUM(cumo_cuda_runtime_get_device());
}

/*
  Returns information about the device. It calls cudaDeviceGetAttribute,
  and returns one attribute.

  @param [Integer] attrib Device attribute to query
  @param [Integer] device Device number to query
  @return [Integer] Returned device attribute value
  @raise [Cumo::CUDA::RuntimeError]
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1gb22e8256592b836df9a9cc36c9db7151
 */
static VALUE
rb_cudaDeviceGetAttributes(VALUE self, VALUE attrib, VALUE device)
{
    int _attrib = NUM2INT(attrib);
    int _device = NUM2INT(device);
    int _ret;
    cudaError_t status;

    status = cudaDeviceGetAttribute(&_ret, _attrib, _device);

    check_status(status);
    return INT2NUM(_ret);
}

/*
  Returns the number of compute-capable devices.

  @return [Integer] Returns the number of devices with compute capability greater or equal to 2.0
  @raise [Cumo::CUDA::RuntimeError]
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g18808e54893cfcaafefeab31a73cc55f
 */
static VALUE
rb_cudaGetDeviceCount(VALUE self)
{
    return INT2NUM(cumo_cuda_runtime_get_device_count());
}

/*
  Set device to be used for GPU executions.

  @param [Integer] device Device on which the active host thread should execute the device code.
  @raise [Cumo::CUDA::RuntimeError]
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g159587909ffa0791bbe4b40187a4c6bb
 */
static VALUE
rb_cudaSetDevice(VALUE self, VALUE device)
{
    int _device = NUM2INT(device);
    cudaError_t status;

    status = cudaSetDevice(_device);

    check_status(status);
    return Qnil;
}

/*
  Returns whether a device can directly access the memory of another.

  @param [Integer] device Device from which the memory would be accessed.
  @param [Integer] peer_device Device whose memory would be accessed.
  @return [Integer] 1 if it can, 0 if it cannot
  @raise [Cumo::CUDA::RuntimeError]
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__PEER.html#group__CUDART__PEER_1g4db0d04e44995d5c1c34be4ecc863f22
 */
static VALUE
rb_cudaDeviceCanAccessPeer(VALUE self, VALUE device, VALUE peer_device)
{
    int _device = NUM2INT(device);
    int _peer_device = NUM2INT(peer_device);
    int can_access = 0;
    cudaError_t status;

    status = cudaDeviceCanAccessPeer(&can_access, _device, _peer_device);

    check_status(status);
    return INT2NUM(can_access);
}

/*
  Creates a stream. cudaStreamNonBlocking makes one that does not wait for
  the legacy stream 0.

  @param [Integer] flags CUDA_STREAM_DEFAULT or CUDA_STREAM_NON_BLOCKING
  @return [Integer] the stream handle
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaStreamCreateWithFlags(VALUE self, VALUE flags)
{
    cudaStream_t stream;
    // Converted first: to_int is Ruby, and Ruby can change the device.
    unsigned int _flags = NUM2UINT(flags);
    int concurrent = cumo_cuda_runtime_host_shares_memory();
    int device;

    check_status(cudaGetDevice(&device));
    // Until a stream is made, scratch that kernels still use goes back to the
    // pool, and what takes it could be written on this one ahead of them. Each
    // device waits for its own, as the first stream may be another device's.
    cumo_atomic_size_fetch_add(&cumo_cuda_streams_made, 1);
    if (!cumo_atomic_size_load(&first_stream_waited[device])) {
        cumo_cuda_runtime_device_synchronize();
        cumo_atomic_size_store(&first_stream_waited[device], 1);
    }
    check_status(cudaStreamCreateWithFlags(&stream, _flags));
    cumo_cuda_handle_set_add(&streams, (size_t)stream);
    if (!concurrent) {
        cumo_atomic_size_fetch_add(&cumo_cuda_streams_bar_host, 1);
    }
    return SIZET2NUM((size_t)stream);
}

// Answers whether the stream was there. It takes the serial the stream was
// checked as, since the address can be let go and handed out again for another
// one while the threads are being read.
static int
destroy_stream(size_t given, size_t serial)
{
    cudaStream_t handle = (cudaStream_t)given;

    if (!cumo_cuda_handle_set_remove(&streams, given, serial)) { return 0; }
    // Every thread asks the live set for its current stream again from here.
    cumo_atomic_size_fetch_add(&stream_bind_epoch, 1);
    // Ahead of the destroy, which is what lets the driver hand the address out
    // again.
    cumo_cuda_memory_pool_retire_stream(handle);
    cumo_cuda_runtime_check_status(cudaStreamDestroy(handle));
    return 1;
}

/*
  Destroys a stream. A stream that is current in a live thread of the calling
  Ractor cannot be destroyed. A thread of another Ractor is out of reach,
  since a Ractor sees its own threads only, and a launch from such a thread
  raises ArgumentError once the stream it has current is destroyed, bar a
  destroy that lands in the middle of a launch already under way.

  Like the CUDA function, this does not wait for what the stream has queued.
  The memory the pool holds for the stream is kept, rather than handed to the
  stream that takes the address next. An allocation takes it once nothing can
  be writing it, which a wait for the whole device is what answers for, and
  MemoryPool.free_all_blocks hands it back to CUDA. Stream#destroy waits and
  hands it back.

  @param [Integer] stream
  @raise [ArgumentError] if the stream is current in a live thread of the
    calling Ractor, or is not a live stream, such as 0 or one already
    destroyed.
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaStreamDestroy(VALUE self, VALUE stream)
{
    // Converted once: to_int is Ruby, and Ruby need not answer the same twice,
    // which would let the checks below be about another stream than the one
    // this destroys.
    size_t given = NUM2SIZET(stream);
    size_t serial = cumo_cuda_handle_set_serial(&streams, given);

    if (serial != 0 && stream_in_use_p((cudaStream_t)given, serial)) {
        rb_raise(rb_eArgError, "a stream that is current in a thread of this Ractor cannot be destroyed");
    }
    if (!destroy_stream(given, serial)) {
        rb_raise(rb_eArgError, "not a live cudaStream_t");
    }
    return Qnil;
}

/*
  Returns the serial of a stream, which tells it from a later one that the
  driver gives the same handle.

  @param [Integer] stream
  @return [Integer] 0 if it is not a live stream
  @private
 */
static VALUE
rb_stream_serial(VALUE self, VALUE stream)
{
    return SIZET2NUM(cumo_cuda_handle_set_serial(&streams, NUM2SIZET(stream)));
}

/*
  Destroys the stream of a handle and a serial, and nothing if that one is gone.

  @param [Integer] stream
  @param [Integer] serial
  @return [Boolean] false if it is still there, because it is current in a live
    thread of the calling Ractor
  @raise [Cumo::CUDA::RuntimeError]
  @private
 */
static VALUE
rb_destroy_stream(VALUE self, VALUE stream, VALUE serial)
{
    size_t given = NUM2SIZET(stream), number = NUM2SIZET(serial);

    if (number == 0 || cumo_cuda_handle_set_serial(&streams, given) != number) { return Qtrue; }
    if (stream_in_use_p((cudaStream_t)given, number)) { return Qfalse; }
    destroy_stream(given, number);
    return Qtrue;
}

cudaStream_t
cumo_cuda_stream_get_now(size_t handle)
{
    if (handle == 0) { return 0; }
    return (cudaStream_t)cumo_cuda_handle_get_now(&streams, handle, "cudaStream_t");
}

cudaStream_t
cumo_cuda_stream_get(VALUE v)
{
    return cumo_cuda_stream_get_now(NUM2SIZET(v));
}

void
cumo_cuda_stream_follow_current(cudaStream_t stream)
{
    cudaStream_t current = cumo_cuda_stream();
    cudaEvent_t event;
    cudaError_t status, destroyed;

    if (stream == current) { return; }
    cumo_cuda_runtime_check_status(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    status = cudaEventRecord(event, current);
    if (status == cudaSuccess) {
        status = cudaStreamWaitEvent(stream, event, 0);
    }
    // CUDA keeps what a queued wait needs past this.
    destroyed = cudaEventDestroy(event);
    cumo_cuda_runtime_check_status(status != cudaSuccess ? status : destroyed);
}

static cudaEvent_t
event_get_now(size_t handle)
{
    return (cudaEvent_t)cumo_cuda_handle_get_now(&events, handle, "cudaEvent_t");
}

static cudaEvent_t
event_get(VALUE v)
{
    return event_get_now(NUM2SIZET(v));
}

// cudaSuccess and cudaErrorNotReady are the two answers of a query; anything
// else is an error.
static VALUE
query_result(cudaError_t status)
{
    if (status == cudaSuccess) { return Qtrue; }
    if (status == cudaErrorNotReady) { return Qfalse; }
    cumo_cuda_runtime_check_status(status);
    return Qfalse;
}

/*
  Returns whether everything queued on a stream has finished.

  @param [Integer] stream
  @return [Boolean]
 */
static VALUE
rb_cudaStreamQuery(VALUE self, VALUE stream)
{
    return query_result(cudaStreamQuery(cumo_cuda_stream_get(stream)));
}

/*
  Makes everything queued on a stream after this call wait for an event.

  @param [Integer] stream
  @param [Integer] event
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaStreamWaitEvent(VALUE self, VALUE stream, VALUE event)
{
    // Both Integers are converted before either handle is looked up: to_int
    // is Ruby, and Ruby is free to destroy the other one.
    size_t s = NUM2SIZET(stream), e = NUM2SIZET(event);

    cumo_cuda_runtime_check_status(cudaStreamWaitEvent(cumo_cuda_stream_get_now(s), event_get_now(e), 0));
    return Qnil;
}

/*
  Creates an event.

  @param [Integer] flags CUDA_EVENT_DEFAULT, CUDA_EVENT_BLOCKING_SYNC and CUDA_EVENT_DISABLE_TIMING, or'ed
  @return [Integer] the event handle
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaEventCreateWithFlags(VALUE self, VALUE flags)
{
    cudaEvent_t event;
    cumo_cuda_runtime_check_status(cudaEventCreateWithFlags(&event, NUM2UINT(flags)));
    cumo_cuda_handle_set_add(&events, (size_t)event);
    return SIZET2NUM((size_t)event);
}

/*
  Destroys an event.

  @param [Integer] event
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaEventDestroy(VALUE self, VALUE event)
{
    cumo_cuda_runtime_check_status(cudaEventDestroy((cudaEvent_t)cumo_cuda_handle_take(&events, event, "cudaEvent_t")));
    return Qnil;
}

/*
  Returns the serial of an event, which tells it from a later one that the
  driver gives the same handle.

  @param [Integer] event
  @return [Integer] 0 if it is not a live event
  @private
 */
static VALUE
rb_event_serial(VALUE self, VALUE event)
{
    return SIZET2NUM(cumo_cuda_handle_set_serial(&events, NUM2SIZET(event)));
}

/*
  Destroys the event of a handle and a serial, and nothing if that one is gone.

  @param [Integer] event
  @param [Integer] serial
  @raise [Cumo::CUDA::RuntimeError]
  @private
 */
static VALUE
rb_destroy_event(VALUE self, VALUE event, VALUE serial)
{
    size_t given = NUM2SIZET(event), number = NUM2SIZET(serial);

    if (cumo_cuda_handle_set_remove(&events, given, number)) {
        cumo_cuda_runtime_check_status(cudaEventDestroy((cudaEvent_t)given));
    }
    return Qnil;
}

/*
  Records an event on a stream, after everything queued on it so far.

  @param [Integer] event
  @param [Integer] stream 0 is the legacy default stream
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaEventRecord(VALUE self, VALUE event, VALUE stream)
{
    size_t e = NUM2SIZET(event), s = NUM2SIZET(stream);

    cumo_cuda_runtime_check_status(cudaEventRecord(event_get_now(e), cumo_cuda_stream_get_now(s)));
    return Qnil;
}

/*
  Waits for an event to be reached.

  @param [Integer] event
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaEventSynchronize(VALUE self, VALUE event)
{
    cumo_cuda_runtime_check_status(cudaEventSynchronize(event_get(event)));
    return Qnil;
}

/*
  Returns whether an event has been reached.

  @param [Integer] event
  @return [Boolean]
 */
static VALUE
rb_cudaEventQuery(VALUE self, VALUE event)
{
    return query_result(cudaEventQuery(event_get(event)));
}

/*
  Returns the milliseconds between two recorded events.

  @param [Integer] start
  @param [Integer] stop
  @return [Float] milliseconds
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaEventElapsedTime(VALUE self, VALUE start, VALUE stop)
{
    float ms = 0;
    size_t a = NUM2SIZET(start), b = NUM2SIZET(stop);

    cumo_cuda_runtime_check_status(cudaEventElapsedTime(&ms, event_get_now(a), event_get_now(b)));
    return DBL2NUM((double)ms);
}

/*
  Waits for everything queued on a stream. 0 is the legacy default stream.

  @param [Integer] stream
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaStreamSynchronize(VALUE self, VALUE stream)
{
    cumo_cuda_runtime_check_status(cudaStreamSynchronize(cumo_cuda_stream_get(stream)));
    return Qnil;
}

/*
  Returns the stream Cumo launches its kernels and copies on in this thread.
  0 until set.

  @return [Integer]
  @private
 */
static VALUE
rb_current_stream(VALUE self)
{
    return SIZET2NUM((size_t)current_stream_of(rb_thread_current()));
}

/*
  Sets the stream Cumo launches its kernels and copies on in this thread.

  @param [Integer] stream a stream this process created, or 0
  @return [Integer] the stream
  @private
 */
static VALUE
rb_current_stream_set(VALUE self, VALUE stream)
{
    cumo_cuda_stream_set(cumo_cuda_stream_get(stream));
    return stream;
}

/*
  Returns the handle and the serial of the stream this thread bound, which may
  have been destroyed since.

  @return [Array<Integer>] 0 and 0 for the null stream
  @private
 */
static VALUE
rb_stream_binding(VALUE self)
{
    VALUE thread = rb_thread_current();
    VALUE stream = rb_ivar_get(thread, id_current_stream);

    if (NIL_P(stream)) { return rb_assoc_new(INT2FIX(0), INT2FIX(0)); }
    return rb_assoc_new(stream, rb_ivar_get(thread, id_current_stream_serial));
}

/*
  Binds this thread to the stream of a handle and a serial. One that is gone is
  taken as well, and a launch on it raises ArgumentError.

  @param [Integer] stream
  @param [Integer] serial
  @private
 */
static VALUE
rb_bind_stream(VALUE self, VALUE stream, VALUE serial)
{
    size_t given = NUM2SIZET(stream), number = NUM2SIZET(serial);

    bind_stream(given, number);
    return Qnil;
}

// Reads what is in the table, and runs no Ruby: a free in another Ractor is
// what releases the entry, so what it holds is copied out under the lock
// rather than read after it.
static char*
pinned_lookup(size_t handle, size_t *size, size_t *serial)
{
    st_data_t n = 0;
    int found;
    size_t bytes = 0, was = 0;

    rb_nativethread_lock_lock(&pinned.lock);
    found = st_lookup(pinned.table, (st_data_t)handle, &n);
    if (found) {
        bytes = ((pinned_entry_t*)n)->bytes;
        was = ((pinned_entry_t*)n)->serial;
    }
    rb_nativethread_lock_unlock(&pinned.lock);
    if (!found) {
        rb_raise(rb_eArgError, "not a live pinned host buffer");
    }
    if (size) { *size = bytes; }
    if (serial) { *serial = was; }
    return (char*)handle;
}

static char*
pinned_get(VALUE v, size_t *size, size_t *serial)
{
    return pinned_lookup(NUM2SIZET(v), size, serial);
}

// The same buffer the serial was read for, which is not the same question as
// an address that is live now: a copy asks it again after the Ruby it had to
// run, and that Ruby is free to have freed this buffer and taken another one,
// which cudaHostAlloc hands back at the same address. Takes the handle rather
// than the Ruby object it came from, so asking again runs no Ruby.
static char*
pinned_lookup_same(size_t handle, size_t serial)
{
    size_t now = 0;
    char *ptr = pinned_lookup(handle, NULL, &now);

    if (now != serial) {
        rb_raise(rb_eArgError, "the pinned host buffer was freed during the copy");
    }
    return ptr;
}

/*
  Allocates page-locked host memory, which a copy to or from the device can
  be asynchronous with.

  @param [Integer] bytes
  @param [Integer] flags CUDA_HOST_ALLOC_DEFAULT, PORTABLE, MAPPED and WRITE_COMBINED, or'ed
  @return [Integer] the buffer handle
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaHostAlloc(VALUE self, VALUE bytes, VALUE flags)
{
    size_t _bytes = NUM2SIZET(bytes);
    unsigned int _flags = NUM2UINT(flags);
    void *ptr = NULL;
    pinned_entry_t *entry;
    cudaError_t status;

    if (_bytes == 0) {
        rb_raise(rb_eArgError, "a pinned host buffer has at least one byte");
    }
    // The entry before the buffer: taking it can raise, and a buffer that
    // never reached the table is one nothing can free.
    entry = ALLOC(pinned_entry_t);
    status = cudaHostAlloc(&ptr, _bytes, _flags);
    if (status != cudaSuccess) {
        xfree(entry);
        cumo_cuda_runtime_check_status(status);
    }
    entry->bytes = _bytes;
    rb_nativethread_lock_lock(&pinned.lock);
    entry->serial = ++pinned.serials;
    st_insert(pinned.table, (st_data_t)ptr, (st_data_t)entry);
    rb_nativethread_lock_unlock(&pinned.lock);
    return SIZET2NUM((size_t)ptr);
}

/*
  Frees a pinned host buffer.

  @param [Integer] buffer
  @raise [Cumo::CUDA::RuntimeError]
 */
static VALUE
rb_cudaFreeHost(VALUE self, VALUE buffer)
{
    size_t handle = NUM2SIZET(buffer);
    st_data_t key = (st_data_t)handle;
    st_data_t entry = 0;
    int found;
    rb_nativethread_lock_lock(&pinned.lock);
    found = st_delete(pinned.table, &key, &entry);
    rb_nativethread_lock_unlock(&pinned.lock);
    if (!found) {
        rb_raise(rb_eArgError, "not a live pinned host buffer");
    }
    xfree((pinned_entry_t*)entry);
    cumo_cuda_runtime_check_status(cudaFreeHost((void*)handle));
    return Qnil;
}

/*
  Returns the size of a pinned host buffer in bytes.

  @param [Integer] buffer
  @return [Integer]
  @private
 */
static VALUE
rb_pinned_size(VALUE self, VALUE buffer)
{
    size_t size;
    pinned_get(buffer, &size, NULL);
    return SIZET2NUM(size);
}

static void
pinned_range(size_t size, size_t offset, size_t len)
{
    if (offset > size || len > size - offset) {
        rb_raise(rb_eRangeError, "%"PRIuSIZE" bytes at %"PRIuSIZE" do not fit in a pinned host buffer of %"PRIuSIZE, len, offset, size);
    }
}

/*
  Reads bytes out of a pinned host buffer.

  @param [Integer] buffer
  @param [Integer] offset
  @param [Integer] length
  @return [String]
  @private
 */
static VALUE
rb_pinned_read(VALUE self, VALUE buffer, VALUE offset, VALUE length)
{
    size_t size, off = NUM2SIZET(offset), len = NUM2SIZET(length);
    char *ptr = pinned_get(buffer, &size, NULL);
    pinned_range(size, off, len);
    return rb_str_new(ptr + off, cumo_len(len));
}

/*
  Writes a String into a pinned host buffer.

  @param [Integer] buffer
  @param [Integer] offset
  @param [String] bytes
  @return [Integer] the number of bytes written
  @private
 */
static VALUE
rb_pinned_write(VALUE self, VALUE buffer, VALUE offset, VALUE bytes)
{
    size_t size, off = NUM2SIZET(offset), len;
    char *ptr;
    StringValue(bytes);
    ptr = pinned_get(buffer, &size, NULL);
    len = (size_t)RSTRING_LEN(bytes);
    pinned_range(size, off, len);
    memcpy(ptr + off, RSTRING_PTR(bytes), len);
    RB_GC_GUARD(bytes);
    return SIZET2NUM(len);
}

static void
pinned_narray_check(VALUE narray, size_t bytes)
{
    cumo_narray_t *na;
    if (!rb_obj_is_kind_of(narray, cumo_cNArray)) {
        rb_raise(rb_eTypeError, "an NArray is needed, got a %s", rb_obj_classname(narray));
    }
    if (rb_obj_is_kind_of(narray, cumo_cBit) || rb_obj_is_kind_of(narray, cumo_cRObject)) {
        rb_raise(rb_eTypeError, "a %s cannot be copied to or from a pinned host buffer", rb_obj_classname(narray));
    }
    if (cumo_na_check_contiguous(narray) != Qtrue) {
        rb_raise(rb_eArgError, "the NArray is not contiguous");
    }
    CumoGetNArray(narray, na);
    if (CUMO_NA_SIZE(na) * (size_t)cumo_na_element_stride(narray) != bytes) {
        rb_raise(rb_eArgError, "the NArray holds %"PRIuSIZE" bytes where the pinned host buffer holds %"PRIuSIZE,
                 CUMO_NA_SIZE(na) * (size_t)cumo_na_element_stride(narray), bytes);
    }
}

// Gives the array its buffer, which runs allocate and so is Ruby: nothing is
// held while that happens, and the pass that takes the pointer measures the
// array again. Answers the pointer it had, which is NULL for none.
static char*
pinned_narray_ready(VALUE narray, size_t bytes, int write)
{
    char *before;

    pinned_narray_check(narray, bytes);
    before = cumo_na_get_pointer(narray);
    if (before != NULL) {
        before += cumo_na_get_offset(narray);
    }
    if (write) {
        cumo_na_get_offset_pointer_for_write(narray);
    } else {
        cumo_na_get_offset_pointer_for_read(narray);
    }
    return before;
}

// The pointer of an array that already has its buffer, which runs no Ruby.
// One that lost it to the Ruby above is refused rather than given another,
// and a copy into one that Ruby froze in there is refused as well.
static char*
pinned_narray_pointer_now(VALUE narray, size_t bytes, int write)
{
    char *ptr = write ? cumo_na_get_pointer_for_write_now(narray) : cumo_na_get_pointer(narray);

    pinned_narray_check(narray, bytes);
    if (ptr == NULL) {
        rb_raise(rb_eRuntimeError, "the NArray lost its buffer during the copy");
    }
    return ptr + cumo_na_get_offset(narray);
}

static cudaStream_t
stream_or_current(VALUE stream)
{
    return NIL_P(stream) ? cumo_cuda_stream() : cumo_cuda_stream_get(stream);
}

/*
  Copies a pinned host buffer into an NArray, asynchronously on a stream.

  @param [Integer] buffer
  @param [Cumo::NArray] narray contiguous, and of the buffer's size
  @param [Integer, nil] stream nil for the current stream
  @raise [Cumo::CUDA::RuntimeError]
  @private
 */
static VALUE
rb_memcpy_pinned_to_narray(VALUE self, VALUE buffer, VALUE narray, VALUE stream)
{
    size_t handle = NUM2SIZET(buffer);
    size_t size, serial;
    char *src, *dst, *before;
    cudaStream_t s;

    // The size to measure the array against, then the array's own buffer,
    // then the stream, which is asked for after that Ruby so that one it
    // destroyed is still refused. The two pointers last, with nothing between
    // them and the copy that runs Ruby.
    pinned_lookup(handle, &size, &serial);
    before = pinned_narray_ready(narray, size, 1);
    s = stream_or_current(stream);
    dst = pinned_narray_pointer_now(narray, size, 1);
    src = pinned_lookup_same(handle, serial);
    if (dst != before) {
        cumo_cuda_stream_follow_current(s);
    }
    cumo_cuda_runtime_check_status(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, s));
    cumo_cuda_runtime_note_device_write();
    return Qnil;
}

/*
  Copies an NArray into a pinned host buffer, asynchronously on a stream.

  @param [Cumo::NArray] narray contiguous, and of the buffer's size
  @param [Integer] buffer
  @param [Integer, nil] stream nil for the current stream
  @raise [Cumo::CUDA::RuntimeError]
  @private
 */
static VALUE
rb_memcpy_narray_to_pinned(VALUE self, VALUE narray, VALUE buffer, VALUE stream)
{
    size_t handle = NUM2SIZET(buffer);
    size_t size, serial;
    char *src, *dst;
    cudaStream_t s;

    // The size to measure the array against, then the array's own buffer,
    // then the stream, which is asked for after that Ruby so that one it
    // destroyed is still refused. The two pointers last, with nothing between
    // them and the copy.
    pinned_lookup(handle, &size, &serial);
    pinned_narray_ready(narray, size, 0);
    s = stream_or_current(stream);
    src = pinned_narray_pointer_now(narray, size, 0);
    dst = pinned_lookup_same(handle, serial);
    cumo_cuda_runtime_check_status(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, s));
    // Not a write, but the array can be freed ahead of the end of this copy,
    // and the pool goes by the count to tell which wait answers for it.
    cumo_cuda_runtime_note_device_write();
    return Qnil;
}

/*
  Wait for compute device to finish.

  @raise [Cumo::CUDA::RuntimeError]
  @see http://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g10e20b05a95f638a4071a655503df25d
 */
static VALUE
rb_cudaDeviceSynchronize(VALUE self)
{
    cumo_cuda_runtime_device_synchronize();
    return Qnil;
}

typedef struct {
    cumo_cuda_thread_local_t *local;
    size_t device_count;
    char entries[];
} thread_table_t;

typedef struct spare_entry {
    struct spare_entry *next;
    size_t device;
    char entry[];
} spare_entry_t;

static int
entry_filled(const char *entry, size_t size)
{
    size_t i;
    for (i = 0; i < size; ++i) {
        if (entry[i]) { return 1; }
    }
    return 0;
}

static void
thread_table_free(void *ptr)
{
    thread_table_t *t = (thread_table_t*)ptr;
    cumo_cuda_thread_local_t *local = t->local;
    size_t i;
    if (cumo_thread_process_exiting()) { return; }
    for (i = 0; i < t->device_count; ++i) {
        char *entry = t->entries + i * local->entry_size;
        spare_entry_t *spare;
        if (!entry_filled(entry, local->entry_size)) { continue; }
        if (local->release != NULL) {
            local->release(entry);
            if (!entry_filled(entry, local->entry_size)) { continue; }
        }
        spare = (spare_entry_t*)malloc(sizeof(spare_entry_t) + local->entry_size);
        if (spare == NULL) { continue; }
        spare->device = i;
        memcpy(spare->entry, entry, local->entry_size);
        cumo_mutex_lock(&local->lock);
        spare->next = (spare_entry_t*)local->spare;
        local->spare = spare;
        cumo_mutex_unlock(&local->lock);
    }
    free(t);
}

void
cumo_cuda_thread_local_init(cumo_cuda_thread_local_t *local, size_t entry_size)
{
    local->entry_size = entry_size;
    local->spare = NULL;
    local->release = NULL;
    if (cumo_mutex_init(&local->lock) != 0 || cumo_thread_key_create(&local->key, thread_table_free) != 0) {
        rb_raise(rb_eRuntimeError, "cannot set up a per-thread table");
    }
}

void
cumo_cuda_thread_local_on_exit(cumo_cuda_thread_local_t *local, void (*release)(void *entry))
{
    local->release = release;
}

static int
take_spare(cumo_cuda_thread_local_t *local, size_t device, char *entry)
{
    spare_entry_t **link;
    spare_entry_t *found = NULL;

    cumo_mutex_lock(&local->lock);
    for (link = (spare_entry_t**)&local->spare; *link; link = &(*link)->next) {
        if ((*link)->device == device) {
            found = *link;
            *link = found->next;
            break;
        }
    }
    cumo_mutex_unlock(&local->lock);
    if (found == NULL) { return 0; }
    memcpy(entry, found->entry, local->entry_size);
    free(found);
    return 1;
}

void *
cumo_cuda_thread_local_get(cumo_cuda_thread_local_t *local)
{
    thread_table_t *t = (thread_table_t*)cumo_thread_key_get(local->key);
    size_t device = (size_t)cumo_cuda_runtime_get_device();
    char *entry;

    if (t == NULL) {
        size_t count = (size_t)cumo_cuda_runtime_get_device_count();
        t = (thread_table_t*)calloc(1, sizeof(thread_table_t) + count * local->entry_size);
        if (t == NULL) { rb_memerror(); }
        t->local = local;
        t->device_count = count;
        if (cumo_thread_key_set(local->key, t) != 0) {
            free(t);
            rb_memerror();
        }
    }
    entry = t->entries + device * local->entry_size;
    if (!entry_filled(entry, local->entry_size) && take_spare(local, device, entry)) {
        cumo_cuda_runtime_check_status(cudaSetDevice((int)device));
    }
    return entry;
}

void
Init_cumo_cuda_runtime()
{
    size_t i;
    VALUE mCumo = rb_define_module("Cumo");
    VALUE mCUDA = rb_define_module_under(mCumo, "CUDA");
    /* Cumo\:\:CUDA: The same module as CUDA, under another name. */
    rb_define_const(mCumo, "Cuda", mCUDA);
    /*
      Document-module: Cumo::CUDA::Runtime

      The functions of the CUDA runtime API under their own names, with
      stream and event handles as Integers, and a few helpers. Device, Stream,
      Event and PinnedMemory wrap them.
    */
    mRuntime = rb_define_module_under(mCUDA, "Runtime");
    /*
      Document-class: Cumo::CUDA::RuntimeError

      Raised when a call to the CUDA runtime fails.
    */
    eRuntimeError = rb_define_class_under(mCUDA, "RuntimeError", rb_eStandardError);

    rb_define_singleton_method(mRuntime, "cudaDriverGetVersion", rb_cudaDriverGetVersion, 0);
    rb_define_singleton_method(mRuntime, "cudaRuntimeGetVersion", rb_cudaRuntimeGetVersion, 0);
    rb_define_singleton_method(mRuntime, "cudaGetDevice", rb_cudaGetDevice, 0);
    rb_define_singleton_method(mRuntime, "cudaDeviceGetAttributes", rb_cudaDeviceGetAttributes, 2);
    rb_define_singleton_method(mRuntime, "cudaGetDeviceCount", rb_cudaGetDeviceCount, 0);
    rb_define_singleton_method(mRuntime, "cudaSetDevice", rb_cudaSetDevice, 1);
    rb_define_singleton_method(mRuntime, "cudaDeviceCanAccessPeer", rb_cudaDeviceCanAccessPeer, 2);
    rb_define_singleton_method(mRuntime, "cudaDeviceSynchronize", rb_cudaDeviceSynchronize, 0);
    rb_define_singleton_method(mRuntime, "cudaStreamCreateWithFlags", rb_cudaStreamCreateWithFlags, 1);
    rb_define_singleton_method(mRuntime, "cudaStreamDestroy", rb_cudaStreamDestroy, 1);
    rb_define_singleton_method(mRuntime, "stream_serial", rb_stream_serial, 1);
    rb_define_singleton_method(mRuntime, "stream_binding", rb_stream_binding, 0);
    rb_define_singleton_method(mRuntime, "bind_stream", rb_bind_stream, 2);
    rb_define_singleton_method(mRuntime, "destroy_stream", rb_destroy_stream, 2);
    rb_define_singleton_method(mRuntime, "cudaStreamSynchronize", rb_cudaStreamSynchronize, 1);
    id_current_stream = rb_intern("__cumo_current_stream__");
    id_current_stream_serial = rb_intern("__cumo_current_stream_serial__");
    rb_define_singleton_method(mRuntime, "current_stream", rb_current_stream, 0);
    rb_define_singleton_method(mRuntime, "current_stream=", rb_current_stream_set, 1);
    /* 0x00: The flag of cudaStreamCreateWithFlags for a stream that synchronizes implicitly with the legacy default stream. */
    rb_define_const(mRuntime, "CUDA_STREAM_DEFAULT", UINT2NUM(cudaStreamDefault));
    /* 0x01: The flag of cudaStreamCreateWithFlags for a stream that does not synchronize implicitly with the legacy default stream. */
    rb_define_const(mRuntime, "CUDA_STREAM_NON_BLOCKING", UINT2NUM(cudaStreamNonBlocking));
    rb_define_singleton_method(mRuntime, "cudaStreamQuery", rb_cudaStreamQuery, 1);
    rb_define_singleton_method(mRuntime, "cudaStreamWaitEvent", rb_cudaStreamWaitEvent, 2);
    rb_define_singleton_method(mRuntime, "cudaEventCreateWithFlags", rb_cudaEventCreateWithFlags, 1);
    rb_define_singleton_method(mRuntime, "cudaEventDestroy", rb_cudaEventDestroy, 1);
    rb_define_singleton_method(mRuntime, "event_serial", rb_event_serial, 1);
    rb_define_singleton_method(mRuntime, "destroy_event", rb_destroy_event, 2);
    rb_define_singleton_method(mRuntime, "cudaEventRecord", rb_cudaEventRecord, 2);
    rb_define_singleton_method(mRuntime, "cudaEventSynchronize", rb_cudaEventSynchronize, 1);
    rb_define_singleton_method(mRuntime, "cudaEventQuery", rb_cudaEventQuery, 1);
    rb_define_singleton_method(mRuntime, "cudaEventElapsedTime", rb_cudaEventElapsedTime, 2);
    /* 0x00: The flag of cudaEventCreateWithFlags for a default event. */
    rb_define_const(mRuntime, "CUDA_EVENT_DEFAULT", UINT2NUM(cudaEventDefault));
    /* 0x01: The flag of cudaEventCreateWithFlags for an event that cudaEventSynchronize waits for by blocking rather than spinning. */
    rb_define_const(mRuntime, "CUDA_EVENT_BLOCKING_SYNC", UINT2NUM(cudaEventBlockingSync));
    /* 0x02: The flag of cudaEventCreateWithFlags for an event that cannot be timed. */
    rb_define_const(mRuntime, "CUDA_EVENT_DISABLE_TIMING", UINT2NUM(cudaEventDisableTiming));
    cumo_cuda_handle_set_init(&streams);
    cumo_cuda_handle_set_init(&events);
    rb_define_singleton_method(mRuntime, "cudaHostAlloc", rb_cudaHostAlloc, 2);
    rb_define_singleton_method(mRuntime, "cudaFreeHost", rb_cudaFreeHost, 1);
    rb_define_singleton_method(mRuntime, "pinned_size", rb_pinned_size, 1);
    rb_define_singleton_method(mRuntime, "pinned_read", rb_pinned_read, 3);
    rb_define_singleton_method(mRuntime, "pinned_write", rb_pinned_write, 3);
    rb_define_singleton_method(mRuntime, "memcpy_pinned_to_narray", rb_memcpy_pinned_to_narray, 3);
    rb_define_singleton_method(mRuntime, "memcpy_narray_to_pinned", rb_memcpy_narray_to_pinned, 3);
    /* 0x00: The flag of cudaHostAlloc for default pinned memory. */
    rb_define_const(mRuntime, "CUDA_HOST_ALLOC_DEFAULT", UINT2NUM(cudaHostAllocDefault));
    /* 0x01: The flag of cudaHostAlloc for pinned memory that every context sees as pinned. */
    rb_define_const(mRuntime, "CUDA_HOST_ALLOC_PORTABLE", UINT2NUM(cudaHostAllocPortable));
    /* 0x02: The flag of cudaHostAlloc for pinned memory mapped into the address space of the device. */
    rb_define_const(mRuntime, "CUDA_HOST_ALLOC_MAPPED", UINT2NUM(cudaHostAllocMapped));
    /* 0x04: The flag of cudaHostAlloc for write-combined pinned memory, which the host should only write, since reading it from the host is slow. */
    rb_define_const(mRuntime, "CUDA_HOST_ALLOC_WRITE_COMBINED", UINT2NUM(cudaHostAllocWriteCombined));
    for (i = 0; i < sizeof(send_rings) / sizeof(send_rings[0]); i++) {
        rb_nativethread_lock_initialize(&send_rings[i].lock);
    }
    pinned.table = st_init_numtable();
    rb_nativethread_lock_initialize(&pinned.lock);
    pinned.serials = 0;
}
