#ifndef CUMO_CUDA_MEMORY_POOL_IMPL_H
#define CUMO_CUDA_MEMORY_POOL_IMPL_H

#include <algorithm>
#include <cassert>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

// CUDA memory pool implementation highly referring CuPy

namespace cumo {
namespace internal {

// cudaMalloc() is aligned to at least 512 bytes
// cf. https://gist.github.com/sonots/41daaa6432b1c8b27ef782cd14064269
constexpr int kRoundSize = 512; // bytes

// The largest size which can be rounded up to a multiple of kRoundSize without
// wrapping around in size_t. Larger requests can never be satisfied anyway.
constexpr size_t kMaxAllocationSize = std::numeric_limits<size_t>::max() - (kRoundSize - 1);

class CUDARuntimeError : public std::runtime_error {
private:
    cudaError_t status_;

public:
    CUDARuntimeError(cudaError_t status) :
        runtime_error(cudaGetErrorString(status)), status_(status) {}
    cudaError_t status() const { return status_; }
};


class OutOfMemoryError : public std::runtime_error {
public:
    OutOfMemoryError(size_t size, size_t total) :
        runtime_error("out of memory to allocate " + std::to_string(size) + " bytes (total " + std::to_string(total) + " bytes)") {}
};

void CheckStatus(cudaError_t status);

// Whether arrays on the device go in memory the host cannot touch, out of the
// pool CUDA keeps, rather than in managed memory. That is a device whose
// managed memory the host may not touch while a kernel runs, as on Windows and
// WSL2: waiting for the GPU there takes longer the more of it a process holds.
bool UsesDriverPool(int device_id);

// Memory allocation on a CUDA device.
//
// This class provides an RAII interface of the CUDA memory allocation.
class Memory {
private:
    // Pointer to the place within the buffer.
    void* ptr_ = nullptr;
    // Size of the memory allocation in bytes.
    size_t size_ = 0;
    // GPU device id whose memory the pointer refers to.
    int device_id_ = -1;

public:
    Memory(size_t size);

    ~Memory();

    intptr_t ptr() const { return reinterpret_cast<intptr_t>(ptr_); }

    size_t size() const { return size_; }

    int device_id() const { return device_id_; }
};

// A chunk points to a device memory.
//
// A chunk might be a splitted memory block from a larger allocation.
// The prev/next pointers contruct a doubly-linked list of memory addresses
// sorted by base address that must be contiguous.
class Chunk {
private:
    // The device memory buffer.
    std::shared_ptr<Memory> mem_;
    // Memory address.
    intptr_t ptr_ = 0;
    // An offset bytes from the head of the buffer.
    size_t offset_ = 0;
    // Chunk size in bytes.
    size_t size_ = 0;
    // GPU device id whose memory the pointer refers to.
    int device_id_;
    // prev memory pointer if split from a larger allocation
    std::shared_ptr<Chunk> prev_;
    // next memory pointer if split from a larger allocation
    std::shared_ptr<Chunk> next_;
    // Raw stream handle of cuda stream
    cudaStream_t stream_ptr_;
    // The count of writes this process had queued when the chunk was last let
    // go: a wait for the whole device which began no earlier than that, and
    // has come back, is what says nothing can be writing the chunk any more.
    // Only asked of a chunk whose stream was destroyed, which is the only one
    // ever handed to another stream. See RetireStream.
    size_t writes_when_freed_ = 0;
    // chunk is in use
    bool in_use_ = false;

public:
    Chunk() {}

    // mem: The device memory buffer.
    // offset: An offset bytes from the head of the buffer.
    // size: Chunk size in bytes.
    // stream_ptr: Raw stream handle of cuda stream
    Chunk(const std::shared_ptr<Memory>& mem, size_t offset, size_t size, cudaStream_t stream_ptr = 0) :
        mem_(mem), ptr_(mem->ptr() + offset), offset_(offset), size_(size), device_id_(mem->device_id()), stream_ptr_(stream_ptr) {
        assert(mem->ptr() > 0 || offset == 0);
    }

    Chunk(const Chunk&) = default;

    ~Chunk() {
        // std::cout << "Chunk dtor " << (void*)ptr_ << " " << this << std::endl;
    }

    intptr_t ptr() const { return ptr_; }

    size_t offset() const { return offset_; }

    size_t size() const { return size_; }

    int device_id() const { return device_id_; }

    const std::shared_ptr<Chunk>& prev() const { return prev_; }

    std::shared_ptr<Chunk>& prev() { return prev_; }

    const std::shared_ptr<Chunk>& next() const { return next_; }

    std::shared_ptr<Chunk>& next() { return next_; }

    cudaStream_t stream_ptr() const { return stream_ptr_; }

    void set_prev(const std::shared_ptr<Chunk>& prev) { prev_ = prev; }

    void set_next(const std::shared_ptr<Chunk>& next) { next_ = next; }

    // Which arena the chunk goes back to once it is free. It is set again when
    // the stream it was allocated on is destroyed. See RetireStream.
    void set_stream_ptr(cudaStream_t stream_ptr) { stream_ptr_ = stream_ptr; }

    size_t writes_when_freed() const { return writes_when_freed_; }

    void set_writes_when_freed(size_t writes) { writes_when_freed_ = writes; }

    bool in_use() const { return in_use_; }

    void set_in_use(bool in_use) { in_use_ = in_use; }

    // Split contiguous block of a larger allocation
    friend std::shared_ptr<Chunk> Split(std::shared_ptr<Chunk>& self, size_t size);

    // Merge previously splitted block (chunk)
    friend void Merge(std::shared_ptr<Chunk>& self, std::shared_ptr<Chunk> remaining);
};

using FreeList = std::vector<std::shared_ptr<Chunk>>;  // list of free chunk
using Arena = std::vector<FreeList>;  // free_list w.r.t arena index
using ArenaIndexMap = std::vector<size_t>;  // arena index <=> bin size index

// What MemoryPool asks of the pool of one device.
class DevicePool {
public:
    virtual ~DevicePool() {}

    // may_spill is what a caller passes that has collected the garbage already,
    // see DriverMemoryPool.
    virtual intptr_t Malloc(size_t size, cudaStream_t stream_ptr, bool may_spill) = 0;

    // Returns false if this pool did not allocate the pointer, in which case
    // nothing was freed.
    //
    // There is no stream parameter: the pool records the stream it was
    // allocated on, until that stream is destroyed. writes is the count of
    // writes queued so far, or 0 while no stream has ever been made and the
    // null stream is the only one that can be writing. It is not defaulted: the
    // value that would read as safe is the one that is never right.
    virtual bool Free(intptr_t ptr, size_t writes) = 0;

    virtual void FreeAllBlocks() = 0;

    virtual void FreeAllBlocks(cudaStream_t stream_ptr) = 0;

    virtual void RetireStream(cudaStream_t stream_ptr, size_t writes) = 0;

    virtual void DeviceWaited(size_t writes) = 0;

    virtual void FreeRetiredBlocks() = 0;

    virtual size_t GetNumFreeBlocks() = 0;

    virtual size_t GetUsedBytes() = 0;

    virtual size_t GetFreeBytes() = 0;

    virtual size_t GetTotalBytes() = 0;
};

// Memory pool implementation for single device.
// - The allocator attempts to find the smallest cached block that will fit
//   the requested size. If the block is larger than the requested size,
//   it may be split. If no block is found, the allocator will delegate to
//   cudaMalloc.
// - If the cudaMalloc fails, the allocator will free all cached blocks that
//   are not split and retry the allocation.
// - Managed memory does not fail when the GPU is full. It moves to the memory
//   of the host. So the allocator frees the same blocks ahead of that, except
//   those of the other streams.
class SingleDeviceMemoryPool : public DevicePool {
private:
    // How much comes from CUDA between two looks at the room there is, since
    // asking CUDA takes longer than an allocation does.
    static constexpr size_t kLookBytes = size_t{256} << 20;

    int device_id_;
    std::unordered_map<intptr_t, std::shared_ptr<Chunk>> in_use_; // ptr => Chunk
    std::unordered_map<cudaStream_t, Arena> free_;
    std::unordered_map<cudaStream_t, ArenaIndexMap> index_;
    // The largest write count a whole-device wait that has come back began at.
    size_t waited_after_writes_ = 0;
    // Of each stream, since each has to free its own.
    std::unordered_map<cudaStream_t, size_t> bytes_since_look_;
    // As of the last look. The first one is before the pool holds much, and so
    // is close.
    size_t taken_by_others_ = std::numeric_limits<size_t>::max();
    std::recursive_mutex mutex_;

    // Frees what is cached if the GPU has no room for `size` more from CUDA.
    void MakeRoom(size_t size, cudaStream_t stream_ptr);

protected:
    struct DeviceMemory {
        size_t free;
        size_t total;
    };

    virtual DeviceMemory GetDeviceMemory();

public:
    SingleDeviceMemoryPool() {
        CheckStatus(cudaGetDevice(&device_id_));
    }

    intptr_t Malloc(size_t size, cudaStream_t stream_ptr = 0, bool may_spill = false) override;

    // The chunk goes back to the arena it records. Only a chunk of a destroyed
    // stream keeps writes.
    bool Free(intptr_t ptr, size_t writes) override;

    // Free all **non-split** chunks in all arenas
    void FreeAllBlocks() override;

    // Free all **non-split** chunks in specified arena
    void FreeAllBlocks(cudaStream_t stream_ptr) override;

    // Takes what the pool holds for a stream out of the arena of its handle,
    // for a stream that is about to be destroyed.
    //
    // The driver hands a stream address out again right after a destroy, and a
    // free chunk belongs to the arena of the stream it was allocated on, which
    // is what makes reuse safe: the next allocation from that arena is queued
    // on the same stream as the work that last used the chunk. The stream that
    // takes the address has no such order with it, so the chunks are moved to
    // an arena of no stream, which no allocation asks for by the stream it is
    // on. They go to whichever stream asks next, once nothing can be using
    // them. Does nothing for a pool which holds nothing for the stream.
    //
    void RetireStream(cudaStream_t stream_ptr, size_t writes) override;

    // Says that a wait for the whole device which began when `writes` writes
    // had been queued has come back, so everything queued before then has
    // finished. A chunk let go no later than that may go to another stream.
    void DeviceWaited(size_t writes) override;

    // Frees what the pool keeps for the streams that have been destroyed, bar
    // the chunks that are part of a buffer still in use.
    void FreeRetiredBlocks() override;

    size_t GetNumFreeBlocks() override;

    size_t GetUsedBytes() override;

    size_t GetFreeBytes() override;

    size_t GetTotalBytes() override {
        return GetUsedBytes() + GetFreeBytes();
    }

// private:

    // Rounds up the memory size to fit memory alignment of cudaMalloc.
    //
    // `size` must not exceed kMaxAllocationSize. Otherwise the addition below
    // wraps around in size_t, and the largest sizes would round down to 0.
    size_t GetRoundedSize(size_t size) {
        assert(size <= kMaxAllocationSize);
        return ((size + kRoundSize - 1) / kRoundSize) * kRoundSize;
    }

    // Get bin index regarding the memory size
    //
    // The index is a size_t rather than an int because the bin index of a huge
    // size does not fit in an int. A truncated (possibly negative) index makes
    // the free list search below start at the wrong bin and hand out a chunk
    // smaller than requested.
    //
    // `size` must be positive; a zero-sized allocation has no bin.
    size_t GetBinIndex(size_t size) {
        assert(size > 0);
        return (size - 1) / kRoundSize;
    }

    // Returns where a chunk of `size` belongs in the arena of `stream_ptr`.
    //
    // The stream is not optional: an index taken from one stream's index map
    // means nothing in another stream's arena, and defaulting it silently
    // started the free list search at the wrong bin.
    size_t GetArenaIndex(size_t size, cudaStream_t stream_ptr) {
        size_t bin_index = GetBinIndex(size);
        ArenaIndexMap& arena_index_map = GetArenaIndexMap(stream_ptr);
        return std::lower_bound(arena_index_map.begin(), arena_index_map.end(), bin_index) - arena_index_map.begin();
    }

    bool HasArena(cudaStream_t stream_ptr) {
        auto it = free_.find(stream_ptr);
        return it != free_.end();
    }

    // Returns appropriate arena (list of bins) of a given stream.
    //
    // All free chunks in the stream belong to one of the bin in the arena.
    //
    // Caller is responsible to acquire lock.
    Arena& GetArena(cudaStream_t stream_ptr) {
        return free_[stream_ptr];  // find or create
    }

    // Returns appropriate arena sparse index of a given stream.
    //
    // Each element of the returned vector is an index value of the arena
    // for the stream. The k-th element of the arena index is the bin index
    // of the arena. For example, when the arena index is `[1, 3]`, it means
    // that the arena has 2 bins, and `arena[0]` is for bin index 1 and
    // `arena[1]` is for bin index 3.
    //
    // Caller is responsible to acquire lock.
    ArenaIndexMap& GetArenaIndexMap(cudaStream_t stream_ptr) {
        return index_[stream_ptr];  // find or create
    }

    std::shared_ptr<Chunk> PopFromFreeList(FreeList& free_list) {
        auto data = free_list.back();
        free_list.pop_back();
        return data;
    }

    // std::vector erase-remove idiom
    // http://minus9d.hatenablog.com/entry/20120605/1338896754
    bool EraseFromFreeList(FreeList& free_list, const std::shared_ptr<Chunk>& chunk) {
        assert(!chunk->in_use());
        auto iter = std::find(free_list.begin(), free_list.end(), chunk);
        if (iter == free_list.end()) {
            return false;
        }
        free_list.erase(iter);
        return true;
    }

    // Files the chunk in the bin of its size, inserting the bin if the arena
    // has none. The arena and its index are given, so that an arena being
    // built beside the one it replaces can be filled the same way.
    void AppendToArena(Arena& arena, ArenaIndexMap& index, const std::shared_ptr<Chunk>& chunk) {
        size_t bin_index = GetBinIndex(chunk->size());
        size_t at = std::lower_bound(index.begin(), index.end(), bin_index) - index.begin();

        if (at >= index.size() || index.at(at) != bin_index) {
            index.insert(index.begin() + at, bin_index);
            arena.insert(arena.begin() + at, FreeList{});
        }
        arena[at].emplace_back(chunk);
    }

    // The arena and the bin are the chunk's own: its size and the stream it
    // names. Taking either from the caller instead left room to file a chunk
    // where it would not be looked for.
    void AppendToFreeList(std::shared_ptr<Chunk>& chunk);

    // Removes the chunk from the free list.
    //
    // @return true if the chunk can successfully be removed from
    //         the free list. false` otherwise (e.g., the chunk could not
    //         be found in the free list as the chunk is allocated.)
    bool RemoveFromFreeList(std::shared_ptr<Chunk>& chunk);

    // Drops every chunk that is a whole buffer of its own, and every bin left
    // empty by that. A chunk whose buffer is partly in use stays: only the
    // head of a buffer can go back to CUDA, and only whole.
    void CompactIndex(cudaStream_t stream_ptr);

    // A chunk of `size` or more from the retired arena, for a stream which
    // found nothing of its own, or nullptr. Only one is taken, and only one
    // that nothing can be writing and that is whole, since two chunks merge
    // within one arena alone: a chunk whose buffer is partly in use waits in
    // the retired arena for the rest of it. The chunk comes out of the free
    // list and names `stream_ptr`.
    std::shared_ptr<Chunk> TakeRetired(size_t size, cudaStream_t stream_ptr);
};

// The pool CUDA keeps, behind the same calls. It holds memory the host cannot
// touch, which never leaves the device to make room for something else, so what
// the pool above keeps for later would be out of reach of everything else in
// the process. CUDA hands the unused part of its own pool to whatever asks for
// memory, be it another allocation, a library or a module.
//
// CUDA orders whoever gets a chunk next after the free, and not after a write
// that a third stream still has queued. So once a program has made a stream, a
// freed chunk is kept here until a wait for the whole device has come back.
// Until then only the stream it was allocated on can have it again, as in the
// arenas of the pool above.
//
// Windows does not refuse an allocation the GPU has no room for. It puts it in
// the memory of the host, where the GPU is several times slower. So such an
// allocation is taken for a failed one, for the caller to collect the garbage,
// and let through only if there is still no room after that.
class DriverMemoryPool : public DevicePool {
private:
    struct Block {
        size_t size;
        cudaStream_t stream_ptr;
        bool stream_destroyed;
    };

    struct Kept {
        intptr_t ptr;
        size_t size;
        size_t writes; // as given to Free
    };

    // A program that works on the null stream alone never waits for the device,
    // and arrays of ever new sizes never find what is kept. Above this, and
    // above what is in use, an allocation waits.
    static constexpr size_t kKeptBytes = size_t{256} << 20;

    int device_id_;
    std::unordered_map<intptr_t, Block> in_use_;
    size_t used_bytes_ = 0;
    std::multimap<std::pair<cudaStream_t, size_t>, Kept> kept_; // by stream and size
    std::vector<Kept> retired_; // kept, of streams that were destroyed
    size_t kept_bytes_ = 0; // of both
    size_t spilled_bytes_ = 0; // in use when a spill was let through, or 0
    size_t spill_limit_ = 0; // the total up to which one goes on being let through
    std::mutex mutex_;
    // Of what looks at the room there is and goes by it. Taken ahead of mutex_,
    // and held over calls that can wait for the device.
    std::mutex room_mutex_;

    // Null if there is no room. With room_mutex_ held.
    void* TryMalloc(size_t size, cudaStream_t stream_ptr, bool may_spill);

    // Hands over what is kept and was freed when no more than `writes` writes
    // had been queued.
    std::vector<intptr_t> TakeKept(size_t writes);

    // For chunks nothing can be writing.
    void GiveBack(const std::vector<intptr_t>& ptrs);

    // The same, and waits for the null stream: CUDA lets others have only what
    // it has seen the end of the free of.
    void GiveBackForGood(const std::vector<intptr_t>& ptrs);

    // With room_mutex_ held, for no other thread to trim the pool while it waits.
    void GiveBackAfterWait();

    // Gives all that is free back to the device. A spill is over with it if
    // little is in use, together with the bytes that come next. With
    // room_mutex_ held.
    void Trim(size_t coming);

protected:
    cudaMemPool_t pool_ = nullptr;

    size_t GetAttribute(cudaMemPoolAttr attr);

    // What is left for all that takes memory of the device, by the OS.
    virtual size_t DeviceFreeBytes();

public:
    explicit DriverMemoryPool(int device_id);

    ~DriverMemoryPool() override;

    DriverMemoryPool(const DriverMemoryPool&) = delete;
    DriverMemoryPool& operator=(const DriverMemoryPool&) = delete;

    intptr_t Malloc(size_t size, cudaStream_t stream_ptr = 0, bool may_spill = false) override;

    bool Free(intptr_t ptr, size_t writes) override;

    void FreeAllBlocks() override;

    // CUDA keeps no memory apart for a stream, so this is all of it.
    void FreeAllBlocks(cudaStream_t) override { FreeAllBlocks(); }

    void RetireStream(cudaStream_t stream_ptr, size_t writes) override;

    void DeviceWaited(size_t writes) override;

    void FreeRetiredBlocks() override;

    // CUDA does not say how many there are, so this only tells some from none.
    size_t GetNumFreeBlocks() override { return GetFreeBytes() > 0 ? 1 : 0; }

    size_t GetUsedBytes() override;

    size_t GetFreeBytes() override;

    size_t GetTotalBytes() override;
};

// Memory pool for all GPU devices on the host.
//
// A memory pool preserves any allocations even if they are freed by the user.
// Freed memory buffers are held by the memory pool as *free blocks*, and they
// are reused for further memory allocations of the same sizes. The allocated
// blocks are managed for each device, so one instance of this class can be
// used for multiple devices.
// .. note::
//    When the allocation is skipped by reusing the pre-allocated block, it
//    does not call ``cudaMalloc`` and therefore CPU-GPU synchronization does
//    not occur. It makes interleaves of memory allocations and kernel
//    invocations very fast.
// .. note::
//    The memory pool holds allocated blocks without freeing as much as
//    possible. It makes the program hold most of the device memory, which may
//    make other CUDA programs running in parallel out-of-memory situation.
class MemoryPool {
private:
    int device_id() {
        int device_id = -1;
        CheckStatus(cudaGetDevice(&device_id));
        return device_id;
    }

    std::unordered_map<int, std::unique_ptr<DevicePool>> pools_;
    std::mutex pools_mutex_;

    // Returns the pool of the current device, creating it on first use.
    //
    // The lock only has to cover the lookup: pools_ is never erased from
    // before destruction, and unordered_map keeps references to its elements
    // valid across a rehash, so the returned reference outlives the lock.
    // Without it, the insert operator[] performs on first use could rehash the
    // map underneath another thread walking it.
    DevicePool& GetPool() {
        int id = device_id();  // a CUDA call, so keep it out of the lock
        std::lock_guard<std::mutex> lock{pools_mutex_};
        std::unique_ptr<DevicePool>& pool = pools_[id];  // find or create
        if (pool == nullptr) {
            pool = MakePool(id);
        }
        return *pool;
    }

    static std::unique_ptr<DevicePool> MakePool(int device_id);

    // The pool of the current device, or null: without one it holds nothing.
    DevicePool* FindPool() {
        int id = device_id();
        std::lock_guard<std::mutex> lock{pools_mutex_};
        auto it = pools_.find(id);
        return it == pools_.end() ? nullptr : it->second.get();
    }

    // Every pool there is. An element of pools_ stays put once inserted, so
    // the pointers outlive the lock.
    std::vector<DevicePool*> Pools() {
        std::vector<DevicePool*> pools;

        std::lock_guard<std::mutex> lock{pools_mutex_};
        for (auto& entry : pools_) {
            if (entry.second != nullptr) {
                pools.emplace_back(entry.second.get());
            }
        }
        return pools;
    }

public:
    MemoryPool() {}

    ~MemoryPool() { pools_.clear(); }

    // Allocates the memory, from the pool if possible.
    //
    // Args:
    //     size (int): Size of the memory buffer to allocate in bytes.
    //     stream_ptr (cudaStream_t): Get the memory from the arena of given stream
    // Returns:
    //     intptr_t: Pointer address to the allocated buffer.
    intptr_t Malloc(size_t size, cudaStream_t stream_ptr = 0, bool may_spill = false) {
        return GetPool().Malloc(size, stream_ptr, may_spill);
    }

    // Frees the memory, to the pool
    //
    // Args:
    //     ptr (intptr_t): Pointer of the memory buffer
    // Returns:
    //     bool: false if no pool allocated the pointer, in which case nothing
    //           was freed and the caller has to free it by its own means.
    //
    // The stream is not a parameter: the chunk records the arena it goes back
    // to, which is the stream it was allocated on until that stream is
    // destroyed.
    bool Free(intptr_t ptr, size_t writes) {
        int current_device_id = device_id();

        // Take the pointers out under the lock and release it before freeing:
        // an element of pools_ stays put once inserted, so the pointers remain
        // valid, and this keeps a Free of one device's pool from blocking a
        // Malloc on another. `others` does not allocate in the usual
        // single-device case, where it stays empty.
        DevicePool* current = nullptr;
        std::vector<DevicePool*> others;
        {
            std::lock_guard<std::mutex> lock{pools_mutex_};
            for (auto& entry : pools_) {
                if (entry.second == nullptr) {
                    continue;
                }
                if (entry.first == current_device_id) {
                    current = entry.second.get();
                } else {
                    others.emplace_back(entry.second.get());
                }
            }
        }

        if (current != nullptr && current->Free(ptr, writes)) {
            return true;
        }
        // The current device may have been switched since the allocation.
        // CUDA hands out addresses which are unique across the host and every
        // device, so the pointer identifies its pool on its own.
        for (DevicePool* mp : others) {
            if (mp->Free(ptr, writes)) {
                return true;
            }
        }
        return false;
    }

    // Free all **non-split** chunks in all arenas
    void FreeAllBlocks() {
        if (DevicePool* mp = FindPool()) {
            mp->FreeAllBlocks();
        }
    }

    // Free all **non-split** chunks in specified arena
    //
    // Args:
    //     stream_ptr (cudaStream_t): Release free blocks in the arena of given stream
    void FreeAllBlocks(cudaStream_t stream_ptr) {
        if (DevicePool* mp = FindPool()) {
            mp->FreeAllBlocks(stream_ptr);
        }
    }

    // See SingleDeviceMemoryPool::RetireStream. Every pool is asked, rather
    // than the one of the current device: the handle names the device it was
    // created on, and a pool which holds nothing for it does nothing. The
    // pointers are taken under the lock and the lock let go before the pools
    // are asked, as Free does, so that one device does not wait on another.
    void RetireStream(cudaStream_t stream_ptr, size_t writes) {
        for (DevicePool* mp : Pools()) {
            mp->RetireStream(stream_ptr, writes);
        }
    }

    // See SingleDeviceMemoryPool::DeviceWaited. Only the pool of the device
    // waited for is told.
    void DeviceWaited(size_t writes) {
        if (DevicePool* mp = FindPool()) {
            mp->DeviceWaited(writes);
        }
    }

    // Frees what the pools keep for the streams that have been destroyed. As
    // RetireStream, every pool is asked: the stream may have been created
    // while another device was the current one.
    void FreeRetiredBlocks() {
        for (DevicePool* mp : Pools()) {
            mp->FreeRetiredBlocks();
        }
    }

    // Count the total number of free blocks.
    //
    // Returns:
    //     size_t: The total number of free blocks.
    size_t GetNumFreeBlocks() {
        return GetPool().GetNumFreeBlocks();
    }

    // Get the total number of bytes used.
    //
    // Returns:
    //     size_t: The total number of bytes used.
    size_t GetUsedBytes() {
        return GetPool().GetUsedBytes();
    }

    // Get the total number of bytes acquired but not used in the pool.
    //
    // Returns:
    //     size_t: The total number of bytes acquired but not used in the pool.
    size_t GetFreeBytes() {
        return GetPool().GetFreeBytes();
    }

    // Get the total number of bytes acquired in the pool.
    //
    // Returns:
    //     size_t: The total number of bytes acquired in the pool.
    size_t GetTotalBytes() {
        return GetPool().GetTotalBytes();
    }
};

} // namespace internal
} // namespace cumo

#endif /* ifndef CUMO_CUDA_MEMORY_POOL_IMPL_H */
