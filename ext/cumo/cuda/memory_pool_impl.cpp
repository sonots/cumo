#include "memory_pool_impl.hpp"

#include <cstdio>
#include <cstring>

#include <ruby.h>

namespace cumo {
namespace internal {

void CheckStatus(cudaError_t status) {
    if (status != 0) {
        // As in cumo_cuda_runtime_check_status. It matters here even when
        // nothing is raised, since the pool tries again after a failure.
        cudaGetLastError();
        throw CUDARuntimeError(status);
    }
}

bool UsesDriverPool(int device_id) {
    int host_shares, has_pool;

    CheckStatus(cudaDeviceGetAttribute(&host_shares, cudaDevAttrConcurrentManagedAccess, device_id));
    if (host_shares) {
        return false;
    }
    CheckStatus(cudaDeviceGetAttribute(&has_pool, cudaDevAttrMemoryPoolsSupported, device_id));
    return has_pool != 0;
}

Memory::Memory(size_t size) : size_(size) {
    if (size_ > 0) {
        CheckStatus(cudaGetDevice(&device_id_));
        CheckStatus(cudaMallocManaged(&ptr_, size_, cudaMemAttachGlobal));
        // std::cout << "cudaMalloc " << ptr_ << std::endl;
    }
}

Memory::~Memory() {
    if (size_ > 0) {
        // std::cout << "cudaFree  " << ptr_ << std::endl;
        cudaError_t status = cudaFree(ptr_);
        // CUDA driver may shut down before freeing memory inside memory pool.
        // It is okay to simply ignore because CUDA driver automatically frees memory.
        if (status == cudaSuccess || status == cudaErrorCudartUnloading) {
            return;
        }
        // A destructor is implicitly noexcept, so throwing here would call
        // std::terminate and abort the process. Report the failure instead:
        // cudaFree only fails once the context is already unusable, and the
        // next runtime call reports the same status to the caller anyway.
        std::fprintf(stderr, "cumo: failed to free %zu bytes of device memory: %s\n",
                     size_, cudaGetErrorString(status));
    }
}

// The arena of the chunks of the streams that have been destroyed. See
// RetireStream for why they cannot stay in the arena of their handle. The key
// is the address of an object of ours, where a stream of the driver never is,
// so nothing asks for this arena by the stream it is allocating on.
static char retired_stream_storage;
static cudaStream_t const kRetiredStream = reinterpret_cast<cudaStream_t>(&retired_stream_storage);

std::shared_ptr<Chunk> Split(std::shared_ptr<Chunk>& self, size_t size) {
    assert(self->size_ >= size);
    if (self->size_ == size) {
        return nullptr;
    }

    auto remaining = std::make_shared<Chunk>(self->mem_, self->offset_ + size, self->size_ - size, self->stream_ptr_);
    remaining->set_writes_when_freed(self->writes_when_freed_);
    self->size_ = size;

    if (self->next_) {
        remaining->set_next(std::move(self->next_));
        remaining->next()->set_prev(remaining);
    }
    self->next_ = remaining;
    remaining->set_prev(self);

    return remaining;
}


void Merge(std::shared_ptr<Chunk>& self, std::shared_ptr<Chunk> remaining) {
    assert(remaining != nullptr);
    assert(self->stream_ptr_ == remaining->stream_ptr());
    self->size_ += remaining->size();
    // Both halves are of one buffer of one stream, so what a wait has to cover
    // for the merged chunk is the later of the two.
    if (remaining->writes_when_freed() > self->writes_when_freed_) {
        self->writes_when_freed_ = remaining->writes_when_freed();
    }
    self->next_ = remaining->next();
    if (remaining->next() != nullptr) {
        self->next_->set_prev(self);
    }
}

void SingleDeviceMemoryPool::AppendToFreeList(std::shared_ptr<Chunk>& chunk) {
    assert(chunk != nullptr && !chunk->in_use());

    std::lock_guard<std::recursive_mutex> lock{mutex_};

    // Both are taken before either is written: the find-or-create of one can
    // rehash the map of the other.
    Arena& arena = GetArena(chunk->stream_ptr());
    ArenaIndexMap& arena_index_map = GetArenaIndexMap(chunk->stream_ptr());
    AppendToArena(arena, arena_index_map, chunk);
}

bool SingleDeviceMemoryPool::RemoveFromFreeList(std::shared_ptr<Chunk>& chunk) {
    assert(chunk != nullptr && !chunk->in_use());
    size_t bin_index = GetBinIndex(chunk->size());

    std::lock_guard<std::recursive_mutex> lock{mutex_};

    Arena& arena = GetArena(chunk->stream_ptr());
    ArenaIndexMap& arena_index_map = GetArenaIndexMap(chunk->stream_ptr());
    if (arena_index_map.size() == 0) {
        return false;
    }
    size_t arena_index = std::lower_bound(arena_index_map.begin(), arena_index_map.end(), bin_index) - arena_index_map.begin();
    if (arena_index == arena_index_map.size()) {
        // Bin does not exist for the given chunk size.
        return false;
    }
    if (arena_index_map.at(arena_index) != bin_index) {
        return false;
    }
    assert(arena.size() > arena_index);
    FreeList& free_list = arena[arena_index];
    if (!EraseFromFreeList(free_list, chunk)) {
        return false;
    }
    // A bin left empty here would be walked by every later search, and the
    // merge path below Free empties one whenever it takes a neighbour out.
    if (free_list.empty()) {
        arena.erase(arena.begin() + arena_index);
        arena_index_map.erase(arena_index_map.begin() + arena_index);
    }
    return true;
}

intptr_t SingleDeviceMemoryPool::Malloc(size_t size, cudaStream_t stream_ptr, bool) {
    if (size == 0) {
        // A zero-sized chunk would share its address with the chunk it was
        // split from, and aliased addresses break the `in_use_` bookkeeping.
        // cudaMalloc returns a null pointer for a zero-sized request as well.
        return 0;
    }
    if (size > kMaxAllocationSize) {
        // Rounding up would wrap around in size_t and the pool would then hand
        // out a chunk far smaller than requested. Such a request can never be
        // satisfied, so report it as out of memory instead.
        throw OutOfMemoryError(size, GetTotalBytes());
    }
    size = GetRoundedSize(size);
    std::shared_ptr<Chunk> chunk = nullptr;

    {
        std::lock_guard<std::recursive_mutex> lock{mutex_};

        // find best-fit, or a smallest larger allocation
        Arena& arena = GetArena(stream_ptr);
        ArenaIndexMap& arena_index_map = GetArenaIndexMap(stream_ptr);
        size_t arena_index = GetArenaIndex(size, stream_ptr);
        size_t arena_length = arena.size();
        for (size_t i = arena_index; i < arena_length; ++i) {
            FreeList& free_list = arena[i];
            if (free_list.empty()) {
                continue;
            }
            chunk = PopFromFreeList(free_list);
            if (free_list.empty()) {
                // Drop just this bin. Rebuilding the whole arena instead
                // copied every other bin's free list, and a free list holds
                // shared pointers, so a fragmented pool touched the reference
                // count of every chunk it held on every allocation.
                // This leaves free_list, the elements of arena_index_map and
                // every iterator from i on dangling, so nothing below may
                // touch them.
                arena.erase(arena.begin() + i);
                arena_index_map.erase(arena_index_map.begin() + i);
            }
            break;
        }

        if (chunk == nullptr) {
            chunk = TakeRetired(size, stream_ptr);
        }

        // Splitting rewrites the prev/next pointers of the neighbouring
        // chunks, which other threads reach through the free lists, so it has
        // to happen under the same lock as the search above.
        if (chunk != nullptr) {
            std::shared_ptr<Chunk> remaining = Split(chunk, size);
            if (remaining != nullptr) {
                AppendToFreeList(remaining);
            }
        }
    }

    if (chunk == nullptr) {
        // cudaMalloc if a cache is not found. This stays outside the lock: it
        // is slow, and a chunk of a fresh allocation has no neighbours for
        // another thread to reach it through.
        MakeRoom(size, stream_ptr);
        std::shared_ptr<Memory> mem = nullptr;
        try {
            mem = std::make_shared<Memory>(size);
        } catch (const CUDARuntimeError& e) {
            if (e.status() != cudaErrorMemoryAllocation) {
                throw;
            }
            // Retry after free all free blocks.
            // NOTE: Anotehr retry after GC is done at cumo_cuda_runtime_malloc.
            FreeAllBlocks();
            try {
                mem = std::make_shared<Memory>(size);
            } catch (const CUDARuntimeError& e) {
                if (e.status() != cudaErrorMemoryAllocation) {
                    throw;
                }
                size_t total = size + GetTotalBytes();
                throw OutOfMemoryError(size, total);
            }
        }
        chunk = std::make_shared<Chunk>(mem, 0, size, stream_ptr);
    }

    assert(chunk != nullptr);
    assert(chunk->stream_ptr() == stream_ptr);
    {
        std::lock_guard<std::recursive_mutex> lock{mutex_};

        chunk->set_in_use(true);
        in_use_.emplace(chunk->ptr(), chunk);
    }
    return chunk->ptr();
}

void SingleDeviceMemoryPool::MakeRoom(size_t size, cudaStream_t stream_ptr) {
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    size_t& bytes_since_look = bytes_since_look_[stream_ptr];
    if (size < kLookBytes - bytes_since_look) {
        bytes_since_look += size;
        return;
    }
    bytes_since_look = 0;

    DeviceMemory device = GetDeviceMemory();
    size_t held = GetTotalBytes();
    // A page takes room on the device only once it is written, so what the
    // queued work is going to write does not show there. Of what is taken, any
    // part up to held can be of this pool.
    size_t taken = device.total - device.free;
    taken_by_others_ = std::clamp(taken_by_others_, taken - std::min(taken, held), taken);
    size_t room = device.total - std::min(device.total, taken_by_others_ + held);
    if (room < size || room - size < kLookBytes) {
        // These were all too small for the request, and the one made for it can
        // stand in for them. A block of another stream is only out of reach.
        // Two streams that freed those would make each other's again and again.
        FreeAllBlocks(stream_ptr);
        FreeRetiredBlocks();
    }
}

SingleDeviceMemoryPool::DeviceMemory SingleDeviceMemoryPool::GetDeviceMemory() {
    DeviceMemory memory;

    CheckStatus(cudaMemGetInfo(&memory.free, &memory.total));
    return memory;
}

bool SingleDeviceMemoryPool::Free(intptr_t ptr, size_t writes) {
    std::shared_ptr<Chunk> chunk = nullptr;

    // The whole body runs under the lock. Walking prev/next and merging is a
    // read-modify-write of the chunk graph, which is shared: a neighbour can
    // be split by a concurrent Malloc while this reads its prev/next.
    //
    // The lost merge is the part that shows: two threads freeing neighbouring
    // chunks each look for the other in the free list before the other has
    // appended itself, so both merges fail and the two chunks stay split for
    // good. Fragmentation accumulates from there.
    //
    // mutex_ is recursive, so the RemoveFromFreeList/AppendToFreeList calls
    // below can take it again.
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    {
        // find rather than operator[], which would insert an empty entry for
        // every pointer this pool does not own.
        auto it = in_use_.find(ptr);
        if (it == in_use_.end()) {
            return false;
        }
        chunk = it->second;
        in_use_.erase(it);
        if (!chunk) {
            return false;
        }
        chunk->set_in_use(false);
    }

    // Work could be queued on a chunk of a destroyed stream until it was
    // freed, so what a wait has to cover for it to go to another stream is
    // everything up to here.
    if (chunk->stream_ptr() == kRetiredStream) {
        chunk->set_writes_when_freed(writes);
    }

    // A chunk goes back to the arena it names, which is what makes reuse safe:
    // the next allocation from that arena is queued on the same stream as the
    // work that last used the chunk. RetireStream has the arena of a stream
    // that is gone. Malloc and Merge each state the invariant in an assert, but
    // ruby.h defines NDEBUG, so neither ever runs.
    // A neighbour which names another arena is left alone: merging would
    // carry a chunk of one arena into the other, and the arena of a destroyed
    // stream is what is kept apart. Two neighbours are of one buffer of one
    // stream, so they differ only while a destroy is under way.
    if (chunk->next() != nullptr && !chunk->next()->in_use()
            && chunk->next()->stream_ptr() == chunk->stream_ptr()) {
        if (RemoveFromFreeList(chunk->next())) {
            Merge(chunk, chunk->next());
        }
    }
    if (chunk->prev() != nullptr && !chunk->prev()->in_use()
            && chunk->prev()->stream_ptr() == chunk->stream_ptr()) {
        if (RemoveFromFreeList(chunk->prev())) {
            chunk = chunk->prev();
            Merge(chunk, chunk->next());
        }
    }
    AppendToFreeList(chunk);
    return true;
}

void SingleDeviceMemoryPool::CompactIndex(cudaStream_t stream_ptr) {
    // need lock ouside this function
    if (!HasArena(stream_ptr)) return;

    Arena new_arena;
    ArenaIndexMap new_arena_index_map;
    Arena& arena = GetArena(stream_ptr);
    ArenaIndexMap& arena_index_map = GetArenaIndexMap(stream_ptr);
    size_t arena_length = arena.size();
    for (size_t arena_index = 0; arena_index < arena_length; ++arena_index) {
        FreeList& free_list = arena[arena_index];
        if (free_list.empty()) {
            continue;
        }
        FreeList keep_list;
        for (auto chunk : free_list) {
            if (chunk->prev() != nullptr || chunk->next() != nullptr) {
                keep_list.emplace_back(chunk);
            }
        }
        if (keep_list.size() == 0) {
            continue;
        }
        new_arena_index_map.emplace_back(arena_index_map[arena_index]);
        new_arena.emplace_back(keep_list);
    }
    if (new_arena.empty()) {
        index_.erase(stream_ptr);
        free_.erase(stream_ptr);
    } else {
        arena_index_map.swap(new_arena_index_map);
        arena.swap(new_arena);
    }
}

void SingleDeviceMemoryPool::RetireStream(cudaStream_t stream_ptr, size_t writes) {
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    // Neither is a stream that can be destroyed, and moving the arena of the
    // null stream would put nearly the whole pool out of reach.
    if (stream_ptr == kRetiredStream || stream_ptr == 0) return;

    bytes_since_look_.erase(stream_ptr);
    if (HasArena(stream_ptr)) {
        // Out of the map before anything that can fail, which the move and the
        // erases are not: running out of memory in the appends below then
        // loses the chunks, where leaving them in the arena of the handle
        // would hand them to the next stream the driver gives that address to.
        Arena arena = std::move(free_[stream_ptr]);
        free_.erase(stream_ptr);
        index_.erase(stream_ptr);
        for (FreeList& free_list : arena) {
            for (std::shared_ptr<Chunk>& chunk : free_list) {
                chunk->set_stream_ptr(kRetiredStream);
                chunk->set_writes_when_freed(writes);
                AppendToFreeList(chunk);
            }
        }
    }

    // A chunk which is still in use is freed later, and Free puts it in the
    // arena the chunk names, so that is what has to change here. What a wait
    // has to cover for it is set when it is freed, since work can be queued
    // on it until then.
    for (auto& kv : in_use_) {
        if (kv.second != nullptr && kv.second->stream_ptr() == stream_ptr) {
            kv.second->set_stream_ptr(kRetiredStream);
        }
    }
}


void SingleDeviceMemoryPool::DeviceWaited(size_t writes) {
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    if (writes > waited_after_writes_) {
        waited_after_writes_ = writes;
    }
}

void SingleDeviceMemoryPool::FreeRetiredBlocks() {
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    CompactIndex(kRetiredStream);
}

std::shared_ptr<Chunk> SingleDeviceMemoryPool::TakeRetired(size_t size, cudaStream_t stream_ptr) {
    // need lock outside this function
    if (stream_ptr == kRetiredStream || !HasArena(kRetiredStream)) return nullptr;

    Arena& arena = GetArena(kRetiredStream);
    size_t arena_length = arena.size();
    for (size_t i = GetArenaIndex(size, kRetiredStream); i < arena_length; ++i) {
        for (std::shared_ptr<Chunk>& candidate : arena[i]) {
            // The size as well as the bin: an index and an arena that ever
            // disagreed would otherwise hand out a chunk too small, which
            // Split would then grow past the end of its buffer.
            if (candidate->size() < size
                    || candidate->writes_when_freed() > waited_after_writes_
                    || candidate->prev() != nullptr || candidate->next() != nullptr) {
                continue;
            }
            std::shared_ptr<Chunk> chunk = candidate;
            // A chunk that could not be taken out stays where it is: handing
            // it over while a free list still holds it would give the same
            // address to two arrays.
            if (!RemoveFromFreeList(chunk)) {
                continue;
            }
            chunk->set_stream_ptr(stream_ptr);
            return chunk;
        }
    }
    return nullptr;
}


// Handing a buffer back to CUDA is what waits for the work that was queued on
// it: cudaFree makes the device settle across every stream, which is why these
// do not ask what TakeRetired asks before a chunk may go to another stream.
//
// Free all **non-split** chunks in all arenas
void SingleDeviceMemoryPool::FreeAllBlocks() {
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    std::vector<cudaStream_t> keys(free_.size());
    transform(free_.begin(), free_.end(), keys.begin(), [](auto& pair) { return pair.first; });
    for (cudaStream_t stream_ptr : keys) {
        CompactIndex(stream_ptr);
    }
}

// Free all **non-split** chunks in specified arena
void SingleDeviceMemoryPool::FreeAllBlocks(cudaStream_t stream_ptr) {
    std::lock_guard<std::recursive_mutex> lock{mutex_};

    CompactIndex(stream_ptr);
}

size_t SingleDeviceMemoryPool::GetNumFreeBlocks() {
    size_t n = 0;

    std::lock_guard<std::recursive_mutex> lock{mutex_};

    for (auto kv : free_) {
        Arena& arena = kv.second;
        for (auto free_list : arena) {
            n += free_list.size();
        }
    }
    return n;
}

size_t SingleDeviceMemoryPool::GetUsedBytes() {
    size_t size = 0;

    std::lock_guard<std::recursive_mutex> lock{mutex_};

    for (auto& kv : in_use_) {
        std::shared_ptr<Chunk>& chunk = kv.second;
        if (chunk) size += chunk->size();
    }
    return size;
}

size_t SingleDeviceMemoryPool::GetFreeBytes() {
    size_t size = 0;

    std::lock_guard<std::recursive_mutex> lock{mutex_};

    for (auto& kv : free_) {
        Arena& arena = kv.second;
        for (auto& free_list : arena) {
            for (auto& chunk : free_list) {
                if (chunk) size += chunk->size();
            }
        }
    }
    return size;
}

// Makes a device the current one for as long as this lives. The null stream is
// the one of the current device, and a free can come from anywhere.
class OnDevice {
private:
    int from_;
    int to_;

public:
    explicit OnDevice(int device_id) : to_(device_id) {
        CheckStatus(cudaGetDevice(&from_));
        if (from_ != to_) {
            CheckStatus(cudaSetDevice(to_));
        }
    }

    ~OnDevice() {
        if (from_ != to_) {
            cudaSetDevice(from_);
        }
    }
};

DriverMemoryPool::DriverMemoryPool(int device_id) : device_id_(device_id) {
    cudaMemPoolProps props;
    uint64_t keep = std::numeric_limits<uint64_t>::max();
    int off = 0;

    std::memset(&props, 0, sizeof(props));
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device_id_;
    CheckStatus(cudaMemPoolCreate(&pool_, &props));
    // Without this every wait for the device hands all of it back.
    CheckStatus(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &keep));
    // With these a stream gets a chunk whose last write is still to come, and
    // waits for it. Any other stream it goes on to use the chunk with does not.
    CheckStatus(cudaMemPoolSetAttribute(pool_, cudaMemPoolReuseFollowEventDependencies, &off));
    CheckStatus(cudaMemPoolSetAttribute(pool_, cudaMemPoolReuseAllowInternalDependencies, &off));
}

DriverMemoryPool::~DriverMemoryPool() {
    // The driver may be gone already, and then so is the memory.
    cudaMemPoolDestroy(pool_);
}

intptr_t DriverMemoryPool::Malloc(size_t size, cudaStream_t stream_ptr, bool may_spill) {
    if (size == 0) {
        return 0;
    }
    if (size > kMaxAllocationSize) {
        throw OutOfMemoryError(size, GetTotalBytes());
    }
    size = (size + kRoundSize - 1) / kRoundSize * kRoundSize;

    bool spill_is_over, keeps_too_much;
    {
        std::lock_guard<std::mutex> lock{mutex_};
        spill_is_over = used_bytes_ + size < spilled_bytes_ / 4 * 3;
        auto it = spill_is_over ? kept_.end() : kept_.find({stream_ptr, size});
        if (it != kept_.end()) {
            intptr_t kept = it->second.ptr;
            in_use_[kept] = Block{size, stream_ptr, false};
            used_bytes_ += size;
            kept_.erase(it);
            kept_bytes_ -= size;
            return kept;
        }
        keeps_too_much = kept_bytes_ > std::max(used_bytes_, kKeptBytes);
    }

    std::lock_guard<std::mutex> lock{room_mutex_};
    if (spill_is_over) {
        // What was put in the memory of the host stays there otherwise.
        Trim(size);
    } else if (keeps_too_much) {
        GiveBackAfterWait();
    }

    void* ptr = TryMalloc(size, stream_ptr, false);
    if (ptr == nullptr) {
        Trim(size);
        ptr = TryMalloc(size, stream_ptr, may_spill);
        if (ptr == nullptr) {
            // The pool can have grown for what was then turned down.
            Trim(size);
            throw OutOfMemoryError(size, size + GetTotalBytes());
        }
    }
    return reinterpret_cast<intptr_t>(ptr);
}

void* DriverMemoryPool::TryMalloc(size_t size, cudaStream_t stream_ptr, bool may_spill) {
    size_t before = GetTotalBytes(), room = 0, limit;
    {
        std::lock_guard<std::mutex> lock{mutex_};
        limit = std::max(before, spill_limit_);
    }
    // Ahead of the allocation where the pool cannot but grow: one that spills
    // can push out what is on the device.
    bool grows = size > before - GetAttribute(cudaMemPoolAttrUsedMemCurrent) && before + size > limit;
    if (grows) {
        room = DeviceFreeBytes();
        if (size > room && !may_spill) {
            return nullptr;
        }
    }

    void* ptr = nullptr;
    cudaError_t status = cudaMallocFromPoolAsync(&ptr, size, pool_, stream_ptr);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return nullptr;
    }
    CheckStatus(status);

    // It grows by more than was asked for, and also where what is free in it
    // is in pieces.
    size_t total = GetTotalBytes();
    bool spills = total > limit && (grows ? total > before + room : DeviceFreeBytes() == 0);
    if (spills && !may_spill) {
        // On its own stream, for the allocation to come first.
        CheckStatus(cudaFreeAsync(ptr, stream_ptr));
        return nullptr;
    }

    std::lock_guard<std::mutex> lock{mutex_};
    in_use_[reinterpret_cast<intptr_t>(ptr)] = Block{size, stream_ptr, false};
    used_bytes_ += size;
    if (spills) {
        // A program that needs more than the GPU has is not to collect its
        // garbage for every array.
        spill_limit_ = total + std::max(total / 8, kKeptBytes);
        spilled_bytes_ = used_bytes_;
    }
    return ptr;
}

size_t DriverMemoryPool::DeviceFreeBytes() {
    size_t free_bytes, total_bytes;

    CheckStatus(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

bool DriverMemoryPool::Free(intptr_t ptr, size_t writes) {
    {
        std::lock_guard<std::mutex> lock{mutex_};
        auto it = in_use_.find(ptr);
        if (it == in_use_.end()) {
            return false;
        }
        const Block& block = it->second;
        if (writes != 0) {
            Kept kept{ptr, block.size, writes};
            if (block.stream_destroyed) {
                retired_.push_back(kept);
            } else {
                kept_.emplace(std::make_pair(block.stream_ptr, block.size), kept);
            }
            kept_bytes_ += block.size;
        }
        // Ahead of giving it back, after which another thread can be handed
        // the same address.
        used_bytes_ -= block.size;
        in_use_.erase(it);
    }
    if (writes == 0) {
        GiveBack({ptr});
    }
    return true;
}

std::vector<intptr_t> DriverMemoryPool::TakeKept(size_t writes) {
    std::lock_guard<std::mutex> lock{mutex_};
    std::vector<intptr_t> ptrs;

    ptrs.reserve(kept_.size() + retired_.size());
    for (auto it = kept_.begin(); it != kept_.end();) {
        if (it->second.writes <= writes) {
            ptrs.push_back(it->second.ptr);
            kept_bytes_ -= it->second.size;
            it = kept_.erase(it);
        } else {
            ++it;
        }
    }
    auto rest = std::partition(retired_.begin(), retired_.end(),
                               [writes](const Kept& kept) { return kept.writes > writes; });
    for (auto it = rest; it != retired_.end(); ++it) {
        ptrs.push_back(it->ptr);
        kept_bytes_ -= it->size;
    }
    retired_.erase(rest, retired_.end());
    return ptrs;
}

void DriverMemoryPool::GiveBack(const std::vector<intptr_t>& ptrs) {
    OnDevice on(device_id_);
    cudaError_t failed = cudaSuccess;

    // On the null stream, which is there whatever became of the one a chunk was
    // allocated on. CUDA crashes on the handle of a stream that was destroyed.
    for (intptr_t ptr : ptrs) {
        cudaError_t status = cudaFreeAsync(reinterpret_cast<void*>(ptr), 0);
        if (failed == cudaSuccess) {
            failed = status;
        }
    }
    CheckStatus(failed);
}

void DriverMemoryPool::GiveBackAfterWait() {
    OnDevice on(device_id_);
    // Taken ahead of the wait, which then answers for every write to them.
    std::vector<intptr_t> ptrs = TakeKept(std::numeric_limits<size_t>::max());

    CheckStatus(cudaDeviceSynchronize());
    GiveBackForGood(ptrs);
}

void DriverMemoryPool::GiveBackForGood(const std::vector<intptr_t>& ptrs) {
    if (ptrs.empty()) return;

    OnDevice on(device_id_);
    GiveBack(ptrs);
    CheckStatus(cudaStreamSynchronize(0));
}

void DriverMemoryPool::FreeAllBlocks() {
    std::lock_guard<std::mutex> lock{room_mutex_};

    Trim(0);
}

void DriverMemoryPool::Trim(size_t coming) {
    OnDevice on(device_id_);

    GiveBackAfterWait();
    CheckStatus(cudaMemPoolTrimTo(pool_, 0));

    std::lock_guard<std::mutex> lock{mutex_};
    // What was freed since the wait is kept, and can be what spilled.
    if (used_bytes_ + kept_bytes_ + coming < spilled_bytes_ / 4 * 3) {
        spilled_bytes_ = 0;
        spill_limit_ = 0;
    }
}

void DriverMemoryPool::RetireStream(cudaStream_t stream_ptr, size_t) {
    std::lock_guard<std::mutex> lock{mutex_};

    if (stream_ptr == 0) return;

    for (auto& entry : in_use_) {
        if (entry.second.stream_ptr == stream_ptr) {
            entry.second.stream_destroyed = true;
        }
    }
    auto it = kept_.lower_bound({stream_ptr, 0});
    while (it != kept_.end() && it->first.first == stream_ptr) {
        retired_.push_back(it->second);
        it = kept_.erase(it);
    }
}

void DriverMemoryPool::DeviceWaited(size_t writes) {
    GiveBackForGood(TakeKept(writes));
}

void DriverMemoryPool::FreeRetiredBlocks() {
    {
        std::lock_guard<std::mutex> lock{mutex_};
        if (retired_.empty()) return;
    }
    std::lock_guard<std::mutex> lock{room_mutex_};
    GiveBackAfterWait();
}

size_t DriverMemoryPool::GetUsedBytes() {
    std::lock_guard<std::mutex> lock{mutex_};

    return used_bytes_;
}

size_t DriverMemoryPool::GetAttribute(cudaMemPoolAttr attr) {
    uint64_t value = 0;

    CheckStatus(cudaMemPoolGetAttribute(pool_, attr, &value));
    return static_cast<size_t>(value);
}

size_t DriverMemoryPool::GetTotalBytes() {
    return GetAttribute(cudaMemPoolAttrReservedMemCurrent);
}

size_t DriverMemoryPool::GetFreeBytes() {
    size_t used = GetUsedBytes();
    size_t total = GetTotalBytes();

    return total > used ? total - used : 0;
}

std::unique_ptr<DevicePool> MemoryPool::MakePool(int device_id) {
    if (UsesDriverPool(device_id)) {
        return std::unique_ptr<DevicePool>(new DriverMemoryPool(device_id));
    }
    return std::unique_ptr<DevicePool>(new SingleDeviceMemoryPool());
}

} // namespace internal
} // namespace cumo
