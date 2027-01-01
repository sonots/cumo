#include "device_uses.hpp"
#include "memory_pool_impl.hpp"

#include <atomic>
#include <cassert>
#include <cstring>
#include <memory>
#include <iostream>
#include <random>
#include <chrono>
#include <thread>
#include <vector>

// TODO(sonots): Use googletest?
// TODO(sonots): Provide clean way to build this test outside extconf.rb

namespace cumo {
namespace internal {

class TestChunk {
private:
    cudaStream_t stream_ptr_ = 0;

public:
    TestChunk() {}

    void Run() {
        TestSplit();
        TestMerge();
    }

    void TestSplit() {
        auto mem = std::make_shared<Memory>(kRoundSize * 4);
        auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);

        auto tail = Split(chunk, kRoundSize * 2);
        assert(chunk->ptr() == mem->ptr());
        assert(chunk->offset() == 0);
        assert(chunk->size() == kRoundSize * 2);
        assert(chunk->prev() == nullptr);
        assert(chunk->next()->ptr() == tail->ptr());
        assert(chunk->stream_ptr() == stream_ptr_);
        assert(tail->ptr() == mem->ptr() + kRoundSize * 2);
        assert(tail->offset() == kRoundSize * 2);
        assert(tail->size() == kRoundSize * 2);
        assert(tail->prev()->ptr() == chunk->ptr());
        assert(tail->next() == nullptr);
        assert(tail->stream_ptr() == stream_ptr_);

        auto tail_of_head = Split(chunk, kRoundSize);
        assert(chunk->ptr() == mem->ptr());
        assert(chunk->offset() == 0);
        assert(chunk->size() == kRoundSize);
        assert(chunk->prev() == nullptr);
        assert(chunk->next()->ptr() == tail_of_head->ptr());
        assert(chunk->stream_ptr() == stream_ptr_);
        assert(tail_of_head->ptr() == mem->ptr() + kRoundSize);
        assert(tail_of_head->offset() == kRoundSize);
        assert(tail_of_head->size() == kRoundSize);
        assert(tail_of_head->prev()->ptr() == chunk->ptr());
        assert(tail_of_head->next()->ptr() == tail->ptr());
        assert(tail_of_head->stream_ptr() == stream_ptr_);

        auto tail_of_tail = Split(tail, kRoundSize);
        assert(tail->ptr() == chunk->ptr() + kRoundSize * 2);
        assert(tail->offset() == kRoundSize * 2);
        assert(tail->size() == kRoundSize);
        assert(tail->prev()->ptr() == tail_of_head->ptr());
        assert(tail->next()->ptr() == tail_of_tail->ptr());
        assert(tail->stream_ptr() == stream_ptr_);
        assert(tail_of_tail->ptr() == mem->ptr() + kRoundSize * 3);
        assert(tail_of_tail->offset() == kRoundSize * 3);
        assert(tail_of_tail->size() == kRoundSize);
        assert(tail_of_tail->prev()->ptr() == tail->ptr());
        assert(tail_of_tail->next() == nullptr);
        assert(tail_of_tail->stream_ptr() == stream_ptr_);
    }

    void TestMerge() {
        auto mem = std::make_shared<Memory>(kRoundSize * 4);
        auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);

        auto chunk_ptr = chunk->ptr();
        auto chunk_offset = chunk->offset();
        auto chunk_size = chunk->size();

        auto tail = Split(chunk, kRoundSize * 2);
        auto head = chunk;
        auto head_ptr = head->ptr();
        auto head_offset = head->offset();
        auto head_size = head->size();
        auto tail_ptr = tail->ptr();
        auto tail_offset = tail->offset();
        auto tail_size = tail->size();

        auto tail_of_head = Split(head, kRoundSize);
        auto tail_of_tail = Split(tail, kRoundSize);

        Merge(head, tail_of_head);
        assert(head->ptr() == head_ptr);
        assert(head->offset() == head_offset);
        assert(head->size() == head_size);
        assert(head->prev() == nullptr);
        assert(head->next()->ptr() == tail_ptr);
        assert(head->stream_ptr() == stream_ptr_);

        Merge(tail, tail_of_tail);
        assert(tail->ptr() == tail_ptr);
        assert(tail->offset() == tail_offset);
        assert(tail->size() == tail_size);
        assert(tail->prev()->ptr() == head_ptr);
        assert(tail->next() == nullptr);
        assert(tail->stream_ptr() == stream_ptr_);

        Merge(head, tail);
        assert(head->ptr() == chunk_ptr);
        assert(head->offset() == chunk_offset);
        assert(head->size() == chunk_size);
        assert(head->prev() == nullptr);
        assert(head->next() == nullptr);
        assert(head->stream_ptr() == stream_ptr_);
    }
};

class TestSingleDeviceMemoryPool {
private:
    std::shared_ptr<SingleDeviceMemoryPool> pool_;
    cudaStream_t stream_ptr_ = 0;

public:
    TestSingleDeviceMemoryPool() {}

    void SetUp() {
        pool_ = std::make_shared<SingleDeviceMemoryPool>();
    }

    void TearDown() {
        pool_.reset();
    }

    void Run() {
        TearDown(); SetUp(); TestGetRoundedSize();
        TearDown(); SetUp(); TestMallocCompactsEmptiedBin();
        TearDown(); SetUp(); TestMallocCompactsLastBin();
        TearDown(); SetUp(); TestGetBinIndex();
        TearDown(); SetUp(); TestGetArenaIndexWithHugeSize();
        TearDown(); SetUp(); TestMallocOnAnotherStream();
        TearDown(); SetUp(); TestFreeReturnsChunkToItsOwnStream();
        TearDown(); SetUp(); TestAppendToFreeList();
        TearDown(); SetUp(); TestRemoveFromFreeList();
        TearDown(); SetUp(); TestMalloc();
        TearDown(); SetUp(); TestMallocWithZero();
        TearDown(); SetUp(); TestMallocWithHugeSize();
        TearDown(); SetUp(); TestFree();
        TearDown(); SetUp(); TestFreeDoubly();
        TearDown(); SetUp(); TestFreeReportsOwnership();
        TearDown(); SetUp(); TestMallocSplit();
        TearDown(); SetUp(); TestFreeMerge();
        TearDown(); SetUp(); TestFreeDifferentSize();
        TearDown(); SetUp(); TestFreeAllBlocks();
        TearDown(); SetUp(); TestFreeAllBlocksWithoutMalloc();
        TearDown(); SetUp(); TestFreeAllBlocksSplit();
        TearDown(); SetUp(); TestRetireStream();
        TearDown(); SetUp(); TestRetireStreamTakesOneChunk();
        TearDown(); SetUp(); TestRetireStreamSplit();
        TearDown(); SetUp(); TestGetUsedBytes();
        TearDown(); SetUp(); TestGetFreeBytes();
        TearDown(); SetUp(); TestGetTotalBytes();
        TearDown();
    }

    void TestGetRoundedSize() {
        assert(pool_->GetRoundedSize(kRoundSize - 1) == kRoundSize);
        assert(pool_->GetRoundedSize(kRoundSize) == kRoundSize);
        assert(pool_->GetRoundedSize(kRoundSize + 1) == kRoundSize * 2);
        // the largest roundable size must not wrap around to 0
        assert(pool_->GetRoundedSize(kMaxAllocationSize) == kMaxAllocationSize);
    }

    void TestGetBinIndex() {
        assert(pool_->GetBinIndex(kRoundSize - 1) == 0);
        assert(pool_->GetBinIndex(kRoundSize) == 0);
        assert(pool_->GetBinIndex(kRoundSize + 1) == 1);
        // the bin index of a huge size does not fit in an int
        assert(pool_->GetBinIndex(kMaxAllocationSize) == (kMaxAllocationSize - 1) / kRoundSize);
    }

    void TestGetArenaIndexWithHugeSize() {
        auto mem = std::make_shared<Memory>(kRoundSize * 4);
        auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
        pool_->AppendToFreeList(chunk);

        assert(pool_->GetArenaIndex(kRoundSize * 4, stream_ptr_) == 0);
        // A bin index which does not fit in an int must not fold back to a
        // smaller arena index, or the free list search would pick this chunk.
        assert(pool_->GetArenaIndex(size_t(1) << 41, stream_ptr_) == 1);
        assert(pool_->GetArenaIndex(kMaxAllocationSize, stream_ptr_) == 1);
    }

    // Malloc used to take the starting arena index from stream 0's index map
    // and then index the requested stream's arena with it. The two index maps
    // are unrelated, so the search could start below the requested size and
    // hand out a chunk too small for it.
    void TestMallocOnAnotherStream() {
        cudaStream_t other = reinterpret_cast<cudaStream_t>(1);

        auto small_mem = std::make_shared<Memory>(kRoundSize);
        auto small = std::make_shared<Chunk>(small_mem, 0, small_mem->size(), other);
        pool_->AppendToFreeList(small);

        auto big_mem = std::make_shared<Memory>(kRoundSize * 4);
        auto big = std::make_shared<Chunk>(big_mem, 0, big_mem->size(), other);
        pool_->AppendToFreeList(big);

        // stream 0 has no bins at all here, so its index is 0 for any size.
        assert(pool_->GetArenaIndex(kRoundSize * 4, stream_ptr_) == 0);
        assert(pool_->GetArenaIndex(kRoundSize * 4, other) == 1);

        auto p = pool_->Malloc(kRoundSize * 4, other);
        assert(p == big->ptr());
        assert(pool_->GetUsedBytes() == kRoundSize * 4);
        // The small chunk is untouched, and no chunk was split to a size its
        // buffer cannot back -- which used to underflow GetFreeBytes.
        assert(pool_->GetFreeBytes() == kRoundSize);
        assert(small->size() == kRoundSize);
    }

    // Free used to append the chunk to the arena of the stream it was passed,
    // and cumo_cuda_runtime_free passes none, so anything allocated on another
    // stream was returned to stream 0's arena -- where a later Malloc on
    // stream 0 would reuse memory it never ordered against.
    void TestFreeReturnsChunkToItsOwnStream() {
        cudaStream_t other = reinterpret_cast<cudaStream_t>(1);

        auto p = pool_->Malloc(kRoundSize, other);
        pool_->Free(p, 0);
        assert(pool_->GetNumFreeBlocks() == 1);
        assert(!pool_->HasArena(stream_ptr_));

        // The owning stream gets its own chunk back rather than cudaMalloc'ing
        // a second one, which is the same thing seen from the other side.
        auto q = pool_->Malloc(kRoundSize, other);
        assert(q == p);
        assert(pool_->GetTotalBytes() == kRoundSize);
    }

    void TestAppendToFreeList() {
        Arena& arena = pool_->GetArena(stream_ptr_);
        ArenaIndexMap& arena_index_map = pool_->GetArenaIndexMap(stream_ptr_);

        {
            auto mem = std::make_shared<Memory>(kRoundSize * 4);
            auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
            pool_->AppendToFreeList(chunk);
        }
        assert(arena.size() == 1);
        assert(arena[0].size() == 1);
        assert(arena_index_map.size() == 1);
        assert(arena_index_map[0] == 3);

        // insert to same arena index
        {
            auto mem = std::make_shared<Memory>(kRoundSize * 4);
            auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
            pool_->AppendToFreeList(chunk);
        }
        assert(arena.size() == 1);
        assert(arena[0].size() == 2);
        assert(arena_index_map.size() == 1);
        assert(arena_index_map[0] == 3);

        // insert to larger arena index
        {
            auto mem = std::make_shared<Memory>(kRoundSize * 5);
            auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
            pool_->AppendToFreeList(chunk);
        }
        assert(arena.size() == 2);
        assert(arena[0].size() == 2);
        assert(arena[1].size() == 1);
        assert(arena_index_map.size() == 2);
        assert(arena_index_map[0] == 3);
        assert(arena_index_map[1] == 4);

        // insert to smaller arena index
        {
            auto mem = std::make_shared<Memory>(kRoundSize * 3);
            auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
            pool_->AppendToFreeList(chunk);
        }
        assert(arena.size() == 3);
        assert(arena[0].size() == 1);
        assert(arena[1].size() == 2);
        assert(arena[2].size() == 1);
        assert(arena_index_map.size() == 3);
        assert(arena_index_map[0] == 2);
        assert(arena_index_map[1] == 3);
        assert(arena_index_map[2] == 4);
    }

    // Malloc drops a bin it just emptied, so a later search does not walk it.
    void TestMallocCompactsEmptiedBin() {
        Arena& arena = pool_->GetArena(stream_ptr_);
        ArenaIndexMap& arena_index_map = pool_->GetArenaIndexMap(stream_ptr_);

        // three bins, one chunk each, none of them adjacent in memory
        for (int k = 2; k <= 4; ++k) {
            auto mem = std::make_shared<Memory>(kRoundSize * k);
            auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
            pool_->AppendToFreeList(chunk);
        }
        assert(arena.size() == 3);
        assert(arena_index_map.size() == 3);

        // takes the whole chunk of the middle bin, which then has nothing left
        intptr_t ptr = pool_->Malloc(kRoundSize * 3, stream_ptr_);
        assert(ptr != 0);
        assert(arena.size() == 2);
        assert(arena_index_map.size() == 2);
        assert(arena_index_map[0] == 1);
        assert(arena_index_map[1] == 3);

        pool_->Free(ptr, 0);
        assert(arena.size() == 3);
    }

    // Emptying the last bin leaves no arena at all, and the pool has to carry
    // on: the split remainder of that very allocation goes back into a new one.
    void TestMallocCompactsLastBin() {
        auto mem = std::make_shared<Memory>(kRoundSize * 8);
        auto chunk = std::make_shared<Chunk>(mem, 0, mem->size(), stream_ptr_);
        pool_->AppendToFreeList(chunk);
        assert(pool_->GetArena(stream_ptr_).size() == 1);

        intptr_t ptr = pool_->Malloc(kRoundSize * 2, stream_ptr_);
        assert(ptr != 0);
        // the remaining 6 units are back in a free list
        assert(pool_->GetNumFreeBlocks() == 1);
        assert(pool_->GetFreeBytes() == kRoundSize * 6);

        pool_->Free(ptr, 0);
        assert(pool_->GetNumFreeBlocks() == 1);
        assert(pool_->GetFreeBytes() == kRoundSize * 8);
    }

    // RemoveFromFreeList drops a bin its erase leaves empty, the same as
    // Malloc. The merge path below Free empties one whenever it takes a
    // neighbour out, so a bin left behind here would be walked by every later
    // search.
    void TestRemoveFromFreeList() {
        Arena& arena = pool_->GetArena(stream_ptr_);
        ArenaIndexMap& arena_index_map = pool_->GetArenaIndexMap(stream_ptr_);

        auto mem1 = std::make_shared<Memory>(kRoundSize * 4);
        auto chunk1 = std::make_shared<Chunk>(mem1, 0, mem1->size(), stream_ptr_);
        pool_->AppendToFreeList(chunk1);

        auto mem2 = std::make_shared<Memory>(kRoundSize * 4);
        auto chunk2 = std::make_shared<Chunk>(mem2, 0, mem2->size(), stream_ptr_);
        pool_->AppendToFreeList(chunk2);

        auto mem3 = std::make_shared<Memory>(kRoundSize * 5);
        auto chunk3 = std::make_shared<Chunk>(mem3, 0, mem3->size(), stream_ptr_);
        pool_->AppendToFreeList(chunk3);

        auto mem4 = std::make_shared<Memory>(kRoundSize * 3);
        auto chunk4 = std::make_shared<Chunk>(mem4, 0, mem4->size(), stream_ptr_);
        pool_->AppendToFreeList(chunk4);

        // remove one from two
        pool_->RemoveFromFreeList(chunk1);
        assert(arena.size() == 3);
        assert(arena[0].size() == 1);
        assert(arena[1].size() == 1);
        assert(arena[2].size() == 1);
        assert(arena_index_map.size() == 3);
        assert(arena_index_map[0] == 2);
        assert(arena_index_map[1] == 3);
        assert(arena_index_map[2] == 4);

        // remove two from two, which empties that bin
        pool_->RemoveFromFreeList(chunk2);
        assert(arena.size() == 2);
        assert(arena[0].size() == 1);
        assert(arena[1].size() == 1);
        assert(arena_index_map.size() == 2);
        assert(arena_index_map[0] == 2);
        assert(arena_index_map[1] == 4);

        pool_->RemoveFromFreeList(chunk3);
        assert(arena.size() == 1);
        assert(arena[0].size() == 1);
        assert(arena_index_map.size() == 1);
        assert(arena_index_map[0] == 2);

        pool_->RemoveFromFreeList(chunk4);
        assert(arena.size() == 0);
        assert(arena_index_map.size() == 0);

        // A chunk that is not in the free list leaves the arena alone.
        pool_->AppendToFreeList(chunk1);
        assert(!pool_->RemoveFromFreeList(chunk2));
        assert(arena.size() == 1);
        assert(arena[0].size() == 1);
    }

    void TestMalloc() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        intptr_t p2 = pool_->Malloc(kRoundSize * 4);
        intptr_t p3 = pool_->Malloc(kRoundSize * 8);
        assert(p1 != p2);
        assert(p1 != p3);
        assert(p2 != p3);
    }

    void TestMallocWithZero() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);

        assert(pool_->Malloc(0) == 0); // actually, cuda returns 0
        // A zero-sized request must not take a cached chunk, or two live
        // allocations would share one address.
        assert(pool_->GetUsedBytes() == 0);
        assert(pool_->GetFreeBytes() == kRoundSize * 4);
        assert(pool_->Malloc(kRoundSize * 4) == p1);
    }

    void TestMallocWithHugeSize() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);

        // Sizes which cannot be rounded up without wrapping around in size_t
        // must be rejected instead of being rounded down to 0.
        assert(RaisesOutOfMemory(kMaxAllocationSize + 1));
        assert(RaisesOutOfMemory(std::numeric_limits<size_t>::max()));

        assert(pool_->GetUsedBytes() == 0);
        assert(pool_->GetFreeBytes() == kRoundSize * 4);
        assert(pool_->Malloc(kRoundSize * 4) == p1);
    }

    bool RaisesOutOfMemory(size_t size) {
        try {
            pool_->Malloc(size);
        } catch (const OutOfMemoryError&) {
            return true;
        }
        return false;
    }

    void TestFree() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);
        intptr_t p2 = pool_->Malloc(kRoundSize * 4);
        assert(p1 == p2);
    }

    void TestFreeDoubly() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);
        // pool_->Free(p1, 0); // will abort
    }

    // Free reports whether the pool owns the pointer, so that a caller which
    // allocated outside the pool can fall back to cudaFree without releasing
    // memory the pool still hands out.
    void TestFreeReportsOwnership() {
        intptr_t p = pool_->Malloc(kRoundSize * 4);
        assert(pool_->Free(p, 0));
        assert(!pool_->Free(p, 0));  // already returned to the free list

        assert(!pool_->Free(0, 0));
        assert(!pool_->Free(p + 1, 0));

        // a buffer allocated outside the pool, as happens while the pool is
        // disabled, stays the caller's to free
        void* raw = nullptr;
        CheckStatus(cudaMallocManaged(&raw, kRoundSize, cudaMemAttachGlobal));
        assert(!pool_->Free(reinterpret_cast<intptr_t>(raw), 0));
        CheckStatus(cudaFree(raw));

        // a chunk which is not at the head of its buffer is owned just as much,
        // and is exactly the one cudaFree cannot free
        intptr_t head = pool_->Malloc(kRoundSize * 2);
        intptr_t tail = pool_->Malloc(kRoundSize * 2);
        assert(head != tail);
        assert(pool_->Free(tail, 0));
        assert(pool_->Free(head, 0));
    }

    void TestMallocSplit() {
        intptr_t p = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p, 0);
        intptr_t head = pool_->Malloc(kRoundSize * 2);
        intptr_t tail = pool_->Malloc(kRoundSize * 2);
        assert(p == head);
        assert(p + kRoundSize * 2 == tail);
    }

    void TestFreeMerge() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);

        // merge head into tail
        {
            intptr_t head = pool_->Malloc(kRoundSize * 2);
            intptr_t tail = pool_->Malloc(kRoundSize * 2);
            assert(p1 == head);
            pool_->Free(tail, 0);
            pool_->Free(head, 0);
            intptr_t p2 = pool_->Malloc(kRoundSize * 4);
            assert(p1 == p2);
            pool_->Free(p2, 0);
        }

        // merge tail into head
        {
            intptr_t head = pool_->Malloc(kRoundSize * 2);
            intptr_t tail = pool_->Malloc(kRoundSize * 2);
            assert(p1 == head);
            pool_->Free(head, 0);
            pool_->Free(tail, 0);
            intptr_t p2 = pool_->Malloc(kRoundSize * 4);
            assert(p1 == p2);
            pool_->Free(p2, 0);
        }
    }

    void TestFreeDifferentSize() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);
        intptr_t p2 = pool_->Malloc(kRoundSize * 8);
        assert(p1 != p2);
    }

    void TestFreeAllBlocks() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p1, 0);
        pool_->FreeAllBlocks();
        intptr_t p2 = pool_->Malloc(kRoundSize * 4);
        // assert(p1 != p2); // cudaMalloc gets same address ...
        pool_->Free(p2, 0);
    }

    void TestFreeAllBlocksWithoutMalloc() {
        pool_->FreeAllBlocks();
    }

    void TestFreeAllBlocksSplit() {
        // do not free splitted blocks
        intptr_t p = pool_->Malloc(kRoundSize * 4);
        pool_->Free(p, 0);
        intptr_t head = pool_->Malloc(kRoundSize * 2);
        intptr_t tail = pool_->Malloc(kRoundSize * 2);
        pool_->Free(tail, 0);
        pool_->FreeAllBlocks();
        intptr_t p2 = pool_->Malloc(kRoundSize * 2);
        assert(tail == p2);
        pool_->Free(head, 0);
    }

    // The driver hands a stream address out again right after a destroy, so
    // the chunks of a destroyed stream are kept apart until a wait for the
    // whole device says nothing can be writing them.
    //
    // The last argument of Free and RetireStream is the count of writes queued
    // so far, and of DeviceWaited the count a wait that has come back began
    // at, which is what the chunks are compared against.
    void TestRetireStream() {
        cudaStream_t other = reinterpret_cast<cudaStream_t>(1);

        intptr_t p = pool_->Malloc(kRoundSize, other);
        intptr_t in_use = pool_->Malloc(kRoundSize * 2, other);
        pool_->Free(p, 1);
        assert(pool_->HasArena(other));

        pool_->RetireStream(other, 2);
        assert(!pool_->HasArena(other));
        // kept, and in the arena of no stream
        assert(pool_->GetNumFreeBlocks() == 1);
        assert(pool_->GetFreeBytes() == kRoundSize);

        // A wait that began before the chunk was let go says nothing about it,
        // so neither the stream that takes the address nor the null stream is
        // handed it.
        pool_->DeviceWaited(1);
        intptr_t q = pool_->Malloc(kRoundSize, other);
        assert(q != p);
        intptr_t null_q = pool_->Malloc(kRoundSize, 0);
        assert(null_q != p);

        // A wait that began after it did, so it goes to whichever stream asks.
        pool_->DeviceWaited(2);
        intptr_t r = pool_->Malloc(kRoundSize, 0);
        assert(r == p);

        // The one which was in use at the destroy counts from its own free,
        // since work could be queued on it until then.
        pool_->Free(in_use, 3);
        intptr_t s = pool_->Malloc(kRoundSize * 2, other);
        assert(s != in_use);
        pool_->DeviceWaited(3);
        intptr_t t = pool_->Malloc(kRoundSize * 2, other);
        assert(t == in_use);

        pool_->Free(q, 0);
        pool_->Free(null_q, 0);
        pool_->Free(r, 0);
        pool_->Free(s, 0);
        pool_->Free(t, 0);
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() == 0);
    }

    // Only the one chunk the request needs is taken, so a stream does not
    // empty the retired arena into its own.
    void TestRetireStreamTakesOneChunk() {
        cudaStream_t other = reinterpret_cast<cudaStream_t>(1);
        cudaStream_t third = reinterpret_cast<cudaStream_t>(2);

        intptr_t p = pool_->Malloc(kRoundSize, other);
        intptr_t q = pool_->Malloc(kRoundSize, other);
        pool_->Free(p, 1);
        pool_->Free(q, 1);
        pool_->RetireStream(other, 1);
        pool_->DeviceWaited(1);
        assert(pool_->GetNumFreeBlocks() == 2);

        intptr_t r = pool_->Malloc(kRoundSize, 0);
        assert(r == p || r == q);
        assert(pool_->GetNumFreeBlocks() == 1);

        // r is kept, so this asks with an empty arena of its own: the other
        // chunk is still in the retired arena rather than in stream 0's.
        intptr_t s = pool_->Malloc(kRoundSize, third);
        assert((s == p || s == q) && s != r);
        assert(pool_->GetNumFreeBlocks() == 0);

        pool_->Free(r, 0);
        pool_->Free(s, 0);
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() == 0);
    }

    // A chunk whose buffer is partly in use has neighbours, and two chunks
    // merge only inside one arena, so it waits in the retired arena until the
    // rest of the buffer is free again.
    void TestRetireStreamSplit() {
        cudaStream_t other = reinterpret_cast<cudaStream_t>(1);
        cudaStream_t third = reinterpret_cast<cudaStream_t>(2);

        intptr_t whole = pool_->Malloc(kRoundSize * 4, other);
        pool_->Free(whole, 1);
        intptr_t head = pool_->Malloc(kRoundSize * 2, other);
        intptr_t tail = pool_->Malloc(kRoundSize * 2, other);
        assert(head == whole);
        pool_->Free(head, 2);

        pool_->RetireStream(other, 3);
        pool_->DeviceWaited(3);
        // The head alone would be ready, but the rest of its buffer is in use.
        intptr_t q = pool_->Malloc(kRoundSize * 2, 0);
        assert(q != whole);
        assert(pool_->GetFreeBytes() == kRoundSize * 2);

        // The tail joins it in the retired arena and the two merge there.
        pool_->Free(tail, 7);
        assert(pool_->GetNumFreeBlocks() == 1);
        assert(pool_->GetFreeBytes() == kRoundSize * 4);

        // The merged chunk counts from the later of the two frees.
        intptr_t r = pool_->Malloc(kRoundSize * 4, third);
        assert(r != whole);
        pool_->DeviceWaited(7);
        // r is kept, so this asks the retired arena rather than r's bin.
        intptr_t s = pool_->Malloc(kRoundSize * 4, third);
        assert(s == whole);

        pool_->Free(q, 0);
        pool_->Free(r, 0);
        pool_->Free(s, 0);
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() == 0);
    }


    // void TestFreeAllBlocksStream() {
    //      intptr_t p1 = pool_->Malloc(kRoundSize * 4);
    //      pool_->Free(p1, 0);
    //      with self.stream:
    //          p2 = pool_->Malloc(kRoundSize * 4)
    //          ptr2 = p2.ptr
    //          del p2
    //      pool_->free_all_blocks(stream=stream_module.Stream.null)
    //      p3 = pool_->Malloc(kRoundSize * 4)
    //      self.assertNotEqual(ptr1, p3.ptr)
    //      self.assertNotEqual(ptr2, p3.ptr)
    //      with self.stream:
    //          p4 = pool_->Malloc(kRoundSize * 4)
    //          self.assertNotEqual(ptr1, p4.ptr)
    //          assert(ptr2, p4.ptr)

    // def test_free_all_blocks_all_streams(self):
    //     p1 = pool_.Malloc(kRoundSize * 4)
    //     ptr1 = p1.ptr
    //     del p1
    //     with self.stream:
    //         p2 = pool_.Malloc(kRoundSize * 4)
    //         ptr2 = p2.ptr
    //         del p2
    //     pool_.free_all_blocks()
    //     p3 = pool_.Malloc(kRoundSize * 4)
    //     self.assertNotEqual(ptr1, p3.ptr)
    //     self.assertNotEqual(ptr2, p3.ptr)
    //     with self.stream:
    //         p4 = pool_.Malloc(kRoundSize * 4)
    //         self.assertNotEqual(ptr1, p4.ptr)
    //         self.assertNotEqual(ptr2, p4.ptr)

    void TestGetUsedBytes() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 2);
        assert(kRoundSize * 2 == pool_->GetUsedBytes());
        intptr_t p2 = pool_->Malloc(kRoundSize * 4);
        assert(kRoundSize * 6 == pool_->GetUsedBytes());
        pool_->Free(p2, 0);
        assert(kRoundSize * 2 == pool_->GetUsedBytes());
        pool_->Free(p1, 0);
        assert(kRoundSize * 0 == pool_->GetUsedBytes());
        intptr_t p3 = pool_->Malloc(kRoundSize * 1);
        assert(kRoundSize * 1 == pool_->GetUsedBytes());
        pool_->Free(p3, 0);
    }

    // def test_used_bytes_stream(self):
    //     p1 = pool_.Malloc(kRoundSize * 4)
    //     del p1
    //     with self.stream:
    //         p2 = pool_.Malloc(kRoundSize * 2)
    //     assert(kRoundSize * 2, pool_.used_bytes())
    //     del p2

    void TestGetFreeBytes() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 2);
        assert(kRoundSize * 0 == pool_->GetFreeBytes());
        intptr_t p2 = pool_->Malloc(kRoundSize * 4);
        assert(kRoundSize * 0 == pool_->GetFreeBytes());
        pool_->Free(p2, 0);
        assert(kRoundSize * 4 == pool_->GetFreeBytes());
        pool_->Free(p1, 0);
        assert(kRoundSize * 6 == pool_->GetFreeBytes());
        intptr_t p3 = pool_->Malloc(kRoundSize * 1);
        assert(kRoundSize * 5 == pool_->GetFreeBytes());
        pool_->Free(p3, 0);
    }

    // def test_free_bytes_stream(self):
    //     p1 = pool_.Malloc(kRoundSize * 4)
    //     del p1
    //     with self.stream:
    //         p2 = pool_.Malloc(kRoundSize * 2)
    //     assert(kRoundSize * 4, pool_.free_bytes())
    //     del p2

    void TestGetTotalBytes() {
        intptr_t p1 = pool_->Malloc(kRoundSize * 2);
        assert(kRoundSize * 2 == pool_->GetTotalBytes());
        intptr_t p2 = pool_->Malloc(kRoundSize * 4);
        assert(kRoundSize * 6 == pool_->GetTotalBytes());
        pool_->Free(p1, 0);
        assert(kRoundSize * 6 == pool_->GetTotalBytes());
        pool_->Free(p2, 0);
        assert(kRoundSize * 6 == pool_->GetTotalBytes());
        intptr_t p3 = pool_->Malloc(kRoundSize * 1);
        assert(kRoundSize * 6 == pool_->GetTotalBytes());
        pool_->Free(p3, 0);
    }

    // def test_total_bytes_stream(self):
    //     p1 = pool_.Malloc(kRoundSize * 4)
    //     del p1
    //     with self.stream:
    //         p2 = pool_.Malloc(kRoundSize * 2)
    //     assert(kRoundSize * 6, pool_.total_bytes())
    //     del p2

};

// Believes the device to be as large and as free as it is told.
class ToldPool : public SingleDeviceMemoryPool {
public:
    size_t device_free = static_cast<size_t>(1) << 30;
    size_t device_total = static_cast<size_t>(1) << 30;
    int looks = 0;

protected:
    DeviceMemory GetDeviceMemory() override {
        ++looks;
        return {device_free, device_total};
    }
};

class TestRoomOnTheDevice {
private:
    static constexpr size_t kMiB = static_cast<size_t>(1) << 20;
    std::shared_ptr<ToldPool> pool_;

public:
    void Run() {
        for (auto test : {&TestRoomOnTheDevice::TestGrowingSizesStayOnTheDevice,
                          &TestRoomOnTheDevice::TestWhatOthersTakeCounts,
                          &TestRoomOnTheDevice::TestWhatOthersTakeCountsAheadOfTheWrites,
                          &TestRoomOnTheDevice::TestOthersThatComeLaterCount,
                          &TestRoomOnTheDevice::TestOthersThatLeaveDoNotCount,
                          &TestRoomOnTheDevice::TestCacheStaysWhileThereIsRoom,
                          &TestRoomOnTheDevice::TestStreamsLeaveEachOtherTheirCache,
                          &TestRoomOnTheDevice::TestStreamsThatGrowStayOnTheDevice,
                          &TestRoomOnTheDevice::TestWhatADestroyedStreamLeftGoesToo,
                          &TestRoomOnTheDevice::TestWhatIsInUseStays,
                          &TestRoomOnTheDevice::TestWhatIsInUseCounts,
                          &TestRoomOnTheDevice::TestHugeSizeDoesNotWrapAround,
                          &TestRoomOnTheDevice::TestCountsAnewAfterALook,
                          &TestRoomOnTheDevice::TestSmallAllocationsDoNotLook}) {
            pool_ = std::make_shared<ToldPool>();
            (this->*test)();
            pool_.reset();
        }
    }

    void Cache(size_t size, uintptr_t stream = 0) {
        pool_->Free(pool_->Malloc(size, reinterpret_cast<cudaStream_t>(stream)), 0);
    }

    // A freed chunk is always a little too small for the next size. Nothing
    // writes them, so the device says it is free all along.
    void TestGrowingSizesStayOnTheDevice() {
        for (size_t i = 0; i < 200; ++i) {
            Cache((64 + i) * kMiB);
            assert(pool_->GetTotalBytes() <= pool_->device_total);
        }
    }

    void TestWhatOthersTakeCounts() {
        Cache(300 * kMiB);
        pool_->device_free = 500 * kMiB;
        intptr_t p = pool_->Malloc(310 * kMiB);
        assert(pool_->GetFreeBytes() == 0);
        pool_->Free(p, 0);
    }

    void TestWhatOthersTakeCountsAheadOfTheWrites() {
        pool_->device_free = 600 * kMiB;
        for (size_t i = 0; i < 200; ++i) {
            Cache((64 + i) * kMiB);
            assert(pool_->GetTotalBytes() <= 600 * kMiB);
        }
    }

    // The first two are written by the time the others come, the third is not.
    void TestOthersThatComeLaterCount() {
        pool_->device_total = pool_->device_free = 2000 * kMiB;
        Cache(300 * kMiB);
        Cache(310 * kMiB);
        pool_->device_free = (2000 - 610 - 500) * kMiB;
        Cache(320 * kMiB);
        assert(pool_->GetNumFreeBlocks() == 3);
        Cache(330 * kMiB);
        assert(pool_->GetNumFreeBlocks() == 1);
    }

    void TestOthersThatLeaveDoNotCount() {
        pool_->device_free = 100 * kMiB;
        Cache(300 * kMiB);
        pool_->device_free = pool_->device_total;
        Cache(310 * kMiB);
        assert(pool_->looks == 2);
        assert(pool_->GetNumFreeBlocks() == 2);
    }

    void TestCacheStaysWhileThereIsRoom() {
        pool_->device_free = pool_->device_total = 4096 * kMiB;
        for (size_t i = 0; i < 8; ++i) {
            Cache((256 + i) * kMiB);
        }
        assert(pool_->looks == 8);
        assert(pool_->GetNumFreeBlocks() == 8);
    }

    void TestStreamsLeaveEachOtherTheirCache() {
        pool_->device_free = pool_->device_total = 500 * kMiB;
        for (int i = 0; i < 4; ++i) {
            Cache(300 * kMiB, 1);
            Cache(300 * kMiB, 2);
            assert(pool_->GetNumFreeBlocks() == 2);
        }
        assert(pool_->looks == 2);
    }

    void TestStreamsThatGrowStayOnTheDevice() {
        for (size_t i = 0; i < 200; ++i) {
            Cache((64 + i) * kMiB, 1);
            Cache((64 + i) * kMiB, 2);
            assert(pool_->GetTotalBytes() <= pool_->device_total + 256 * kMiB);
        }
    }

    void TestWhatADestroyedStreamLeftGoesToo() {
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(1);
        intptr_t p = pool_->Malloc(600 * kMiB, stream);
        pool_->RetireStream(stream, 1);
        pool_->Free(p, 0);
        Cache(610 * kMiB);
        assert(pool_->GetTotalBytes() == 610 * kMiB);
    }

    void TestWhatIsInUseStays() {
        Cache(600 * kMiB);
        intptr_t p = pool_->Malloc(100 * kMiB);
        Cache(550 * kMiB);
        intptr_t q = pool_->Malloc(700 * kMiB);
        assert(pool_->GetUsedBytes() == 800 * kMiB);
        assert(pool_->GetFreeBytes() == 500 * kMiB);
        assert(pool_->Free(p, 0));
        assert(pool_->Free(q, 0));
    }

    void TestWhatIsInUseCounts() {
        pool_->device_free = pool_->device_total = 2000 * kMiB;
        Cache(300 * kMiB);
        intptr_t p = pool_->Malloc(600 * kMiB);
        intptr_t q = pool_->Malloc(900 * kMiB);
        assert(pool_->GetFreeBytes() == 0);
        assert(pool_->Free(p, 0));
        assert(pool_->Free(q, 0));
    }

    void TestHugeSizeDoesNotWrapAround() {
        Cache(200 * kMiB);
        bool ran_out = false;
        try {
            pool_->Malloc(kMaxAllocationSize);
        } catch (const OutOfMemoryError&) {
            ran_out = true;
        }
        assert(ran_out);
        assert(pool_->looks == 1);
    }

    void TestCountsAnewAfterALook() {
        std::vector<intptr_t> ptrs;
        for (int looks : {0, 1, 1, 2}) {
            ptrs.push_back(pool_->Malloc(200 * kMiB));
            assert(pool_->looks == looks);
        }
        for (intptr_t p : ptrs) {
            pool_->Free(p, 0);
        }
    }

    // What is cached is of another stream, for the small ones to miss it.
    void TestSmallAllocationsDoNotLook() {
        Cache(300 * kMiB, 1);
        assert(pool_->looks == 1);
        std::vector<intptr_t> ptrs;
        for (size_t i = 0; i < 1000; ++i) {
            ptrs.push_back(pool_->Malloc(kRoundSize));
        }
        assert(pool_->looks == 1);
        for (intptr_t p : ptrs) {
            pool_->Free(p, 0);
        }
        Cache(300 * kMiB);
        assert(pool_->looks == 2);
    }
};

class TestMemoryPool {
private:
    std::shared_ptr<MemoryPool> pool_;
    cudaStream_t stream_ptr_ = 0;

public:
    TestMemoryPool() {}

    void SetUp() {
        pool_ = std::make_shared<MemoryPool>();
    }

    void TearDown() {
        pool_.reset();
    }

    void Run() {
        if (UsesDriverPool(0)) {
            std::cerr << "(MemoryPool is a DriverMemoryPool on this device)" << std::endl;
            return;
        }
        TearDown(); SetUp(); TestMalloc();
        TearDown(); SetUp(); TestFree();
        TearDown(); SetUp(); TestFreeAllBlocks();
        TearDown(); SetUp(); TestGetNumFreeBlocks();
        TearDown(); SetUp(); TestGetUsedBytes();
        TearDown(); SetUp(); TestGetFreeBytes();
        TearDown(); SetUp(); TestGetTotalBytes();
        TearDown();
    }

    void TestMalloc() {
        auto p = pool_->Malloc(1);
        assert(0 != p);
    }

    void TestFree() {
        auto p = pool_->Malloc(1);
        pool_->Free(p, 0);
    }

    void TestFreeAllBlocks() {
        auto p = pool_->Malloc(1);
        assert(pool_->GetNumFreeBlocks() == 0);
        pool_->Free(p, 0);
        assert(pool_->GetNumFreeBlocks() == 1);
        pool_->FreeAllBlocks();
        assert(pool_->GetNumFreeBlocks() == 0);
    }

    void TestGetNumFreeBlocks() {
        assert(0 == pool_->GetNumFreeBlocks());
    }

    void TestGetUsedBytes() {
        assert(0 == pool_->GetUsedBytes());
    }

    void TestGetFreeBytes() {
        assert(0 == pool_->GetFreeBytes());
    }

    void TestGetTotalBytes() {
        assert(0 == pool_->GetTotalBytes());
    }
};

// Few devices let an allocation spill. This one has room for as much as it is
// told, and lets the rest through.
class CrowdedPool : public DriverMemoryPool {
public:
    size_t room = static_cast<size_t>(1) << 30;

    CrowdedPool() : DriverMemoryPool(0) {}

    size_t GetMostBytes() { return GetAttribute(cudaMemPoolAttrReservedMemHigh); }

    void Shrink() {
        CheckStatus(cudaDeviceSynchronize());
        CheckStatus(cudaMemPoolTrimTo(pool_, 0));
    }

protected:
    size_t DeviceFreeBytes() override {
        size_t total = GetTotalBytes();
        return room > total ? room - total : 0;
    }
};

// A device can have this pool whichever kind of memory MemoryPool picks for it.
class TestDriverMemoryPool {
private:
    std::shared_ptr<DriverMemoryPool> pool_;
    std::shared_ptr<CrowdedPool> crowded_;

    static size_t DeviceFree() {
        size_t free_bytes, total_bytes;
        CheckStatus(cudaMemGetInfo(&free_bytes, &total_bytes));
        return free_bytes;
    }

    static cudaStream_t NewStream() {
        cudaStream_t stream;
        CheckStatus(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        return stream;
    }

    static void QueueWrites(intptr_t p, size_t size, int times, cudaStream_t stream) {
        for (int i = 0; i < times; ++i) {
            CheckStatus(cudaMemsetAsync(reinterpret_cast<void*>(p), i, size, stream));
        }
    }

public:
    void SetUp() { pool_ = std::make_shared<DriverMemoryPool>(0); }

    void SetUpCrowded() {
        crowded_ = std::make_shared<CrowdedPool>();
        pool_ = crowded_;
    }

    // What a test leaves kept would stay taken after the pool is gone.
    void TearDown() {
        pool_->FreeAllBlocks();
        crowded_.reset();
        pool_.reset();
    }

    void Run() {
        int supported;
        CheckStatus(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0));
        if (!supported) {
            std::cerr << "(no memory pool on this device)" << std::endl;
            return;
        }
        SetUp(); TestMallocIsOutOfReachOfTheHost(); TearDown();
        SetUp(); TestFreeReportsOwnership(); TearDown();
        SetUp(); TestOutOfMemory(); TearDown();
        SetUp(); TestOutOfMemoryIsTriedAgain(); TearDown();
        SetUp(); TestBytes(); TearDown();
        SetUp(); TestFreeAllBlocks(); TearDown();
        SetUp(); TestRetireStream(); TearDown();
        SetUp(); TestFreedChunkIsNotHandedOutAheadOfItsLastWrite(); TearDown();
        SetUp(); TestWhatIsKeptIsBounded(); TearDown();
        SetUp(); TestFreeRetiredBlocksWaits(); TearDown();
        SetUp(); TestKeptUntilTheDeviceWasWaitedFor(); TearDown();
        SetUp(); TestFreeOnAnotherThread(); TearDown();
        SetUp(); TestOtherAllocationTakesWhatIsFree(); TearDown();
        SetUpCrowded(); TestSpillIsTheLastResort(); TearDown();
        SetUpCrowded(); TestSpillIsOverOnceAllIsFree(); TearDown();
        SetUpCrowded(); TestWhatIsFreeGoesAheadOfASpill(); TearDown();
        SetUpCrowded(); TestNothingSpillsUnasked(); TearDown();
        SetUpCrowded(); TestSpillIsToldAheadOfTheAllocation(); TearDown();
        SetUpCrowded(); TestRoomComesAndGoes(); TearDown();
        SetUpCrowded(); TestLargeArraysOfNewSizes(); TearDown();
        SetUpCrowded(); TestSpillIsRememberedThroughRoom(); TearDown();
        SetUpCrowded(); TestPoolThatDoesNotGrowSpillsNothing(); TearDown();
        SetUpCrowded(); TestPoolGrowsByMoreThanAskedFor(); TearDown();
        SetUpCrowded(); TestThreadsShareTheRoom(); TearDown();
        SetUpCrowded(); TestSpillIsOverThoughAnotherThreadFrees(); TearDown();
        SetUpCrowded(); TestSpillIsNotOverWhileItIsKept(); TearDown();
        SetUpCrowded(); TestRoomIsLookedAtAgainAfterAnotherTookIt(); TearDown();
    }

    void TestMallocIsOutOfReachOfTheHost() {
        assert(pool_->Malloc(0) == 0);
        intptr_t p = pool_->Malloc(1);
        assert(p != 0 && p % kRoundSize == 0);

        cudaPointerAttributes attrs;
        CheckStatus(cudaPointerGetAttributes(&attrs, reinterpret_cast<void*>(p)));
        assert(attrs.type == cudaMemoryTypeDevice);
        assert(attrs.hostPointer == nullptr);
        pool_->Free(p, 0);
    }

    void TestFreeReportsOwnership() {
        void* raw;
        intptr_t p = pool_->Malloc(1);

        CheckStatus(cudaMalloc(&raw, 1));
        assert(!pool_->Free(reinterpret_cast<intptr_t>(raw), 0));
        CheckStatus(cudaFree(raw));
        assert(pool_->Free(p, 0));
        assert(!pool_->Free(p, 0));
    }

    void TestOutOfMemory() {
        for (size_t size : {std::numeric_limits<size_t>::max(), static_cast<size_t>(1) << 60}) {
            bool raised = false;
            try {
                pool_->Malloc(size);
            } catch (const OutOfMemoryError& e) {
                raised = true;
            }
            assert(raised);
            assert(cudaPeekAtLastError() == cudaSuccess);
        }
        assert(pool_->GetUsedBytes() == 0);
        assert(pool_->Free(pool_->Malloc(1), 0));
    }

    // What is kept for a wait is out of reach of CUDA.
    void TestOutOfMemoryIsTriedAgain() {
        size_t size = DeviceFree() / 10 * 4;
        cudaStream_t stream = NewStream();

        intptr_t in_use = pool_->Malloc(size);
        pool_->Free(pool_->Malloc(size, stream), 1);
        assert(pool_->Free(pool_->Malloc(size), 1));
        assert(cudaPeekAtLastError() == cudaSuccess);
        pool_->Free(in_use, 1);
        CheckStatus(cudaStreamDestroy(stream));
    }

    void TestBytes() {
        assert(pool_->GetTotalBytes() == 0);
        assert(pool_->GetNumFreeBlocks() == 0);

        intptr_t p = pool_->Malloc(1000);
        intptr_t q = pool_->Malloc(24);
        assert(pool_->GetUsedBytes() == 1024 + kRoundSize);
        assert(pool_->GetTotalBytes() >= 1024 + kRoundSize);
        assert(pool_->GetTotalBytes() == pool_->GetUsedBytes() + pool_->GetFreeBytes());
        pool_->Free(p, 0);
        assert(pool_->GetUsedBytes() == kRoundSize);
        pool_->Free(q, 0);
        assert(pool_->GetUsedBytes() == 0);
        assert(pool_->GetFreeBytes() == pool_->GetTotalBytes());
        assert(pool_->GetNumFreeBlocks() == 1);
    }

    // What was freed last has not been waited for.
    void TestFreeAllBlocks() {
        intptr_t kept = pool_->Malloc(1);
        intptr_t p = pool_->Malloc(static_cast<size_t>(1) << 28);

        CheckStatus(cudaMemsetAsync(reinterpret_cast<void*>(p), 1, static_cast<size_t>(1) << 28, 0));
        pool_->Free(p, 0);
        assert(pool_->GetTotalBytes() >= static_cast<size_t>(1) << 28);
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() < static_cast<size_t>(1) << 28);
        pool_->Free(kept, 0);
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() == 0);
    }

    // A stream made after a destroy can have the same handle. The one here is
    // not destroyed until the end, to have it for certain.
    void TestRetireStream() {
        cudaStream_t stream = NewStream();
        size_t size = static_cast<size_t>(1) << 26;
        intptr_t held = pool_->Malloc(size, stream);
        intptr_t freed = pool_->Malloc(size, stream);

        assert(pool_->Free(freed, 1));
        pool_->RetireStream(stream, 1);
        assert(pool_->Free(held, 2));
        assert(pool_->GetUsedBytes() == 0);
        intptr_t next = pool_->Malloc(size, stream);
        assert(next != held && next != freed);

        size_t total = pool_->GetTotalBytes();
        pool_->FreeRetiredBlocks();
        intptr_t p = pool_->Malloc(size);
        intptr_t q = pool_->Malloc(size);
        assert(pool_->GetTotalBytes() == total);
        for (intptr_t each : {next, p, q}) pool_->Free(each, 3);
        CheckStatus(cudaStreamDestroy(stream));
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() == 0);
    }

    // Whatever the stream that is given a chunk does with it next, a write from
    // before the free must not come after.
    void TestFreedChunkIsNotHandedOutAheadOfItsLastWrite() {
        size_t size = DeviceFree() / 10 * 7;
        cudaStream_t stream = NewStream();
        intptr_t p = pool_->Malloc(size);

        QueueWrites(p, size, 8, 0);
        pool_->Free(p, 0);
        p = pool_->Malloc(size, stream);
        assert(cudaStreamQuery(0) == cudaSuccess);
        pool_->Free(p, 0);
        CheckStatus(cudaStreamDestroy(stream));
    }

    void TestWhatIsKeptIsBounded() {
        size_t step = static_cast<size_t>(1) << 25;

        for (int i = 1; i <= 64; ++i) {
            pool_->Free(pool_->Malloc(step + i * kRoundSize), 1);
        }
        assert(pool_->GetTotalBytes() <= 16 * step);

        cudaStream_t writer = NewStream();
        pool_->FreeAllBlocks();
        intptr_t p = pool_->Malloc(4 * step);
        CheckStatus(cudaStreamSynchronize(0));
        QueueWrites(p, 4 * step, 32, writer);
        pool_->Free(pool_->Malloc(1), 2);
        intptr_t q = pool_->Malloc(step);
        assert(cudaStreamQuery(writer) == cudaErrorNotReady);
        pool_->Free(p, 3);
        pool_->Free(q, 3);
        CheckStatus(cudaStreamDestroy(writer));
    }

    void TestFreeRetiredBlocksWaits() {
        cudaStream_t own = NewStream(), writer = NewStream();
        size_t size = static_cast<size_t>(1) << 27;
        intptr_t p = pool_->Malloc(size, own);

        CheckStatus(cudaStreamSynchronize(own));
        QueueWrites(p, size, 32, writer);
        pool_->Free(p, 1);
        pool_->RetireStream(own, 1);
        assert(cudaStreamQuery(writer) == cudaErrorNotReady);
        pool_->FreeRetiredBlocks();
        assert(cudaStreamQuery(writer) == cudaSuccess);
        for (cudaStream_t stream : {own, writer}) {
            CheckStatus(cudaStreamDestroy(stream));
        }
    }

    // Neither the stream of the chunk nor CUDA knows of a write that a third
    // one has queued.
    void TestKeptUntilTheDeviceWasWaitedFor() {
        cudaStream_t own = NewStream(), writer = NewStream(), taker = NewStream();
        size_t size = static_cast<size_t>(1) << 27;

        intptr_t p = pool_->Malloc(size, own);
        CheckStatus(cudaStreamSynchronize(own));
        QueueWrites(p, size, 32, writer);
        pool_->Free(p, 7);
        pool_->DeviceWaited(6);
        intptr_t other = pool_->Malloc(size, taker);
        assert(other != p);
        assert(cudaStreamQuery(writer) == cudaErrorNotReady);
        intptr_t same = pool_->Malloc(size - 1, own);
        assert(same == p);
        pool_->Free(same, 8);
        CheckStatus(cudaDeviceSynchronize());
        pool_->DeviceWaited(8);
        intptr_t waited = pool_->Malloc(size, taker);
        assert(waited == p);
        pool_->Free(waited, 9);
        pool_->Free(other, 9);
        pool_->FreeAllBlocks();
        assert(pool_->GetTotalBytes() == 0);
        for (cudaStream_t stream : {own, writer, taker}) {
            CheckStatus(cudaStreamDestroy(stream));
        }
    }

    void TestFreeOnAnotherThread() {
        std::vector<std::thread> threads;
        std::atomic<int> refused{0};

        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([this, &refused] {
                std::vector<intptr_t> ptrs;
                for (int round = 0; round < 200; ++round) {
                    for (int k = 0; k < 8; ++k) ptrs.emplace_back(pool_->Malloc(kRoundSize));
                    for (intptr_t p : ptrs) {
                        if (!pool_->Free(p, 0)) ++refused;
                    }
                    ptrs.clear();
                }
            });
        }
        for (auto& thread : threads) thread.join();
        assert(refused == 0);
        assert(pool_->GetUsedBytes() == 0);
    }

    // Why this pool is used at all: memory of the other one would stay taken.
    void TestOtherAllocationTakesWhatIsFree() {
        size_t size = DeviceFree() / 10 * 7;
        void* other = nullptr;

        for (size_t writes : {0, 1}) {
            pool_->Free(pool_->Malloc(size), writes);
            CheckStatus(cudaDeviceSynchronize());
            pool_->DeviceWaited(writes);
            assert(pool_->GetFreeBytes() >= size);
            CheckStatus(cudaMalloc(&other, size));
            CheckStatus(cudaFree(other));
        }
    }

    bool RunsOut(size_t size) {
        size_t used = pool_->GetUsedBytes();
        try {
            pool_->Malloc(size);
        } catch (const OutOfMemoryError& e) {
            assert(pool_->GetUsedBytes() == used);
            return true;
        }
        return false;
    }

    void TestSpillIsTheLastResort() {
        size_t room = crowded_->room, quarter = room / 4;
        std::vector<intptr_t> ptrs;

        for (int i = 0; i < 4; ++i) ptrs.push_back(pool_->Malloc(quarter));
        assert(RunsOut(quarter));
        assert(pool_->GetTotalBytes() == room);
        ptrs.push_back(pool_->Malloc(quarter, 0, true));
        assert(pool_->GetTotalBytes() == room + quarter);

        // Once let through, the next one is let through for a while.
        pool_->FreeAllBlocks();
        ptrs.push_back(pool_->Malloc(quarter));
        assert(RunsOut(quarter));

        // And is over with what it was for, what is kept for a wait included.
        for (intptr_t ptr : ptrs) pool_->Free(ptr, 1);
        ptrs.assign(1, pool_->Malloc(quarter));
        assert(pool_->GetTotalBytes() == quarter);
        for (int i = 0; i < 3; ++i) ptrs.push_back(pool_->Malloc(quarter));
        assert(RunsOut(quarter));
        for (intptr_t ptr : ptrs) pool_->Free(ptr, 0);
    }

    void TestSpillIsOverOnceAllIsFree() {
        size_t room = crowded_->room, quarter = room / 4;
        intptr_t p = pool_->Malloc(room + quarter, 0, true);

        pool_->Free(p, 0);
        pool_->FreeAllBlocks();
        p = pool_->Malloc(room);
        assert(RunsOut(quarter));
        pool_->Free(p, 0);
    }

    void TestWhatIsFreeGoesAheadOfASpill() {
        size_t room = crowded_->room, half = room / 2;

        // Kept for a wait, and so out of reach of CUDA.
        intptr_t p = pool_->Malloc(half);
        intptr_t q = pool_->Malloc(half);
        pool_->Free(q, 1);
        q = pool_->Malloc(half - kRoundSize);
        assert(pool_->GetTotalBytes() <= room);
        pool_->Free(p, 1);
        pool_->Free(q, 1);
    }

    // The pool grows as well where what is free in it is in pieces.
    void TestNothingSpillsUnasked() {
        std::mt19937 random(1);
        std::vector<intptr_t> live;

        int ran_out = 0;

        for (int i = 0; i < 1000; ++i) {
            size_t size = (random() % (1 << 16) + 1) << 10;
            while (pool_->GetUsedBytes() + size > crowded_->room / 4 * 3) {
                std::swap(live[random() % live.size()], live.back());
                pool_->Free(live.back(), 0);
                live.pop_back();
            }
            try {
                live.push_back(pool_->Malloc(size));
            } catch (const OutOfMemoryError& e) {
                ++ran_out;
            }
            assert(pool_->GetTotalBytes() <= crowded_->room);
        }
        assert(ran_out < 100);
        for (intptr_t ptr : live) pool_->Free(ptr, 0);
    }

    void TestSpillIsToldAheadOfTheAllocation() {
        size_t room = crowded_->room;
        intptr_t p = pool_->Malloc(room / 2);

        assert(RunsOut(room));
        assert(crowded_->GetMostBytes() <= room);
        pool_->Free(p, 0);
    }

    // Other programs take memory of the device too.
    void TestRoomComesAndGoes() {
        size_t room = crowded_->room;
        intptr_t p = pool_->Malloc(room / 2);

        crowded_->room = room / 2;
        assert(RunsOut(room / 4));
        crowded_->room = room * 2;
        intptr_t q = pool_->Malloc(room);
        pool_->Free(p, 0);
        pool_->Free(q, 0);
    }

    // The garbage is collected for the first of them, and not for each.
    void TestLargeArraysOfNewSizes() {
        size_t room = crowded_->room, step = static_cast<size_t>(1) << 21;
        intptr_t used = pool_->Malloc(room / 8);

        pool_->Free(pool_->Malloc(room, 0, true), 0);
        for (int i = 1; i < 8; ++i) {
            pool_->Free(pool_->Malloc(room + i * step), 0);
        }
        pool_->Free(used, 0);
    }

    void TestSpillIsRememberedThroughRoom() {
        size_t room = crowded_->room;
        intptr_t p = pool_->Malloc(room / 4 * 5, 0, true);

        crowded_->room = room * 4;
        intptr_t q = pool_->Malloc(room);
        crowded_->room = room;
        pool_->Free(p, 0);
        pool_->Free(q, 0);
        p = pool_->Malloc(kRoundSize);
        assert(pool_->GetTotalBytes() < room / 4);
        pool_->Free(p, 0);
    }

    void TestPoolThatDoesNotGrowSpillsNothing() {
        intptr_t p = pool_->Malloc(kRoundSize);

        pool_->FreeAllBlocks();
        crowded_->room = 0;
        intptr_t q = pool_->Malloc(kRoundSize);
        pool_->Free(p, 0);
        pool_->Free(q, 0);
    }

    void TestPoolGrowsByMoreThanAskedFor() {
        crowded_->room = kRoundSize;
        assert(RunsOut(kRoundSize));
    }

    void TestThreadsShareTheRoom() {
        std::vector<std::thread> threads;
        std::atomic<int> got{0};

        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([this, &got] {
                for (int round = 0; round < 100; ++round) {
                    try {
                        intptr_t p = pool_->Malloc(crowded_->room / 4);
                        ++got;
                        std::this_thread::yield();
                        pool_->Free(p, 0);
                    } catch (const OutOfMemoryError& e) {
                    }
                    if (round % 10 == 0) pool_->FreeAllBlocks();
                }
            });
        }
        for (auto& thread : threads) thread.join();
        assert(got > 0);
        assert(crowded_->GetMostBytes() <= crowded_->room);
    }

    // Frees them while another thread waits for the device to give back all.
    void FreeAllBlocksAhead(const std::vector<intptr_t>& ptrs, intptr_t busy, size_t size) {
        QueueWrites(busy, size, 400, 0);
        std::thread thread([this] { pool_->FreeAllBlocks(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (intptr_t p : ptrs) pool_->Free(p, 1);
        thread.join();
    }

    std::vector<intptr_t> SpillInQuarters() {
        std::vector<intptr_t> ptrs;

        for (int i = 0; i < 5; ++i) {
            ptrs.push_back(pool_->Malloc(crowded_->room / 4, 0, i == 4));
        }
        return ptrs;
    }

    void TestSpillIsOverThoughAnotherThreadFrees() {
        size_t room = crowded_->room;
        std::vector<intptr_t> quarters = SpillInQuarters();
        intptr_t small = pool_->Malloc(kRoundSize);

        for (int i = 1; i < 5; ++i) pool_->Free(quarters[i], 0);
        FreeAllBlocksAhead({small}, quarters[0], room / 4);
        assert(RunsOut(room));
        pool_->Free(quarters[0], 0);
    }

    void TestSpillIsNotOverWhileItIsKept() {
        size_t quarter = crowded_->room / 4;
        std::vector<intptr_t> quarters = SpillInQuarters();

        FreeAllBlocksAhead(quarters, quarters[0], quarter);
        intptr_t p = pool_->Malloc(quarter);
        assert(pool_->GetTotalBytes() == quarter);
        pool_->Free(p, 0);
    }

    // CUDA hands what is free in the pool to others without a word.
    void TestRoomIsLookedAtAgainAfterAnotherTookIt() {
        size_t room = crowded_->room;

        pool_->Free(pool_->Malloc(room / 4 * 3), 0);
        crowded_->Shrink();
        assert(pool_->GetTotalBytes() == 0);
        crowded_->room = room / 4;
        assert(RunsOut(room / 2));
    }
};

// The pool is reachable from several threads at once: cumo.c declares the
// extension Ractor-safe, and a Ractor does not hold the GVL that serializes
// ordinary Ruby threads.
class TestConcurrency {
private:
    static const int kThreads = 8;
    static const int kRounds = 400;
    static const int kPerThread = 8;

public:
    void Run() {
        TestConcurrentSplitAndMerge();
        TestConcurrentPools();
    }

    // Chunks are only neighbours when they were Split from a common
    // allocation, so prime the pool with one large free chunk: every Malloc
    // below splits off it, and each thread then frees chunks sitting next to
    // chunks other threads still hold. That is the state Free walks over.
    void TestConcurrentSplitAndMerge() {
        SingleDeviceMemoryPool pool;
        const size_t total = size_t{kRoundSize} * kThreads * kPerThread * 2;
        intptr_t big = pool.Malloc(total);
        pool.Free(big, 0);
        assert(pool.GetNumFreeBlocks() == 1);

        std::atomic<int> corrupted{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&pool, &corrupted, t] {
                std::vector<intptr_t> ptrs(kPerThread);
                for (int round = 0; round < kRounds; ++round) {
                    for (int k = 0; k < kPerThread; ++k) {
                        ptrs[k] = pool.Malloc(kRoundSize);
                        // Stamp the chunk with a value no other thread uses.
                        // Merging across a chunk which is still in use hands
                        // the same bytes out twice, and the second holder's
                        // stamp overwrites the first one's.
                        std::memset(reinterpret_cast<void*>(ptrs[k]),
                                    Stamp(t, k), kRoundSize);
                    }
                    for (int k = 0; k < kPerThread; ++k) {
                        auto* p = reinterpret_cast<unsigned char*>(ptrs[k]);
                        for (size_t i = 0; i < kRoundSize; ++i) {
                            if (p[i] != Stamp(t, k)) {
                                ++corrupted;
                                break;
                            }
                        }
                        pool.Free(ptrs[k], 0);
                    }
                }
            });
        }
        for (auto& thread : threads) thread.join();

        assert(corrupted == 0);
        assert(pool.GetUsedBytes() == 0);
        // Free merges a chunk with any free neighbour, so once every chunk is
        // freed they all collapse back into the single block they came from.
        // A lost merge leaves the pool fragmented forever.
        assert(pool.GetNumFreeBlocks() == 1);
        assert(pool.GetFreeBytes() == total);
    }

    // MemoryPool::pools_ is inserted into on first use of a device.
    void TestConcurrentPools() {
        MemoryPool pool;
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&pool] {
                for (int round = 0; round < kRounds; ++round) {
                    intptr_t p = pool.Malloc(kRoundSize);
                    assert(p != 0);
                    pool.Free(p, 0);
                }
            });
        }
        for (auto& thread : threads) thread.join();

        assert(pool.GetUsedBytes() == 0);
    }

private:
    static unsigned char Stamp(int t, int k) {
        return static_cast<unsigned char>(t * kPerThread + k + 1);
    }
};

// Resets the CUDA device, so it has to run after every other test.
class TestDeviceUses {
private:
    static const intptr_t kPtr = 0x1000;

    static DeviceSet Of(std::initializer_list<int> devices) {
        DeviceSet set;
        for (int device : devices) { set.set(device); }
        return set;
    }

    static DeviceSet Use(DeviceUses& uses, int device, bool write) {
        DeviceSet pending = uses.Pending(kPtr, device, write);
        uses.Used(kPtr, device, write, pending);
        return pending;
    }

public:
    void Run() {
        TestOneDeviceWaitsForNone();
        TestNewMemoryIsStillOfItsOwner();
        TestReadersDoNotWaitForEachOther();
        TestAWriteWaitsForEveryReader();
        TestFreeWaitsForAllButTheOwner();
        TestMemoryFromElsewhere();
    }

    void TestOneDeviceWaitsForNone() {
        DeviceUses uses;
        uses.Allocated(kPtr, 1);
        assert(Use(uses, 1, true).none());
        assert(Use(uses, 1, false).none());
        assert(Use(uses, 1, true).none());
        assert(uses.Freed(kPtr).none());
    }

    void TestNewMemoryIsStillOfItsOwner() {
        DeviceUses uses;
        uses.Allocated(kPtr, 0);
        assert(Use(uses, 1, true) == Of({0}));
        assert(Use(uses, 1, true).none());
    }

    void TestReadersDoNotWaitForEachOther() {
        DeviceUses uses;
        uses.Allocated(kPtr, 0);
        assert(Use(uses, 1, false) == Of({0}));
        assert(Use(uses, 0, false).none());
        assert(Use(uses, 2, false).none());
        assert(Use(uses, 1, false).none());
    }

    void TestAWriteWaitsForEveryReader() {
        DeviceUses uses;
        uses.Allocated(kPtr, 0);
        Use(uses, 0, false);
        Use(uses, 1, false);
        Use(uses, 2, false);
        assert(Use(uses, 1, true) == Of({0, 2}));
        assert(Use(uses, 0, false) == Of({1}));
        assert(Use(uses, 2, true) == Of({0}));
    }

    void TestFreeWaitsForAllButTheOwner() {
        DeviceUses uses;
        uses.Allocated(kPtr, 0);
        Use(uses, 0, false);
        Use(uses, 1, false);
        Use(uses, 2, false);
        assert(uses.Freed(kPtr) == Of({1, 2}));
        assert(uses.Freed(kPtr).none());
        uses.Allocated(kPtr, 1);
        assert(Use(uses, 1, true).none());
        assert(Use(uses, 0, true) == Of({1}));
        assert(uses.Freed(kPtr) == Of({0}));
    }

    void TestMemoryFromElsewhere() {
        DeviceUses uses;
        assert(Use(uses, 1, true).none());
        assert(Use(uses, 0, true).none());
        assert(uses.Freed(kPtr).none());
    }
};

class TestMemoryAllocation {
public:
    void Run() {
        TestFailureLeavesNoLastError();
    }

    // The pool goes on after a failure, and a kernel launch would take what is
    // left in the last error for its own.
    void TestFailureLeavesNoLastError() {
        cudaError_t status = cudaSuccess;
        try {
            Memory mem(static_cast<size_t>(1) << 60);
        } catch (const CUDARuntimeError& e) {
            status = e.status();
        }
        assert(status == cudaErrorMemoryAllocation);
        assert(cudaPeekAtLastError() == cudaSuccess);
    }
};

class TestMemoryDestructor {
public:
    void Run() {
        TestFailingFreeDoesNotAbort();
    }

    // A destructor is implicitly noexcept, so a throwing CheckStatus here used
    // to call std::terminate and abort the whole process.
    void TestFailingFreeDoesNotAbort() {
        auto mem = std::make_shared<Memory>(kRoundSize);
        // Destroying the primary context invalidates the pointer, so the
        // cudaFree in ~Memory fails with cudaErrorInvalidValue.
        CheckStatus(cudaDeviceReset());

        std::cerr << "(the cumo warning below is expected)" << std::endl;
        mem.reset();
        // Reaching this line is the assertion: the destructor reported the
        // failure instead of terminating the process.
        cudaGetLastError();  // clear the error left by the failed cudaFree
    }
};

}  // namespace internal
}  // namespace cumo

int main() {
    cumo::internal::TestDeviceUses{}.Run();
    cumo::internal::TestChunk{}.Run();
    cumo::internal::TestSingleDeviceMemoryPool{}.Run();
    cumo::internal::TestRoomOnTheDevice{}.Run();
    cumo::internal::TestMemoryPool{}.Run();
    cumo::internal::TestDriverMemoryPool{}.Run();
    cumo::internal::TestConcurrency{}.Run();
    cumo::internal::TestMemoryAllocation{}.Run();
    cumo::internal::TestMemoryDestructor{}.Run();
    return 0;
}
