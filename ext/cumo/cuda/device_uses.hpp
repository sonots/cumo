#ifndef CUMO_CUDA_DEVICE_USES_H
#define CUMO_CUDA_DEVICE_USES_H

#include <bitset>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace cumo {
namespace internal {

using DeviceSet = std::bitset<256>;

// Which devices may still be working on the memory that has been handed out.
// A device runs its own work in order, but does not wait for another one, so
// what this answers has to be waited for by the caller. That wait does not
// clear the other memory the device used: a use is noted before its kernel is
// launched, and a wait from another Ractor can come between the two.
class DeviceUses {
private:
    struct Use {
        int owner;
        DeviceSet writers;
        DeviceSet readers;
    };

    std::unordered_map<intptr_t, Use> uses_;
    std::mutex mutex_;

public:
    // The memory can be what the owner still works on for an array that is
    // gone, so the owner counts as writing it.
    void Allocated(intptr_t ptr, int owner) {
        Use use{owner, DeviceSet{}, DeviceSet{}};
        use.writers.set(owner);
        std::lock_guard<std::mutex> lock{mutex_};
        uses_[ptr] = use;
    }

    // What to wait for before the device reads or writes the memory. Memory
    // that is not from here, as the elements of an RObject, has none.
    DeviceSet Pending(intptr_t ptr, int device, bool write) {
        std::lock_guard<std::mutex> lock{mutex_};
        auto it = uses_.find(ptr);
        if (it == uses_.end()) {
            return DeviceSet{};
        }
        DeviceSet pending = write ? it->second.writers | it->second.readers : it->second.writers;
        return pending.reset(device);
    }

    // Says that the device is about to read or write the memory, and that the
    // ones Pending answered have been waited for.
    void Used(intptr_t ptr, int device, bool write, const DeviceSet& waited) {
        std::lock_guard<std::mutex> lock{mutex_};
        auto it = uses_.find(ptr);
        if (it == uses_.end()) {
            return;
        }
        it->second.writers &= ~waited;
        if (write) {
            it->second.writers.set(device);
            it->second.readers.reset();
        } else {
            it->second.readers.set(device);
        }
    }

    // What to wait for before the memory goes back to the pool of its owner,
    // which only orders it after the work of that device.
    DeviceSet Freed(intptr_t ptr) {
        std::lock_guard<std::mutex> lock{mutex_};
        auto it = uses_.find(ptr);
        if (it == uses_.end()) {
            return DeviceSet{};
        }
        DeviceSet pending = (it->second.writers | it->second.readers).reset(it->second.owner);
        uses_.erase(it);
        return pending;
    }
};

} // namespace internal
} // namespace cumo

#endif /* ifndef CUMO_CUDA_DEVICE_USES_H */
