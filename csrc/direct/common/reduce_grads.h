#pragma once

#include <cstdint>

#ifdef ASCEND_DEEPEP_LB_DEVICE
#define DEEPEP_LB_INLINE __aicore__ inline
#else
#define DEEPEP_LB_INLINE inline
#endif

namespace ascend_deepep::lb {

inline constexpr bool kPull = false;
inline constexpr uint32_t kMaxElements = (256U << 20) / sizeof(float);

DEEPEP_LB_INLINE uint64_t MinElements(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

// Offsets and lengths are in FP32 elements throughout, including SHMEM calls.
struct Plan {
    uint64_t hidden, capacity;
    uint32_t experts, slots, rank, world;

    template <class Ops>
    DEEPEP_LB_INLINE void Run(Ops& ops) const
    {
        if (!slots) return;
        ops.Sync();  // The previous collective may still be using the payload.
        const uint64_t total = hidden * experts;
        for (uint64_t start = 0; start < total; start += capacity) {
            const uint64_t end = MinElements(total, start + capacity);
            ops.Stage(start, end - start);
            ops.Sync();  // Every owner has seeded its symmetric destination.

            // A cyclic permutation gives each owner exactly one writer per
            // round. The last round is local, after all remote writes drain.
            for (uint32_t step = 1; step <= world; ++step) {
                if (ops.Leader()) {
                    const uint32_t owner = (rank + world - step) % world;
                    for (uint32_t slot = 0; slot < slots; ++slot) {
                        const int32_t id = ops.Expert(rank, slot);
                        if (id < 0 || uint32_t(id) / experts != owner) continue;
                        const uint64_t row = uint64_t(uint32_t(id) % experts) * hidden;
                        const uint64_t first = start > row ? start : row;
                        const uint64_t limit = MinElements(end, row + hidden);
                        for (uint64_t pos = first; pos < limit; pos += kMaxElements) {
                            const uint64_t src = slot * hidden + (pos - row);
                            const auto n = static_cast<uint32_t>(MinElements(kMaxElements, limit - pos));
                            ops.Reduce(owner, src, pos - start, n);
                        }
                    }
                }
                ops.Sync();
            }
            ops.Store(start, end - start);
            ops.Sync();  // Finish copy-out before reusing the window.
        }
    }
};

}  // namespace ascend_deepep::lb

#undef DEEPEP_LB_INLINE
