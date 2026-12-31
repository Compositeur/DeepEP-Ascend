#pragma once

#include <cstdint>

#ifdef ASCEND_DEEPEP_LB_DEVICE
#define DEEPEP_LB_INLINE __aicore__ inline
#else
#define DEEPEP_LB_INLINE inline
#endif

namespace ascend_deepep::lb {

inline constexpr uint32_t kMaxElements = (256U << 20) / sizeof(float);

DEEPEP_LB_INLINE uint64_t MinElements(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

// Offsets and lengths are in FP32 elements throughout, including SHMEM calls.
struct Plan {
    uint64_t hidden, capacity;  // Zero capacity means the full input is already symmetric.
    uint32_t experts, slots, rank, world;

    template <class Ops>
    DEEPEP_LB_INLINE void ReduceRange(Ops& ops, uint64_t start, uint64_t end) const
    {
        // One AIV owns the shared SQ. Pull remote slots first, then self.
        if (!ops.Leader()) return;
        for (uint64_t slot = start / hidden; slot * hidden < end; ++slot) {
            const uint64_t row = slot * hidden;
            const uint64_t first = start > row ? start : row;
            const uint64_t limit = MinElements(end, row + hidden);
            for (uint32_t step = 1; step <= world; ++step) {
                const uint32_t borrower = (rank + step) % world;
                const int32_t id = ops.Expert(borrower, static_cast<uint32_t>(slot));
                if (id < 0 || uint32_t(id) / experts != rank) continue;
                const uint64_t dst = uint64_t(uint32_t(id) % experts) * hidden;
                for (uint64_t pos = first; pos < limit; pos += kMaxElements) {
                    const auto n = static_cast<uint32_t>(MinElements(kMaxElements, limit - pos));
                    ops.Reduce(borrower, pos - start, dst + (pos - row), n);
                }
            }
        }
    }

    template <class Ops>
    DEEPEP_LB_INLINE void Run(Ops& ops) const
    {
        if (!slots) return;
        const uint64_t total = hidden * slots;
        ops.Sync();  // Every producer is ready and the previous collective is finished.
        if (capacity == 0) {
            ReduceRange(ops, 0, total);
            ops.Sync();  // All peers have drained GETs before the LB input can be reused.
            return;
        }
        for (uint64_t start = 0; start < total; start += capacity) {
            const uint64_t end = MinElements(total, start + capacity);
            ops.Stage(start, end - start);
            ops.Sync();  // All borrowed gradients are now visible.
            ReduceRange(ops, start, end);
            ops.Sync();  // No peer can overwrite a window still being read.
        }
    }
};

}  // namespace ascend_deepep::lb

#undef DEEPEP_LB_INLINE
