#include "kernel_operator.h"
#include "shmem.h"
#include "common/launch.h"
#include "kernels/common/ub_workspace.h"

namespace {
using namespace AscendC;

// A window can cut a slot in two. Every rank walks identical byte ranges;
// only the owner of the requested expert writes the slot.
__aicore__ inline uint64_t MinBytes(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

__aicore__ inline void CopyWeight(GM_ADDR dst, GM_ADDR src, LocalTensor<uint8_t> tile, uint64_t bytes)
{
    GlobalTensor<uint8_t> out, in;
    out.SetGlobalBuffer(dst);
    in.SetGlobalBuffer(src);
    for (uint64_t off = 0; off < bytes; off += 32768) {
        const uint32_t count = static_cast<uint32_t>(MinBytes(32768, bytes - off));
        DataCopy(tile, in[off], count);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(out[off], tile, count);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
}  // namespace

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__ void lb_prefetch_weights_kernel(
    GM_ADDR dst, GM_ADDR src, GM_ADDR mapping, GM_ADDR workspace, uint64_t capacity, uint64_t row_bytes,
    uint32_t experts, uint32_t slots, uint32_t rank, uint32_t world, uint32_t lanes,
    uint64_t ffts_addr, uint32_t instance_id)
{
    aclshmemx_instance_ctx_set(instance_id);
    util_set_ffts_config(ffts_addr);
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    ascend_deepep::UbWorkspace ub;
    auto tile = ub.GetBufferByByte<uint8_t>(0);
    GlobalTensor<int32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mapping));
    constexpr uint64_t kRequestBytes = 64ULL << 20;
    const uint64_t total = row_bytes * slots;
    for (uint64_t start = 0; start < total; start += capacity) {
        // Don't overwrite the preceding window until every consumer has read it.
        aclshmemx_sync_vec_all();
        const uint64_t end = MinBytes(total, start + capacity);
        for (uint32_t step = 1; step <= world; ++step) {
            const bool local = step == world;
            const uint32_t peer = (rank + step) % world;
            if (local) {
                // Every producer drained its QPs. Local slots bypass SHMEM.
                aclshmemx_sync_vec_all();
            } else if (core >= lanes) {
                continue;
            }
            bool issued = false;
            for (uint64_t slot = start / row_bytes; slot * row_bytes < end; ++slot) {
                const int32_t id = ids.GetValue(uint64_t(peer) * slots + slot);
                if (id == -1) continue;
                if (id < -1 || uint32_t(id) >= world * experts) {
                    trap();
                    return;
                }
                const uint32_t owner = uint32_t(id) / experts;
                if (!local && owner != rank) continue;
                const uint64_t row = slot * row_bytes;
                const uint64_t first = start > row ? start : row;
                const uint64_t bytes = MinBytes(row + row_bytes, end) - first;
                const uint32_t workers = local ? cores : lanes;
                const uint64_t units = bytes / 32;
                const uint32_t lane = (core + slot) % workers;
                const uint64_t lo = (units * lane / workers) * 32;
                const uint64_t hi = (units * (lane + 1) / workers) * 32;
                if (hi == lo) continue;
                auto* stage = workspace + (first - start + lo);
                auto* weight = src + uint64_t(uint32_t(id) % experts) * row_bytes + (first - row + lo);
                if (local) {
                    CopyWeight(dst + first + lo, owner == rank ? weight : stage, tile, hi - lo);
                } else {
                    for (uint64_t off = 0; off < hi - lo; off += kRequestBytes) {
                        const auto len = static_cast<uint32_t>(MinBytes(kRequestBytes, hi - lo - off));
                        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(
                            stage + off, weight + off, nullptr, len, peer, core);
                    }
                    issued = true;
                }
            }
            if (issued) aclshmemx_udma_qp_quiet(peer, core);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" ASCEND_DEEPEP_EXPORT void lb_prefetch_weights_kernel_do(
    uint32_t cores, void* stream, uint8_t* dst, uint8_t* src, uint8_t* mapping, uint8_t* workspace,
    uint64_t capacity, uint64_t row_bytes, uint32_t experts, uint32_t slots, uint32_t rank, uint32_t world,
    uint32_t lanes, uint64_t ffts_addr, uint32_t instance_id)
{
    lb_prefetch_weights_kernel<<<cores, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(
        dst, src, mapping, workspace, capacity, row_bytes, experts, slots, rank, world, lanes, ffts_addr, instance_id);
}
