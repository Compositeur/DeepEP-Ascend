#include "kernel_operator.h"
#include "shmem.h"

#include "common/launch.h"
#include "kernels/common/ub_workspace.h"

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
namespace {
using namespace AscendC;

__aicore__ inline uint64_t MinBytes(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

__aicore__ inline void CopyWeight(GM_ADDR dst, GM_ADDR src, LocalTensor<uint8_t> tile, uint64_t bytes)
{
    GlobalTensor<uint8_t> out, in;
    out.SetGlobalBuffer(dst);
    in.SetGlobalBuffer(src);
    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
    for (uint64_t off = 0; off < bytes; off += 32768) {
        const uint32_t count = static_cast<uint32_t>(MinBytes(32768, bytes - off));
        DataCopy(tile, in[off], count);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(out[off], tile, count);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}
}  // namespace
#endif

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__ void lb_prefetch_weights_kernel(
    GM_ADDR dst, GM_ADDR src, GM_ADDR mapping, GM_ADDR workspace, uint64_t capacity, uint64_t row_bytes,
    uint32_t experts, uint32_t slots, uint32_t rank, uint32_t world, uint32_t lanes,
    uint64_t ffts_addr, uint32_t instance_id)
{
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    using namespace AscendC;
    aclshmemx_instance_ctx_set(instance_id);
    util_set_ffts_config(ffts_addr);
    if ASCEND_IS_AIC {
        return;
    }
    const uint32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
    const uint32_t cores = get_block_num() * get_subblockdim();
    ascend_deepep::UbWorkspace ub;
    auto tile = ub.GetBufferByByte<uint8_t>(0);
    GlobalTensor<int32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(mapping));
    // Check the shared map before allowing any remote writes.
    for (uint32_t i = core; i < world * slots; i += cores) {
        const int32_t id = ids.GetValue(i);
        if (id < -1 || id >= static_cast<int32_t>(world * experts)) {
            trap();
            return;
        }
    }

    // A symmetric output spans all slots. Ordinary outputs need a bounded
    // symmetric window which can split a single slot across several passes.
    constexpr uint64_t kRequestBytes = 64ULL << 20;
    const uint64_t total = row_bytes * slots;
    const bool direct = workspace == nullptr;
    auto* window = direct ? dst : workspace;
    const uint64_t window_bytes = direct ? total : capacity;
    for (uint64_t start = 0; start < total; start += window_bytes) {
        // Wait for every rank's input producers and prior output consumers.
        PipeBarrier<PIPE_ALL>();
        aclshmemx_sync_vec_all();
        const uint64_t end = MinBytes(total, start + window_bytes);
        for (uint32_t step = 1; step <= world; ++step) {
            const bool local = step == world;
            const uint32_t peer = (rank + step) % world;
            if (local) {
                // All senders drained their QPs. Only staged outputs need
                // a local copy of incoming remote rows.
                aclshmemx_sync_vec_all();
            } else if (core >= lanes) {
                continue;
            }
            bool issued = false;
            for (uint64_t slot = start / row_bytes; slot * row_bytes < end; ++slot) {
                const int32_t id = ids.GetValue(uint64_t(peer) * slots + slot);
                if (id == -1) continue;
                const uint32_t owner = uint32_t(id) / experts;
                if (owner != rank && (!local || direct)) continue;
                const uint64_t row = slot * row_bytes;
                const uint64_t first = start > row ? start : row;
                const uint64_t bytes = MinBytes(row + row_bytes, end) - first;
                const uint32_t workers = local ? cores : lanes;
                const uint64_t units = bytes / 32;
                const uint32_t lane = (core + slot) % workers;
                const uint64_t lo = (units * lane / workers) * 32;
                const uint64_t hi = (units * (lane + 1) / workers) * 32;
                if (hi == lo) continue;
                auto* target = window + (first - start + lo);
                auto* weight = src + uint64_t(uint32_t(id) % experts) * row_bytes + (first - row + lo);
                if (local) {
                    CopyWeight(dst + first + lo, owner == rank ? weight : target, tile, hi - lo);
                } else {
                    for (uint64_t off = 0; off < hi - lo; off += kRequestBytes) {
                        const auto len = static_cast<uint32_t>(MinBytes(kRequestBytes, hi - lo - off));
                        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(
                            target + off, weight + off, nullptr, len, peer, core);
                    }
                    issued = true;
                }
            }
            if (issued) aclshmemx_udma_qp_quiet(peer, core);
        }
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

extern "C" ASCEND_DEEPEP_EXPORT void lb_prefetch_weights_kernel_do(
    uint32_t cores, void* stream, uint8_t* dst, uint8_t* src, uint8_t* mapping, uint8_t* workspace,
    uint64_t capacity, uint64_t row_bytes, uint32_t experts, uint32_t slots, uint32_t rank, uint32_t world,
    uint32_t lanes, uint64_t ffts_addr, uint32_t instance_id)
{
    constexpr auto ub_bytes = static_cast<uint32_t>(ascend_deepep::platform::kKernelUbBytes);
    lb_prefetch_weights_kernel<<<cores, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(ub_bytes), stream>>>(
        dst, src, mapping, workspace, capacity, row_bytes, experts, slots, rank, world, lanes, ffts_addr, instance_id);
}
