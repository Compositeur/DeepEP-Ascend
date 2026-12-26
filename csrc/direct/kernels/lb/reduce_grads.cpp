#include "kernel_operator.h"
#include "shmem.h"

#include "common/launch.h"
#include "kernels/common/ub_workspace.h"
#define ASCEND_DEEPEP_LB_DEVICE
#include "common/reduce_grads.h"
#undef ASCEND_DEEPEP_LB_DEVICE

namespace ascend_deepep::lb {

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
using namespace AscendC;

struct DeviceOps {
    __gm__ float* src;
    __gm__ float* dst;
    __gm__ float* window;
    GlobalTensor<int32_t> ids;
    LocalTensor<float> tile;
    uint32_t rank, slots;

    __aicore__ inline uint32_t Core() const { return get_block_idx() * get_subblockdim() + get_subblockid(); }
    __aicore__ inline bool Leader() const { return Core() == 0; }

    __aicore__ inline int32_t Expert(uint32_t borrower, uint32_t slot)
    {
        return ids.GetValue(borrower * slots + slot);
    }

    __aicore__ inline void Sync()
    {
        PipeBarrier<PIPE_ALL>();
        aclshmemx_sync_vec_all();
    }

    // Each tile is a multiple of 32 bytes, including the final partial row.
    template <bool Add>
    __aicore__ inline void Copy(__gm__ float* out, __gm__ float* in, uint64_t count)
    {
        if (!count) return;
        GlobalTensor<float> input, output;
        input.SetGlobalBuffer(in);
        output.SetGlobalBuffer(out);
        constexpr uint32_t kTile = 8192;
        // Order the first DMA read after scalar CQ polling and peer sync.
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        if constexpr (Add) SetAtomicAdd<float>();
        for (uint64_t pos = 0; pos < count; pos += kTile) {
            const auto n = static_cast<uint32_t>(MinElements(kTile, count - pos));
            DataCopy(tile, input[pos], n);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(output[pos], tile, n);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        // Drain before another READ, a WQE using this UB, or a team barrier.
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        if constexpr (Add) SetAtomicNone();
    }

    __aicore__ inline void ParallelCopy(__gm__ float* out, __gm__ float* in, uint64_t count)
    {
        const uint64_t units = count / 8;
        const uint32_t core = Core(), cores = get_block_num() * get_subblockdim();
        const uint64_t first = (units * core / cores) * 8;
        const uint64_t last = (units * (core + 1) / cores) * 8;
        Copy<false>(out + first, in + first, last - first);
    }

    __aicore__ inline void Stage(uint64_t start, uint64_t count)
    {
        ParallelCopy(window, (kPull ? src : dst) + start, count);
    }

    __aicore__ inline void Store(uint64_t start, uint64_t count)
    {
        ParallelCopy(dst + start, window, count);
    }

    __aicore__ inline void Reduce(uint32_t owner, uint64_t from, uint64_t to, uint32_t count)
    {
        auto* in = src + from;
        auto* out = window + to;
        if (owner == rank) {
            Copy<true>(out, in, count);
            return;
        }
#ifdef DEEPEP_HAS_UDMA_PUT_REDUCE
        aclshmemx_udma_put_reduce_nbi<float, ACLSHMEMX_REDUCE_ADD>(out, in, count, owner);
#else
        // The pinned dev SDK has WRITE_WITH_REDUCE but only exposes a scalar
        // atomic. Use its FP32 ADD header and point the SGE at the full row
        // slice. The SDK still owns SQ credits, wrap, doorbell and CQ state.
        constexpr auto op = aclshmemi_udma_opcode_t::UDMA_OP_WRITE_WITH_REDUCE;
        static_assert(get_wqe_bb_cnt<op>() == 1);
        static_assert(sizeof(aclshmemi_sqe_ctx_t) + sizeof(aclshmemi_sge_ctx_t) == ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE);
        auto* info = aclshmemi_udma_qp_info_fetch();
        const uint32_t slot = aclshmemi_udma_compute_slot(owner, static_cast<uint32_t>(-1));
        auto* ctx = aclshmemi_udma_get_qp_ctx(info, slot, 0);
        auto* mem = aclshmemi_udma_get_mem_info(info, slot, 0);
        auto* remote = static_cast<__gm__ uint8_t*>(aclshmem_ptr(out, owner));
        if (!remote || !ctx->state_addr || !ctx->buf_addr || ctx->depth != shm::UDMA_SQ_BASKBLK_CNT ||
            ctx->wqe_size != ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE) {
            trap();
            return;
        }
        auto* wqe = reinterpret_cast<__ubuf__ uint8_t*>(tile.GetPhyAddr());
        auto* header = reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(wqe);
        auto* sge = reinterpret_cast<__ubuf__ aclshmemi_sge_ctx_t*>(wqe + sizeof(aclshmemi_sqe_ctx_t));
        aclshmemi_udma_fill_sqe_base_ctx<float, op, __ubuf__ aclshmemi_sqe_ctx_t*>(header, remote, mem, 0);
        aclshmemi_fill_sge_header_ctx(sge, uint64_t(count) * sizeof(float), reinterpret_cast<uint64_t>(in));
        aclshmemi_udma_flush_aggregate_wqes(wqe, ctx, slot, 0, EVENT_ID0, 1, ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE);
#endif
        aclshmemx_udma_quiet(owner);
    }
};
#endif

}  // namespace ascend_deepep::lb

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__ void lb_reduce_grads_kernel(
    __gm__ float* src, __gm__ float* dst, __gm__ int32_t* mapping, __gm__ float* workspace,
    uint64_t capacity, uint64_t hidden, uint32_t experts, uint32_t slots, uint32_t rank, uint32_t world,
    uint64_t ffts_addr, uint32_t instance_id)
{
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    using namespace ascend_deepep::lb;
    aclshmemx_instance_ctx_set(instance_id);
    util_set_ffts_config(ffts_addr);
    if ASCEND_IS_AIC {
        return;
    }
    ascend_deepep::UbWorkspace ub;
    DeviceOps ops;
    ops.src = src;
    ops.dst = dst;
    ops.window = workspace;
    ops.ids.SetGlobalBuffer(mapping);
    ops.tile = ub.GetBufferByByte<float>(0);
    ops.rank = rank;
    ops.slots = slots;
    // Inspect the identical global map on every rank before any peer writes.
    if (ops.Leader()) {
        for (uint32_t i = 0; i < world * slots; ++i) {
            const int32_t id = ops.ids.GetValue(i);
            if (id < -1 || id >= int32_t(world * experts)) {
                trap();
                return;
            }
        }
    }
    const Plan plan{hidden, capacity, experts, slots, rank, world};
    plan.Run(ops);
#endif
}

extern "C" ASCEND_DEEPEP_EXPORT void lb_reduce_grads_kernel_do(
    uint32_t cores, void* stream, float* src, float* dst, int32_t* mapping, float* workspace,
    uint64_t capacity, uint64_t hidden, uint32_t experts, uint32_t slots, uint32_t rank, uint32_t world,
    uint64_t ffts_addr, uint32_t instance_id)
{
    constexpr auto ub_bytes = static_cast<uint32_t>(ascend_deepep::platform::kKernelUbBytes);
    lb_reduce_grads_kernel<<<cores, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(ub_bytes), stream>>>(
        src, dst, mapping, workspace, capacity, hidden, experts, slots, rank, world, ffts_addr, instance_id);
}
