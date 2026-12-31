"""Exercise staged and direct Global Clos weight prefetch on Ascend 950.

torchrun --standalone --nproc-per-node=4 tests/clos/source/test_prefetch_weights.py --first-device 0
"""

import argparse
import os


def run(torch, group, rank, world, *, direct):
    from ascend_deepep import BufferAllocator, ElasticBuffer, EventOverlap, topk_idx_t

    experts, slots = 3, 5
    large = (1 << 20) + 32  # One BF16 expert exceeds the entire EP workspace.
    cases = {
        64: [(64, torch.bfloat16)],
        160: [(160, torch.uint8), (8, torch.float32)],
        4096: [(4096, torch.bfloat16)],
        large: [(large, torch.bfloat16)],
    }
    plan = BufferAllocator() if direct else 0
    views = {}
    if direct:
        for width, specs in cases.items():
            views[width] = [plan.allocate((slots, n), dtype) for n, dtype in specs]
    buffer = ElasticBuffer(
        group, num_bytes=2 << 20, num_max_tokens_per_rank=16, hidden=256, num_topk=1,
        machine_type="global_clos", explicitly_destroy=True, lb_allocation_plan_or_num_bytes=plan,
    )

    def exercise(width, sms, shift):
        # Repeated remote expert, self, unused slot and a second remote source.
        ids = [[((r + 1) % world) * experts + shift, r * experts, -1,
                ((r + 1) % world) * experts + shift, ((r - 1) % world) * experts + 2] for r in range(world)]
        mapping = torch.tensor(ids, dtype=torch.int32).npu()

        def values(r, length, dtype):
            return ((torch.arange(experts * length).view(experts, length) + r * 17 + shift) % 251).to(dtype)

        specs = cases[width]
        src = [values(rank, n, dtype).npu() for n, dtype in specs]
        if direct:
            dst = views[width]
            for tensor in dst:
                tensor.fill_(253)
        else:
            dst = [torch.full((slots, n), 253, dtype=dtype).npu() for n, dtype in specs]
        multiple = len(specs) > 1
        result = buffer.lb_prefetch_weights(
            dst if multiple else dst[0], src if multiple else src[0], mapping,
            num_sms=sms, previous_event=buffer.capture() if shift else None,
        )
        assert isinstance(result, EventOverlap) and result.event is not None
        result.wait()
        for out, (length, dtype) in zip(dst, specs):
            ref = torch.full((slots, length), 253, dtype=dtype)
            for slot, expert in enumerate(ids[rank]):
                if expert >= 0:
                    owner, local = divmod(expert, experts)
                    ref[slot] = values(owner, length, dtype)[local]
            assert torch.equal(out.cpu(), ref), (rank, direct, width, sms, dtype)
        assert torch.equal(mapping.cpu(), torch.tensor(ids, dtype=torch.int32))
        if direct:
            # Register a separate consumer before the next prefetch may reuse this region.
            before = dst[0].cpu()
            with torch.npu.stream(torch.npu.Stream()):
                result.wait()
                saved = dst[0].clone()
                buffer.record_lb_use()
            buffer.lb_prefetch_weights(dst, [torch.zeros_like(t) for t in src], mapping).wait()
            assert torch.equal(saved.cpu(), before)
            assert not dst[0][0].cpu().any()

    def check_reuse():
        # A live dispatch handle must survive both kinds of prefetch.
        x = torch.full((16, 256), rank + 1, dtype=torch.bfloat16).npu()
        idx = torch.full((16, 1), ((rank + 1) % world) * 8, dtype=topk_idx_t).npu()
        received, _, _, handle, ready = buffer.dispatch(
            x, topk_idx=idx, num_experts=world * 8, async_with_compute_stream=True,
        )
        ready.wait()
        exercise(160, 1, 2)
        combined, _, done = buffer.combine(received, handle, async_with_compute_stream=True)
        done.wait()
        assert torch.equal(combined.cpu(), x.cpu())

    def check_validation():
        data = torch.ones((experts, 64), dtype=torch.bfloat16).npu()
        mapping = torch.full((world, slots), -1, dtype=torch.int32).npu()
        ordinary = torch.zeros((slots, 64), dtype=torch.bfloat16).npu()
        if direct:
            try:
                buffer.lb_prefetch_weights(ordinary, data, mapping)
            except (RuntimeError, torch.jit.Error) as exc:
                assert "LB storage" in str(exc), exc
            else:
                raise AssertionError("direct prefetch accepted an ordinary destination")
        out = views[64][0] if direct else ordinary
        for invalid in (
            lambda: buffer.lb_prefetch_weights([], [], mapping),
            lambda: buffer.lb_prefetch_weights(out, data, mapping, num_sms=-1),
            lambda: buffer.lb_prefetch_weights(out, data, mapping, num_sms=buffer.num_device_aiv),
            lambda: buffer.lb_prefetch_weights(out, data, mapping.long()),
            lambda: buffer.lb_prefetch_weights(out, data, mapping[:-1]),
            lambda: buffer.lb_prefetch_weights(out, data.t(), mapping),
            lambda: buffer.lb_prefetch_weights(data, data, mapping[:, :experts].contiguous()),
            lambda: buffer.lb_prefetch_weights(out, data[:, :16].contiguous(), mapping),
        ):
            try:
                invalid()
            except (RuntimeError, ValueError, torch.jit.Error):
                continue
            raise AssertionError("invalid input accepted")
        out.zero_()
        buffer.lb_prefetch_weights(out, data, mapping).wait()
        assert not out.cpu().any()
        buffer.lb_prefetch_weights(out[:0], data, mapping[:, :0].contiguous()).wait()

    try:
        check_validation()
        assert buffer.lb_get_theoretical_num_sms() == 1
        exercise(64, 0, 0)
        exercise(160, 1, 1)
        exercise(4096, 2, 2)
        exercise(large, 0, 1)
        exercise(64, 0, 2)
        check_reuse()
        if direct:
            # A single surviving alias must prevent collective teardown on every rank.
            alias = views[160][1][0].detach() if rank == 0 else None
            views.clear()
            try:
                buffer.destroy()
            except RuntimeError as exc:
                assert "release LB" in str(exc) and "[0]" in str(exc), exc
            else:
                raise AssertionError("destroy succeeded with a live LB scale alias")
            finally:
                del alias
    finally:
        views.clear()
        buffer.destroy()


def main():
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument("--first-device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.first_device + int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world < 2:
            raise ValueError("Global Clos ElasticBuffer requires at least two ranks")
        for direct in (False, True):
            run(torch, dist.group.WORLD, rank, world, direct=direct)
            dist.barrier()
        if rank == 0:
            print(f"lb_prefetch_weights staged and direct passed on {world} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
