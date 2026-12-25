"""Run with torchrun --standalone --nproc-per-node=4 on idle Ascend 950 NPUs."""

import argparse
import os


def main():
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    from deep_ep import ElasticBuffer, topk_idx_t

    parser = argparse.ArgumentParser()
    parser.add_argument("--first-device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.first_device + int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world >= 2
    buffer = ElasticBuffer(
        dist.group.WORLD, num_bytes=2 << 20, num_max_tokens_per_rank=16,
        hidden=256, num_topk=1, machine_type="global_clos", explicitly_destroy=True,
    )
    experts = 3

    def exercise(width, sms, multiple, shift):
        # Repeated remote expert, self, unused slot and a second remote source.
        ids = [[((r + 1) % world) * experts + shift, r * experts, -1,
                ((r + 1) % world) * experts + shift, ((r - 1) % world) * experts + 2] for r in range(world)]
        mapping = torch.tensor(ids, dtype=torch.int32).npu()

        def values(r, length, dtype):
            return ((torch.arange(experts * length).view(experts, length) + r * 17 + shift) % 251).to(dtype)

        specs = [(width, torch.bfloat16)] if not multiple else [(width, torch.uint8), (8, torch.float32)]
        src = [values(rank, n, dtype).npu() for n, dtype in specs]
        dst = [torch.full((5, n), 253, dtype=dtype).npu() for n, dtype in specs]
        event = buffer.capture()
        result = buffer.lb_prefetch_weights(
            dst if multiple else dst[0], src if multiple else src[0], mapping,
            num_sms=sms, previous_event=event if shift else None,
        )
        result.wait()
        for out, (length, dtype) in zip(dst, specs):
            ref = torch.full((5, length), 253, dtype=dtype)
            for slot, expert in enumerate(ids[rank]):
                if expert >= 0:
                    owner, local = divmod(expert, experts)
                    ref[slot] = values(owner, length, dtype)[local]
            assert torch.equal(out.cpu(), ref), (rank, width, sms, dtype)
        if rank == 0:
            print("PASS", width, sms, multiple, shift, flush=True)

    def check_reuse():
        # Prefetch reuses the payload area. A routing handle must survive it.
        x = torch.full((16, 256), rank + 1, dtype=torch.bfloat16).npu()
        idx = torch.full((16, 1), ((rank + 1) % world) * 8, dtype=topk_idx_t).npu()
        received, _, _, handle, ready = buffer.dispatch(
            x, topk_idx=idx, num_experts=world * 8, async_with_compute_stream=True,
        )
        ready.wait()
        exercise(160, 1, True, 2)
        combined, _, done = buffer.combine(received, handle, async_with_compute_stream=True)
        done.wait()
        assert torch.equal(combined.cpu(), x.cpu())

    def check_validation():
        data = torch.ones((experts, 32), dtype=torch.float32).npu()
        mapping = torch.full((world, experts), -1, dtype=torch.int32).npu()
        out = torch.zeros_like(data)
        for invalid in (
            lambda: buffer.lb_prefetch_weights([], [], mapping),
            lambda: buffer.lb_prefetch_weights(out, data, mapping, num_sms=-1),
            lambda: buffer.lb_prefetch_weights(out, data, mapping, num_sms=buffer.num_device_aiv),
            lambda: buffer.lb_prefetch_weights(out, data, mapping.long()),
            lambda: buffer.lb_prefetch_weights(out, data, mapping[:-1]),
            lambda: buffer.lb_prefetch_weights(out, data.t(), mapping),
            lambda: buffer.lb_prefetch_weights(data, data, mapping),
            lambda: buffer.lb_prefetch_weights(out, data[:, :16].contiguous(), mapping),
        ):
            try:
                invalid()
            except (RuntimeError, ValueError, torch.jit.Error):
                continue
            raise AssertionError("invalid input accepted")
        buffer.lb_prefetch_weights(out, data, mapping).wait()
        assert not out.cpu().any()
        buffer.lb_prefetch_weights(out[:0], data, mapping[:, :0].contiguous()).wait()

    try:
        check_validation()
        assert buffer.lb_get_theoretical_num_sms() == 1
        exercise(64, 0, False, 0)
        exercise(160, 1, True, 1)
        exercise(4096, 2, False, 2)
        # A single BF16 expert exceeds the entire symmetric workspace.
        exercise(1048608, 0, False, 1)
        exercise(64, 0, False, 2)
        check_reuse()
        dist.barrier()
        if rank == 0:
            print("PASS validation, empty slots, dispatch/prefetch/combine reuse", flush=True)
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
