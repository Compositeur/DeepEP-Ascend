"""Global Clos FP32 gradient reduction against an independent CPU reference.

Run with an installed wheel on at least two Ascend 950 NPUs. Use four to
exercise multiple remote borrowers contributing to the same expert:
    torchrun --standalone --nproc-per-node=4 tests/clos/source/test_reduce_grads.py
"""

import os


def check_inputs(torch, buffer, world):
    src = torch.ones((3, 32), dtype=torch.float32, device="npu")
    dst = torch.zeros_like(src)
    mapping = torch.full((world, 3), -1, dtype=torch.int32, device="npu")
    # Construct invalid arguments outside the exception handler so failures in
    # the tensor operations cannot count as successful input validation.
    for name, args, kwargs in (
        ("source dtype", (src.half(), dst, mapping), {}),
        ("destination dtype", (src, dst.half(), mapping), {}),
        ("mapping dtype", (src, dst, mapping.long()), {}),
        ("mapping ranks", (src, dst, mapping[:-1]), {}),
        ("slot count", (src[:-1], dst, mapping), {}),
        ("no local experts", (src, dst[:0], mapping), {}),
        ("width", (src, dst[:, :16].contiguous(), mapping), {}),
        ("alignment", (src[:, :31].contiguous(), dst[:, :31].contiguous(), mapping), {}),
        ("stride", (src[:, ::2], dst[:, :16].contiguous(), mapping), {}),
        ("alias", (src, src, mapping), {}),
        ("num_sms", (src, dst, mapping), {"num_sms": -1}),
        ("previous_event", (src, dst, mapping), {"previous_event": object()}),
    ):
        try:
            buffer.lb_reduce_grads(*args, **kwargs)
        except (TypeError, ValueError, RuntimeError, torch.jit.Error):
            continue
        raise AssertionError(f"accepted invalid {name}")


def check_reduction(torch, buffer, ids, width, num_sms, *, repeat=True):
    from ascend_deepep import EventOverlap

    rank = buffer.rank_idx
    experts, slots = 3, len(ids[0])
    # Small integers keep sums exact under any FP32 arrival order. An odd
    # period distinguishes adjacent aligned chunks, including the last tail.
    columns = torch.arange(width, dtype=torch.int32)

    def row(key):
        return ((columns * (1 + key % 251) + key * 37) % 4093 - 2046).float()

    def redundant(peer, slot):
        return row(-1 - peer * slots - slot)

    # Guard rows bracket the destination and verify nonzero storage offsets.
    seed = torch.stack([row(rank * experts + i) for i in range(-1, experts + 1)])
    source = torch.empty((slots, width), dtype=torch.float32)
    for slot in range(slots):
        source[slot] = redundant(rank, slot)
    mapping = torch.tensor(ids, dtype=torch.int32)
    expected = seed.clone()
    for peer, entries in enumerate(ids):
        for slot, expert in enumerate(entries):
            if rank * experts <= expert < (rank + 1) * experts:
                expected[1 + expert - rank * experts] += redundant(peer, slot)

    # Submit from a different stream than the producer, then consume on the
    # caller stream. The repeat uses its implicit dependency and the same data.
    with torch.npu.stream(torch.npu.Stream()):
        src = source.npu().clone()
        guarded = seed.npu().clone()
        plan = mapping.npu().clone()
        ready = buffer.capture()
    dst = guarded[1:-1]
    done = buffer.lb_reduce_grads(src, dst, plan, num_sms=num_sms, previous_event=ready)
    assert isinstance(done, EventOverlap) and done.event is not None
    done.wait()
    first = guarded.clone()
    if repeat:
        buffer.lb_reduce_grads(src, dst, plan).wait()
    case = (rank, width, slots, num_sms)
    assert torch.equal(first.cpu(), expected), ("first reduction", case)
    if repeat:
        assert torch.equal(guarded.cpu(), expected + (expected - seed)), ("repeated reduction", case)
    assert torch.equal(src.cpu(), source), ("source changed", case)
    assert torch.equal(plan.cpu(), mapping), ("mapping changed", case)


def check_accumulation_order(torch, buffer, world):
    # Rank 0 pulls rank 1 first, then the other peers, then itself. A unit
    # added before cancellation would be lost at this FP32 magnitude.
    seed = float(1 << 26)
    value = -seed if buffer.rank_idx == 1 else 1.0
    src = torch.full((1, 8), value, dtype=torch.float32, device="npu")
    dst = torch.full_like(src, seed)
    mapping = torch.zeros((world, 1), dtype=torch.int32, device="npu")
    buffer.lb_reduce_grads(src, dst, mapping).wait()
    expected = world - 1 if buffer.rank_idx == 0 else seed
    assert torch.equal(dst.cpu(), torch.full((1, 8), expected, dtype=torch.float32)), buffer.rank_idx


def run(torch, group, world):
    from ascend_deepep import ElasticBuffer

    buffer = ElasticBuffer(group, num_bytes=2 << 20, machine_type="global_clos", explicitly_destroy=True)
    try:
        check_inputs(torch, buffer, world)
        check_reduction(torch, buffer, [[] for _ in range(world)], 24, 0)
        check_reduction(torch, buffer, [[-1, -1] for _ in range(world)], 24, 1)
        check_reduction(torch, buffer, [[3 * r, -1, 3 * r] for r in range(world)], 24, 2)
        check_accumulation_order(torch, buffer, world)

        # Expert zero receives twice from each borrower, including itself.
        # The ring touches the last local expert. Middle rows remain unchanged.
        mixed = [[0, 3 * ((r + 1) % world) + 2, -1, 0] for r in range(world)]
        check_reduction(torch, buffer, mixed, 3080, 2)
        # A single remote row exceeds the entire workspace by one aligned
        # block. Idle ranks must still participate in every window barrier.
        sparse = [[-1] for _ in range(world)]
        sparse[-1][0] = 1
        check_reduction(torch, buffer, sparse, (1 << 19) + 8, 1, repeat=False)
        check_reduction(torch, buffer, mixed, 24, 0)
    finally:
        buffer.destroy()


def main():
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    try:
        world = dist.get_world_size()
        if world < 2:
            raise ValueError("Global Clos ElasticBuffer requires at least two ranks")
        run(torch, dist.group.WORLD, world)
        dist.barrier()
        if dist.get_rank() == 0:
            print(f"lb_reduce_grads passed on {world} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
