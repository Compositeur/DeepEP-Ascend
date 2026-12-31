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


def lb_source(torch, storage, slots, width):
    # Use a nonzero symmetric offset to catch addressing from the heap base.
    return storage.narrow(0, 32, slots * width * 4).view(torch.float32).view(slots, width)


def check_reduction(torch, buffer, storage, ids, width, num_sms, *, repeat=True):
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
        if storage is None:
            src = source.npu().clone()
        else:
            src = lb_source(torch, storage, slots, width)
            src.copy_(source)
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
    case = (rank, storage is not None, width, slots, num_sms)
    assert torch.equal(first.cpu(), expected), ("first reduction", case)
    if repeat:
        assert torch.equal(guarded.cpu(), expected + (expected - seed)), ("repeated reduction", case)
    assert torch.equal(src.cpu(), source), ("source changed", case)
    assert torch.equal(plan.cpu(), mapping), ("mapping changed", case)


def check_accumulation_order(torch, buffer, storage, world):
    # Rank 0 pulls rank 1 first, then the other peers, then itself. A unit
    # added before cancellation would be lost at this FP32 magnitude.
    seed = float(1 << 26)
    value = -seed if buffer.rank_idx == 1 else 1.0
    if storage is None:
        src = torch.full((1, 8), value, dtype=torch.float32, device="npu")
    else:
        src = lb_source(torch, storage, 1, 8).fill_(value)
    dst = torch.full((1, 8), seed, dtype=torch.float32, device="npu")
    mapping = torch.zeros((world, 1), dtype=torch.int32, device="npu")
    buffer.lb_reduce_grads(src, dst, mapping).wait()
    expected = world - 1 if buffer.rank_idx == 0 else seed
    assert torch.equal(dst.cpu(), torch.full((1, 8), expected, dtype=torch.float32)), buffer.rank_idx


def check_ordinary_source_rejected(torch, buffer, world):
    src = torch.ones((1, 8), dtype=torch.float32, device="npu")
    dst = torch.zeros_like(src)
    mapping = torch.zeros((world, 1), dtype=torch.int32, device="npu")
    try:
        buffer.lb_reduce_grads(src, dst, mapping)
    except (RuntimeError, torch.jit.Error) as exc:
        assert "LB storage" in str(exc), exc
    else:
        raise AssertionError("direct reduction accepted an ordinary source")


def run(torch, group, world, *, direct):
    from ascend_deepep import ElasticBuffer

    large = (1 << 19) + 8
    lb_bytes = 32 + 4 * large if direct else 0
    buffer = ElasticBuffer(
        group, num_bytes=2 << 20, machine_type="global_clos", explicitly_destroy=True,
        lb_allocation_plan_or_num_bytes=lb_bytes, lb_validate_layout=direct,
    )
    storage = None
    try:
        if direct:
            storage = buffer.lb_storage()
            assert storage.dtype == torch.uint8 and storage.shape == (lb_bytes,)
            check_ordinary_source_rejected(torch, buffer, world)
            # Equal shapes with different offsets would read the wrong peer address.
            offset = 32 if buffer.rank_idx else 0
            source = storage.narrow(0, offset, 32).view(torch.float32).view(1, 8)
            target = torch.zeros_like(source)
            mapping = torch.zeros((world, 1), dtype=torch.int32, device="npu")
            try:
                buffer.lb_reduce_grads(source, target, mapping)
            except ValueError as exc:
                assert "LB operation and tensor layout" in str(exc), exc
            else:
                raise AssertionError("mismatched offsets were accepted")
            finally:
                del source
        else:
            check_inputs(torch, buffer, world)
        check_reduction(torch, buffer, storage, [[] for _ in range(world)], 24, 0)
        check_reduction(torch, buffer, storage, [[-1, -1] for _ in range(world)], 24, 1)
        check_reduction(torch, buffer, storage, [[3 * r, -1, 3 * r] for r in range(world)], 24, 2)
        check_accumulation_order(torch, buffer, storage, world)

        # Expert zero receives twice from each borrower, including itself.
        # The ring touches the last local expert. Middle rows remain unchanged.
        mixed = [[0, 3 * ((r + 1) % world) + 2, -1, 0] for r in range(world)]
        check_reduction(torch, buffer, storage, mixed, 3080, 2)
        # A single remote row exceeds the entire workspace by one aligned
        # block. Idle ranks must still participate in every window barrier.
        sparse = [[-1] for _ in range(world)]
        sparse[-1][0] = 1
        check_reduction(torch, buffer, storage, sparse, large, 1, repeat=False)
        check_reduction(torch, buffer, storage, mixed, 24, 0)
        if direct:
            alias = lb_source(torch, storage, 1, 8).detach() if buffer.rank_idx == 0 else None
            storage = None
            try:
                buffer.destroy()
            except RuntimeError as exc:
                assert "release LB" in str(exc) and "[0]" in str(exc), exc
            else:
                raise AssertionError("destroy succeeded with a live LB gradient alias")
            finally:
                del alias
    finally:
        storage = None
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
        for direct in (False, True):
            run(torch, dist.group.WORLD, world, direct=direct)
            dist.barrier()
        if dist.get_rank() == 0:
            print(f"lb_reduce_grads staged and direct passed on {world} ranks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
