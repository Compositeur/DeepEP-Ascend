"""Plan aligned tensor views over a single, collectively allocated LB region."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class BufferAllocator:
    """Describe redundant weights and gradients before constructing ElasticBuffer.

    allocate() returns a meta tensor. Construction replaces its backing storage
    in place. Keep the original object and create any aliases only afterwards.
    Every rank must supply the same plan in the same order.
    """

    alignment = 32

    def __init__(self):
        self._allocations = []
        self._num_bytes = 0
        self._materialized = False

    @property
    def num_bytes(self) -> int:
        return self._num_bytes

    @property
    def materialized(self) -> bool:
        return self._materialized

    def allocate(self, shape, dtype: torch.dtype) -> torch.Tensor:
        import torch

        if self._materialized:
            raise RuntimeError("LB plan is already materialized")
        shape = tuple(operator.index(dim) for dim in shape)
        if not shape or any(dim < 0 for dim in shape):
            raise ValueError("expected a nonnegative shape with a slot dimension")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("expected a torch.dtype")
        tensor = torch.empty(shape, dtype=dtype, device="meta")
        # Reserve an aligned slot even for a zero-element placeholder.
        end = self._num_bytes + max(tensor.nbytes, 1)
        aligned = (end + self.alignment - 1) // self.alignment * self.alignment
        if aligned >= 1 << 63:
            raise OverflowError("LB allocation exceeds int64")
        self._allocations.append((tensor, self._num_bytes, shape, dtype))
        self._num_bytes = aligned
        return tensor

    def _layout(self):
        if self._materialized or not self._allocations:
            raise ValueError("expected a nonempty unused LB plan")
        return tuple((offset, shape, str(dtype)) for _, offset, shape, dtype in self._allocations)

    def _bind(self, storage):
        """Return the swaps so a failed peer's initialization can be rolled back."""
        import torch

        self._layout()
        if storage.dtype != torch.uint8 or storage.shape != (self.num_bytes,) or not storage.is_contiguous():
            raise ValueError("incompatible LB storage")
        swaps = []
        try:
            for tensor, offset, shape, dtype in self._allocations:
                if not tensor.is_meta or tensor.shape != shape or tensor.dtype != dtype or tensor.requires_grad:
                    raise ValueError("LB placeholder changed before initialization")
                view = storage.narrow(0, offset, tensor.nbytes).view(dtype).view(shape)
                if view.nbytes and view.data_ptr() != storage.data_ptr() + offset:
                    raise RuntimeError("LB tensor does not alias the expected symmetric address")
                torch.utils.swap_tensors(tensor, view)
                swaps.append((tensor, view))
        except Exception:
            self._rollback(swaps)
            raise
        return swaps

    @staticmethod
    def _rollback(swaps):
        import torch

        for tensor, original in reversed(swaps):
            torch.utils.swap_tensors(tensor, original)
        swaps.clear()

    def _commit(self):
        self._materialized = True
        # The plan is saved for constructor diagnostics. It must not pin storage.
        self._allocations.clear()
