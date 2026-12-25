"""Exclusive prefix sum on the device, for any number of elements."""

from std.bit import log2_floor
from std.math import ceildiv
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import (
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    row_major,
    stack_allocation,
)

from gsplat_kernels.config import COUNT_MAX, IDTYPE, LayoutN

comptime SCAN_BLOCK = 1024


def _add_saturating(a: Int32, b: Int32) -> Int32:
    """Sum of two non-negative counts, clamped to COUNT_MAX.

    Clamped addition of non-negative values is still associative, so a scan
    built from it is exact below the limit and pinned at the limit above it.
    """
    var total = a + b
    return COUNT_MAX if total < 0 else total


def scan_block(
    values: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    offsets: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    block_sums: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    """Exclusive prefix sum within each block, plus the block's own total."""
    comptime assert values.flat_rank == 1
    comptime assert offsets.flat_rank == 1
    comptime assert block_sums.flat_rank == 1
    var tid = thread_idx.x
    var gid = block_idx.x * SCAN_BLOCK + tid
    var inside = gid < Int(values.dim[0]())

    var sums = stack_allocation[IDTYPE, address_space=AddressSpace.shared](
        row_major[SCAN_BLOCK]()
    )
    sums[tid] = values[gid] if inside else 0
    barrier()

    comptime for step in range(log2_floor(SCAN_BLOCK)):
        comptime stride = 1 << step
        var acc: Int32 = sums[tid]
        if tid >= stride:
            acc = _add_saturating(acc, sums[tid - stride])
        barrier()
        sums[tid] = acc
        barrier()

    if inside:
        offsets[gid] = sums[tid - 1] if tid > 0 else 0
    if tid == SCAN_BLOCK - 1:
        block_sums[block_idx.x] = sums[tid]


def add_block_offsets(
    offsets: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    block_offsets: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
):
    """Fold each block's base offset into its elements."""
    comptime assert offsets.flat_rank == 1
    comptime assert block_offsets.flat_rank == 1
    var gid = global_idx.x
    if gid < Int(offsets.dim[0]()):
        offsets[gid] = _add_saturating(
            offsets[gid], block_offsets[gid // SCAN_BLOCK]
        )


struct PrefixSum(Movable):
    """Scratch space for exclusive prefix sums over `size` elements.

    Each level scans blocks of SCAN_BLOCK elements and hands the block totals
    to the next, until one block is left; the levels are then folded back down.
    Reuse one instance for repeated scans of the same size.
    """

    var size: Int
    var sums: List[DeviceBuffer[IDTYPE]]  # block totals, one buffer per level
    var offsets: List[DeviceBuffer[IDTYPE]]  # and their prefix sums

    def __init__(out self, ctx: DeviceContext, size: Int) raises:
        if size <= 0:
            raise Error("prefix sum: nothing to sum")
        self.size = size
        self.sums = []
        self.offsets = []
        var n = size
        while True:
            n = ceildiv(n, SCAN_BLOCK)
            self.sums.append(ctx.enqueue_create_buffer[IDTYPE](n))
            if n == 1:
                break
            self.offsets.append(ctx.enqueue_create_buffer[IDTYPE](n))

    def run(
        self,
        ctx: DeviceContext,
        values: DeviceBuffer[IDTYPE],
        offsets: DeviceBuffer[IDTYPE],
    ) raises:
        """Enqueue `offsets[i] = sum(values[:i])` for non-negative values."""
        if len(values) < self.size or len(offsets) < self.size:
            raise Error("prefix sum: buffer shorter than the scan")
        var n = self.size
        var sizes: List[Int] = []
        for level in range(len(self.sums)):
            var n_blocks = ceildiv(n, SCAN_BLOCK)
            ref src = values if level == 0 else self.sums[level - 1]
            ref dst = offsets if level == 0 else self.offsets[level - 1]
            ctx.enqueue_function[scan_block](
                TileTensor(src, row_major(n)).as_imm(),
                TileTensor(dst, row_major(n)),
                TileTensor(self.sums[level], row_major(n_blocks)),
                grid_dim=n_blocks,
                block_dim=SCAN_BLOCK,
            )
            sizes.append(n)
            n = n_blocks
        for level in reversed(range(len(self.offsets))):
            var size = sizes[level]
            var n_blocks = sizes[level + 1]
            ref dst = offsets if level == 0 else self.offsets[level - 1]
            ctx.enqueue_function[add_block_offsets](
                TileTensor(dst, row_major(size)),
                TileTensor(self.offsets[level], row_major(n_blocks)).as_imm(),
                grid_dim=n_blocks,
                block_dim=SCAN_BLOCK,
            )

    def total(self, ctx: DeviceContext) raises -> Int:
        """Wait for the last `run` and return the sum of all its values.

        Raises if the sum does not fit the int32 offsets.
        """
        var host = ctx.enqueue_create_host_buffer[IDTYPE](1)
        ctx.enqueue_copy(dst_buf=host, src_buf=self.sums[len(self.sums) - 1])
        ctx.synchronize()
        if host[0] == COUNT_MAX:
            raise Error("prefix sum: the total exceeds the int32 range")
        return Int(host[0])
