"""Stable LSD radix sort of (uint64 key, int32 value) pairs on the device."""

from std.math import ceildiv
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import (
    Idx,
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    row_major,
    stack_allocation,
)

from gsplat_kernels.config import IDTYPE, KDTYPE, LayoutN
from gsplat_kernels.scan import PrefixSum

comptime RADIX_BITS = 4
comptime RADIX = 1 << RADIX_BITS
comptime RADIX_TPB = 256
comptime RADIX_EPT = 8  # elements per thread
comptime RADIX_EPB = RADIX_TPB * RADIX_EPT  # elements per block

# Digit counts, [digit, block]. Digit-major, so that a plain prefix sum gives
# each block the base offset of each of its digits.
comptime LayoutHist = type_of(row_major(Idx[RADIX], 1))
comptime layout_thread_counts = row_major[RADIX, RADIX_TPB]()


def _digit(key: UInt64, shift: Int32) -> Int:
    return Int((key >> UInt64(shift)) & UInt64(RADIX - 1))


def _count_digits(
    keys: ImmTileTensor[KDTYPE, LayoutN, _],
    counts: MutTileTensor[
        IDTYPE,
        type_of(layout_thread_counts),
        _,
        address_space=AddressSpace.shared,
    ],
    shift: Int32,
):
    """Count each thread's digits into `counts[digit, thread]`."""
    comptime assert keys.flat_rank == 1
    comptime assert counts.flat_rank == 2
    var tid = thread_idx.x
    comptime for d in range(RADIX):
        counts[d, tid] = 0
    var first = block_idx.x * RADIX_EPB + tid * RADIX_EPT
    var end = min(first + RADIX_EPT, Int(keys.dim[0]()))
    for i in range(first, end):
        counts[_digit(keys[i], shift), tid] += 1
    barrier()


def radix_histogram(
    keys: ImmTileTensor[KDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    hist: MutTileTensor[IDTYPE, LayoutHist, MutUnsafeUntrackedOrigin],
    shift: Int32,
):
    """Count digit occurrences per block."""
    comptime assert hist.flat_rank == 2
    var counts = stack_allocation[IDTYPE, address_space=AddressSpace.shared](
        layout_thread_counts
    )
    comptime assert counts.flat_rank == 2
    _count_digits(keys, counts, shift)

    # One thread per digit folds that digit's per-thread counts together.
    var digit = thread_idx.x
    if digit < RADIX:
        var acc: Int32 = 0
        for t in range(RADIX_TPB):
            acc += counts[digit, t]
        hist[digit, block_idx.x] = acc


def radix_scatter(
    keys_in: ImmTileTensor[KDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    vals_in: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    keys_out: MutTileTensor[KDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    vals_out: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    hist_offsets: ImmTileTensor[IDTYPE, LayoutHist, ImmUnsafeUntrackedOrigin],
    shift: Int32,
):
    """Place each element at its final position for this digit pass.

    Stability -- which LSD radix requires to be correct at all -- comes from
    summing three offsets that are all in order: the scanned per-(digit, block)
    base, this thread's slot within the block's run of that digit, and a
    running count over the thread's own elements, which it walks in order.
    """
    comptime assert keys_in.flat_rank == 1
    comptime assert vals_in.flat_rank == 1
    comptime assert keys_out.flat_rank == 1
    comptime assert vals_out.flat_rank == 1
    comptime assert hist_offsets.flat_rank == 2
    var counts = stack_allocation[IDTYPE, address_space=AddressSpace.shared](
        layout_thread_counts
    )
    comptime assert counts.flat_rank == 2
    _count_digits(keys_in, counts, shift)

    # Exclusive scan across threads, within each digit row.
    var tid = thread_idx.x
    if tid < RADIX:
        var run: Int32 = 0
        for t in range(RADIX_TPB):
            var count: Int32 = counts[tid, t]
            counts[tid, t] = run
            run += count
    barrier()

    var seen = SIMD[IDTYPE, RADIX](0)
    var first = block_idx.x * RADIX_EPB + tid * RADIX_EPT
    var end = min(first + RADIX_EPT, Int(keys_in.dim[0]()))
    for i in range(first, end):
        var key: UInt64 = keys_in[i]
        var digit = _digit(key, shift)
        var base: Int32 = hist_offsets[digit, block_idx.x]
        var pos = Int(base + counts[digit, tid] + seen[digit])
        keys_out[pos] = key
        vals_out[pos] = vals_in[i]
        seen[digit] += 1


def radix_sort_pairs(
    ctx: DeviceContext,
    mut keys: DeviceBuffer[KDTYPE],
    mut vals: DeviceBuffer[IDTYPE],
    key_bits: Int,
) raises:
    """Sort pairs ascending by the low `key_bits` bits of the key, in place.

    Each pass scatters into a second pair of buffers and swaps, so `keys` and
    `vals` may name different device memory afterwards: create tensor views
    after the call, not before.
    """
    var n = len(keys)
    if len(vals) != n:
        raise Error("radix sort: key and value counts differ")
    var n_blocks = ceildiv(n, RADIX_EPB)
    var hist_size = RADIX * n_blocks
    var keys_alt = ctx.enqueue_create_buffer[KDTYPE](n)
    var vals_alt = ctx.enqueue_create_buffer[IDTYPE](n)
    var hist = ctx.enqueue_create_buffer[IDTYPE](hist_size)
    var hist_offsets = ctx.enqueue_create_buffer[IDTYPE](hist_size)
    var scan = PrefixSum(ctx, hist_size)

    for digit in range(ceildiv(key_bits, RADIX_BITS)):
        var shift = Int32(digit * RADIX_BITS)
        ctx.enqueue_function[radix_histogram](
            TileTensor(keys, row_major(n)).as_imm(),
            TileTensor(hist, row_major(Idx[RADIX], n_blocks)),
            shift,
            grid_dim=n_blocks,
            block_dim=RADIX_TPB,
        )
        scan.run(ctx, hist, hist_offsets)
        ctx.enqueue_function[radix_scatter](
            TileTensor(keys, row_major(n)).as_imm(),
            TileTensor(vals, row_major(n)).as_imm(),
            TileTensor(keys_alt, row_major(n)),
            TileTensor(vals_alt, row_major(n)),
            TileTensor(hist_offsets, row_major(Idx[RADIX], n_blocks)).as_imm(),
            shift,
            grid_dim=n_blocks,
            block_dim=RADIX_TPB,
        )
        swap(keys, keys_alt)
        swap(vals, vals_alt)
