"""Check the prefix sum and the radix sort against serial host versions.

The sizes sit on either side of every block boundary, and past the
1,048,576 elements that two levels of 1,024 can cover.
"""

from std.sys import has_accelerator
from max.gpu.host import DeviceContext

from device_scene import GUARD
from gsplat_kernels.config import COUNT_MAX, IDTYPE
from gsplat_kernels.optim import upload
from gsplat_kernels.scan import SCAN_BLOCK, PrefixSum
from gsplat_kernels.sort import RADIX_EPB, radix_sort_pairs
from scene import rnd


def check_scan(ctx: DeviceContext, n: Int) raises:
    var values = List[Int32](capacity=n)
    for i in range(n):
        values.append(Int32(1000.0 * rnd(i, 1)))
    var out = ctx.enqueue_create_buffer[IDTYPE](n + GUARD)
    out.enqueue_fill(-1)
    var scan = PrefixSum(ctx, n)
    scan.run(ctx, upload(ctx, values), out)
    var total = scan.total(ctx)

    var running = 0
    with out.map_to_host() as got:
        for i in range(n):
            if Int(got[i]) != running:
                raise Error(t"scan of {n}: wrong offset at {i}")
            running += Int(values[i])
        for i in range(n, n + GUARD):
            if got[i] != -1:
                raise Error(t"scan of {n}: wrote past the end")
    if total != running:
        raise Error(t"scan of {n}: total {total}, expected {running}")
    print("  scan", n, "in", len(scan.sums), "levels")


def check_scan_overflow(ctx: DeviceContext, excess: Int32) raises -> Bool:
    """Whether `total` rejects values summing to COUNT_MAX - 1 + excess."""
    var n = 3 * SCAN_BLOCK
    var values = List[Int32](length=n, fill=0)
    values[5] = COUNT_MAX // 2
    values[SCAN_BLOCK + 7] = COUNT_MAX - 1 - COUNT_MAX // 2
    values[n - 1] = excess
    var out = ctx.enqueue_create_buffer[IDTYPE](n)
    var scan = PrefixSum(ctx, n)
    scan.run(ctx, upload(ctx, values), out)
    try:
        _ = scan.total(ctx)
        return False
    except:
        return True


def check_sort(ctx: DeviceContext, n: Int, key_bits: Int) raises:
    """Values are the original positions, so equal keys expose instability."""
    var mask = (
        UInt64(1) << UInt64(key_bits)
    ) - 1 if key_bits < 64 else ~UInt64(0)
    var keys = List[UInt64](capacity=n)
    var vals = List[Int32](capacity=n)
    for i in range(n):
        # Every seventh key repeats its neighbour.
        var x = UInt64(i - 1 if i % 7 == 6 else i) * 0x9E3779B97F4A7C15
        keys.append((x ^ (x >> 29)) & mask)
        vals.append(Int32(i))
    var keys_buf = upload(ctx, keys)
    var vals_buf = upload(ctx, vals)
    radix_sort_pairs(ctx, keys_buf, vals_buf, key_bits)

    # Sorted, stable, and a permutation of what went in: that is unique.
    var seen = List[Bool](length=n, fill=False)
    with keys_buf.map_to_host() as k, vals_buf.map_to_host() as v:
        for i in range(n):
            var source = Int(v[i])
            if source < 0 or source >= n or seen[source]:
                raise Error(t"sort of {n}: not a permutation at {i}")
            seen[source] = True
            if k[i] != keys[source]:
                raise Error(t"sort of {n}: key and value separated at {i}")
            if i > 0 and (
                k[i] < k[i - 1] or (k[i] == k[i - 1] and v[i] < v[i - 1])
            ):
                raise Error(t"sort of {n}: out of order at {i}")
    print("  sort", n, "by", key_bits, "bits")


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()

    comptime two_levels = SCAN_BLOCK * SCAN_BLOCK
    var scan_sizes: List[Int] = [
        1,
        13,
        SCAN_BLOCK - 1,
        SCAN_BLOCK,
        SCAN_BLOCK + 1,
        two_levels - 1,
        two_levels,
        two_levels + 1,
        3000017,
    ]
    for n in scan_sizes:
        check_scan(ctx, n)

    # The largest total that fits is accepted; one more is reported.
    if check_scan_overflow(ctx, 0) or not check_scan_overflow(ctx, 1):
        raise Error("scan: wrong overflow boundary")
    if not check_scan_overflow(ctx, COUNT_MAX):
        raise Error("scan: a wrapped total was not reported")
    print("  scan reports int32 overflow")

    var sort_sizes: List[Int] = [
        1,
        13,
        RADIX_EPB - 1,
        RADIX_EPB,
        RADIX_EPB + 1,
        two_levels + 1,
    ]
    for n in sort_sizes:
        check_sort(ctx, n, 44)  # an odd number of passes, so the buffers swap
    check_sort(ctx, 5003, 3)
    check_sort(ctx, 5003, 32)
    check_sort(ctx, 5003, 64)
    print("PASS: prefix sum and radix sort match the serial host versions")
