"""Exact verification of the tile-intersection and depth-sort stage.

Bins the spread scene on the device, then rebuilds the expected result
serially on the host and compares:

  * total intersection count
  * `tile_offsets` for every tile, entry by entry
  * the gaussians listed for every tile: each belongs there, none repeats, and
    the count is right, so none is missing
  * that depths are non-decreasing inside each tile's run, and that every key
    carries its own tile

The host side recomputes the tile footprint independently of the device
kernel, but does reuse `Mat3`/`quat_to_rotmat` for the covariance, since
`forward_test` already pins those against a scalar reference. What is being
checked here is the binning, scan, emit, sort and run-boundary logic, which is
where the parallelism lives.
"""

from std.math import ceildiv, log, sqrt
from std.sys import has_accelerator
from max.gpu.host import DeviceContext

from device_scene import DeviceScene
from gsplat_kernels.config import MIN_ALPHA, TILE, Z_NEAR
from gsplat_kernels.intersect import SPLAT_DILATION
from gsplat_kernels.utils_t import Mat3, matmul3x3, quat_to_rotmat, transpose
from gsplat_kernels.vec import Vec3, Vec4
from scene import (
    FOCAL,
    intrinsics,
    spread_mean,
    spread_opacity,
    spread_quat,
    spread_quat_norm,
    spread_scale,
    spread_scene,
    view_matrix,
    view_rot,
    view_trans,
)

# Enough gaussians that the sort spans several radix blocks.
comptime N_GAUSS = 160
comptime WIDTH = 1024
comptime HEIGHT = 768
comptime CX = Float32(WIDTH) * 0.5 + 0.5
comptime CY = Float32(HEIGHT) * 0.5 + 0.5
comptime N_TILES_X = ceildiv(WIDTH, TILE)
comptime N_TILES_Y = ceildiv(HEIGHT, TILE)
comptime N_TILES = N_TILES_X * N_TILES_Y


def ref_bbox(g: Int, n_total: Int) -> Tuple[Int, Int, Int, Int, Float32]:
    """Host recomputation of one gaussian's tile bbox. Returns (x0,y0,x1,y1,z);
    an empty box (x1<=x0) means the gaussian is culled."""
    var rv = Mat3()
    comptime for r in range(3):
        comptime for c in range(3):
            rv[r, c] = view_rot(r, c)
    var tv = Vec3(view_trans(0), view_trans(1), view_trans(2))
    var mean = Vec3(
        spread_mean(g, 0, n_total),
        spread_mean(g, 1, n_total),
        spread_mean(g, 2, n_total),
    )
    var pc = rv * mean + tv
    var z = pc[2]
    if z < Z_NEAR:
        return (0, 0, 0, 0, Float32(0.0))

    var opacity = spread_opacity(g)
    var ratio = opacity / MIN_ALPHA
    if ratio <= 1.0:
        return (0, 0, 0, 0, Float32(0.0))
    var kappa = sqrt(2.0 * log(ratio))

    var qn = spread_quat_norm(g)
    var quat = Vec4(
        spread_quat(g, 0) / qn,
        spread_quat(g, 1) / qn,
        spread_quat(g, 2) / qn,
        spread_quat(g, 3) / qn,
    )
    var rot = quat_to_rotmat(quat)
    var ssq = Mat3.diagonal(
        spread_scale(g, 0) * spread_scale(g, 0),
        spread_scale(g, 1) * spread_scale(g, 1),
        spread_scale(g, 2) * spread_scale(g, 2),
    )
    var cov_cam = matmul3x3(
        matmul3x3(rv, matmul3x3(matmul3x3(rot, ssq), transpose(rot))),
        transpose(rv),
    )

    var inv_z = 1.0 / z
    var j00 = FOCAL * inv_z
    var j02 = -FOCAL * pc[0] * inv_z * inv_z
    var j11 = FOCAL * inv_z
    var j12 = -FOCAL * pc[1] * inv_z * inv_z
    var jr0 = Vec3(j00, 0.0, j02)
    var jr1 = Vec3(0.0, j11, j12)
    var a = jr0.dot(cov_cam * jr0) + SPLAT_DILATION
    var b = jr0.dot(cov_cam * jr1)
    var c2 = jr1.dot(cov_cam * jr1) + SPLAT_DILATION

    var mid = 0.5 * (a + c2)
    var disc = mid * mid - (a * c2 - b * b)
    if disc < 0.0:
        disc = 0.0
    var lam = mid + sqrt(disc)
    if lam <= 0.0:
        return (0, 0, 0, 0, Float32(0.0))
    var radius = kappa * sqrt(lam)

    var sx = FOCAL * pc[0] * inv_z + CX
    var sy = FOCAL * pc[1] * inv_z + CY

    var x0 = Int((sx - radius) / Float32(TILE))
    var x1 = Int(ceildiv(sx + radius, Float32(TILE)))
    var y0 = Int((sy - radius) / Float32(TILE))
    var y1 = Int(ceildiv(sy + radius, Float32(TILE)))
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > N_TILES_X:
        x1 = N_TILES_X
    if y1 > N_TILES_Y:
        y1 = N_TILES_Y
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0, 0, Float32(0.0))
    return (x0, y0, x1, y1, z)


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()
    var host = spread_scene(N_GAUSS)
    var scene = DeviceScene(
        ctx,
        host.means,
        host.quats,
        host.scales,
        host.colors,
        host.opacities,
        view_matrix(),
        intrinsics(FOCAL, CX, CY),
    )
    var bins = scene.bin(ctx, WIDTH, HEIGHT)
    ctx.synchronize()

    # ---- host reference --------------------------------------------------
    var ref_counts = List[Int](length=N_TILES, fill=0)
    var boxes = List[Tuple[Int, Int, Int, Int, Float32]]()
    var ref_total = 0
    for g in range(N_GAUSS):
        var box = ref_bbox(g, N_GAUSS)
        for ty in range(box[1], box[3]):
            for tx in range(box[0], box[2]):
                ref_counts[ty * N_TILES_X + tx] += 1
                ref_total += 1
        boxes.append(box)
    print("intersections:", bins.n_isects, "| host reference:", ref_total)

    var bad_offsets = 0
    var bad_members = 0
    var bad_order = 0
    var nonempty = 0
    var last_tile = List[Int](length=N_GAUSS, fill=-1)  # where g last appeared
    with bins.keys.map_to_host() as keys, bins.ids.map_to_host() as ids:
        with bins.tile_offsets.map_to_host() as offsets:
            var running = 0
            for t in range(N_TILES):
                var start = Int(offsets[t])
                var end = Int(offsets[t + 1])
                if start != running or end != running + ref_counts[t]:
                    bad_offsets += 1
                running += ref_counts[t]
                if end > start:
                    nonempty += 1
                var ty, tx = divmod(t, N_TILES_X)
                for i in range(start, end):
                    var g = Int(ids[i])
                    ref box = boxes[g]
                    if (
                        last_tile[g] == t
                        or not box[0] <= tx < box[2]
                        or not box[1] <= ty < box[3]
                    ):
                        bad_members += 1
                    last_tile[g] = t
                    if Int(keys[i] >> 32) != t:
                        bad_order += 1
                    if i > start and keys[i] < keys[i - 1]:
                        bad_order += 1

    print("tiles with gaussians:", nonempty, "of", N_TILES)
    print(
        "mismatches — offsets:",
        bad_offsets,
        "| tile membership:",
        bad_members,
        "| ordering:",
        bad_order,
    )
    if (
        bins.n_isects != ref_total
        or bad_offsets + bad_members + bad_order != 0
        or nonempty == 0
    ):
        raise Error("FAIL: intersection stage disagrees with the reference")
    print("PASS: binning and depth order match the host reference")
