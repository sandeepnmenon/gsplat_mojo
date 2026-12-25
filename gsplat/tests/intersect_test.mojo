"""Exact verification of the tile-intersection and depth-sort stage.

Bins the spread scene on the device, then rebuilds the expected result
serially on the host and compares:

  * total intersection count
  * `tile_offsets` for every tile, entry by entry
  * the gaussians listed for every tile: each belongs there, none repeats, and
    the count is right, so none is missing
  * that depths are non-decreasing inside each tile's run, and that every key
    carries its own tile

The host side recomputes each tile footprint from the float64 projection in
`refmath.mojo`. What is being checked here is the binning, scan, emit, sort and
run-boundary logic, which is where the parallelism lives; `forward_test` checks
the projection itself.
"""

from std.math import ceil, ceildiv, floor, log, sqrt
from std.sys import has_accelerator
from max.gpu.host import DeviceContext

from device_scene import DeviceScene
from gsplat_kernels.config import MIN_ALPHA, TILE
from refmath import project_splat
from scene import FOCAL, HostScene, intrinsics, spread_scene, view_matrix

# Enough gaussians that the sort spans several radix blocks.
comptime N_GAUSS = 160
comptime WIDTH = 1024
comptime HEIGHT = 768
comptime CX = Float32(WIDTH) * 0.5 + 0.5
comptime CY = Float32(HEIGHT) * 0.5 + 0.5
comptime N_TILES_X = ceildiv(WIDTH, TILE)
comptime N_TILES_Y = ceildiv(HEIGHT, TILE)
comptime N_TILES = N_TILES_X * N_TILES_Y


def ref_bbox(
    scene: HostScene, g: Int, view: List[Float32], ks: List[Float32]
) -> Tuple[Int, Int, Int, Int]:
    """Tiles (x0, y0, x1, y1) covering the box around the ellipse on which the
    gaussian's opacity falls to MIN_ALPHA. Every gaussian here has one."""
    var splat = project_splat(scene, g, view, ks, WIDTH, HEIGHT)
    var sigmas = sqrt(
        2.0 * log(Float64(scene.opacities[g]) / Float64(MIN_ALPHA))
    )
    var rx = ceil(sigmas * sqrt(splat.var_x))
    var ry = ceil(sigmas * sqrt(splat.var_y))
    return (
        max(Int(floor((splat.x - rx) / TILE)), 0),
        max(Int(floor((splat.y - ry) / TILE)), 0),
        min(Int(ceil((splat.x + rx) / TILE)), N_TILES_X),
        min(Int(ceil((splat.y + ry) / TILE)), N_TILES_Y),
    )


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()
    var host = spread_scene(N_GAUSS)
    var view = view_matrix()
    var ks = intrinsics(FOCAL, CX, CY)
    var scene = DeviceScene(ctx, host, view, ks)
    var bins = scene.bin(ctx, WIDTH, HEIGHT)
    ctx.synchronize()

    # ---- host reference --------------------------------------------------
    var ref_counts = List[Int](length=N_TILES, fill=0)
    var boxes = List[Tuple[Int, Int, Int, Int]]()
    var ref_total = 0
    for g in range(N_GAUSS):
        var box = ref_bbox(host, g, view, ks)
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
