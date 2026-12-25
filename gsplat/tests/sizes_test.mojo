"""Check that image size, camera count and gaussian count are free to vary.

None of this needs a reference renderer, because changing a size must not
change the pixels that remain:

  1. an image equals the top-left crop of a larger one, including sizes that
     do not divide into whole tiles
  2. several cameras rendered together equal each camera rendered alone
  3. adding more than a million gaussians on the right of the frame leaves the
     left of it untouched
  4. a view of nothing is empty

`DeviceScene.render` also checks that every pixel is written and nothing past
the end of the image is. `forward_test` checks the pixel values themselves.
"""

from std.sys import has_accelerator
from max.gpu.host import DeviceContext

from device_scene import DeviceScene, Image
from gsplat_kernels.config import CDIM, TILE
from gsplat_kernels.scan import SCAN_BLOCK
from gsplat_kernels.vec import Vec3
from scene import (
    FOCAL,
    HostScene,
    intrinsics,
    rnd,
    spread_scene,
    view_matrix,
    view_rot,
    view_trans,
)

comptime N_GAUSS = 160
comptime N_FILLER = 1500000
comptime CX: Float32 = 512.5
comptime CY: Float32 = 384.5

# Puts the scene over the top-left corner, so that small crops have content.
comptime CORNER_CX: Float32 = 100.5
comptime CORNER_CY: Float32 = 60.5


def on_device(
    ctx: DeviceContext,
    host: HostScene,
    viewmats: List[Float32],
    ks: List[Float32],
) raises -> DeviceScene:
    """Every camera sees the same colours and opacities."""
    var colors: List[Float32] = []
    var opacities: List[Float32] = []
    for _ in range(len(viewmats) // 16):
        colors.extend(host.colors.copy())
        opacities.extend(host.opacities.copy())
    return DeviceScene(
        ctx,
        host.means,
        host.quats,
        host.scales,
        colors,
        opacities,
        viewmats,
        ks,
    )


def differing(
    a: Image, b: Image, width: Int, height: Int, camera: Int = 0
) -> Int:
    """Values that differ between image `camera` of `a` and the first of `b`,
    over their common top-left corner."""
    var count = 0
    for y in range(height):
        for x in range(width):
            var pa = (camera * a.height + y) * a.width + x
            var pb = y * b.width + x
            count += Int(a.alphas[pa] != b.alphas[pb])
            comptime for k in range(CDIM):
                count += Int(a.colors[pa * CDIM + k] != b.colors[pb * CDIM + k])
    return count


def lit(image: Image, x0: Int, x1: Int) -> Int:
    """Pixels of the first camera's columns x0..x1 with any coverage."""
    var count = 0
    for y in range(image.height):
        for x in range(x0, x1):
            count += Int(image.alphas[y * image.width + x] > 0.0)
    return count


def check(what: String, ok: Bool) raises:
    if not ok:
        raise Error(t"FAIL: {what}")
    print("  ok:", what)


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    var ctx = DeviceContext()
    var host = spread_scene(N_GAUSS)
    var view = view_matrix()
    var ks = intrinsics(FOCAL, CORNER_CX, CORNER_CY)
    var scene = on_device(ctx, host, view, ks)

    # 1080 is not a multiple of the tile size.
    var full = scene.render(ctx, 1920, 1080)
    var sizes: List[Tuple[Int, Int]] = [
        (1, 1),
        (TILE, TILE),
        (TILE + 1, TILE - 1),
        (333, 217),
        (1024, 768),
    ]
    for size in sizes:
        var width, height = size
        var image = scene.render(ctx, width, height)
        check(
            String(t"{width} x {height} is a crop of 1920 x 1080"),
            differing(image, full, width, height) == 0
            and lit(image, 0, width) > 0,
        )

    # Three cameras: the original, one pushed sideways and in, one zoomed.
    var moved = view.copy()
    moved[3] += 0.4
    moved[11] -= 0.5
    var zoomed = intrinsics(2.0 * FOCAL, 170.0, 100.0)
    var views = view.copy()
    views.extend(moved.copy())
    views.extend(view.copy())
    var all_ks = ks.copy()
    all_ks.extend(ks.copy())
    all_ks.extend(zoomed.copy())
    var together = on_device(ctx, host, views, all_ks).render(ctx, 333, 217)
    for camera in range(3):
        var alone = on_device(
            ctx,
            host,
            List(views[camera * 16 : (camera + 1) * 16]),
            List(all_ks[camera * 9 : (camera + 1) * 9]),
        ).render(ctx, 333, 217)
        check(
            String(t"camera {camera} of 3 matches rendering it alone"),
            differing(together, alone, 333, 217, camera) == 0
            and lit(alone, 0, 333) > 10000,
        )

    # The scene's gaussians are spread through the whole index range, so their
    # offsets come from every part of the prefix sum.
    var crowd = HostScene()
    comptime every = N_FILLER // N_GAUSS
    for i in range(N_FILLER):
        if i % every == 0 and i // every < N_GAUSS:
            crowd.add_spread(i // every, N_GAUSS)
        # A few pixels across, between columns 700 and 1000. The R2 sequence
        # covers that area evenly; `rnd` would repeat after 100,003 points.
        var u = Float32(Float64(i) * 0.7548776662466927 % 1.0)
        var v = Float32(Float64(i) * 0.5698402909980532 % 1.0)
        var z = 4.0 + rnd(i, 1)
        var cam = Vec3(
            (700.0 + 300.0 * u - CX) / FOCAL * z - view_trans(0),
            (20.0 + 700.0 * v - CY) / FOCAL * z - view_trans(1),
            z - view_trans(2),
        )
        var world = Vec3()
        for r in range(3):
            for c in range(3):
                world[c] = world[c] + view_rot(r, c) * cam[r]
        crowd.add_isotropic(world, 0.004, 0.5, Vec3(0.2, 0.5, 0.8))
    ks = intrinsics(FOCAL, CX, CY)
    var base = on_device(ctx, host, view, ks).render(ctx, 1024, 768)
    var big = on_device(ctx, crowd, view, ks)
    var n_isects = big.bin(ctx, 1024, 768).n_isects
    print("  ", big.n, "gaussians,", n_isects, "tile intersections")
    var crowded = big.render(ctx, 1024, 768)
    check(
        "both counts pass the old 1,048,576 ceiling",
        min(big.n, n_isects) > SCAN_BLOCK * SCAN_BLOCK,
    )
    print("   lit: left", lit(base, 0, 640), "right", lit(crowded, 710, 990))
    check(
        "the crowd leaves the left of the image unchanged",
        differing(crowded, base, 640, 768) == 0 and lit(base, 0, 640) > 50000,
    )
    # 280 columns by the 700 rows the crowd covers.
    check(
        "the crowd covers the right",
        lit(crowded, 710, 990) > 280 * 700 * 99 // 100,
    )

    # Turned to face the other way, everything is behind the camera.
    var away = view.copy()
    for i in range(4):
        away[i] = -away[i]
        away[8 + i] = -away[8 + i]
    var empty = on_device(ctx, host, away, ks).render(ctx, 333, 217)
    check("a view of nothing is empty", lit(empty, 0, 333) == 0)

    print("PASS: image, camera and gaussian counts are free to vary")
