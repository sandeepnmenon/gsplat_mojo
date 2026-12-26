"""Self-checking render of the forward pass, in four phases.

  1. isotropic gaussians on the optical axis, identity camera, every tile
     given every gaussian -- checked against a closed form
  2. rotated / anisotropic / off-axis gaussians and a moved camera, still
     every tile given every gaussian -- checked against the float64 reference
     in `refmath.mojo`
  3. the same scene as 2, but with tiles and depth order from the real
     intersection stage -- checked against the phase 2 image, which is the
     brute-force answer
  4. gaussians that strain the projection: centred far outside the view, very
     long and thin, next to the camera, smaller than a pixel, or opaque

Phase 1 pins the maths, phase 2 covers the rotation/anisotropy/pose paths that
phase 1 leaves on the identity path, and phase 3 shows the culling drops only
gaussians that could not have changed the image.
"""

from std.math import ceildiv, exp
from std.sys import has_accelerator
from max.gpu.host import DeviceContext

from device_scene import DeviceScene, upload
from gsplat_kernels.config import (
    CDIM,
    DTYPE,
    MAX_ALPHA,
    MIN_ALPHA,
    SPLAT_BLUR,
    TILE,
    T_EPS,
)
from gsplat_kernels.vec import Vec3, Vec4
from refmath import HostImage, project_splat
from scene import (
    FOCAL,
    HostScene,
    axis_opacity,
    axis_scale,
    axis_z,
    gauss_color,
    intrinsics,
    spread_scene,
    view_matrix,
)

comptime N_GAUSS = 24
comptime IMG_W = 1024
comptime IMG_H = 768
comptime N_TILES_X = ceildiv(IMG_W, TILE)
comptime N_TILES_Y = ceildiv(IMG_H, TILE)
comptime N_TILES = N_TILES_X * N_TILES_Y

# The principal point is half a pixel off centre so that one pixel centre lies
# exactly on the optical axis, where the falloff is exactly 1.
comptime CX = Float32(IMG_W) * 0.5 + 0.5
comptime CY = Float32(IMG_H) * 0.5 + 0.5

comptime BG = SIMD[DTYPE, 4](0.1, 0.15, 0.2, 0.0)
comptime MASKED_TILE = 0  # one tile forced invisible, to cover the mask path
comptime TOL: Float32 = 1e-4


def every_tile(order: List[Int]) -> Tuple[List[Int32], List[Int32]]:
    """Tile lists that hand every tile every gaussian: (offsets, ids)."""
    var offsets: List[Int32] = [0]
    var ids: List[Int32] = []
    for t in range(N_TILES):
        for g in order:
            ids.append(Int32(g))
        offsets.append(Int32((t + 1) * len(order)))
    return (offsets^, ids^)


def closed_form(x: Int, y: Int) -> Tuple[SIMD[DTYPE, 4], Float32]:
    """Colour and alpha of the phase 1 scene at a pixel.

    On the axis an isotropic gaussian projects to a circle of variance
    (focal * scale / z)^2, plus the blur.
    """
    if (y // TILE) * N_TILES_X + x // TILE == MASKED_TILE:
        return (BG, Float32(0.0))
    var dx = Float32(x) + 0.5 - CX
    var dy = Float32(y) + 0.5 - CY
    var color = SIMD[DTYPE, 4](0.0)
    var transmittance: Float32 = 1.0
    for g in range(N_GAUSS):
        var sigma = FOCAL * axis_scale(g) / axis_z(g)
        var variance = sigma * sigma + SPLAT_BLUR
        var alpha = min(
            MAX_ALPHA,
            axis_opacity(g) * exp(-0.5 * (dx * dx + dy * dy) / variance),
        )
        if alpha < MIN_ALPHA:
            continue
        var next = transmittance * (1.0 - alpha)
        if next <= T_EPS:
            break
        for k in range(CDIM):
            color[k] += alpha * transmittance * gauss_color(g, k)
        transmittance = next
    return (color + transmittance * BG, 1.0 - transmittance)


def hard_scene() -> HostScene:
    """Seen by an identity camera with a 1024 x 768 view."""
    var scene = HostScene()
    var red = Vec3(0.9, 0.2, 0.1)
    var green = Vec3(0.1, 0.8, 0.3)
    var blue = Vec3(0.2, 0.3, 0.9)
    # Centred beyond the point where the Jacobian stops following, on each
    # side, but wide enough to reach into the view.
    scene.add_isotropic(Vec3(-3.4, 0.2, 2.0), 0.8, 0.6, red)
    scene.add_isotropic(Vec3(3.6, -0.3, 2.2), 0.9, 0.5, green)
    scene.add_isotropic(Vec3(0.3, -3.0, 2.1), 0.8, 0.4, blue)
    scene.add_isotropic(Vec3(-0.2, 3.1, 2.3), 0.9, 0.7, red)
    # A needle, turned 30 degrees in the image and tilted into it.
    scene.add(
        Vec3(0.1, 0.1, 4.0),
        Vec4(0.12, 0.05, 0.2571, 0.9576),
        Vec3(1.5, 0.002, 0.002),
        0.95,
        green,
    )
    # Just past the near plane, and just before it.
    scene.add_isotropic(Vec3(0.05, 0.03, 0.21), 0.02, 0.3, blue)
    scene.add_isotropic(Vec3(0.0, 0.0, 0.19), 0.02, 0.9, red)
    # Far smaller than a pixel, and a stack opaque enough to saturate.
    scene.add_isotropic(Vec3(-0.6, -0.4, 3.0), 0.00001, 0.9, green)
    for i in range(6):
        scene.add_isotropic(
            Vec3(0.7, 0.4, 3.0 + 0.1 * Float32(i)), 0.1, 1.0, blue
        )
    # Too faint to draw at all.
    scene.add_isotropic(Vec3(0.0, 0.0, 3.0), 0.5, 0.003, red)
    return scene^


def main() raises:
    comptime assert has_accelerator(), "gsplat forward pass requires a GPU"
    var ctx = DeviceContext()
    var background: List[Float32] = [BG[0], BG[1], BG[2]]
    var ks = intrinsics(FOCAL, CX, CY)
    var identity = List[Float32](length=16, fill=0.0)
    for i in range(4):
        identity[i * 5] = 1.0

    # ---- phase 1: isotropic, on-axis, identity camera ---------------------
    var axis = HostScene()
    var order: List[Int] = []
    for g in range(N_GAUSS):
        axis.add_isotropic(
            Vec3(0.0, 0.0, axis_z(g)),
            axis_scale(g),
            axis_opacity(g),
            Vec3(gauss_color(g, 0), gauss_color(g, 1), gauss_color(g, 2)),
        )
        order.append(g)  # index order is already front to back here
    var axis_scene = DeviceScene(ctx, axis, identity, ks)
    var masks = List[Int32](length=N_TILES, fill=1)
    masks[MASKED_TILE] = 0
    var offsets1, ids1 = every_tile(order)
    var image1 = axis_scene.rasterize(
        ctx,
        axis_scene.bin(ctx, IMG_W, IMG_H),
        background,
        masks,
        upload(ctx, offsets1),
        upload(ctx, ids1),
        IMG_W,
        IMG_H,
    )
    var worst: Float32 = 0.0
    var lit = 0
    for y in range(IMG_H):
        for x in range(IMG_W):
            var p = y * IMG_W + x
            var color, alpha = closed_form(x, y)
            lit += Int(alpha > 0.0)
            worst = max(worst, abs(image1.alphas[p] - alpha))
            for k in range(CDIM):
                worst = max(worst, abs(image1.colors[p * CDIM + k] - color[k]))
    print("  closed form:", lit, "px lit | max error", worst)
    if worst > TOL or lit == 0:
        raise Error("FAIL: phase 1 does not match the closed form")

    # ---- phase 2: rotated, anisotropic, off-axis, camera moved ------------
    var view = view_matrix()
    var spread = spread_scene(N_GAUSS)
    var scene = DeviceScene(ctx, spread, view, ks)
    var depths: List[Float64] = []
    for g in range(N_GAUSS):
        depths.append(project_splat(spread, g, view, ks, IMG_W, IMG_H).z)
    for i in range(1, N_GAUSS):  # insertion sort, front to back
        var j = i
        while j > 0 and depths[order[j - 1]] > depths[order[j]]:
            order.swap_elements(j - 1, j)
            j -= 1
    masks[MASKED_TILE] = 1
    var offsets2, ids2 = every_tile(order)
    var bins = scene.bin(ctx, IMG_W, IMG_H)
    var image2 = scene.rasterize(
        ctx,
        bins,
        background,
        masks,
        upload(ctx, offsets2),
        upload(ctx, ids2),
        IMG_W,
        IMG_H,
    )
    HostImage(spread, view, ks, IMG_W, IMG_H, background).check(
        "spread scene, every tile given every gaussian", image2, Float64(TOL)
    )

    # ---- phase 3: the same, through the real tile lists -------------------
    var image3 = scene.rasterize(
        ctx,
        bins,
        background,
        masks,
        bins.tile_offsets,
        bins.ids,
        IMG_W,
        IMG_H,
    )
    var differing = 0
    for i in range(len(image2.alphas)):
        differing += Int(image3.alphas[i] != image2.alphas[i])
    for i in range(len(image2.colors)):
        differing += Int(image3.colors[i] != image2.colors[i])
    print(
        t"  real tile lists: {bins.n_isects} intersections instead of"
        t" {N_TILES * N_GAUSS} | {differing} values differ"
    )
    if differing != 0:
        raise Error("FAIL: culling changed the image")

    # ---- phase 4: gaussians that strain the projection --------------------
    var hard = hard_scene()
    HostImage(hard, identity, ks, IMG_W, IMG_H, [0.0, 0.0, 0.0]).check(
        "hard cases",
        DeviceScene(ctx, hard, identity, ks).render(ctx, IMG_W, IMG_H),
        Float64(TOL),
    )
    print("PASS: the forward pass matches its independent references")
