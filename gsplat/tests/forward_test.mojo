"""Self-checking render of the forward rasterizer, in three phases.

  1. isotropic gaussians on the optical axis, identity camera, every tile
     given every gaussian -- checked against a closed form
  2. rotated / anisotropic / off-axis gaussians and a moved camera, still
     every tile given every gaussian -- checked against `_ref_rho2`, a scalar
     reference written from the definitions
  3. the same scene as 2, but with tiles and depth order computed by the real
     intersection stage -- checked against the phase 2 image, which is the
     brute-force answer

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
    T_EPS,
    TILE,
)
from gsplat_kernels.vec import Vec3
from refmath import _ref_rho2
from scene import (
    FOCAL,
    HostScene,
    axis_opacity,
    axis_scale,
    axis_z,
    gauss_color,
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

comptime N_GAUSS = 24
comptime IMG_W = 1024
comptime IMG_H = 768
comptime N_TILES_X = ceildiv(IMG_W, TILE)
comptime N_TILES_Y = ceildiv(IMG_H, TILE)
comptime N_TILES = N_TILES_X * N_TILES_Y

# The principal point is half a pixel off centre so that one pixel centre lies
# exactly on the optical axis; otherwise rho^2 never reaches 0.
comptime CX = Float32(IMG_W) * 0.5 + 0.5
comptime CY = Float32(IMG_H) * 0.5 + 0.5

comptime BG = SIMD[DTYPE, 4](0.1, 0.15, 0.2, 0.0)
comptime MASKED_TILE = 0  # one tile forced invisible, to cover the mask path
comptime TOL: Float32 = 2e-4  # GPU vs host exp() disagree in the last bits


def every_tile(order: List[Int]) -> Tuple[List[Int32], List[Int32]]:
    """Tile lists that hand every tile every gaussian: (offsets, ids)."""
    var offsets: List[Int32] = [0]
    var ids: List[Int32] = []
    for t in range(N_TILES):
        for g in order:
            ids.append(Int32(g))
        offsets.append(Int32((t + 1) * len(order)))
    return (offsets^, ids^)


def main() raises:
    comptime assert has_accelerator(), "gsplat forward pass requires a GPU"
    comptime n_gauss = N_GAUSS
    comptime n_brute = N_TILES * N_GAUSS
    var ctx = DeviceContext()
    var background: List[Float32] = [BG[0], BG[1], BG[2]]
    var ks = intrinsics(FOCAL, CX, CY)
    print(
        t"render {IMG_W} x {IMG_H} | {N_GAUSS} gaussians |"
        t" {N_TILES_X} x {N_TILES_Y} tiles"
    )

    # =====================================================================
    # Phase 1 — isotropic, on-axis, identity camera. Closed form applies.
    # =====================================================================
    var axis = HostScene()
    var order: List[Int] = []
    for g in range(n_gauss):
        axis.add_isotropic(
            Vec3(0.0, 0.0, axis_z(g)),
            axis_scale(g),
            axis_opacity(g),
            Vec3(gauss_color(g, 0), gauss_color(g, 1), gauss_color(g, 2)),
        )
        order.append(g)  # index order is already front to back here
    var identity = List[Float32](length=16, fill=0.0)
    for i in range(4):
        identity[i * 5] = 1.0
    var axis_scene = DeviceScene(
        ctx,
        axis.means,
        axis.quats,
        axis.scales,
        axis.colors,
        axis.opacities,
        identity,
        ks,
    )
    var masks = List[Int32](length=N_TILES, fill=1)
    masks[MASKED_TILE] = 0
    var offsets1, ids1 = every_tile(order)
    var image1 = axis_scene.rasterize(
        ctx,
        IMG_W,
        IMG_H,
        background,
        masks,
        upload(ctx, offsets1),
        upload(ctx, ids1),
    )

    var worst_c1: Float32 = 0.0
    var worst_a1: Float32 = 0.0
    var bad1 = 0
    var lit1 = 0
    var n_sat = 0
    for y in range(IMG_H):
        for x in range(IMG_W):
            var exp_a: Float32
            var exp_c = SIMD[DTYPE, 4](0.0)
            if ((y // TILE) * N_TILES_X + (x // TILE)) == MASKED_TILE:
                exp_a = 0.0
                comptime for k in range(CDIM):
                    exp_c[k] = BG[k]
            else:
                var u = (Float32(x) + 0.5 - CX) / FOCAL
                var v = (Float32(y) + 0.5 - CY) / FOCAL
                var w = u * u + v * v
                var tr: Float32 = 1.0
                for g in range(n_gauss):
                    var s = axis_scale(g)
                    var z = axis_z(g)
                    var rho2 = z * z * w / ((1.0 + w) * s * s)
                    var a = min(
                        MAX_ALPHA,
                        axis_opacity(g) * exp(-0.5 * rho2),
                    )
                    if a < MIN_ALPHA:
                        continue
                    var nt = tr * (1.0 - a)
                    if nt < T_EPS:
                        n_sat += 1
                        break
                    comptime for k in range(CDIM):
                        exp_c[k] += a * tr * gauss_color(g, k)
                    tr = nt
                exp_a = 1.0 - tr
                comptime for k in range(CDIM):
                    exp_c[k] += tr * BG[k]
            if exp_a > MIN_ALPHA:
                lit1 += 1
            var pix = y * IMG_W + x
            var miss = False
            comptime for k in range(CDIM):
                var d = abs(image1.colors[pix * CDIM + k] - exp_c[k])
                if d > worst_c1:
                    worst_c1 = d
                if d > TOL:
                    miss = True
            var da = abs(image1.alphas[pix] - exp_a)
            if da > worst_a1:
                worst_a1 = da
            if da > TOL:
                miss = True
            if miss:
                bad1 += 1
    print(
        "phase 1  closed form   | lit",
        lit1,
        "| max err color",
        worst_c1,
        "alpha",
        worst_a1,
        "| bad",
        bad1,
    )
    var ok1 = bad1 == 0 and lit1 > 0

    # =====================================================================
    # Phase 2 — rotated / anisotropic / off-axis, camera moved. Brute-force
    # binning again, but ordered by true camera depth so phase 3 (which sorts
    # by depth) composites the same gaussians in the same relative order.
    # =====================================================================
    var cam_z = List[Float32]()
    for g in range(n_gauss):
        var zz: Float32 = 0.0
        comptime for a in range(3):
            zz += view_rot(2, a) * spread_mean(g, a, n_gauss)
        cam_z.append(zz + view_trans(2))
    for i in range(1, n_gauss):  # insertion sort, n_gauss is tiny
        var j = i
        while j > 0 and cam_z[order[j - 1]] > cam_z[order[j]]:
            var tmp = order[j - 1]
            order[j - 1] = order[j]
            order[j] = tmp
            j -= 1

    var spread = spread_scene(n_gauss)
    var scene = DeviceScene(
        ctx,
        spread.means,
        spread.quats,
        spread.scales,
        spread.colors,
        spread.opacities,
        view_matrix(),
        ks,
    )
    masks[MASKED_TILE] = 1
    var offsets2, ids2 = every_tile(order)
    var image2 = scene.rasterize(
        ctx,
        IMG_W,
        IMG_H,
        background,
        masks,
        upload(ctx, offsets2),
        upload(ctx, ids2),
    )

    var cam_x = -(
        view_rot(0, 0) * view_trans(0)
        + view_rot(1, 0) * view_trans(1)
        + view_rot(2, 0) * view_trans(2)
    )
    var cam_y = -(
        view_rot(0, 1) * view_trans(0)
        + view_rot(1, 1) * view_trans(1)
        + view_rot(2, 1) * view_trans(2)
    )
    var cam_zc = -(
        view_rot(0, 2) * view_trans(0)
        + view_rot(1, 2) * view_trans(1)
        + view_rot(2, 2) * view_trans(2)
    )

    var worst_c2: Float32 = 0.0
    var worst_a2: Float32 = 0.0
    var bad2 = 0
    var lit2 = 0
    for y in range(IMG_H):
        for x in range(IMG_W):
            var u = (Float32(x) + 0.5 - CX) / FOCAL
            var v = (Float32(y) + 0.5 - CY) / FOCAL
            var dwx = view_rot(0, 0) * u + view_rot(1, 0) * v + view_rot(2, 0)
            var dwy = view_rot(0, 1) * u + view_rot(1, 1) * v + view_rot(2, 1)
            var dwz = view_rot(0, 2) * u + view_rot(1, 2) * v + view_rot(2, 2)
            var tr: Float32 = 1.0
            var acc = SIMD[DTYPE, 4](0.0)
            for oi in range(n_gauss):
                var g = order[oi]
                var qn = spread_quat_norm(g)
                var res = _ref_rho2(
                    spread_mean(g, 0, n_gauss),
                    spread_mean(g, 1, n_gauss),
                    spread_mean(g, 2, n_gauss),
                    spread_quat(g, 0) / qn,
                    spread_quat(g, 1) / qn,
                    spread_quat(g, 2) / qn,
                    spread_quat(g, 3) / qn,
                    spread_scale(g, 0),
                    spread_scale(g, 1),
                    spread_scale(g, 2),
                    cam_x,
                    cam_y,
                    cam_zc,
                    dwx,
                    dwy,
                    dwz,
                )
                if res[1] <= 0.0:
                    continue
                var a = min(
                    MAX_ALPHA,
                    spread_opacity(g) * exp(-0.5 * res[0]),
                )
                if a < MIN_ALPHA:
                    continue
                var nt = tr * (1.0 - a)
                if nt < T_EPS:
                    break
                comptime for k in range(CDIM):
                    acc[k] += a * tr * gauss_color(g, k)
                tr = nt
            var exp_a = 1.0 - tr
            if exp_a > MIN_ALPHA:
                lit2 += 1
            var pix = y * IMG_W + x
            var miss = False
            comptime for k in range(CDIM):
                var want = acc[k] + tr * BG[k]
                var d = abs(image2.colors[pix * CDIM + k] - want)
                if d > worst_c2:
                    worst_c2 = d
                if d > TOL:
                    miss = True
            var da = abs(image2.alphas[pix] - exp_a)
            if da > worst_a2:
                worst_a2 = da
            if da > TOL:
                miss = True
            if miss:
                bad2 += 1
    print(
        "phase 2  scalar ref    | lit",
        lit2,
        "| max err color",
        worst_c2,
        "alpha",
        worst_a2,
        "| bad",
        bad2,
    )
    var ok2 = bad2 == 0 and lit2 > 0

    # =====================================================================
    # Phase 3 — same scene, but tiles and depth order from the real
    # intersection stage instead of handing every tile every gaussian.
    # =====================================================================
    var bins = scene.bin(ctx, IMG_W, IMG_H)
    var image3 = scene.rasterize(
        ctx, IMG_W, IMG_H, background, masks, bins.tile_offsets, bins.ids
    )

    var worst_c3: Float32 = 0.0
    var worst_a3: Float32 = 0.0
    var differing = 0
    for i in range(IMG_H * IMG_W):
        var miss = False
        comptime for kk in range(CDIM):
            var d = abs(
                image3.colors[i * CDIM + kk] - image2.colors[i * CDIM + kk]
            )
            if d > worst_c3:
                worst_c3 = d
            if d > TOL:
                miss = True
        var da = abs(image3.alphas[i] - image2.alphas[i])
        if da > worst_a3:
            worst_a3 = da
        if da > TOL:
            miss = True
        if miss:
            differing += 1

    print(
        "phase 3  real binning  |",
        bins.n_isects,
        "intersections vs",
        n_brute,
        "brute force  (",
        Int(100.0 * Float32(bins.n_isects) / Float32(n_brute)),
        "% )",
    )
    print(
        "         vs phase 2 image | max diff color",
        worst_c3,
        "alpha",
        worst_a3,
        "| pixels differing",
        differing,
    )
    # A culled gaussian is one the rasterizer would have rejected at MIN_ALPHA
    # anyway, so its weight was under 1/255; anything larger means the bound
    # is dropping gaussians that mattered.
    var ok3 = worst_c3 <= MIN_ALPHA and worst_a3 <= MIN_ALPHA

    print("tolerance:", TOL, "| culling budget:", MIN_ALPHA)
    if ok1 and ok2 and ok3:
        print(
            "PASS: rasterizer matches independent references, and real binning"
            " reproduces the brute-force image"
        )
    else:
        raise Error(
            String("FAIL: p1 bad=")
            + String(bad1)
            + " p2 bad="
            + String(bad2)
            + " p3 maxdiff="
            + String(worst_c3)
        )
