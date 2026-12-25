"""Render a 3DGS PLY through the full pipeline and check the result.

Writes the procedural scene from `sample_scene.mojo` as a PLY, loads it back,
resolves its spherical harmonics, renders it on the GPU, writes a PPM, and
checks the loaded values and every pixel of the image. The reference is the
float64 renderer in `refmath.mojo`, which does its own projection, culling and
sorting.
"""

from std.math import exp, sqrt
from std.sys import has_accelerator
from max.gpu.host import DeviceContext
from layout import Idx, TileTensor, row_major

from device_scene import DeviceScene, upload
from gsplat_kernels.config import CDIM, DTYPE, MIN_ALPHA
from gsplat_kernels.ply import PlyGaussians, load_ply
from gsplat_kernels.spherical_harmonics import compute_colors_from_sh
from refmath import HostImage
from sample_scene import (
    N_SAMPLE,
    SH_C0,
    sample_point,
    sample_rest,
    write_sample_ply,
)
from scene import HostScene, intrinsics

comptime IMG_W = 1024
comptime IMG_H = 768

comptime PLY_PATH = "../sample_scene.ply"
comptime OUT_PATH = "../render.ppm"

# Camera pose carried over from the original driver.py: a 10-degree tilt about
# x, backed off along z. World -> camera, so x_cam = R x_world + t.
comptime VR = SIMD[DTYPE, 16](
    1.0,
    0.0,
    0.0,
    0.0,
    0.98480777,
    -0.17364819,
    0.0,
    0.17364819,
    0.98480777,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)
comptime VT = SIMD[DTYPE, 4](0.0, -0.86824093, 4.92403887, 0.0)

# driver.py used f = 309.02 for a 256px frame; keep that vertical field of
# view at our height so nothing is cropped top to bottom.
comptime PLY_FOCAL: Float32 = 309.01933598 * Float32(IMG_H) / 256.0
comptime PLY_CX: Float32 = Float32(IMG_W) * 0.5
comptime PLY_CY: Float32 = Float32(IMG_H) * 0.5


def check_loaded(gs: PlyGaussians) raises:
    """Compare the loader's output with the values the scene was built from."""
    if gs.count != N_SAMPLE or gs.sh_coeffs != 4:
        raise Error("ply: wrong gaussian or coefficient count")
    var worst: Float32 = 0.0
    for g in range(0, N_SAMPLE, 97):
        var p = sample_point(g)
        var q = p.quat_wxyz()
        var qn = sqrt((q * q).reduce_add())
        comptime for k in range(3):
            worst = max(worst, abs(gs.means[g * 3 + k] - p.mean[k]))
            worst = max(worst, abs(gs.scales[g * 3 + k] - exp(p.log_scale[k])))
            worst = max(worst, abs(gs.colors[g * 3 + k] - p.rgb[k]))
            worst = max(worst, abs(gs.quats[g * 4 + k] - q[k + 1] / qn))
            worst = max(
                worst, abs(gs.sh[g * 12 + k] - (p.rgb[k] - 0.5) / SH_C0)
            )
            for c in range(3):
                var want = sample_rest(p, c, k)
                worst = max(worst, abs(gs.sh[g * 12 + (c + 1) * 3 + k] - want))
        worst = max(worst, abs(gs.quats[g * 4 + 3] - q[0] / qn))
        worst = max(worst, abs(gs.opacities[g] - 1.0 / (1.0 + exp(-p.logit))))
    print("  loader vs generated values: max diff", worst)
    if worst > 1e-5:
        raise Error("ply: loaded values do not match the generated scene")


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"

    print("writing and loading", PLY_PATH)
    write_sample_ply(PLY_PATH)
    var gs = load_ply(PLY_PATH)
    check_loaded(gs)
    var n_gauss = gs.count
    print(
        "  gaussians:",
        n_gauss,
        "| SH degree",
        gs.sh_degree,
        "(",
        gs.sh_coeffs,
        "coefficients )",
    )

    # Quick look at the model's extent, as a sanity check on the pose.
    var lo = SIMD[DTYPE, 4](1e30, 1e30, 1e30, 0.0)
    var hi = SIMD[DTYPE, 4](-1e30, -1e30, -1e30, 0.0)
    var cen = SIMD[DTYPE, 4](0.0)
    for g in range(n_gauss):
        comptime for a in range(3):
            var v = gs.means[g * 3 + a]
            if v < lo[a]:
                lo[a] = v
            if v > hi[a]:
                hi[a] = v
            cen[a] += v
    comptime for a in range(3):
        cen[a] /= Float32(n_gauss)
    print("  bbox x", lo[0], hi[0], "| y", lo[1], hi[1], "| z", lo[2], hi[2])
    print("  centroid", cen[0], cen[1], cen[2])

    var ctx = DeviceContext()

    var view: List[Float32] = []
    for r in range(3):
        for c in range(3):
            view.append(VR[r * 3 + c])
        view.append(VT[r])
    view.extend([Float32(0.0), 0.0, 0.0, 1.0])
    var ks = intrinsics(PLY_FOCAL, PLY_CX, PLY_CY)
    var host = HostScene(
        gs.means.copy(),
        gs.quats.copy(),
        gs.scales.copy(),
        gs.colors.copy(),
        gs.opacities.copy(),
    )
    var scene = DeviceScene(ctx, host, view, ks)

    # Colour is view-dependent, so resolve the SH for this camera first; the
    # rasterizer then reads plain RGB and needs no knowledge of SH.
    var sh = upload(ctx, gs.sh)
    compute_colors_from_sh(
        ctx,
        TileTensor(sh, row_major(n_gauss, gs.sh_coeffs, Idx[3])),
        TileTensor(scene.means, row_major(n_gauss, Idx[3])),
        TileTensor(scene.viewmats, row_major(1, Idx[4], Idx[4])),
        TileTensor(scene.colors, row_major(1, n_gauss, Idx[3])),
        gs.sh_degree,
    )
    var image = scene.render(ctx, IMG_W, IMG_H)

    print("  tile intersections:", scene.bin(ctx, IMG_W, IMG_H).n_isects)

    # ---- write the image -------------------------------------------------
    var pixels = List[UInt8](capacity=IMG_W * IMG_H * 3)
    var lit = 0
    var alpha_sum: Float32 = 0.0
    var max_alpha: Float32 = 0.0
    for i in range(IMG_H * IMG_W):
        comptime for kk in range(CDIM):
            var v = image.colors[i * CDIM + kk]
            pixels.append(UInt8(Int((v.clamp(0.0, 1.0) * 255.0) + 0.5)))
        var a = image.alphas[i]
        alpha_sum += a
        if a > max_alpha:
            max_alpha = a
        if a > MIN_ALPHA:
            lit += 1

    var hdr = String("P6\n") + String(IMG_W) + " " + String(IMG_H) + "\n255\n"
    with open(OUT_PATH, "w") as out:
        out.write(hdr)
        out.write_bytes(pixels)
    print("  wrote", OUT_PATH)
    print(
        "  coverage:",
        lit,
        "of",
        IMG_H * IMG_W,
        "px lit (",
        Int(100.0 * Float32(lit) / Float32(IMG_H * IMG_W)),
        "% ) | mean alpha",
        alpha_sum / Float32(IMG_H * IMG_W),
        "| max alpha",
        max_alpha,
    )

    # ---- check every pixel -----------------------------------------------
    with scene.colors.map_to_host() as resolved:
        for i in range(n_gauss * CDIM):
            host.colors[i] = resolved[i]
    HostImage(host, view, ks, IMG_W, IMG_H, [0.0, 0.0, 0.0]).check(
        "render vs float64 reference", image, 1e-4
    )
    print("PASS: the PLY loads correctly and renders as the reference does")
