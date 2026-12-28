"""Verify the spherical-harmonic colour pre-pass.

`render_ply` only reaches degree 1, and has no independent check of the basis.
This test drives the kernel directly with degree-3 coefficients and checks:

  1. degree 0 reduces exactly to `C0 * c0 + 0.5`, the constant-colour path
  2. degree 3 matches a host evaluation whose basis constants are written as
     closed forms (`0.5*sqrt(1/pi)` and friends) rather than the decimal
     literals the kernel uses -- so a mistyped constant is caught
  3. the result actually depends on view direction: moving the camera changes
     the colours, which a constant-colour implementation would not do
  4. the gradients by coefficient and by mean, summed over two cameras, match
     finite differences of the float64 reference in `refmath.mojo`
"""

from std.math import pi, sqrt
from std.sys import has_accelerator
from std.testing import assert_raises
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, TileTensor, row_major

from device_scene import ALREADY_THERE
from gsplat_kernels.config import CDIM, DTYPE
from gsplat_kernels.optim import upload
from gsplat_kernels.spherical_harmonics import (
    compute_colors_from_sh,
    sh_backward,
)
from refmath import reference_sh, widen
from scene import rnd

comptime SH_COEFFS = 16  # degree 3
comptime N_SH_TEST = 512
comptime TOL: Float32 = 1e-5


def _shk(sh: List[Float32], g: Int, i: Int, ch: Int) -> Float32:
    return sh[(g * SH_COEFFS + i) * 3 + ch]


def compare(
    got: List[Float32],
    sh_ref: List[Float32],
    means: List[Float32],
    n: Int,
    deg: Int,
    ex: Float32,
    ey: Float32,
    ez: Float32,
) -> Float32:
    var wide = widen(sh_ref)
    var worst: Float32 = 0.0
    for g in range(n):
        var direction = SIMD[DType.float64, 4](
            Float64(means[g * 3 + 0]) - Float64(ex),
            Float64(means[g * 3 + 1]) - Float64(ey),
            Float64(means[g * 3 + 2]) - Float64(ez),
            0.0,
        )
        for ch in range(CDIM):
            var want = reference_sh(wide, g * SH_COEFFS * 3, deg, direction, ch)
            worst = max(worst, abs(got[g * CDIM + ch] - Float32(want)))
    return worst


def look_from(x: Float32, y: Float32, z: Float32) -> List[Float32]:
    """A world -> camera matrix with no rotation, so x_cam = x_world - eye."""
    # fmt: off
    return [
        1.0, 0.0, 0.0, -x,
        0.0, 1.0, 0.0, -y,
        0.0, 0.0, 1.0, -z,
        0.0, 0.0, 0.0, 1.0,
    ]
    # fmt: on


def device_colors(
    ctx: DeviceContext,
    sh: DeviceBuffer[DTYPE],
    means: DeviceBuffer[DTYPE],
    view: List[Float32],
    n: Int,
    n_coeffs: Int,
    degree: Int,
) raises -> List[Float32]:
    var view_buf = upload(ctx, view)
    var colors = ctx.enqueue_create_buffer[DTYPE](n * CDIM)
    compute_colors_from_sh(
        ctx,
        TileTensor(sh, row_major(n, n_coeffs, Idx[3])),
        TileTensor(means, row_major(n, Idx[3])),
        TileTensor(view_buf, row_major(1, Idx[4], Idx[4])),
        TileTensor(colors, row_major(1, n, Idx[3])),
        degree,
    )
    var out: List[Float32] = []
    with colors.map_to_host() as host:
        for i in range(n * CDIM):
            out.append(host[i])
    return out^


def check_gradients(
    ctx: DeviceContext, sh: List[Float32], means: List[Float32], degree: Int
) raises:
    """Loss: a fixed random weighting of every colour seen by two cameras."""
    var n = len(means) // 3
    var eyes: List[List[Float32]] = [[0.4, -0.3, -1.5], [-2.0, 1.5, -4.0]]
    var views: List[Float32] = []
    for eye in eyes:
        views.extend(look_from(eye[0], eye[1], eye[2]))
    var weights: List[Float32] = []  # [C, N, 3]
    for i in range(2 * n * CDIM):
        weights.append(2.0 * rnd(i, 31) - 1.0)

    var sh_buf = upload(ctx, sh)
    var means_buf = upload(ctx, means)
    var view_buf = upload(ctx, views)
    var weight_buf = upload(ctx, weights)
    var colors = ctx.enqueue_create_buffer[DTYPE](2 * n * CDIM)
    var d_sh = ctx.enqueue_create_buffer[DTYPE](len(sh))
    var d_means = ctx.enqueue_create_buffer[DTYPE](len(means))
    d_sh.enqueue_fill(ALREADY_THERE)
    d_means.enqueue_fill(ALREADY_THERE)
    var sh_view = TileTensor(sh_buf, row_major(n, SH_COEFFS, Idx[3]))
    var means_view = TileTensor(means_buf, row_major(n, Idx[3]))
    var cameras = TileTensor(view_buf, row_major(2, Idx[4], Idx[4]))
    var colors_view = TileTensor(colors, row_major(2, n, Idx[3]))
    compute_colors_from_sh(
        ctx, sh_view, means_view, cameras, colors_view, degree
    )
    sh_backward(
        ctx,
        sh_view,
        means_view,
        cameras,
        colors_view.as_imm(),
        TileTensor(weight_buf, row_major(2, n, Idx[3])),
        TileTensor(d_sh, row_major(n, SH_COEFFS, Idx[3])),
        TileTensor(d_means, row_major(n, Idx[3])),
        degree,
    )

    comptime step: Float64 = 1e-6
    var wide = widen(sh)
    var worst_sh: Float64 = 0.0
    var worst_mean: Float64 = 0.0
    var n_clipped = 0
    with d_sh.map_to_host() as got_sh, d_means.map_to_host() as got_means:
        for g in range(n):
            var first = g * SH_COEFFS * 3
            var directions: List[SIMD[DType.float64, 4]] = []
            for eye in eyes:
                var d = SIMD[DType.float64, 4](0.0)
                for k in range(3):
                    d[k] = Float64(means[g * 3 + k]) - Float64(eye[k])
                directions.append(d)

            for i in range(SH_COEFFS * 3):
                var ch = i % 3
                var want: Float64 = 0.0
                for c in range(2):
                    var d = directions[c]
                    var kept = wide[first + i]
                    wide[first + i] = kept + step
                    var above = reference_sh(wide, first, degree, d, ch)
                    wide[first + i] = kept - step
                    var below = reference_sh(wide, first, degree, d, ch)
                    wide[first + i] = kept
                    n_clipped += Int(above == 0.0)
                    want += (
                        Float64(weights[(c * n + g) * 3 + ch])
                        * (above - below)
                        / (2.0 * step)
                    )
                worst_sh = max(
                    worst_sh,
                    abs(Float64(got_sh[first + i] - ALREADY_THERE) - want),
                )

            for k in range(3):
                var want: Float64 = 0.0
                for c in range(2):
                    var d = directions[c]
                    for ch in range(3):
                        var moved = d
                        moved[k] = d[k] + step
                        var above = reference_sh(wide, first, degree, moved, ch)
                        moved[k] = d[k] - step
                        var below = reference_sh(wide, first, degree, moved, ch)
                        want += (
                            Float64(weights[(c * n + g) * 3 + ch])
                            * (above - below)
                            / (2.0 * step)
                        )
                worst_mean = max(
                    worst_mean,
                    abs(Float64(got_means[g * 3 + k] - ALREADY_THERE) - want),
                )
    print(
        t"gradients at degree {degree}: max err by coefficient"
        t" {Float32(worst_sh)}, by mean {Float32(worst_mean)}"
    )
    if n_clipped == 0:
        raise Error("FAIL: no colour was clipped at zero")
    if max(worst_sh, worst_mean) > 1e-5:
        raise Error("FAIL: a gradient does not match finite differences")


def main() raises:
    comptime assert has_accelerator(), "requires a GPU"
    comptime n = N_SH_TEST
    var ctx = DeviceContext()

    # deterministic coefficients and positions
    var sh_ref: List[Float32] = []
    var means_ref: List[Float32] = []
    for g in range(n):
        for i in range(SH_COEFFS):
            for ch in range(3):
                sh_ref.append(2.0 * rnd(g * SH_COEFFS + i, 100 + ch) - 1.0)
        means_ref.append(4.0 * rnd(g, 7) - 2.0)
        means_ref.append(4.0 * rnd(g, 8) - 2.0)
        means_ref.append(2.0 + 3.0 * rnd(g, 9))
    var sh = upload(ctx, sh_ref)
    var means = upload(ctx, means_ref)
    var first = look_from(0.4, -0.3, -1.5)

    # ---- 1. degree 0 must be exactly the constant-colour path ----
    var got0 = device_colors(ctx, sh, means, first, n, SH_COEFFS, 0)
    var w0 = compare(got0, sh_ref, means_ref, n, 0, 0.4, -0.3, -1.5)
    var c0const = 0.5 * sqrt(1.0 / Float32(pi))
    var worst_const: Float32 = 0.0
    for g in range(n):
        for ch in range(CDIM):
            var want = max(c0const * _shk(sh_ref, g, 0, ch) + 0.5, 0.0)
            worst_const = max(worst_const, abs(got0[g * CDIM + ch] - want))
    print("degree 0 vs reference        : max err", w0)
    print("degree 0 vs C0*c0+0.5        : max err", worst_const)

    # ---- 2. degree 3 against the closed-form host basis ----
    var got3 = device_colors(ctx, sh, means, first, n, SH_COEFFS, 3)
    var w3 = compare(got3, sh_ref, means_ref, n, 3, 0.4, -0.3, -1.5)
    print("degree 3 vs closed-form basis: max err", w3)

    # ---- 3. a different viewpoint must give different colours ----
    var second = look_from(-2.0, 1.5, -4.0)
    var got3b = device_colors(ctx, sh, means, second, n, SH_COEFFS, 3)
    var w3b = compare(got3b, sh_ref, means_ref, n, 3, -2.0, 1.5, -4.0)
    var moved: Float32 = 0.0
    for i in range(n * CDIM):
        moved = max(moved, abs(got3b[i] - got3[i]))
    print("degree 3 from a second view  : max err", w3b)
    print(
        "colour change between views  :",
        moved,
        "(0 would mean view-independent)",
    )

    # ---- 4. gradients ----
    check_gradients(ctx, sh_ref, means_ref, 3)
    check_gradients(ctx, sh_ref, means_ref, 1)

    # ---- 5. a degree the coefficients cannot supply is refused ----
    with assert_raises(contains="too few coefficients"):
        _ = device_colors(ctx, sh, means, first, n, 4, 2)

    if (
        w0 <= TOL
        and worst_const <= TOL
        and w3 <= TOL
        and w3b <= TOL
        and moved > 0.01
    ):
        print(
            "PASS: SH matches the closed-form basis at degree 0 and 3,"
            " and is view-dependent"
        )
    else:
        raise Error("FAIL: spherical harmonics check")
