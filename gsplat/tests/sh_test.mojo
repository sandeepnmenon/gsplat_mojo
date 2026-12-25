"""Verify the spherical-harmonic colour pre-pass.

`render_ply` only reaches degree 1, and has no independent check of the basis.
This test drives the kernel directly with degree-3 coefficients and checks:

  1. degree 0 reduces exactly to `C0 * c0 + 0.5`, the constant-colour path
  2. degree 3 matches a host evaluation whose basis constants are written as
     closed forms (`0.5*sqrt(1/pi)` and friends) rather than the decimal
     literals the kernel uses -- so a mistyped constant is caught
  3. the result actually depends on view direction: moving the camera changes
     the colours, which a constant-colour implementation would not do
"""

from std.math import pi, sqrt
from std.sys import has_accelerator
from std.testing import assert_raises
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, TileTensor, row_major

from device_scene import upload
from gsplat_kernels.config import CDIM, DTYPE
from gsplat_kernels.spherical_harmonics import compute_colors_from_sh
from scene import rnd

comptime SH_COEFFS = 16  # degree 3
comptime N_SH_TEST = 512
comptime TOL: Float32 = 1e-5


def _shk(sh: List[Float32], g: Int, i: Int, ch: Int) -> Float32:
    return sh[(g * SH_COEFFS + i) * 3 + ch]


def host_sh(
    sh: List[Float32],
    g: Int,
    deg: Int,
    dx: Float32,
    dy: Float32,
    dz: Float32,
    ch: Int,
) -> Float32:
    """Independent SH evaluation; constants come from their closed forms."""
    var c0 = 0.5 * sqrt(1.0 / Float32(pi))
    var c1 = 0.5 * sqrt(3.0 / Float32(pi))
    var c20 = 0.5 * sqrt(15.0 / Float32(pi))
    var c22 = 0.25 * sqrt(5.0 / Float32(pi))
    var c24 = 0.25 * sqrt(15.0 / Float32(pi))
    var c30 = 0.25 * sqrt(35.0 / (2.0 * Float32(pi)))
    var c31 = 0.5 * sqrt(105.0 / Float32(pi))
    var c32 = 0.25 * sqrt(21.0 / (2.0 * Float32(pi)))
    var c33 = 0.25 * sqrt(7.0 / Float32(pi))
    var c35 = 0.25 * sqrt(105.0 / Float32(pi))

    var v = c0 * _shk(sh, g, 0, ch)
    if deg >= 1:
        v += (
            -c1 * dy * _shk(sh, g, 1, ch)
            + c1 * dz * _shk(sh, g, 2, ch)
            - c1 * dx * _shk(sh, g, 3, ch)
        )
        if deg >= 2:
            var xx = dx * dx
            var yy = dy * dy
            var zz = dz * dz
            v += c20 * dx * dy * _shk(sh, g, 4, ch)
            v += -c20 * dy * dz * _shk(sh, g, 5, ch)
            v += c22 * (2.0 * zz - xx - yy) * _shk(sh, g, 6, ch)
            v += -c20 * dx * dz * _shk(sh, g, 7, ch)
            v += c24 * (xx - yy) * _shk(sh, g, 8, ch)
            if deg >= 3:
                v += -c30 * dy * (3.0 * xx - yy) * _shk(sh, g, 9, ch)
                v += c31 * dx * dy * dz * _shk(sh, g, 10, ch)
                v += -c32 * dy * (4.0 * zz - xx - yy) * _shk(sh, g, 11, ch)
                v += (
                    c33
                    * dz
                    * (2.0 * zz - 3.0 * xx - 3.0 * yy)
                    * _shk(sh, g, 12, ch)
                )
                v += -c32 * dx * (4.0 * zz - xx - yy) * _shk(sh, g, 13, ch)
                v += c35 * dz * (xx - yy) * _shk(sh, g, 14, ch)
                v += -c30 * dx * (xx - 3.0 * yy) * _shk(sh, g, 15, ch)
    v += 0.5
    if v < 0.0:
        v = 0.0
    return v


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
    var worst: Float32 = 0.0
    for g in range(n):
        var dx = means[g * 3 + 0] - ex
        var dy = means[g * 3 + 1] - ey
        var dz = means[g * 3 + 2] - ez
        var L = sqrt(dx * dx + dy * dy + dz * dz)
        dx /= L
        dy /= L
        dz /= L
        comptime for ch in range(CDIM):
            var want = host_sh(sh_ref, g, deg, dx, dy, dz, ch)
            var d = abs(got[g * CDIM + ch] - want)
            if d > worst:
                worst = d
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

    # ---- 4. a degree the coefficients cannot supply is refused ----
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
