"""View-dependent colour from spherical-harmonic coefficients.

3DGS stores each gaussian's colour as SH coefficients rather than a fixed RGB,
so the colour depends on the direction the gaussian is seen from. This is a
per-camera pre-pass: it evaluates the SH for the current view and writes plain
RGB into the same `colors` buffer the rasterizer already reads, which keeps the
rasterizer itself unchanged.

Degree 0 reduces to `C0 * c0 + 0.5`, exactly the constant-colour path, so a
degree-0 file renders identically whether or not this pass runs.
"""

from std.math import ceildiv
from max.gpu import block_idx, global_idx
from max.gpu.host import DeviceContext
from layout import ImmTileTensor, MutTileTensor

from gsplat_kernels.config import (
    CDIM,
    DTYPE,
    TPB,
    LayoutC44,
    LayoutCN3,
    LayoutN3,
    LayoutNK3,
)
from gsplat_kernels.utils_t import load_pose
from gsplat_kernels.vec import Vec3

comptime SH_DEGREE_MAX = 3  # what the reference trainer emits at most

# Real spherical harmonic basis constants, matching the reference 3DGS.
comptime SH_C0: Float32 = 0.28209479177387814
comptime SH_C1: Float32 = 0.4886025119029199
comptime SH_C2_0: Float32 = 1.0925484305920792
comptime SH_C2_1: Float32 = -1.0925484305920792
comptime SH_C2_2: Float32 = 0.31539156525252005
comptime SH_C2_3: Float32 = -1.0925484305920792
comptime SH_C2_4: Float32 = 0.5462742152960396
comptime SH_C3_0: Float32 = -0.5900435899266435
comptime SH_C3_1: Float32 = 2.890611442640554
comptime SH_C3_2: Float32 = -0.4570457994644658
comptime SH_C3_3: Float32 = 0.3731763325901154
comptime SH_C3_4: Float32 = -0.4570457994644658
comptime SH_C3_5: Float32 = 1.445305721320277
comptime SH_C3_6: Float32 = -0.5900435899266435


def _sh_coeff(sh: ImmTileTensor[DTYPE, LayoutNK3, _], g: Int, i: Int) -> Vec3:
    comptime assert sh.flat_rank == 3
    return Vec3(sh[g, i, 0], sh[g, i, 1], sh[g, i, 2])


def eval_sh(
    sh: ImmTileTensor[DTYPE, LayoutNK3, ImmUnsafeUntrackedOrigin],
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, ImmUnsafeUntrackedOrigin],
    colors: MutTileTensor[DTYPE, LayoutCN3, MutUnsafeUntrackedOrigin],
    degree: Int32,
):
    comptime assert means.flat_rank == 2
    comptime assert colors.flat_rank == 3
    comptime assert CDIM == 3, "SH evaluation assumes RGB"

    var g = global_idx.x
    var cid = block_idx.y
    if g >= Int(means.dim[0]()):
        return

    var eye = load_pose(viewmats, cid).camera_center()
    var mean = Vec3(means[g, 0], means[g, 1], means[g, 2])
    var d = mean - eye
    var dlen = d.length()
    if dlen > 0.0:
        d = d / dlen

    var deg = Int(degree)

    var acc = _sh_coeff(sh, g, 0) * SH_C0

    if deg >= 1:
        var x = d[0]
        var y = d[1]
        var z = d[2]
        acc += _sh_coeff(sh, g, 1) * (-SH_C1 * y)
        acc += _sh_coeff(sh, g, 2) * (SH_C1 * z)
        acc += _sh_coeff(sh, g, 3) * (-SH_C1 * x)

        if deg >= 2:
            var xx = x * x
            var yy = y * y
            var zz = z * z
            var xy = x * y
            var yz = y * z
            var xz = x * z
            acc += _sh_coeff(sh, g, 4) * (SH_C2_0 * xy)
            acc += _sh_coeff(sh, g, 5) * (SH_C2_1 * yz)
            acc += _sh_coeff(sh, g, 6) * (SH_C2_2 * (2.0 * zz - xx - yy))
            acc += _sh_coeff(sh, g, 7) * (SH_C2_3 * xz)
            acc += _sh_coeff(sh, g, 8) * (SH_C2_4 * (xx - yy))

            if deg >= 3:
                acc += _sh_coeff(sh, g, 9) * (SH_C3_0 * y * (3.0 * xx - yy))
                acc += _sh_coeff(sh, g, 10) * (SH_C3_1 * xy * z)
                acc += _sh_coeff(sh, g, 11) * (
                    SH_C3_2 * y * (4.0 * zz - xx - yy)
                )
                acc += _sh_coeff(sh, g, 12) * (
                    SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)
                )
                acc += _sh_coeff(sh, g, 13) * (
                    SH_C3_4 * x * (4.0 * zz - xx - yy)
                )
                acc += _sh_coeff(sh, g, 14) * (SH_C3_5 * z * (xx - yy))
                acc += _sh_coeff(sh, g, 15) * (SH_C3_6 * x * (xx - 3.0 * yy))

    # The trainer's convention: SH encodes colour offset from mid grey, and
    # negative radiance is clipped away.
    comptime for k in range(CDIM):
        colors[cid, g, k] = max(acc[k] + 0.5, 0.0)


def compute_colors_from_sh(
    ctx: DeviceContext,
    sh: ImmTileTensor[DTYPE, LayoutNK3, _],
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    colors: MutTileTensor[DTYPE, LayoutCN3, _],
    degree: Int,
) raises:
    """Enqueue RGB for every (camera, gaussian), using SH up to `degree`.

    `sh` may hold more coefficients than `degree` needs, never fewer.
    """
    var n = Int(means.dim[0]())
    var n_cameras = Int(viewmats.dim[0]())
    if not 0 <= degree <= SH_DEGREE_MAX:
        raise Error(t"sh: degree {degree} is outside 0..{SH_DEGREE_MAX}")
    if Int(sh.dim[1]()) < (degree + 1) * (degree + 1):
        raise Error(t"sh: too few coefficients for degree {degree}")
    if (
        Int(sh.dim[0]()) != n
        or Int(colors.dim[1]()) != n
        or Int(colors.dim[0]()) != n_cameras
    ):
        raise Error("sh: tensor shapes disagree")
    ctx.enqueue_function[eval_sh](
        sh,
        means,
        viewmats,
        colors,
        Int32(degree),
        grid_dim=(ceildiv(n, TPB), n_cameras),
        block_dim=TPB,
    )
