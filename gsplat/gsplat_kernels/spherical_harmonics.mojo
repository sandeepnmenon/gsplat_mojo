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
from layout import ImmTileTensor, MutTileTensor, TileTensor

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


comptime Basis = SIMD[DTYPE, 16]  # one value per coefficient


def sh_basis(d: Vec3) -> Basis:
    """The degree-3 basis at a unit direction; lower degrees are a prefix."""
    var x = d[0]
    var y = d[1]
    var z = d[2]
    var xx = x * x
    var yy = y * y
    var zz = z * z
    return Basis(
        SH_C0,
        -SH_C1 * y,
        SH_C1 * z,
        -SH_C1 * x,
        SH_C2_0 * x * y,
        SH_C2_1 * y * z,
        SH_C2_2 * (2.0 * zz - xx - yy),
        SH_C2_3 * x * z,
        SH_C2_4 * (xx - yy),
        SH_C3_0 * y * (3.0 * xx - yy),
        SH_C3_1 * x * y * z,
        SH_C3_2 * y * (4.0 * zz - xx - yy),
        SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        SH_C3_4 * x * (4.0 * zz - xx - yy),
        SH_C3_5 * z * (xx - yy),
        SH_C3_6 * x * (xx - 3.0 * yy),
    )


def sh_basis_derivative(d: Vec3) -> Tuple[Basis, Basis, Basis]:
    """Partial derivatives of `sh_basis` by x, y and z."""
    var x = d[0]
    var y = d[1]
    var z = d[2]
    var xx = x * x
    var yy = y * y
    var zz = z * z
    var by_x = Basis(
        0.0,
        0.0,
        0.0,
        -SH_C1,
        SH_C2_0 * y,
        0.0,
        -2.0 * SH_C2_2 * x,
        SH_C2_3 * z,
        2.0 * SH_C2_4 * x,
        6.0 * SH_C3_0 * x * y,
        SH_C3_1 * y * z,
        -2.0 * SH_C3_2 * x * y,
        -6.0 * SH_C3_3 * x * z,
        SH_C3_4 * (4.0 * zz - 3.0 * xx - yy),
        2.0 * SH_C3_5 * x * z,
        3.0 * SH_C3_6 * (xx - yy),
    )
    var by_y = Basis(
        0.0,
        -SH_C1,
        0.0,
        0.0,
        SH_C2_0 * x,
        SH_C2_1 * z,
        -2.0 * SH_C2_2 * y,
        0.0,
        -2.0 * SH_C2_4 * y,
        3.0 * SH_C3_0 * (xx - yy),
        SH_C3_1 * x * z,
        SH_C3_2 * (4.0 * zz - xx - 3.0 * yy),
        -6.0 * SH_C3_3 * y * z,
        -2.0 * SH_C3_4 * x * y,
        -2.0 * SH_C3_5 * y * z,
        -6.0 * SH_C3_6 * x * y,
    )
    var by_z = Basis(
        0.0,
        0.0,
        SH_C1,
        0.0,
        0.0,
        SH_C2_1 * y,
        4.0 * SH_C2_2 * z,
        SH_C2_3 * x,
        0.0,
        0.0,
        SH_C3_1 * x * y,
        8.0 * SH_C3_2 * y * z,
        SH_C3_3 * (6.0 * zz - 3.0 * xx - 3.0 * yy),
        8.0 * SH_C3_4 * x * z,
        SH_C3_5 * (xx - yy),
        0.0,
    )
    return (by_x, by_y, by_z)


def eval_sh(
    sh: ImmTileTensor[DTYPE, LayoutNK3, ImmUnsafeUntrackedOrigin],
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, ImmUnsafeUntrackedOrigin],
    colors: MutTileTensor[DTYPE, LayoutCN3, MutUnsafeUntrackedOrigin],
    degree: Int32,
):
    comptime assert sh.flat_rank == 3
    comptime assert means.flat_rank == 2
    comptime assert colors.flat_rank == 3
    comptime assert CDIM == 3, "SH evaluation assumes RGB"

    var g = global_idx.x
    var cid = block_idx.y
    if g >= Int(means.dim[0]()):
        return

    var eye = load_pose(viewmats, cid).camera_center()
    var d = Vec3(means[g, 0], means[g, 1], means[g, 2]) - eye
    var distance = d.length()
    if distance > 0.0:
        d = d / distance
    var basis = sh_basis(d)
    var n_coeffs = Int((degree + 1) * (degree + 1))
    var acc = Vec3()
    comptime for i in range(16):
        if i < n_coeffs:
            acc += Vec3(sh[g, i, 0], sh[g, i, 1], sh[g, i, 2]) * basis[i]

    # The trainer's convention: SH encodes colour offset from mid grey, and
    # negative radiance is clipped away.
    comptime for k in range(CDIM):
        colors[cid, g, k] = max(acc[k] + 0.5, 0.0)


def eval_sh_backward(
    sh: ImmTileTensor[DTYPE, LayoutNK3, ImmUnsafeUntrackedOrigin],
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, ImmUnsafeUntrackedOrigin],
    colors: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    grad_colors: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    grad_sh: MutTileTensor[DTYPE, LayoutNK3, MutUnsafeUntrackedOrigin],
    grad_means: MutTileTensor[DTYPE, LayoutN3, MutUnsafeUntrackedOrigin],
    degree: Int32,
):
    """Carry colour gradients to the coefficients, and through the viewing
    direction to the means, summed over cameras."""
    comptime assert sh.flat_rank == 3
    comptime assert means.flat_rank == 2
    comptime assert colors.flat_rank == 3
    comptime assert grad_colors.flat_rank == 3
    comptime assert grad_sh.flat_rank == 3
    comptime assert grad_means.flat_rank == 2

    var g = global_idx.x
    if g >= Int(means.dim[0]()):
        return
    var mean = Vec3(means[g, 0], means[g, 1], means[g, 2])
    var n_coeffs = Int((degree + 1) * (degree + 1))
    var d_mean = Vec3()

    for cid in range(Int(viewmats.dim[0]())):
        var d_color = Vec3()
        comptime for k in range(CDIM):
            if colors[cid, g, k] > 0.0:  # else clipped, which has no slope
                d_color[k] = grad_colors[cid, g, k]
        if d_color.length_squared() == 0.0:
            continue

        var d = mean - load_pose(viewmats, cid).camera_center()
        var distance = d.length()
        if distance > 0.0:
            d = d / distance
        var basis = sh_basis(d)
        var by_x, by_y, by_z = sh_basis_derivative(d)
        var d_dir = Vec3()
        comptime for i in range(16):
            if i < n_coeffs:
                var weight = d_color.dot(
                    Vec3(sh[g, i, 0], sh[g, i, 1], sh[g, i, 2])
                )
                d_dir += Vec3(by_x[i], by_y[i], by_z[i]) * weight
                comptime for k in range(CDIM):
                    grad_sh[g, i, k] += basis[i] * d_color[k]
        if distance > 0.0:
            d_mean += (d_dir - d * d.dot(d_dir)) / distance

    comptime for k in range(3):
        grad_means[g, k] += d_mean[k]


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
    _check_shapes(sh, means, viewmats, colors, degree)
    ctx.enqueue_function[eval_sh](
        sh,
        means,
        viewmats,
        colors,
        Int32(degree),
        grid_dim=(
            ceildiv(Int(means.dim[0]()), TPB),
            Int(viewmats.dim[0]()),
        ),
        block_dim=TPB,
    )


def sh_backward(
    ctx: DeviceContext,
    sh: ImmTileTensor[DTYPE, LayoutNK3, _],
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    grad_colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    grad_sh: MutTileTensor[DTYPE, LayoutNK3, _],
    grad_means: MutTileTensor[DTYPE, LayoutN3, _],
    degree: Int,
) raises:
    """Enqueue the derivative of `compute_colors_from_sh`.

    `colors` is what the forward pass wrote. The gradients are added to
    `grad_sh` and `grad_means`.
    """
    _check_shapes(sh, means, viewmats, colors, degree)
    if (
        Int(grad_colors.dim[0]()) != Int(colors.dim[0]())
        or Int(grad_colors.dim[1]()) != Int(colors.dim[1]())
        or Int(grad_sh.dim[0]()) != Int(sh.dim[0]())
        or Int(grad_sh.dim[1]()) != Int(sh.dim[1]())
        or Int(grad_means.dim[0]()) != Int(means.dim[0]())
    ):
        raise Error("sh: a gradient differs in shape from its value")
    ctx.enqueue_function[eval_sh_backward](
        sh,
        means,
        viewmats,
        colors,
        grad_colors,
        grad_sh,
        grad_means,
        Int32(degree),
        grid_dim=ceildiv(Int(means.dim[0]()), TPB),
        block_dim=TPB,
    )


def _check_shapes(
    sh: ImmTileTensor[DTYPE, LayoutNK3, _],
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    colors: TileTensor[DTYPE, LayoutCN3, _],
    degree: Int,
) raises:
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
