"""EWA projection of one gaussian, and its derivative.

A gaussian with rotation R and scales S has covariance (R S)(R S)^T. Seen
through a camera with rotation W, and linearized with the projection's Jacobian
J at its centre, it becomes a 2D gaussian with covariance M M^T for the 2x3
matrix M = J W R S. Working with the rows of M, rather than forming the 3D
covariance, is what keeps long thin gaussians accurate in float32.
"""

from std.math import ceildiv
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from layout import ImmTileTensor, MutTileTensor

from gsplat_kernels.config import (
    DTYPE,
    SPLAT_BLUR,
    TPB,
    Z_NEAR,
    LayoutC33,
    LayoutC44,
    LayoutCN2,
    LayoutCN3,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.utils_t import (
    Mat3,
    load_pose,
    matmul3x3,
    quat_to_rotmat,
    quat_to_rotmat_backward,
    transpose,
)
from gsplat_kernels.vec import Vec3, Vec4

# How far past the image edge a gaussian's centre may lie before its Jacobian
# stops following it, as a fraction of the half-width. The linear approximation
# degenerates out there and would smear huge splats across the view.
comptime JACOBIAN_MARGIN: Float32 = 0.3


struct Camera(Copyable, ImplicitlyCopyable, Movable):
    """One pinhole view: world -> camera pose, intrinsics and image size."""

    var rotation: Mat3
    var translation: Vec3
    var fx: Float32
    var fy: Float32
    var cx: Float32
    var cy: Float32
    var width: Float32
    var height: Float32

    def __init__(
        out self,
        viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
        ks: ImmTileTensor[DTYPE, LayoutC33, _],
        index: Int,
        width: Int32,
        height: Int32,
    ):
        comptime assert ks.flat_rank == 3
        var pose = load_pose(viewmats, index)
        self.rotation = pose.rotation
        self.translation = pose.translation
        self.fx = ks[index, 0, 0]
        self.fy = ks[index, 1, 1]
        self.cx = ks[index, 0, 2]
        self.cy = ks[index, 1, 2]
        self.width = Float32(width)
        self.height = Float32(height)

    def to_camera(self, point: Vec3) -> Vec3:
        return self.rotation * point + self.translation


struct Projection(Copyable, ImplicitlyCopyable, Movable):
    """A gaussian's 2D ellipse, and what its derivative needs.

    The ellipse is kept as the pixel centre (u, v) and the factors of its
    covariance that `rasterize.mojo` evaluates.
    """

    var u: Float32
    var v: Float32
    var var_x: Float32
    var var_y: Float32
    var shear: Float32  # cov_xy / var_y
    var inv_var_x_given_y: Float32  # var_y / det
    var inv_var_y: Float32

    var center: Vec3  # in camera space
    var axes: Mat3  # W R
    var tx: Float32  # ray slope the Jacobian is taken at
    var ty: Float32
    var row0: Vec3  # rows of J W R, before scaling
    var row1: Vec3
    var m0: Vec3  # rows of M
    var m1: Vec3

    def __init__(out self, cam: Camera, center: Vec3, quat: Vec4, scale: Vec3):
        """Project a gaussian whose camera-space `center` has z >= Z_NEAR."""
        self.center = center
        var inv_z = 1.0 / center[2]
        var slope_x = center[0] * inv_z
        var slope_y = center[1] * inv_z
        self.u = cam.fx * slope_x + cam.cx
        self.v = cam.fy * slope_y + cam.cy

        # J is [[fx/z, 0, -fx*tx/z], [0, fy/z, -fy*ty/z]] for the ray slope
        # (tx, ty), held near the view.
        comptime margin = 0.5 * JACOBIAN_MARGIN
        var margin_x = margin * cam.width
        var margin_y = margin * cam.height
        self.tx = slope_x.clamp(
            -(cam.cx + margin_x) / cam.fx,
            (cam.width - cam.cx + margin_x) / cam.fx,
        )
        self.ty = slope_y.clamp(
            -(cam.cy + margin_y) / cam.fy,
            (cam.height - cam.cy + margin_y) / cam.fy,
        )

        self.axes = matmul3x3(cam.rotation, quat_to_rotmat(quat.unit_vector()))
        var axis_z = self.axes.row(2)
        self.row0 = (self.axes.row(0) - axis_z * self.tx) * (cam.fx * inv_z)
        self.row1 = (self.axes.row(1) - axis_z * self.ty) * (cam.fy * inv_z)
        self.m0 = self.row0 * scale
        self.m1 = self.row1 * scale

        # det(M M^T) is |m0 x m1|^2. Unlike var_x * var_y - cov_xy^2 it cannot
        # cancel to zero or below for a long thin splat, and the blur then
        # keeps the determinant away from zero.
        var normal = self.m0.cross(self.m1)
        var var_x = self.m0.dot(self.m0)
        var var_y = self.m1.dot(self.m1)
        var det = normal.dot(normal) + SPLAT_BLUR * (var_x + var_y + SPLAT_BLUR)
        self.var_x = var_x + SPLAT_BLUR
        self.var_y = var_y + SPLAT_BLUR
        self.inv_var_y = 1.0 / self.var_y
        self.shear = self.m0.dot(self.m1) * self.inv_var_y
        self.inv_var_x_given_y = self.var_y / det


def project_gaussian_backward(
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    quats: ImmTileTensor[DTYPE, LayoutN4, ImmUnsafeUntrackedOrigin],
    scales: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, ImmUnsafeUntrackedOrigin],
    ks: ImmTileTensor[DTYPE, LayoutC33, ImmUnsafeUntrackedOrigin],
    grad_means2d: ImmTileTensor[DTYPE, LayoutCN2, ImmUnsafeUntrackedOrigin],
    grad_ellipses: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    grad_means: MutTileTensor[DTYPE, LayoutN3, MutUnsafeUntrackedOrigin],
    grad_quats: MutTileTensor[DTYPE, LayoutN4, MutUnsafeUntrackedOrigin],
    grad_scales: MutTileTensor[DTYPE, LayoutN3, MutUnsafeUntrackedOrigin],
    image_width: Int32,
    image_height: Int32,
):
    """Carry each 2D gradient back to the 3D gaussian, summed over cameras."""
    comptime assert means.flat_rank == 2
    comptime assert quats.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert grad_means2d.flat_rank == 3
    comptime assert grad_ellipses.flat_rank == 3
    comptime assert grad_means.flat_rank == 2
    comptime assert grad_quats.flat_rank == 2
    comptime assert grad_scales.flat_rank == 2

    var g = global_idx.x
    if g >= Int(means.dim[0]()):
        return
    var mean = Vec3(means[g, 0], means[g, 1], means[g, 2])
    var quat = Vec4(quats[g, 0], quats[g, 1], quats[g, 2], quats[g, 3])
    var scale = Vec3(scales[g, 0], scales[g, 1], scales[g, 2])
    var d_mean = Vec3()
    var d_scale = Vec3()
    var d_rot = Mat3()

    for cid in range(Int(viewmats.dim[0]())):
        var cam = Camera(viewmats, ks, cid, image_width, image_height)
        var center = cam.to_camera(mean)
        if center[2] < Z_NEAR:
            continue
        var p = Projection(cam, center, quat, scale)
        var d_u: Float32 = grad_means2d[cid, g, 0]
        var d_v: Float32 = grad_means2d[cid, g, 1]
        var d_shear: Float32 = grad_ellipses[cid, g, 0]
        var d_inv_x: Float32 = grad_ellipses[cid, g, 1]
        var d_inv_y: Float32 = grad_ellipses[cid, g, 2]

        # With w = var_x_given_y = var_x - cov_xy^2 / var_y:
        #   dw     = 2 (m0 - shear m1) . (dm0 - shear dm1)
        #   dshear = (m1 . dm0 + (m0 - 2 shear m1) . dm1) / var_y
        # Keeping the residual m0 - shear m1 whole avoids subtracting the much
        # larger var_x and cov_xy terms from each other.
        var residual = p.m0 - p.m1 * p.shear
        var d_w = -d_inv_x * p.inv_var_x_given_y * p.inv_var_x_given_y
        var d_var_y = -d_inv_y * p.inv_var_y * p.inv_var_y
        var d_cov = d_shear * p.inv_var_y
        var d_m0 = residual * (2.0 * d_w) + p.m1 * d_cov
        var d_m1 = residual * (d_cov - 2.0 * d_w * p.shear) + p.m1 * (
            2.0 * d_var_y - d_cov * p.shear
        )

        d_scale += d_m0 * p.row0 + d_m1 * p.row1

        # row0 = (axes[0] - tx axes[2]) fx/z, and likewise row1.
        var inv_z = 1.0 / center[2]
        var d_row0 = d_m0 * scale * (cam.fx * inv_z)
        var d_row1 = d_m1 * scale * (cam.fy * inv_z)
        var d_axes = Mat3(d_row0, d_row1, -(d_row0 * p.tx + d_row1 * p.ty))
        var to_world = transpose(cam.rotation)
        d_rot += matmul3x3(to_world, d_axes)

        # The centre moves the ellipse, and through the slope and the depth
        # also its shape. A slope that was held back does not follow.
        var slope_x = center[0] * inv_z
        var slope_y = center[1] * inv_z
        var d_slope_x = d_u * cam.fx
        var d_slope_y = d_v * cam.fy
        if p.tx == slope_x:
            d_slope_x -= d_row0.dot(p.axes.row(2))
        if p.ty == slope_y:
            d_slope_y -= d_row1.dot(p.axes.row(2))
        var d_z = -(
            d_slope_x * slope_x
            + d_slope_y * slope_y
            + d_m0.dot(p.m0)
            + d_m1.dot(p.m1)
        )
        d_mean += to_world * (Vec3(d_slope_x, d_slope_y, d_z) * inv_z)

    var d_quat = quat_to_rotmat_backward(quat, d_rot)
    comptime for k in range(3):
        grad_means[g, k] += d_mean[k]
        grad_scales[g, k] += d_scale[k]
    comptime for k in range(4):
        grad_quats[g, k] += d_quat[k]


def project_backward(
    ctx: DeviceContext,
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    quats: ImmTileTensor[DTYPE, LayoutN4, _],
    scales: ImmTileTensor[DTYPE, LayoutN3, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    ks: ImmTileTensor[DTYPE, LayoutC33, _],
    grad_means2d: ImmTileTensor[DTYPE, LayoutCN2, _],
    grad_ellipses: ImmTileTensor[DTYPE, LayoutCN3, _],
    grad_means: MutTileTensor[DTYPE, LayoutN3, _],
    grad_quats: MutTileTensor[DTYPE, LayoutN4, _],
    grad_scales: MutTileTensor[DTYPE, LayoutN3, _],
    image_width: Int,
    image_height: Int,
) raises:
    """Enqueue the derivative of the projection, adding to the last three."""
    ctx.enqueue_function[project_gaussian_backward](
        means,
        quats,
        scales,
        viewmats,
        ks,
        grad_means2d,
        grad_ellipses,
        grad_means,
        grad_quats,
        grad_scales,
        Int32(image_width),
        Int32(image_height),
        grid_dim=ceildiv(Int(means.dim[0]()), TPB),
        block_dim=TPB,
    )
