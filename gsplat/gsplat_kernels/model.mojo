"""The gaussians being trained, and one training step's forward and backward.

As in the reference 3DGS trainer, the parameters are log scales and logit
opacities, so that any value the optimizer steps to is a valid one. `render`
turns them into what the renderer takes, and `backward` returns through the
same steps in reverse. A training step reads like PyTorch:

    optimizer.zero_grad()
    var output = model.render(ctx, cameras)
    var loss = image_loss(
        ctx,
        TileTensor(output.image.data, shape),
        TileTensor(target, shape),
        TileTensor(output.image.grad, shape),
    )
    model.backward(ctx, output)
    optimizer.step(ctx)
"""

from std.math import ceildiv, exp, log, pi, tan
from std.utils.numerics import max_finite
from max.gpu import block_idx, global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import (
    CDIM,
    DTYPE,
    TPB,
    LayoutCHW3,
    LayoutCN,
    LayoutN,
    LayoutN3,
)
from gsplat_kernels.image import RgbImage
from gsplat_kernels.intersect import TileBins
from gsplat_kernels.optim import Parameter, upload, zeros_like
from gsplat_kernels.render import render, render_backward
from gsplat_kernels.spherical_harmonics import (
    SH_C0,
    compute_colors_from_sh,
    sh_backward,
)
from gsplat_kernels.vec import Vec3

comptime INITIAL_OPACITY: Float32 = 0.1


@fieldwise_init
struct Cameras(Copyable, Movable):
    """One or more pinhole cameras that share an image size."""

    var count: Int
    var width: Int
    var height: Int
    var viewmats: DeviceBuffer[DTYPE]  # [C, 4, 4], world to camera
    var ks: DeviceBuffer[DTYPE]  # [C, 3, 3], in pixels

    def image_shape(self) -> LayoutCHW3:
        return row_major(self.count, self.height, self.width, Idx[CDIM])

    @staticmethod
    def look_at(
        ctx: DeviceContext,
        eye: Vec3,
        target: Vec3,
        width: Int,
        height: Int,
        fov: Float32 = 60.0,  # degrees across the longer side of the image
        up: Vec3 = Vec3(0.0, -1.0, 0.0),  # as in most scenes from COLMAP
    ) raises -> Cameras:
        """One camera at `eye`, with `target` in the middle of its image."""
        var forward = target - eye
        var right = forward.cross(up)
        if not right.length() > 1e-6 * forward.length():
            raise Error("look_at: the camera looks straight along `up`")
        forward = forward.unit_vector()
        right = right.unit_vector()
        var down = forward.cross(right)
        var viewmat: List[Float32] = []
        for axis in [right, down, forward]:
            viewmat.extend([axis.x(), axis.y(), axis.z(), -axis.dot(eye)])
        viewmat.extend([Float32(0.0), 0.0, 0.0, 1.0])

        var size = Float32(max(width, height))
        var focal = size / (2.0 * tan(fov * Float32(pi) / 360.0))
        # fmt: off
        var k: List[Float32] = [
            focal, 0.0, Float32(width) / 2.0,
            0.0, focal, Float32(height) / 2.0,
            0.0, 0.0, 1.0,
        ]
        # fmt: on
        return Cameras(1, width, height, upload(ctx, viewmat), upload(ctx, k))


@fieldwise_init
struct RenderOutput(Movable):
    """The images, and the intermediate values `backward` needs again.

    Put the loss's gradient in `image.grad` and `alpha.grad`, which start at
    zero, before going backward.
    """

    var cameras: Cameras
    var image: Parameter  # [C, H, W, 3]
    var alpha: Parameter  # [C, H, W]
    var scales: DeviceBuffer[DTYPE]  # [N, 3]
    var opacities: DeviceBuffer[DTYPE]  # [C, N]
    var colors: DeviceBuffer[DTYPE]  # [C, N, 3]
    var bins: TileBins
    # [C, N, 2], by the projected centres; `backward` fills it in.
    var grad_means2d: Optional[DeviceBuffer[DTYPE]]

    def to_rgb(self) raises -> RgbImage:
        """The first camera's image, in 8 bits, ready for `save_png`."""
        var width = self.cameras.width
        var height = self.cameras.height
        var pixels = List[UInt8](capacity=width * height * CDIM)
        with self.image.data.map_to_host() as values:
            for i in range(width * height * CDIM):
                pixels.append(UInt8(values[i].clamp(0.0, 1.0) * 255.0 + 0.5))
        return RgbImage(width, height, pixels^)


@fieldwise_init
struct GaussianModel(Movable):
    var count: Int
    var sh_degree: Int  # degree in use; `sh` may hold more coefficients
    var means: Parameter  # [N, 3]
    var quats: Parameter  # [N, 4], (x, y, z, w) of any length
    var log_scales: Parameter  # [N, 3]
    var logit_opacities: Parameter  # [N]
    var sh: Parameter  # [N, K, 3]

    def parameters(self) -> List[Parameter]:
        return [
            self.means.copy(),
            self.quats.copy(),
            self.log_scales.copy(),
            self.logit_opacities.copy(),
            self.sh.copy(),
        ]

    @staticmethod
    def from_points(
        ctx: DeviceContext,
        positions: List[Float32],  # [N, 3]
        colors: List[Float32],  # [N, 3], in [0, 1]
        max_sh_degree: Int = 3,
    ) raises -> GaussianModel:
        """The reference trainer's start: one faint ball per point.

        Each is as large as the typical distance to its three nearest
        neighbours. `sh_degree` starts at 0, the plain colour; raise it, up to
        `max_sh_degree`, as training goes on.
        """
        var n = len(positions) // 3
        if len(positions) != n * 3 or len(colors) != n * 3:
            raise Error("from_points: need three values per point")
        if n < 4:
            raise Error("from_points: need at least four points")
        var means = Parameter(ctx, positions)

        var log_scales = Parameter(ctx, n * 3)
        ctx.enqueue_function[neighbour_scale_kernel](
            TileTensor(means.data, row_major(n, Idx[3])).as_imm(),
            TileTensor(log_scales.data, row_major(n, Idx[3])),
            grid_dim=ceildiv(n, TPB),
            block_dim=TPB,
        )

        var n_coeffs = (max_sh_degree + 1) * (max_sh_degree + 1)
        var quats: List[Float32] = []
        var sh = List[Float32](length=n * n_coeffs * CDIM, fill=0.0)
        for g in range(n):
            quats.extend([Float32(0.0), 0.0, 0.0, 1.0])
            for k in range(CDIM):
                sh[g * n_coeffs * CDIM + k] = (
                    colors[g * CDIM + k] - 0.5
                ) / SH_C0
        var logits = List[Float32](
            length=n, fill=log(INITIAL_OPACITY / (1.0 - INITIAL_OPACITY))
        )
        return GaussianModel(
            n,
            0,
            means^,
            Parameter(ctx, quats),
            log_scales^,
            Parameter(ctx, logits),
            Parameter(ctx, sh),
        )

    def render(
        self, ctx: DeviceContext, cameras: Cameras
    ) raises -> RenderOutput:
        var n = self.count
        var c = cameras.count
        var n_coeffs = len(self.sh.data) // (n * CDIM)
        var n_pixels = c * cameras.height * cameras.width

        var scales = ctx.enqueue_create_buffer[DTYPE](n * 3)
        ctx.enqueue_function[exp_kernel](
            TileTensor(self.log_scales.data, row_major(n * 3)).as_imm(),
            TileTensor(scales, row_major(n * 3)),
            grid_dim=ceildiv(n * 3, TPB),
            block_dim=TPB,
        )
        var opacities = ctx.enqueue_create_buffer[DTYPE](c * n)
        ctx.enqueue_function[sigmoid_kernel](
            TileTensor(self.logit_opacities.data, row_major(n)).as_imm(),
            TileTensor(opacities, row_major(c, n)),
            grid_dim=(ceildiv(n, TPB), c),
            block_dim=TPB,
        )
        var colors = ctx.enqueue_create_buffer[DTYPE](c * n * CDIM)
        compute_colors_from_sh(
            ctx,
            TileTensor(self.sh.data, row_major(n, n_coeffs, Idx[3])),
            TileTensor(self.means.data, row_major(n, Idx[3])),
            TileTensor(cameras.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(colors, row_major(c, n, Idx[3])),
            self.sh_degree,
        )

        var image = Parameter(ctx, n_pixels * CDIM)
        var alpha = Parameter(ctx, n_pixels)
        var bins = render(
            ctx,
            TileTensor(self.means.data, row_major(n, Idx[3])),
            TileTensor(self.quats.data, row_major(n, Idx[4])),
            TileTensor(scales, row_major(n, Idx[3])),
            TileTensor(colors, row_major(c, n, Idx[3])),
            TileTensor(opacities, row_major(c, n)),
            TileTensor(cameras.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(cameras.ks, row_major(c, Idx[3], Idx[3])),
            TileTensor(image.data, cameras.image_shape()),
            TileTensor(alpha.data, row_major(c, cameras.height, cameras.width)),
        )
        return RenderOutput(
            cameras.copy(),
            image^,
            alpha^,
            scales^,
            opacities^,
            colors^,
            bins^,
            None,
        )

    def backward(mut self, ctx: DeviceContext, mut output: RenderOutput) raises:
        """Add the loss's gradient by every parameter to its `grad`."""
        ref cameras = output.cameras
        var n = self.count
        var c = cameras.count
        var n_coeffs = len(self.sh.data) // (n * CDIM)
        var alpha_shape = row_major(c, cameras.height, cameras.width)

        var grad_scales = zeros_like(ctx, output.scales)
        var grad_opacities = zeros_like(ctx, output.opacities)
        var grad_colors = zeros_like(ctx, output.colors)
        output.grad_means2d = render_backward(
            ctx,
            output.bins,
            TileTensor(self.means.data, row_major(n, Idx[3])),
            TileTensor(self.quats.data, row_major(n, Idx[4])),
            TileTensor(output.scales, row_major(n, Idx[3])),
            TileTensor(output.colors, row_major(c, n, Idx[3])),
            TileTensor(output.opacities, row_major(c, n)),
            TileTensor(cameras.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(cameras.ks, row_major(c, Idx[3], Idx[3])),
            TileTensor(output.image.data, cameras.image_shape()),
            TileTensor(output.alpha.data, alpha_shape),
            TileTensor(output.image.grad, cameras.image_shape()),
            TileTensor(output.alpha.grad, alpha_shape),
            TileTensor(self.means.grad, row_major(n, Idx[3])),
            TileTensor(self.quats.grad, row_major(n, Idx[4])),
            TileTensor(grad_scales, row_major(n, Idx[3])),
            TileTensor(grad_colors, row_major(c, n, Idx[3])),
            TileTensor(grad_opacities, row_major(c, n)),
        )
        sh_backward(
            ctx,
            TileTensor(self.sh.data, row_major(n, n_coeffs, Idx[3])),
            TileTensor(self.means.data, row_major(n, Idx[3])),
            TileTensor(cameras.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(output.colors, row_major(c, n, Idx[3])),
            TileTensor(grad_colors, row_major(c, n, Idx[3])),
            TileTensor(self.sh.grad, row_major(n, n_coeffs, Idx[3])),
            TileTensor(self.means.grad, row_major(n, Idx[3])),
            self.sh_degree,
        )
        ctx.enqueue_function[exp_backward_kernel](
            TileTensor(output.scales, row_major(n * 3)).as_imm(),
            TileTensor(grad_scales, row_major(n * 3)).as_imm(),
            TileTensor(self.log_scales.grad, row_major(n * 3)),
            grid_dim=ceildiv(n * 3, TPB),
            block_dim=TPB,
        )
        ctx.enqueue_function[sigmoid_backward_kernel](
            TileTensor(output.opacities, row_major(c, n)).as_imm(),
            TileTensor(grad_opacities, row_major(c, n)).as_imm(),
            TileTensor(self.logit_opacities.grad, row_major(n)),
            grid_dim=ceildiv(n, TPB),
            block_dim=TPB,
        )


def neighbour_scale_kernel(
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    log_scales: MutTileTensor[DTYPE, LayoutN3, MutUnsafeUntrackedOrigin],
):
    """Log of the root mean square distance to the three nearest points.

    Compares every pair of points, which a GPU does quickly enough for the
    point clouds COLMAP makes.
    """
    comptime assert means.flat_rank == 2
    comptime assert log_scales.flat_rank == 2
    var g = global_idx.x
    var n = Int(means.dim[0]())
    if g >= n:
        return
    var mean = Vec3(means[g, 0], means[g, 1], means[g, 2])
    # Squared distances, a <= b <= c.
    var a = max_finite[DTYPE]()
    var b = a
    var c = a
    for j in range(n):
        if j == g:
            continue
        var other = Vec3(means[j, 0], means[j, 1], means[j, 2])
        var d = (other - mean).length_squared()
        if d < c:
            c = max(d, b)
            b = max(min(d, b), a)
            a = min(d, a)
    # Points in the same place still get some size.
    var mean_squared = max((a + b + c) / 3.0, 1e-7)
    comptime for k in range(3):
        log_scales[g, k] = 0.5 * log(mean_squared)


def exp_kernel(
    x: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    y: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    comptime assert x.flat_rank == 1
    comptime assert y.flat_rank == 1
    var i = global_idx.x
    if i < Int(x.dim[0]()):
        y[i] = exp(x[i])


def exp_backward_kernel(
    y: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    grad_y: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    grad_x: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    comptime assert y.flat_rank == 1
    comptime assert grad_y.flat_rank == 1
    comptime assert grad_x.flat_rank == 1
    var i = global_idx.x
    if i < Int(y.dim[0]()):
        grad_x[i] += grad_y[i] * y[i]


def sigmoid_kernel(
    x: ImmTileTensor[DTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    y: MutTileTensor[DTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
):
    """The same values for every camera, as the renderer expects."""
    comptime assert x.flat_rank == 1
    comptime assert y.flat_rank == 2
    var i = global_idx.x
    if i < Int(x.dim[0]()):
        y[block_idx.y, i] = 1.0 / (1.0 + exp(-x[i]))


def sigmoid_backward_kernel(
    y: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    grad_y: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    grad_x: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    comptime assert y.flat_rank == 2
    comptime assert grad_y.flat_rank == 2
    comptime assert grad_x.flat_rank == 1
    var i = global_idx.x
    if i >= Int(grad_x.dim[0]()):
        return
    for c in range(Int(y.dim[0]())):
        grad_x[i] += grad_y[c, i] * y[c, i] * (1.0 - y[c, i])
