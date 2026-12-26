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

from std.math import ceildiv, exp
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
)
from gsplat_kernels.intersect import TileBins
from gsplat_kernels.optim import Parameter, zeros_like
from gsplat_kernels.render import render, render_backward
from gsplat_kernels.spherical_harmonics import (
    compute_colors_from_sh,
    sh_backward,
)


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


@fieldwise_init
struct GaussianModel(Movable):
    var count: Int
    var sh_degree: Int  # degree in use; `sh` may hold more coefficients
    var means: Parameter  # [N, 3]
    var quats: Parameter  # [N, 4], (x, y, z, w) of any length
    var log_scales: Parameter  # [N, 3]
    var logit_opacities: Parameter  # [N]
    var sh: Parameter  # [N, K, 3]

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
        )

    def backward(mut self, ctx: DeviceContext, output: RenderOutput) raises:
        """Add the loss's gradient by every parameter to its `grad`."""
        ref cameras = output.cameras
        var n = self.count
        var c = cameras.count
        var n_coeffs = len(self.sh.data) // (n * CDIM)
        var alpha_shape = row_major(c, cameras.height, cameras.width)

        var grad_scales = zeros_like(ctx, output.scales)
        var grad_opacities = zeros_like(ctx, output.opacities)
        var grad_colors = zeros_like(ctx, output.colors)
        render_backward(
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
