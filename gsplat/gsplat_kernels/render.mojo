"""Gaussians on the device in, images on the device out, and back again.

`render` projects, bins, depth-sorts and rasterizes. `render_backward` turns
the gradient of a loss by the image into its gradient by the gaussians. The
number of gaussians and cameras and the image size are all read from the
tensors.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import (
    CDIM,
    DTYPE,
    LayoutC33,
    LayoutC44,
    LayoutCHW,
    LayoutCHW3,
    LayoutCN,
    LayoutCN3,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.intersect import TileBins, bin_gaussians
from gsplat_kernels.project import project_backward
from gsplat_kernels.rasterize import rasterize, rasterize_backward


def render(
    ctx: DeviceContext,
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    quats: ImmTileTensor[DTYPE, LayoutN4, _],
    scales: ImmTileTensor[DTYPE, LayoutN3, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    ks: ImmTileTensor[DTYPE, LayoutC33, _],
    render_colors: MutTileTensor[DTYPE, LayoutCHW3, _],
    render_alphas: MutTileTensor[DTYPE, LayoutCHW, _],
) raises -> TileBins:
    """Render every camera's view over black into the caller's buffers.

    Inputs are render values, not the trainer's raw parameters: linear scales,
    opacities in [0, 1], RGB colours, and (x, y, z, w) quaternions of any
    length. The final kernels are only enqueued; synchronize `ctx` before
    reading. The returned tile lists are what `render_backward` needs.
    """
    var n = Int(means.dim[0]())
    var n_cameras = Int(viewmats.dim[0]())
    var height = Int(render_alphas.dim[1]())
    var width = Int(render_alphas.dim[2]())
    if (
        Int(quats.dim[0]()) != n
        or Int(scales.dim[0]()) != n
        or Int(colors.dim[1]()) != n
        or Int(opacities.dim[1]()) != n
    ):
        raise Error("render: tensors disagree on the number of gaussians")
    if (
        Int(colors.dim[0]()) != n_cameras
        or Int(opacities.dim[0]()) != n_cameras
        or Int(ks.dim[0]()) != n_cameras
        or Int(render_colors.dim[0]()) != n_cameras
        or Int(render_alphas.dim[0]()) != n_cameras
    ):
        raise Error("render: tensors disagree on the number of cameras")
    if (
        Int(render_colors.dim[1]()) != height
        or Int(render_colors.dim[2]()) != width
    ):
        raise Error("render: colour and alpha images differ in size")

    var bins = bin_gaussians(
        ctx, means, quats, scales, opacities, viewmats, ks, width, height
    )
    var backgrounds = ctx.enqueue_create_buffer[DTYPE](n_cameras * CDIM)
    backgrounds.enqueue_fill(0.0)
    rasterize(
        ctx,
        TileTensor(bins.means2d, row_major(n_cameras, n, Idx[2])),
        TileTensor(bins.ellipses, row_major(n_cameras, n, Idx[3])),
        colors,
        opacities,
        TileTensor(backgrounds, row_major(n_cameras, Idx[CDIM])),
        TileTensor(bins.tile_offsets, row_major(len(bins.tile_offsets))),
        TileTensor(bins.ids, row_major(len(bins.ids))),
        render_colors,
        render_alphas,
    )
    return bins^


def render_backward(
    ctx: DeviceContext,
    bins: TileBins,
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    quats: ImmTileTensor[DTYPE, LayoutN4, _],
    scales: ImmTileTensor[DTYPE, LayoutN3, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    ks: ImmTileTensor[DTYPE, LayoutC33, _],
    render_colors: ImmTileTensor[DTYPE, LayoutCHW3, _],
    render_alphas: ImmTileTensor[DTYPE, LayoutCHW, _],
    grad_render_colors: ImmTileTensor[DTYPE, LayoutCHW3, _],
    grad_render_alphas: ImmTileTensor[DTYPE, LayoutCHW, _],
    grad_means: MutTileTensor[DTYPE, LayoutN3, _],
    grad_quats: MutTileTensor[DTYPE, LayoutN4, _],
    grad_scales: MutTileTensor[DTYPE, LayoutN3, _],
    grad_colors: MutTileTensor[DTYPE, LayoutCN3, _],
    grad_opacities: MutTileTensor[DTYPE, LayoutCN, _],
) raises -> DeviceBuffer[DTYPE]:
    """Add a loss's gradient by every gaussian to the last five tensors.

    Returns the gradient by the projected centres, [C, N, 2] in pixels, which
    shows where more gaussians are needed.

    Takes the inputs of `render`, the tile lists and image it produced, and
    the loss's gradient by that image. Clear the outputs before the first call:
    adding lets several losses or views share them. Kernels are only enqueued.
    """
    var n = Int(means.dim[0]())
    var n_cameras = Int(viewmats.dim[0]())
    var height = Int(render_alphas.dim[1]())
    var width = Int(render_alphas.dim[2]())
    if (
        Int(grad_means.dim[0]()) != n
        or Int(grad_quats.dim[0]()) != n
        or Int(grad_scales.dim[0]()) != n
        or Int(grad_colors.dim[1]()) != n
        or Int(grad_opacities.dim[1]()) != n
        or Int(grad_colors.dim[0]()) != n_cameras
        or Int(grad_opacities.dim[0]()) != n_cameras
        or len(bins.means2d) != n_cameras * n * 2
    ):
        raise Error("render_backward: a gradient differs in shape")
    if (
        Int(grad_render_colors.dim[0]()) != n_cameras
        or Int(grad_render_colors.dim[1]()) != height
        or Int(grad_render_colors.dim[2]()) != width
        or Int(grad_render_alphas.dim[0]()) != n_cameras
        or Int(grad_render_alphas.dim[1]()) != height
        or Int(grad_render_alphas.dim[2]()) != width
    ):
        raise Error("render_backward: image gradients differ in shape")

    var grad_means2d = ctx.enqueue_create_buffer[DTYPE](n_cameras * n * 2)
    var grad_ellipses = ctx.enqueue_create_buffer[DTYPE](n_cameras * n * 3)
    grad_means2d.enqueue_fill(0.0)
    grad_ellipses.enqueue_fill(0.0)
    rasterize_backward(
        ctx,
        TileTensor(bins.means2d, row_major(n_cameras, n, Idx[2])),
        TileTensor(bins.ellipses, row_major(n_cameras, n, Idx[3])),
        colors,
        opacities,
        TileTensor(bins.tile_offsets, row_major(len(bins.tile_offsets))),
        TileTensor(bins.ids, row_major(len(bins.ids))),
        render_colors,
        render_alphas,
        grad_render_colors,
        grad_render_alphas,
        TileTensor(grad_means2d, row_major(n_cameras, n, Idx[2])),
        TileTensor(grad_ellipses, row_major(n_cameras, n, Idx[3])),
        grad_colors,
        grad_opacities,
    )
    project_backward(
        ctx,
        means,
        quats,
        scales,
        viewmats,
        ks,
        TileTensor(grad_means2d, row_major(n_cameras, n, Idx[2])).as_imm(),
        TileTensor(grad_ellipses, row_major(n_cameras, n, Idx[3])).as_imm(),
        grad_means,
        grad_quats,
        grad_scales,
        width,
        height,
    )
    return grad_means2d^
