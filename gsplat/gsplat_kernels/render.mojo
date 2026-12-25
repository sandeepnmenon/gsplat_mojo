"""The forward pass: gaussians on the device in, images on the device out.

Projects, bins, depth-sorts and rasterizes. The number of gaussians and cameras
and the image size are all read from the tensors.
"""

from max.gpu.host import DeviceContext
from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import (
    CDIM,
    DTYPE,
    IDTYPE,
    LayoutC33,
    LayoutC44,
    LayoutCHW,
    LayoutCHW3,
    LayoutCN,
    LayoutCN3,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.intersect import bin_gaussians
from gsplat_kernels.rasterize import rasterize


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
) raises:
    """Render every camera's view over black into the caller's buffers.

    Inputs are render values, not the trainer's raw parameters: linear scales,
    opacities in [0, 1], RGB colours, and normalized (x, y, z, w) quaternions.
    The final kernels are only enqueued; synchronize `ctx` before reading.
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
    var n_tiles = n_cameras * bins.n_tiles_y * bins.n_tiles_x
    var backgrounds = ctx.enqueue_create_buffer[DTYPE](n_cameras * CDIM)
    var masks = ctx.enqueue_create_buffer[IDTYPE](n_tiles)
    var last_ids = ctx.enqueue_create_buffer[IDTYPE](n_cameras * height * width)
    backgrounds.enqueue_fill(0.0)
    masks.enqueue_fill(1)
    rasterize(
        ctx,
        TileTensor(bins.means2d, row_major(n_cameras, n, Idx[2])),
        TileTensor(bins.ellipses, row_major(n_cameras, n, Idx[3])),
        colors,
        opacities,
        TileTensor(backgrounds, row_major(n_cameras, Idx[CDIM])),
        TileTensor(masks, row_major(n_cameras, bins.n_tiles_y, bins.n_tiles_x)),
        TileTensor(bins.tile_offsets, row_major(n_tiles + 1)),
        TileTensor(bins.ids, row_major(len(bins.ids))),
        render_colors,
        render_alphas,
        TileTensor(last_ids, row_major(n_cameras, height, width)),
    )
