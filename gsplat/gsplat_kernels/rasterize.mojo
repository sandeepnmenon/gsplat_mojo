"""Tile-based gaussian rasterization — the forward kernel.

One thread block per (camera, tile); the gaussians for a tile are streamed
through shared memory in block-sized batches and alpha-composited
front-to-back.

Each gaussian arrives already projected to a 2D ellipse (EWA splatting): with
d the offset from its centre and C its 2D covariance, its opacity at a pixel
falls off as exp(-d^T C^-1 d / 2). That product is evaluated as a sum of two
squares,

    (dx - shear * dy)^2 / var_x_given_y + dy^2 / var_y

with shear = cov_xy / var_y and var_x_given_y = det(C) / var_y. Expanding it
into the entries of C^-1 instead would subtract numbers that nearly cancel for
a long thin splat, which float32 cannot afford.

Contributions are composited in `ids` order, so that list must be depth-sorted
per tile. `intersect.mojo` produces both.
"""

from std.math import ceildiv, exp
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from layout import ImmTileTensor, MutTileTensor, row_major, stack_allocation

from gsplat_kernels.config import (
    BLOCK_SIZE,
    CDIM,
    DTYPE,
    IDTYPE,
    MAX_ALPHA,
    MIN_ALPHA,
    T_EPS,
    TILE,
    LayoutCHW,
    LayoutCHW3,
    LayoutCN,
    LayoutCN2,
    LayoutCN3,
    LayoutN,
    LayoutN3,
)
from gsplat_kernels.vec import Vec3


def rasterize_tile(
    means2d: ImmTileTensor[DTYPE, LayoutCN2, ImmUnsafeUntrackedOrigin],
    ellipses: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    colors: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    opacities: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    backgrounds: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    masks: ImmTileTensor[IDTYPE, LayoutCHW, ImmUnsafeUntrackedOrigin],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    ids: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    render_colors: MutTileTensor[DTYPE, LayoutCHW3, MutUnsafeUntrackedOrigin],
    render_alphas: MutTileTensor[DTYPE, LayoutCHW, MutUnsafeUntrackedOrigin],
    last_ids: MutTileTensor[IDTYPE, LayoutCHW, MutUnsafeUntrackedOrigin],
):
    comptime assert means2d.flat_rank == 3
    comptime assert ellipses.flat_rank == 3
    comptime assert colors.flat_rank == 3
    comptime assert opacities.flat_rank == 2
    comptime assert backgrounds.flat_rank == 2
    comptime assert masks.flat_rank == 3
    comptime assert tile_offsets.flat_rank == 1
    comptime assert ids.flat_rank == 1
    comptime assert render_colors.flat_rank == 4
    comptime assert render_alphas.flat_rank == 3
    comptime assert last_ids.flat_rank == 3

    var cid = block_idx.z
    var tile_row = block_idx.y
    var tile_col = block_idx.x
    var i = tile_row * TILE + thread_idx.y
    var j = tile_col * TILE + thread_idx.x
    # Tiles on the right and bottom edges may hang over the image.
    var inside = i < Int(render_alphas.dim[1]()) and j < Int(
        render_alphas.dim[2]()
    )

    # A masked-out tile is uniform across the block, so returning here cannot
    # strand some threads of the block at a later barrier().
    if masks[cid, tile_row, tile_col] == 0:
        if inside:
            comptime for k in range(CDIM):
                render_colors[cid, i, j, k] = backgrounds[cid, k]
            render_alphas[cid, i, j] = 0.0
            last_ids[cid, i, j] = 0
        return

    # Range of this tile's gaussians inside ids.
    var tile = (cid * Int(masks.dim[1]()) + tile_row) * Int(
        masks.dim[2]()
    ) + tile_col
    var range_start = Int(tile_offsets[tile])
    var range_end = Int(tile_offsets[tile + 1])

    var id_batch = stack_allocation[IDTYPE, address_space=AddressSpace.shared](
        row_major[BLOCK_SIZE]()
    )
    # Each gaussian as (centre x, centre y, opacity) and its ellipse.
    var center_batch = stack_allocation[
        DTYPE, address_space=AddressSpace.shared
    ](row_major[BLOCK_SIZE, 3]())
    var ellipse_batch = stack_allocation[
        DTYPE, address_space=AddressSpace.shared
    ](row_major[BLOCK_SIZE, 3]())
    comptime assert id_batch.flat_rank == 1
    comptime assert center_batch.flat_rank == 2
    comptime assert ellipse_batch.flat_rank == 2

    var px = Float32(j) + 0.5
    var py = Float32(i) + 0.5
    var done = not inside
    var transmittance: Float32 = 1.0
    var cur_idx: Int32 = 0
    var pix_out = Vec3()
    var tr = thread_idx.x + thread_idx.y * TILE

    for batch_start in range(range_start, range_end, BLOCK_SIZE):
        # Every thread of the block runs the same number of iterations, so the
        # barriers below are reached uniformly even by finished pixels.
        barrier()

        var idx = batch_start + tr
        if idx < range_end:
            var g = Int(ids[idx])
            id_batch[tr] = Int32(g)
            center_batch[tr, 0] = means2d[cid, g, 0]
            center_batch[tr, 1] = means2d[cid, g, 1]
            center_batch[tr, 2] = opacities[cid, g]
            comptime for k in range(3):
                ellipse_batch[tr, k] = ellipses[cid, g, k]

        barrier()

        var batch_size = min(BLOCK_SIZE, range_end - batch_start)
        var t = 0
        while t < batch_size and not done:
            var dx = center_batch[t, 0] - px
            var dy = center_batch[t, 1] - py
            var opacity: Float32 = center_batch[t, 2]
            var across = dx - ellipse_batch[t, 0] * dy
            var dist2 = (
                ellipse_batch[t, 1] * across * across
                + ellipse_batch[t, 2] * dy * dy
            )
            var alpha = min(MAX_ALPHA, opacity * exp(-0.5 * dist2))
            if alpha >= MIN_ALPHA:
                var next_t = transmittance * (1.0 - alpha)
                if next_t <= T_EPS:
                    # Pixel is saturated; this gaussian is excluded.
                    done = True
                else:
                    var g = Int(id_batch[t])
                    var color = Vec3(
                        colors[cid, g, 0], colors[cid, g, 1], colors[cid, g, 2]
                    )
                    pix_out += color * (alpha * transmittance)
                    transmittance = next_t
                    cur_idx = Int32(batch_start + t)
            t += 1

    if inside:
        render_alphas[cid, i, j] = 1.0 - transmittance
        comptime for k in range(CDIM):
            render_colors[cid, i, j, k] = (
                pix_out[k] + transmittance * backgrounds[cid, k]
            )
        last_ids[cid, i, j] = cur_idx


def rasterize(
    ctx: DeviceContext,
    means2d: ImmTileTensor[DTYPE, LayoutCN2, _],
    ellipses: ImmTileTensor[DTYPE, LayoutCN3, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    backgrounds: ImmTileTensor[DTYPE, LayoutN3, _],
    masks: ImmTileTensor[IDTYPE, LayoutCHW, _],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, _],
    ids: ImmTileTensor[IDTYPE, LayoutN, _],
    render_colors: MutTileTensor[DTYPE, LayoutCHW3, _],
    render_alphas: MutTileTensor[DTYPE, LayoutCHW, _],
    last_ids: MutTileTensor[IDTYPE, LayoutCHW, _],
) raises:
    """Enqueue the compositing of every camera's image from its tile lists.

    `masks` and `tile_offsets` describe the tile grid: a tile whose mask is
    zero is left as background. `last_ids` is the position in `ids` of the last
    gaussian that contributed to each pixel.
    """
    var n_cameras = Int(render_alphas.dim[0]())
    var n_tiles_y = ceildiv(Int(render_alphas.dim[1]()), TILE)
    var n_tiles_x = ceildiv(Int(render_alphas.dim[2]()), TILE)
    if (
        Int(masks.dim[0]()) != n_cameras
        or Int(masks.dim[1]()) != n_tiles_y
        or Int(masks.dim[2]()) != n_tiles_x
        or Int(tile_offsets.dim[0]()) != n_cameras * n_tiles_y * n_tiles_x + 1
    ):
        raise Error("rasterize: tile grid does not match the image size")
    ctx.enqueue_function[rasterize_tile](
        means2d,
        ellipses,
        colors,
        opacities,
        backgrounds,
        masks,
        tile_offsets,
        ids,
        render_colors,
        render_alphas,
        last_ids,
        grid_dim=(n_tiles_x, n_tiles_y, n_cameras),
        block_dim=(TILE, TILE, 1),
    )
