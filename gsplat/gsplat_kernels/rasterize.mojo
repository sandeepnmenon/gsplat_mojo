"""Tile-based gaussian rasterization, and its derivative.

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

from std.atomic import Atomic, Ordering
from std.math import ceildiv, exp
from max.gpu import WARP_SIZE, block_idx, lane_id, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from layout import (
    ImmTileTensor,
    MutTileTensor,
    TileTensor,
    row_major,
    stack_allocation,
)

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


@fieldwise_init
struct Falloff(Copyable, ImplicitlyCopyable, Movable):
    """One gaussian's opacity at one pixel, before the MAX_ALPHA cap."""

    var across: Float32  # dx - shear * dy
    var dy: Float32
    var alpha: Float32

    def __init__(
        out self, center: Vec3, ellipse: Vec3, px: Float32, py: Float32
    ):
        """`center` is (u, v, opacity); `ellipse` is as described above."""
        self.dy = center[1] - py
        self.across = center[0] - px - ellipse[0] * self.dy
        var dist2 = (
            ellipse[1] * self.across * self.across
            + ellipse[2] * self.dy * self.dy
        )
        self.alpha = center[2] * exp(-0.5 * dist2)


def _tile_index(
    camera: Int, row: Int, col: Int, image: TileTensor[DTYPE, LayoutCHW, _]
) -> Int:
    var n_rows = ceildiv(Int(image.dim[1]()), TILE)
    var n_cols = ceildiv(Int(image.dim[2]()), TILE)
    return (camera * n_rows + row) * n_cols + col


def rasterize_tile(
    means2d: ImmTileTensor[DTYPE, LayoutCN2, ImmUnsafeUntrackedOrigin],
    ellipses: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    colors: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    opacities: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    backgrounds: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    ids: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    render_colors: MutTileTensor[DTYPE, LayoutCHW3, MutUnsafeUntrackedOrigin],
    render_alphas: MutTileTensor[DTYPE, LayoutCHW, MutUnsafeUntrackedOrigin],
):
    comptime assert means2d.flat_rank == 3
    comptime assert ellipses.flat_rank == 3
    comptime assert colors.flat_rank == 3
    comptime assert opacities.flat_rank == 2
    comptime assert backgrounds.flat_rank == 2
    comptime assert tile_offsets.flat_rank == 1
    comptime assert ids.flat_rank == 1
    comptime assert render_colors.flat_rank == 4
    comptime assert render_alphas.flat_rank == 3

    var cid = block_idx.z
    var tile_row = block_idx.y
    var tile_col = block_idx.x
    var i = tile_row * TILE + thread_idx.y
    var j = tile_col * TILE + thread_idx.x
    # Tiles on the right and bottom edges may hang over the image.
    var inside = i < Int(render_alphas.dim[1]()) and j < Int(
        render_alphas.dim[2]()
    )

    # Range of this tile's gaussians inside ids.
    var tile = _tile_index(cid, tile_row, tile_col, render_alphas)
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
            var falloff = Falloff(
                Vec3(
                    center_batch[t, 0], center_batch[t, 1], center_batch[t, 2]
                ),
                Vec3(
                    ellipse_batch[t, 0],
                    ellipse_batch[t, 1],
                    ellipse_batch[t, 2],
                ),
                px,
                py,
            )
            var alpha = min(MAX_ALPHA, falloff.alpha)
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
            t += 1

    if inside:
        render_alphas[cid, i, j] = 1.0 - transmittance
        comptime for k in range(CDIM):
            render_colors[cid, i, j, k] = (
                pix_out[k] + transmittance * backgrounds[cid, k]
            )


# The backward pass works through a tile's list in smaller batches, because it
# also keeps every warp's sums for each gaussian of the batch: 9 values, being
# the gradient of (u, v), the ellipse, the colour and the opacity.
comptime GRAD_BATCH = 32
comptime N_GRADS = 9
comptime N_WARPS = BLOCK_SIZE // WARP_SIZE


def rasterize_tile_backward(
    means2d: ImmTileTensor[DTYPE, LayoutCN2, ImmUnsafeUntrackedOrigin],
    ellipses: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    colors: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    opacities: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    ids: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    render_colors: ImmTileTensor[DTYPE, LayoutCHW3, ImmUnsafeUntrackedOrigin],
    render_alphas: ImmTileTensor[DTYPE, LayoutCHW, ImmUnsafeUntrackedOrigin],
    grad_render_colors: ImmTileTensor[
        DTYPE, LayoutCHW3, ImmUnsafeUntrackedOrigin
    ],
    grad_render_alphas: ImmTileTensor[
        DTYPE, LayoutCHW, ImmUnsafeUntrackedOrigin
    ],
    grad_means2d: MutTileTensor[DTYPE, LayoutCN2, MutUnsafeUntrackedOrigin],
    grad_ellipses: MutTileTensor[DTYPE, LayoutCN3, MutUnsafeUntrackedOrigin],
    grad_colors: MutTileTensor[DTYPE, LayoutCN3, MutUnsafeUntrackedOrigin],
    grad_opacities: MutTileTensor[DTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
):
    """Add each pixel's gradient to the gaussians that shaded it.

    Walks the list front to back exactly as the forward pass did, so the
    transmittance and every cutoff come out the same. With T_i the
    transmittance in front of gaussian i, and v_c and v_a the gradients of the
    pixel's colour C and coverage A = 1 - T_end, what lies behind i is

        behind_i = v_c . C - v_a T_end - sum over j <= i of T_j a_j (v_c . c_j)

    and scales with 1 - a_i, hence dL/da_i = T_i (v_c . c_i) -
    behind_i / (1 - a_i). Any background is part of C, so it needs no term.
    """
    comptime assert means2d.flat_rank == 3
    comptime assert ellipses.flat_rank == 3
    comptime assert colors.flat_rank == 3
    comptime assert opacities.flat_rank == 2
    comptime assert tile_offsets.flat_rank == 1
    comptime assert ids.flat_rank == 1
    comptime assert render_colors.flat_rank == 4
    comptime assert render_alphas.flat_rank == 3
    comptime assert grad_render_colors.flat_rank == 4
    comptime assert grad_render_alphas.flat_rank == 3

    var cid = block_idx.z
    var i = block_idx.y * TILE + thread_idx.y
    var j = block_idx.x * TILE + thread_idx.x
    var inside = i < Int(render_alphas.dim[1]()) and j < Int(
        render_alphas.dim[2]()
    )
    var tile = _tile_index(cid, block_idx.y, block_idx.x, render_alphas)
    var n = Int(means2d.dim[1]())
    var range_start = Int(tile_offsets[tile])
    var range_end = Int(tile_offsets[tile + 1])

    var id_batch = stack_allocation[IDTYPE, address_space=AddressSpace.shared](
        row_major[GRAD_BATCH]()
    )
    # Each gaussian as (centre x, centre y, opacity), its ellipse, its colour.
    var batch = stack_allocation[DTYPE, address_space=AddressSpace.shared](
        row_major[GRAD_BATCH, 9]()
    )
    comptime assert id_batch.flat_rank == 1
    comptime assert batch.flat_rank == 2
    var sums = stack_allocation[DTYPE, address_space=AddressSpace.shared](
        row_major[GRAD_BATCH, N_GRADS, N_WARPS]()
    )
    comptime assert sums.flat_rank == 3
    var unfinished = stack_allocation[
        IDTYPE, address_space=AddressSpace.shared
    ](row_major[N_WARPS]())
    comptime assert unfinished.flat_rank == 1

    var px = Float32(j) + 0.5
    var py = Float32(i) + 0.5
    var done = not inside
    var transmittance: Float32 = 1.0
    var v_color = Vec3()
    var behind: Float32 = 0.0
    if inside:
        var color = Vec3(
            render_colors[cid, i, j, 0],
            render_colors[cid, i, j, 1],
            render_colors[cid, i, j, 2],
        )
        v_color = Vec3(
            grad_render_colors[cid, i, j, 0],
            grad_render_colors[cid, i, j, 1],
            grad_render_colors[cid, i, j, 2],
        )
        behind = v_color.dot(color) - grad_render_alphas[cid, i, j] * (
            1.0 - render_alphas[cid, i, j]
        )
    var tr = thread_idx.x + thread_idx.y * TILE
    var warp_index = tr // WARP_SIZE

    for batch_start in range(range_start, range_end, GRAD_BATCH):
        barrier()

        var idx = batch_start + tr
        if tr < GRAD_BATCH and idx < range_end:
            var g = Int(ids[idx])
            id_batch[tr] = Int32(g)
            batch[tr, 0] = means2d[cid, g, 0]
            batch[tr, 1] = means2d[cid, g, 1]
            batch[tr, 2] = opacities[cid, g]
            comptime for k in range(3):
                batch[tr, 3 + k] = ellipses[cid, g, k]
                batch[tr, 6 + k] = colors[cid, g, k]

        barrier()

        # The reductions below need every lane of a warp to reach them, so
        # lanes only ever skip ahead together.
        var batch_size = min(GRAD_BATCH, range_end - batch_start)
        for t in range(batch_size):
            var d_center = Vec3()  # (u, v, opacity)
            var d_ellipse = Vec3()
            var weight: Float32 = 0.0
            var touched = False
            if not done:
                var center = Vec3(batch[t, 0], batch[t, 1], batch[t, 2])
                var ellipse = Vec3(batch[t, 3], batch[t, 4], batch[t, 5])
                var falloff = Falloff(center, ellipse, px, py)
                var alpha = min(MAX_ALPHA, falloff.alpha)
                if alpha >= MIN_ALPHA:
                    var next_t = transmittance * (1.0 - alpha)
                    if next_t <= T_EPS:
                        done = True
                    else:
                        touched = True
                        weight = alpha * transmittance
                        var shade = v_color.dot(
                            Vec3(batch[t, 6], batch[t, 7], batch[t, 8])
                        )
                        behind -= weight * shade
                        # The cap has no slope: only the colour matters there.
                        if falloff.alpha < MAX_ALPHA:
                            var d_alpha = transmittance * shade - behind / (
                                1.0 - alpha
                            )
                            var d_dist2 = -0.5 * alpha * d_alpha
                            var across = falloff.across
                            var dy = falloff.dy
                            var d_across = 2.0 * d_dist2 * ellipse[1] * across
                            d_center = Vec3(
                                d_across,
                                2.0 * d_dist2 * ellipse[2] * dy
                                - ellipse[0] * d_across,
                                d_alpha * alpha / center[2],
                            )
                            d_ellipse = Vec3(
                                -d_across * dy,
                                d_dist2 * across * across,
                                d_dist2 * dy * dy,
                            )
                        transmittance = next_t

            if warp.sum(Int32(touched)) == 0:
                if lane_id() == 0:
                    comptime for k in range(N_GRADS):
                        sums[t, k, warp_index] = 0.0
                continue
            # One scalar at a time: `warp.sum` of a SIMD vector would add up
            # its elements too.
            comptime for k in range(N_GRADS):
                var value: Float32
                comptime if k < 2:
                    value = d_center[k]
                elif k < 5:
                    value = d_ellipse[k - 2]
                elif k < 8:
                    value = weight * v_color[k - 5]
                else:
                    value = d_center[2]
                var total = warp.sum(value)
                if lane_id() == 0:
                    sums[t, k, warp_index] = total

        var lanes_unfinished = warp.sum(Int32(not done))
        if lane_id() == 0:
            unfinished[warp_index] = lanes_unfinished

        barrier()

        # Add the tile's total for each value, spread over the threads. Float
        # atomics are compare-and-swap loops on most GPUs, so there is one per
        # tile and value, and none of the ordering they default to.
        for item in range(tr, batch_size * N_GRADS, BLOCK_SIZE):
            var t, k = divmod(item, N_GRADS)
            var total: Float32 = 0.0
            comptime for w in range(N_WARPS):
                total += sums[t, k, w]
            if total == 0.0:
                continue
            var g = cid * n + Int(id_batch[t])
            var target: MutPointer[Float32, MutUnsafeUntrackedOrigin]
            if k < 2:
                target = grad_means2d.unsafe_ptr().unsafe_offset(g * 2 + k)
            elif k < 5:
                target = grad_ellipses.unsafe_ptr().unsafe_offset(g * 3 + k - 2)
            elif k < 8:
                target = grad_colors.unsafe_ptr().unsafe_offset(g * 3 + k - 5)
            else:
                target = grad_opacities.unsafe_ptr().unsafe_offset(g)
            _ = Atomic.fetch_add[ordering=Ordering.relaxed](target, total)

        # Every thread reads the same counts, so the block leaves together.
        var n_unfinished: Int32 = 0
        comptime for w in range(N_WARPS):
            n_unfinished += unfinished[w]
        if n_unfinished == 0:
            break


def rasterize(
    ctx: DeviceContext,
    means2d: ImmTileTensor[DTYPE, LayoutCN2, _],
    ellipses: ImmTileTensor[DTYPE, LayoutCN3, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    backgrounds: ImmTileTensor[DTYPE, LayoutN3, _],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, _],
    ids: ImmTileTensor[IDTYPE, LayoutN, _],
    render_colors: MutTileTensor[DTYPE, LayoutCHW3, _],
    render_alphas: MutTileTensor[DTYPE, LayoutCHW, _],
) raises:
    """Enqueue the compositing of every camera's image from its tile lists."""
    var grid = _tile_grid(render_alphas, tile_offsets)
    ctx.enqueue_function[rasterize_tile](
        means2d,
        ellipses,
        colors,
        opacities,
        backgrounds,
        tile_offsets,
        ids,
        render_colors,
        render_alphas,
        grid_dim=grid,
        block_dim=(TILE, TILE, 1),
    )


def rasterize_backward(
    ctx: DeviceContext,
    means2d: ImmTileTensor[DTYPE, LayoutCN2, _],
    ellipses: ImmTileTensor[DTYPE, LayoutCN3, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, _],
    ids: ImmTileTensor[IDTYPE, LayoutN, _],
    render_colors: ImmTileTensor[DTYPE, LayoutCHW3, _],
    render_alphas: ImmTileTensor[DTYPE, LayoutCHW, _],
    grad_render_colors: ImmTileTensor[DTYPE, LayoutCHW3, _],
    grad_render_alphas: ImmTileTensor[DTYPE, LayoutCHW, _],
    grad_means2d: MutTileTensor[DTYPE, LayoutCN2, _],
    grad_ellipses: MutTileTensor[DTYPE, LayoutCN3, _],
    grad_colors: MutTileTensor[DTYPE, LayoutCN3, _],
    grad_opacities: MutTileTensor[DTYPE, LayoutCN, _],
) raises:
    """Enqueue the derivative of `rasterize`, adding to the last four tensors.

    Takes the inputs of the forward pass and the image it produced.
    """
    var grid = _tile_grid(render_alphas, tile_offsets)
    ctx.enqueue_function[rasterize_tile_backward](
        means2d,
        ellipses,
        colors,
        opacities,
        tile_offsets,
        ids,
        render_colors,
        render_alphas,
        grad_render_colors,
        grad_render_alphas,
        grad_means2d,
        grad_ellipses,
        grad_colors,
        grad_opacities,
        grid_dim=grid,
        block_dim=(TILE, TILE, 1),
    )


def _tile_grid(
    image: TileTensor[DTYPE, LayoutCHW, _],
    tile_offsets: TileTensor[IDTYPE, LayoutN, _],
) raises -> Tuple[Int, Int, Int]:
    """One block per tile, as (columns, rows, cameras)."""
    var n_cameras = Int(image.dim[0]())
    var n_rows = ceildiv(Int(image.dim[1]()), TILE)
    var n_cols = ceildiv(Int(image.dim[2]()), TILE)
    if Int(tile_offsets.dim[0]()) != n_cameras * n_rows * n_cols + 1:
        raise Error("rasterize: tile lists do not match the image size")
    return (n_cols, n_rows, n_cameras)
