"""Tile-based 3D gaussian rasterization — the forward kernel.

One thread block per (camera, tile); the gaussians for a tile are streamed
through shared memory in block-sized batches and alpha-composited
front-to-back.

Each gaussian is evaluated by ray/gaussian intersection rather than an EWA
2D-splat projection: `iscl_rot` = S^-1 R^T maps world space into the frame
where the gaussian is the unit sphere, the ray's closest approach to the
origin in that frame gives rho^2, and the response is exp(-rho^2 / 2).
Contributions are composited in `ids` order, so that list must be depth-sorted
per tile -- which is what `intersect.mojo` produces.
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
    LayoutC33,
    LayoutC44,
    LayoutCHW,
    LayoutCHW3,
    LayoutCN,
    LayoutCN3,
    LayoutN,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.utils_t import (
    Mat3,
    load_pose,
    matmul3x3,
    quat_to_rotmat,
    transpose,
)
from gsplat_kernels.vec import Vec3, Vec4


def rasterize_tile(
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    quats: ImmTileTensor[DTYPE, LayoutN4, ImmUnsafeUntrackedOrigin],
    scales: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    colors: ImmTileTensor[DTYPE, LayoutCN3, ImmUnsafeUntrackedOrigin],
    opacities: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, ImmUnsafeUntrackedOrigin],
    ks: ImmTileTensor[DTYPE, LayoutC33, ImmUnsafeUntrackedOrigin],
    backgrounds: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    masks: ImmTileTensor[IDTYPE, LayoutCHW, ImmUnsafeUntrackedOrigin],
    tile_offsets: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    ids: ImmTileTensor[IDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    render_colors: MutTileTensor[DTYPE, LayoutCHW3, MutUnsafeUntrackedOrigin],
    render_alphas: MutTileTensor[DTYPE, LayoutCHW, MutUnsafeUntrackedOrigin],
    last_ids: MutTileTensor[IDTYPE, LayoutCHW, MutUnsafeUntrackedOrigin],
):
    comptime assert means.flat_rank == 2
    comptime assert quats.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert colors.flat_rank == 3
    comptime assert opacities.flat_rank == 2
    comptime assert ks.flat_rank == 3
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

    # Pixel ray, camera space. Not normalized: both the closest-approach
    # parameter and rho^2 below are invariant to the length of the direction.
    var ray_d_cam = Vec3(
        (Float32(j) + 0.5 - ks[cid, 0, 2]) / ks[cid, 0, 0],
        (Float32(i) + 0.5 - ks[cid, 1, 2]) / ks[cid, 1, 1],
        1.0,
    )
    # Lift the ray into world space, since the gaussians are world-space.
    var pose = load_pose(viewmats, cid)
    var rayo = pose.camera_center()
    var rayd = transpose(pose.rotation) * ray_d_cam

    # Range of this tile's gaussians inside ids.
    var tile = (cid * Int(masks.dim[1]()) + tile_row) * Int(
        masks.dim[2]()
    ) + tile_col
    var range_start = Int(tile_offsets[tile])
    var range_end = Int(tile_offsets[tile + 1])

    var id_batch = stack_allocation[IDTYPE, address_space=AddressSpace.shared](
        row_major[BLOCK_SIZE]()
    )
    var xyz_opacity_batch = stack_allocation[
        DTYPE, address_space=AddressSpace.shared
    ](row_major[BLOCK_SIZE, 4]())
    var iscl_rot_batch = stack_allocation[
        DTYPE, address_space=AddressSpace.shared
    ](row_major[BLOCK_SIZE, 3, 3]())
    comptime assert id_batch.flat_rank == 1
    comptime assert xyz_opacity_batch.flat_rank == 2
    comptime assert iscl_rot_batch.flat_rank == 3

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
            comptime for k in range(3):
                xyz_opacity_batch[tr, k] = means[g, k]
            xyz_opacity_batch[tr, 3] = opacities[cid, g]

            var rotation = quat_to_rotmat(
                Vec4(quats[g, 0], quats[g, 1], quats[g, 2], quats[g, 3])
            )
            var inv_scale = Mat3.diagonal(
                1.0 / scales[g, 0], 1.0 / scales[g, 1], 1.0 / scales[g, 2]
            )
            var iscl_rot = matmul3x3(inv_scale, transpose(rotation))
            comptime for r in range(3):
                comptime for c in range(3):
                    iscl_rot_batch[tr, r, c] = iscl_rot[r, c]

        barrier()

        var batch_size = min(BLOCK_SIZE, range_end - batch_start)
        var t = 0
        while t < batch_size and not done:
            var opacity: Float32 = xyz_opacity_batch[t, 3]
            var mean = Vec3(
                xyz_opacity_batch[t, 0],
                xyz_opacity_batch[t, 1],
                xyz_opacity_batch[t, 2],
            )
            var cur_iscl_rot = Mat3()
            comptime for r in range(3):
                comptime for c in range(3):
                    cur_iscl_rot[r, c] = iscl_rot_batch[t, r, c]

            # Ray/gaussian intersection. cur_iscl_rot is S^-1 R^T, which
            # maps a world offset into the gaussian's canonical frame where
            # the gaussian is the unit sphere. In that frame the response
            # along the ray is a 1D gaussian, maximal at the ray's closest
            # approach to the origin.
            var og = cur_iscl_rot * (rayo - mean)
            var dg = cur_iscl_rot * rayd
            var dd = dg.dot(dg)
            if dd > 1e-20:
                var t_star = -og.dot(dg) / dd
                if t_star > 0.0:  # ignore gaussians behind the camera
                    var closest = og + dg * t_star
                    var rho2 = closest.dot(closest)
                    var alpha = min(MAX_ALPHA, opacity * exp(-0.5 * rho2))
                    if alpha >= MIN_ALPHA:
                        var next_t = transmittance * (1.0 - alpha)
                        if next_t < T_EPS:
                            # Pixel is saturated; this gaussian is excluded.
                            done = True
                        else:
                            var g = Int(id_batch[t])
                            var color = Vec3(
                                colors[cid, g, 0],
                                colors[cid, g, 1],
                                colors[cid, g, 2],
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
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    quats: ImmTileTensor[DTYPE, LayoutN4, _],
    scales: ImmTileTensor[DTYPE, LayoutN3, _],
    colors: ImmTileTensor[DTYPE, LayoutCN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    ks: ImmTileTensor[DTYPE, LayoutC33, _],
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
        means,
        quats,
        scales,
        colors,
        opacities,
        viewmats,
        ks,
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
