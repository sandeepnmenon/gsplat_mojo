"""The forward pass: gaussians on the device in, an image on the device out.

Projects, bins, depth-sorts and rasterizes. The intersection count is only
known after the prefix sum, so there is one device-to-host sync to size the
sort.
"""

from std.math import ceildiv
from max.gpu.host import DeviceContext
from layout import TileTensor

from gsplat_kernels.config import (
    C,
    CDIM,
    DTYPE,
    IDTYPE,
    IMG_H,
    IMG_W,
    KDTYPE,
    MAX_ISECTS,
    N_MAX,
    N_TILES,
    N_TILES_X,
    N_TILES_Y,
    RADIX,
    RADIX_EPB,
    SCAN_BLOCK,
    SCAN_NUM_BLOCKS,
    TILE,
    layout_blocksums,
    layout_cdim,
    layout_cn,
    layout_cn4,
    layout_cn_cdim,
    layout_cn_f,
    layout_cn_flat,
    layout_cn_i,
    layout_intrinsics,
    layout_isects,
    layout_last_ids,
    layout_n3,
    layout_n4,
    layout_one,
    layout_render_alphas,
    layout_render_colors,
    layout_tiles,
    layout_tiles_flat,
    layout_viewmats,
)
from gsplat_kernels.rasterize import rasterize_to_pixels_from_world_3dgs_fwd
from gsplat_kernels.intersect import (
    KEY_MAX,
    add_block_offsets,
    emit_isects,
    project_and_count,
    radix_sort_pairs,
    scan_block,
    scan_block_sums,
    write_tile_offsets,
)


def render(
    ctx: DeviceContext,
    n_gauss: Int,
    means: TileTensor[DTYPE, type_of(layout_n3), MutAnyOrigin],
    quats: TileTensor[DTYPE, type_of(layout_n4), MutAnyOrigin],
    scales: TileTensor[DTYPE, type_of(layout_n3), MutAnyOrigin],
    colors: TileTensor[DTYPE, type_of(layout_cn_cdim), MutAnyOrigin],
    opacities: TileTensor[DTYPE, type_of(layout_cn), MutAnyOrigin],
    viewmats: TileTensor[DTYPE, type_of(layout_viewmats), MutAnyOrigin],
    ks: TileTensor[DTYPE, type_of(layout_intrinsics), MutAnyOrigin],
    render_colors: TileTensor[
        DTYPE, type_of(layout_render_colors), MutAnyOrigin
    ],
    render_alphas: TileTensor[
        DTYPE, type_of(layout_render_alphas), MutAnyOrigin
    ],
) raises:
    """Render `n_gauss` gaussians over black into the caller's buffers.

    Inputs are render values, not the trainer's raw parameters: linear scales,
    opacities in [0, 1], RGB colours, and normalized (x, y, z, w) quaternions.
    The final kernels are only enqueued; synchronize `ctx` before reading.
    """
    if n_gauss <= 0 or n_gauss > N_MAX:
        raise Error("render: gaussian count outside the configured N_MAX")

    # Scratch owned by this call.
    var bg_buf = ctx.enqueue_create_buffer[DTYPE](C * CDIM)
    var masks_buf = ctx.enqueue_create_buffer[IDTYPE](C * N_TILES)
    var counts_buf = ctx.enqueue_create_buffer[IDTYPE](C * N_MAX)
    var offsets_buf = ctx.enqueue_create_buffer[IDTYPE](C * N_MAX)
    var bbox_buf = ctx.enqueue_create_buffer[IDTYPE](C * N_MAX * 4)
    var depth_buf = ctx.enqueue_create_buffer[DTYPE](C * N_MAX)
    var total_buf = ctx.enqueue_create_buffer[IDTYPE](1)
    var blocksum_buf = ctx.enqueue_create_buffer[IDTYPE](SCAN_NUM_BLOCKS)
    var tileoff_buf = ctx.enqueue_create_buffer[IDTYPE](C * N_TILES)
    var ids_buf = ctx.enqueue_create_buffer[IDTYPE](C * IMG_H * IMG_W)
    var total_h = ctx.enqueue_create_host_buffer[IDTYPE](1)

    bg_buf.enqueue_fill(0.0)
    masks_buf.enqueue_fill(1)
    counts_buf.enqueue_fill(0)
    ids_buf.enqueue_fill(-1)

    var backgrounds = TileTensor(bg_buf, layout_cdim)
    var masks = TileTensor(masks_buf, layout_tiles)
    var counts = TileTensor(counts_buf, layout_cn_i)
    var offsets = TileTensor(offsets_buf, layout_cn_i)
    var counts_flat = TileTensor(counts_buf, layout_cn_flat)
    var offsets_flat = TileTensor(offsets_buf, layout_cn_flat)
    var block_sums = TileTensor(blocksum_buf, layout_blocksums)
    var bboxes = TileTensor(bbox_buf, layout_cn4)
    var depths = TileTensor(depth_buf, layout_cn_f)
    var total = TileTensor(total_buf, layout_one)
    var tile_offsets = TileTensor(tileoff_buf, layout_tiles)
    var tile_offsets_flat = TileTensor(tileoff_buf, layout_tiles_flat)
    var last_ids = TileTensor(ids_buf, layout_last_ids)

    comptime TPB = 256
    var gblocks = ceildiv(n_gauss, TPB)

    ctx.enqueue_function[project_and_count](
        means,
        scales,
        quats,
        opacities,
        viewmats,
        ks,
        counts,
        bboxes,
        depths,
        Int32(n_gauss),
        Int32(N_TILES_X),
        Int32(N_TILES_Y),
        Int32(TILE),
        grid_dim=(gblocks, C),
        block_dim=TPB,
    )
    ctx.enqueue_function[scan_block](
        counts_flat,
        offsets_flat,
        block_sums,
        Int32(C * N_MAX),
        grid_dim=SCAN_NUM_BLOCKS,
        block_dim=SCAN_BLOCK,
    )
    ctx.enqueue_function[scan_block_sums](
        block_sums,
        total,
        Int32(SCAN_NUM_BLOCKS),
        grid_dim=1,
        block_dim=1024,
    )
    ctx.enqueue_function[add_block_offsets](
        offsets_flat,
        block_sums,
        Int32(C * N_MAX),
        grid_dim=SCAN_NUM_BLOCKS,
        block_dim=SCAN_BLOCK,
    )
    ctx.enqueue_copy(dst_buf=total_h, src_buf=total_buf)
    ctx.synchronize()  # the sort has to be sized before it can be issued

    var n_isects = Int(total_h[0])
    if n_isects > MAX_ISECTS:
        raise Error("render: intersection count exceeds configured MAX_ISECTS")
    # With nothing on screen every tile range is empty and the rasterizer
    # writes pure background, so the only special-casing needed is to keep
    # the allocations non-zero and skip the sort.
    var n_alloc = n_isects if n_isects > 0 else 1
    var n_rblocks = ceildiv(n_alloc, RADIX_EPB)
    var hist_size = RADIX * n_rblocks
    var keys_buf = ctx.enqueue_create_buffer[KDTYPE](n_alloc)
    var vals_buf = ctx.enqueue_create_buffer[IDTYPE](n_alloc)
    var keys_alt_buf = ctx.enqueue_create_buffer[KDTYPE](n_alloc)
    var vals_alt_buf = ctx.enqueue_create_buffer[IDTYPE](n_alloc)
    var hist_buf = ctx.enqueue_create_buffer[IDTYPE](hist_size)
    var histoff_buf = ctx.enqueue_create_buffer[IDTYPE](hist_size)
    var scratch_buf = ctx.enqueue_create_buffer[IDTYPE](1)
    keys_buf.enqueue_fill(KEY_MAX)
    vals_buf.enqueue_fill(-1)

    var keys = TileTensor(keys_buf, layout_isects)
    var vals = TileTensor(vals_buf, layout_isects)
    var keys_alt = TileTensor(keys_alt_buf, layout_isects)
    var vals_alt = TileTensor(vals_alt_buf, layout_isects)
    var hist = TileTensor(hist_buf, layout_cn_flat)
    var hist_off = TileTensor(histoff_buf, layout_cn_flat)
    var scratch = TileTensor(scratch_buf, layout_one)

    tileoff_buf.enqueue_fill(Int32(n_isects))
    if n_isects > 0:
        ctx.enqueue_function[emit_isects](
            bboxes,
            depths,
            offsets,
            counts,
            keys,
            vals,
            Int32(n_gauss),
            Int32(N_TILES_X),
            Int32(N_TILES),
            grid_dim=(gblocks, C),
            block_dim=TPB,
        )
        radix_sort_pairs(
            ctx,
            keys,
            vals,
            keys_alt,
            vals_alt,
            hist,
            hist_off,
            block_sums,
            scratch,
            keys_buf,
            vals_buf,
            keys_alt_buf,
            vals_alt_buf,
            n_isects,
        )
        ctx.enqueue_function[write_tile_offsets](
            keys,
            tile_offsets_flat,
            Int32(n_isects),
            grid_dim=ceildiv(n_isects, TPB),
            block_dim=TPB,
        )

    ctx.enqueue_function[rasterize_to_pixels_from_world_3dgs_fwd](
        Int32(C),
        Int32(n_gauss),
        Int32(n_isects),
        means,
        quats,
        scales,
        colors,
        opacities,
        backgrounds,
        masks,
        Int32(1),
        Int32(1),
        Int32(IMG_W),
        Int32(IMG_H),
        Int32(TILE),
        Int32(N_TILES_X),
        Int32(N_TILES_Y),
        viewmats,
        ks,
        tile_offsets,
        vals,
        render_colors,
        render_alphas,
        last_ids,
        grid_dim=(N_TILES_X, N_TILES_Y, C),
        block_dim=(TILE, TILE, 1),
    )
