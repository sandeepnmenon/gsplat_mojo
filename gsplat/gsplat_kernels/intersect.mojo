"""EWA projection, tile binning and depth sort.

Produces what the rasterizer consumes: every gaussian as a 2D ellipse on
screen, and for every tile the gaussians that may touch it, front to back. All
of it runs on the device except one count, read back to size the sort:

  1. `project_and_count`  project each gaussian to an ellipse, bound it, clip
                          the bound to the tile grid, count covered tiles
  2. `PrefixSum`          per-gaussian write offset into the flat list
  3. `emit_isects`        write one (key, gaussian) pair per covered tile,
                          key = (tile << 32) | float_bits(depth)
  4. `radix_sort_pairs`   groups by tile, depth-ordered within a tile
  5. `write_tile_offsets` run-boundary scan over the sorted keys
"""

from std.bit import bit_width
from std.math import ceil, ceildiv, log, sqrt
from max.gpu import block_idx, global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import (
    COUNT_MAX,
    DTYPE,
    IDTYPE,
    KDTYPE,
    MIN_ALPHA,
    SPLAT_BLUR,
    TILE,
    TPB,
    Z_NEAR,
    LayoutC33,
    LayoutC44,
    LayoutCN,
    LayoutCN2,
    LayoutCN3,
    LayoutCN4,
    LayoutN,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.scan import PrefixSum
from gsplat_kernels.sort import radix_sort_pairs
from gsplat_kernels.utils_t import load_pose, matmul3x3, quat_to_rotmat
from gsplat_kernels.vec import Vec3, Vec4

# How far past the image edge a gaussian's centre may lie before its Jacobian
# stops following it, as a fraction of the half-width. The linear approximation
# degenerates out there and would smear huge splats across the view.
comptime JACOBIAN_MARGIN: Float32 = 0.3


def _cutoff_sigma(opacity: Float32) -> Float32:
    """How many sigmas out a gaussian can still reach MIN_ALPHA.

    alpha = opacity * exp(-rho^2 / 2) >= MIN_ALPHA  <=>  rho <= this.
    Tying the bound to MIN_ALPHA means the culling agrees with the test the
    rasterizer actually applies, instead of a hard-coded 3 sigma.
    """
    var ratio = opacity / MIN_ALPHA
    if ratio <= 1.0:
        return 0.0
    return sqrt(2.0 * log(ratio))


def project_and_count(
    means: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    quats: ImmTileTensor[DTYPE, LayoutN4, ImmUnsafeUntrackedOrigin],
    scales: ImmTileTensor[DTYPE, LayoutN3, ImmUnsafeUntrackedOrigin],
    opacities: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, ImmUnsafeUntrackedOrigin],
    ks: ImmTileTensor[DTYPE, LayoutC33, ImmUnsafeUntrackedOrigin],
    means2d: MutTileTensor[DTYPE, LayoutCN2, MutUnsafeUntrackedOrigin],
    ellipses: MutTileTensor[DTYPE, LayoutCN3, MutUnsafeUntrackedOrigin],
    depths: MutTileTensor[DTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
    counts: MutTileTensor[IDTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
    bboxes: MutTileTensor[IDTYPE, LayoutCN4, MutUnsafeUntrackedOrigin],
    image_width: Int32,
    image_height: Int32,
):
    """Project each gaussian to a 2D one, and count the tiles it may touch.

    `means2d` is in pixels, `ellipses` holds the 2D covariance in the form the
    rasterizer evaluates (see `rasterize.mojo`), and `bboxes` is the half-open
    tile range (x0, y0, x1, y1). Only `counts` is written for a gaussian that
    touches no tile.
    """
    comptime assert means.flat_rank == 2
    comptime assert quats.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert opacities.flat_rank == 2
    comptime assert ks.flat_rank == 3
    comptime assert means2d.flat_rank == 3
    comptime assert ellipses.flat_rank == 3
    comptime assert depths.flat_rank == 2
    comptime assert counts.flat_rank == 2
    comptime assert bboxes.flat_rank == 3

    var g = global_idx.x
    var cid = block_idx.y
    if g >= Int(means.dim[0]()):
        return
    counts[cid, g] = 0

    # World -> camera.
    var pose = load_pose(viewmats, cid)
    var mean = Vec3(means[g, 0], means[g, 1], means[g, 2])
    var pc = pose.rotation * mean + pose.translation
    var z = pc[2]
    if z < Z_NEAR:
        return  # behind the camera or too close: contributes nothing

    var kappa = _cutoff_sigma(opacities[cid, g])
    if kappa <= 0.0:
        return  # too faint to reach MIN_ALPHA anywhere

    var fx: Float32 = ks[cid, 0, 0]
    var fy: Float32 = ks[cid, 1, 1]
    var cx: Float32 = ks[cid, 0, 2]
    var cy: Float32 = ks[cid, 1, 2]
    var width = Float32(image_width)
    var height = Float32(image_height)

    # The projection's Jacobian at the mean is [[fx/z, 0, -fx*tx/z],
    # [0, fy/z, -fy*ty/z]] for the ray slope (tx, ty), held near the view.
    var inv_z = 1.0 / z
    var slope_x = pc[0] * inv_z
    var slope_y = pc[1] * inv_z
    comptime margin = 0.5 * JACOBIAN_MARGIN
    var tx = slope_x.clamp(
        -(cx + margin * width) / fx, (width - cx + margin * width) / fx
    )
    var ty = slope_y.clamp(
        -(cy + margin * height) / fy, (height - cy + margin * height) / fy
    )

    # Rows of M = J * R_cam * S, so that the 2D covariance is M M^T.
    var axes = matmul3x3(
        pose.rotation,
        quat_to_rotmat(
            Vec4(quats[g, 0], quats[g, 1], quats[g, 2], quats[g, 3])
        ),
    )
    var s = Vec3(scales[g, 0], scales[g, 1], scales[g, 2])
    var m0 = (axes.row(0) - axes.row(2) * tx) * s * (fx * inv_z)
    var m1 = (axes.row(1) - axes.row(2) * ty) * s * (fy * inv_z)
    var var_x = m0.dot(m0)
    var var_y = m1.dot(m1)
    var cov_xy = m0.dot(m1)

    # det(M M^T) is |m0 x m1|^2. Unlike var_x * var_y - cov_xy^2 it cannot
    # cancel to zero or below for a long thin splat, and the blur then keeps
    # the determinant away from zero.
    var normal = m0.cross(m1)
    var det = normal.dot(normal) + SPLAT_BLUR * (var_x + var_y + SPLAT_BLUR)
    var_x += SPLAT_BLUR
    var_y += SPLAT_BLUR

    # Tight box around the ellipse where alpha reaches MIN_ALPHA, clipped to
    # the grid while still in float, since a gaussian near the camera can
    # project beyond the integer range.
    var u = fx * slope_x + cx
    var v = fy * slope_y + cy
    var radius_x = ceil(kappa * sqrt(var_x))
    var radius_y = ceil(kappa * sqrt(var_y))
    comptime tile = Float32(TILE)
    var x_max = ceil(width / tile)
    var y_max = ceil(height / tile)
    var x0 = Int32(((u - radius_x) / tile).clamp(0.0, x_max))
    var y0 = Int32(((v - radius_y) / tile).clamp(0.0, y_max))
    var x1 = Int32(ceil((u + radius_x) / tile).clamp(0.0, x_max))
    var y1 = Int32(ceil((v + radius_y) / tile).clamp(0.0, y_max))
    if x1 <= x0 or y1 <= y0:
        return  # entirely off screen

    means2d[cid, g, 0] = u
    means2d[cid, g, 1] = v
    ellipses[cid, g, 0] = cov_xy / var_y
    ellipses[cid, g, 1] = var_y / det
    ellipses[cid, g, 2] = 1.0 / var_y
    depths[cid, g] = z
    counts[cid, g] = (x1 - x0) * (y1 - y0)
    bboxes[cid, g, 0] = x0
    bboxes[cid, g, 1] = y0
    bboxes[cid, g, 2] = x1
    bboxes[cid, g, 3] = y1


def emit_isects(
    counts: ImmTileTensor[IDTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    offsets: ImmTileTensor[IDTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    bboxes: ImmTileTensor[IDTYPE, LayoutCN4, ImmUnsafeUntrackedOrigin],
    depths: ImmTileTensor[DTYPE, LayoutCN, ImmUnsafeUntrackedOrigin],
    keys: MutTileTensor[KDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    ids: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
    n_tiles_x: Int32,
    n_tiles_y: Int32,
):
    """Write a (key, gaussian) pair for every tile a gaussian may touch."""
    comptime assert counts.flat_rank == 2
    comptime assert offsets.flat_rank == 2
    comptime assert bboxes.flat_rank == 3
    comptime assert depths.flat_rank == 2
    comptime assert keys.flat_rank == 1
    comptime assert ids.flat_rank == 1
    var g = global_idx.x
    var cid = block_idx.y
    if g >= Int(counts.dim[1]()) or counts[cid, g] == 0:
        return

    # Depth is positive here (Z_NEAR clipped), and the bits of positive IEEE
    # floats order the same way as their values, so they can go straight into
    # the low half of the key.
    var depth: Float32 = depths[cid, g]
    var depth_bits = UInt64(depth.to_bits[DType.uint32]())
    var first_tile = cid * Int(n_tiles_x) * Int(n_tiles_y)
    var out = Int(offsets[cid, g])
    for ty in range(Int(bboxes[cid, g, 1]), Int(bboxes[cid, g, 3])):
        for tx in range(Int(bboxes[cid, g, 0]), Int(bboxes[cid, g, 2])):
            var tile = first_tile + ty * Int(n_tiles_x) + tx
            keys[out] = (UInt64(tile) << 32) | depth_bits
            ids[out] = Int32(g)
            out += 1


def write_tile_offsets(
    keys: ImmTileTensor[KDTYPE, LayoutN, ImmUnsafeUntrackedOrigin],
    tile_offsets: MutTileTensor[IDTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    """Mark where each tile's run starts in the sorted intersection list.

    Every tile between the previous key's tile and this one is empty, so it
    gets the same start index, which makes its range empty. Entries past the
    final key keep the intersection count they were filled with before launch.
    """
    comptime assert keys.flat_rank == 1
    comptime assert tile_offsets.flat_rank == 1
    var i = global_idx.x
    if i >= Int(keys.dim[0]()):
        return
    var first = 0 if i == 0 else Int(keys[i - 1] >> 32) + 1
    for t in range(first, Int(keys[i] >> 32) + 1):
        tile_offsets[t] = Int32(i)


@fieldwise_init
struct TileBins(Movable):
    """Projected gaussians, and a depth-sorted list of them per tile.

    Tile `t = (camera * n_tiles_y + ty) * n_tiles_x + tx` owns the entries
    `tile_offsets[t]` up to `tile_offsets[t + 1]` of `ids`.
    """

    var means2d: DeviceBuffer[DTYPE]  # [C, N, 2], pixels
    # [C, N, 3]: (shear, 1 / var_x_given_y, 1 / var_y), see rasterize.mojo.
    var ellipses: DeviceBuffer[DTYPE]
    var n_isects: Int
    var n_tiles_x: Int
    var n_tiles_y: Int
    var keys: DeviceBuffer[KDTYPE]  # (tile << 32) | float_bits(depth)
    var ids: DeviceBuffer[IDTYPE]
    var tile_offsets: DeviceBuffer[IDTYPE]  # one entry per tile, plus the end


def bin_gaussians(
    ctx: DeviceContext,
    means: ImmTileTensor[DTYPE, LayoutN3, _],
    quats: ImmTileTensor[DTYPE, LayoutN4, _],
    scales: ImmTileTensor[DTYPE, LayoutN3, _],
    opacities: ImmTileTensor[DTYPE, LayoutCN, _],
    viewmats: ImmTileTensor[DTYPE, LayoutC44, _],
    ks: ImmTileTensor[DTYPE, LayoutC33, _],
    image_width: Int,
    image_height: Int,
) raises -> TileBins:
    """Project the gaussians and list those touching each tile, front to back.

    Waits for the device once, to learn how many intersections there are.
    """
    var n = Int(means.dim[0]())
    var n_cameras = Int(viewmats.dim[0]())
    var n_tiles_x = ceildiv(image_width, TILE)
    var n_tiles_y = ceildiv(image_height, TILE)
    var n_tiles = n_cameras * n_tiles_x * n_tiles_y
    if min(n, n_tiles) <= 0:
        raise Error("bin_gaussians: no gaussians, cameras or pixels")
    if max(n_cameras * n, n_tiles) >= Int(COUNT_MAX):
        raise Error("bin_gaussians: gaussians or tiles exceed the int32 range")

    var means2d = ctx.enqueue_create_buffer[DTYPE](n_cameras * n * 2)
    var ellipses = ctx.enqueue_create_buffer[DTYPE](n_cameras * n * 3)
    var counts = ctx.enqueue_create_buffer[IDTYPE](n_cameras * n)
    var offsets = ctx.enqueue_create_buffer[IDTYPE](n_cameras * n)
    var bboxes = ctx.enqueue_create_buffer[IDTYPE](n_cameras * n * 4)
    var depths = ctx.enqueue_create_buffer[DTYPE](n_cameras * n)
    ctx.enqueue_function[project_and_count](
        means,
        quats,
        scales,
        opacities,
        viewmats,
        ks,
        TileTensor(means2d, row_major(n_cameras, n, Idx[2])),
        TileTensor(ellipses, row_major(n_cameras, n, Idx[3])),
        TileTensor(depths, row_major(n_cameras, n)),
        TileTensor(counts, row_major(n_cameras, n)),
        TileTensor(bboxes, row_major(n_cameras, n, Idx[4])),
        Int32(image_width),
        Int32(image_height),
        grid_dim=(ceildiv(n, TPB), n_cameras),
        block_dim=TPB,
    )
    var scan = PrefixSum(ctx, n_cameras * n)
    scan.run(ctx, counts, offsets)
    var n_isects = scan.total(ctx)

    # An empty view still gets a (one-element, unread) list.
    var keys = ctx.enqueue_create_buffer[KDTYPE](max(n_isects, 1))
    var ids = ctx.enqueue_create_buffer[IDTYPE](max(n_isects, 1))
    var tile_offsets = ctx.enqueue_create_buffer[IDTYPE](n_tiles + 1)
    tile_offsets.enqueue_fill(Int32(n_isects))
    if n_isects > 0:
        ctx.enqueue_function[emit_isects](
            TileTensor(counts, row_major(n_cameras, n)).as_imm(),
            TileTensor(offsets, row_major(n_cameras, n)).as_imm(),
            TileTensor(bboxes, row_major(n_cameras, n, Idx[4])).as_imm(),
            TileTensor(depths, row_major(n_cameras, n)).as_imm(),
            TileTensor(keys, row_major(n_isects)),
            TileTensor(ids, row_major(n_isects)),
            Int32(n_tiles_x),
            Int32(n_tiles_y),
            grid_dim=(ceildiv(n, TPB), n_cameras),
            block_dim=TPB,
        )
        radix_sort_pairs(ctx, keys, ids, key_bits=32 + bit_width(n_tiles - 1))
        ctx.enqueue_function[write_tile_offsets](
            TileTensor(keys, row_major(n_isects)).as_imm(),
            TileTensor(tile_offsets, row_major(n_tiles + 1)),
            grid_dim=ceildiv(n_isects, TPB),
            block_dim=TPB,
        )
    return TileBins(
        means2d=means2d^,
        ellipses=ellipses^,
        n_isects=n_isects,
        n_tiles_x=n_tiles_x,
        n_tiles_y=n_tiles_y,
        keys=keys^,
        ids=ids^,
        tile_offsets=tile_offsets^,
    )
