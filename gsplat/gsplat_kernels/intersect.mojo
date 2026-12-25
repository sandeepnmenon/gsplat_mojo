"""Tile/gaussian intersection and depth sort.

Produces what the rasterizer consumes: for every tile, the gaussians that may
touch it, front to back. All of it runs on the device except one count, read
back to size the sort:

  1. `project_and_count`  project each gaussian, bound its screen footprint,
                          clip that to the tile grid, count covered tiles
  2. `PrefixSum`          per-gaussian write offset into the flat list
  3. `emit_isects`        write one (key, gaussian) pair per covered tile,
                          key = (tile << 32) | float_bits(depth)
  4. `radix_sort_pairs`   groups by tile, depth-ordered within a tile
  5. `write_tile_offsets` run-boundary scan over the sorted keys

The footprint bound in step 1 is the usual EWA projection of the 3D
covariance -- it is used *only* to decide which tiles to visit. Shading still
uses the exact ray/gaussian intersection in `rasterize.mojo`, so the bound only
has to be conservative, never exact.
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
    TILE,
    TPB,
    Z_NEAR,
    LayoutC33,
    LayoutC44,
    LayoutCN,
    LayoutCN4,
    LayoutN,
    LayoutN3,
    LayoutN4,
)
from gsplat_kernels.scan import PrefixSum
from gsplat_kernels.sort import radix_sort_pairs
from gsplat_kernels.utils_t import (
    Mat3,
    load_pose,
    matmul3x3,
    quat_to_rotmat,
    transpose,
)
from gsplat_kernels.vec import Vec3, Vec4

# Dilation added to the projected 2D covariance, as in 3DGS. It only grows
# the bound, so culling stays conservative.
comptime SPLAT_DILATION: Float32 = 0.3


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
    counts: MutTileTensor[IDTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
    bboxes: MutTileTensor[IDTYPE, LayoutCN4, MutUnsafeUntrackedOrigin],
    depths: MutTileTensor[DTYPE, LayoutCN, MutUnsafeUntrackedOrigin],
    n_tiles_x: Int32,
    n_tiles_y: Int32,
):
    """Count the tiles each gaussian may touch.

    `bboxes` is the half-open tile range (x0, y0, x1, y1). It and `depths` are
    only written for gaussians with a non-zero count.
    """
    comptime assert means.flat_rank == 2
    comptime assert quats.flat_rank == 2
    comptime assert scales.flat_rank == 2
    comptime assert opacities.flat_rank == 2
    comptime assert ks.flat_rank == 3
    comptime assert counts.flat_rank == 2
    comptime assert bboxes.flat_rank == 3
    comptime assert depths.flat_rank == 2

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
    var pcx: Float32 = ks[cid, 0, 2]
    var pcy: Float32 = ks[cid, 1, 2]

    # World covariance Sigma = R S^2 R^T, then rotated into camera space.
    var rot = quat_to_rotmat(
        Vec4(quats[g, 0], quats[g, 1], quats[g, 2], quats[g, 3])
    )
    var s = Vec3(scales[g, 0], scales[g, 1], scales[g, 2])
    var ssq = Mat3.diagonal(s[0] * s[0], s[1] * s[1], s[2] * s[2])
    var cov_world = matmul3x3(matmul3x3(rot, ssq), transpose(rot))
    var cov_cam = matmul3x3(
        matmul3x3(pose.rotation, cov_world), transpose(pose.rotation)
    )

    # Perspective Jacobian at pc, as a 2x3.
    var inv_z = 1.0 / z
    var inv_z2 = inv_z * inv_z
    var j00 = fx * inv_z
    var j02 = -fx * pc[0] * inv_z2
    var j11 = fy * inv_z
    var j12 = -fy * pc[1] * inv_z2

    # Sigma_2D = J Sigma_cam J^T.
    var jr0 = Vec3(j00, 0.0, j02)
    var jr1 = Vec3(0.0, j11, j12)
    var t0 = cov_cam * jr0  # Sigma_cam is symmetric, so this is J row times it
    var t1 = cov_cam * jr1
    var a = jr0.dot(t0) + SPLAT_DILATION
    var b = jr0.dot(t1)
    var c2 = jr1.dot(t1) + SPLAT_DILATION

    # Largest eigenvalue of [[a, b], [b, c2]].
    var mid = 0.5 * (a + c2)
    var det = a * c2 - b * b
    var disc = mid * mid - det
    if disc < 0.0:
        disc = 0.0
    var lambda_max = mid + sqrt(disc)
    if lambda_max <= 0.0:
        return
    var radius = kappa * sqrt(lambda_max)

    var sx = fx * pc[0] * inv_z + pcx
    var sy = fy * pc[1] * inv_z + pcy

    # Half-open tile bounds, clipped to the grid while still in float, since a
    # gaussian near the camera can project beyond the integer range.
    comptime tile = Float32(TILE)
    var x_max = Float32(n_tiles_x)
    var y_max = Float32(n_tiles_y)
    var x0 = Int32(((sx - radius) / tile).clamp(0.0, x_max))
    var y0 = Int32(((sy - radius) / tile).clamp(0.0, y_max))
    var x1 = Int32(ceil((sx + radius) / tile).clamp(0.0, x_max))
    var y1 = Int32(ceil((sy + radius) / tile).clamp(0.0, y_max))
    if x1 <= x0 or y1 <= y0:
        return  # entirely off screen

    counts[cid, g] = (x1 - x0) * (y1 - y0)
    bboxes[cid, g, 0] = x0
    bboxes[cid, g, 1] = y0
    bboxes[cid, g, 2] = x1
    bboxes[cid, g, 3] = y1
    depths[cid, g] = z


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
    """Depth-sorted gaussians per tile, over all cameras.

    Tile `t = (camera * n_tiles_y + ty) * n_tiles_x + tx` owns the entries
    `tile_offsets[t]` up to `tile_offsets[t + 1]` of `ids`.
    """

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
    """List the gaussians touching each tile, front to back.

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
        TileTensor(counts, row_major(n_cameras, n)),
        TileTensor(bboxes, row_major(n_cameras, n, Idx[4])),
        TileTensor(depths, row_major(n_cameras, n)),
        Int32(n_tiles_x),
        Int32(n_tiles_y),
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
        n_isects=n_isects,
        n_tiles_x=n_tiles_x,
        n_tiles_y=n_tiles_y,
        keys=keys^,
        ids=ids^,
        tile_offsets=tile_offsets^,
    )
