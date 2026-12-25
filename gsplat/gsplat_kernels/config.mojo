"""Constants and tensor shapes shared by every stage.

Only what is fixed by the algorithm lives here. The number of gaussians and
cameras and the image size travel with the tensors: a layout below fixes the
rank and any constant dimension, and the caller supplies the rest, for example
`TileTensor(buf, row_major(n, Idx[3]))` for a `LayoutN3`.
"""

from std.utils.numerics import max_finite
from layout import Idx, row_major

comptime DTYPE = DType.float32
comptime IDTYPE = DType.int32
comptime KDTYPE = DType.uint64  # packed (tile, depth) sort key

comptime CDIM = 3  # color channels (RGB)
comptime TILE = 16  # tile edge, in pixels
comptime BLOCK_SIZE = TILE * TILE  # one thread per pixel in a tile

# Threads per block for the per-gaussian and per-intersection kernels.
comptime TPB = 256

# Projection and compositing constants shared by the reference 3DGS renderer and
# gsplat. Trained scenes depend on them.
comptime SPLAT_BLUR: Float32 = 0.3  # px^2 added to each projected variance
comptime MIN_ALPHA: Float32 = 1.0 / 255.0  # cannot tint a u8 pixel below this
comptime MAX_ALPHA: Float32 = 0.99  # keep some light through a solid gaussian
comptime T_EPS: Float32 = 1e-4  # transmittance at which a pixel is saturated

# Near plane: gaussians closer than this are culled.
comptime Z_NEAR: Float32 = 0.2

# Counts, offsets and gaussian ids are int32. The prefix sum saturates here
# rather than wrapping, so an overflow can be reported.
comptime COUNT_MAX = max_finite[IDTYPE]()

# Shapes: N gaussians, C cameras, K SH coefficients, H x W pixels.
comptime LayoutN = type_of(row_major(1))
comptime LayoutN3 = type_of(row_major(1, Idx[3]))
comptime LayoutN4 = type_of(row_major(1, Idx[4]))
comptime LayoutNK3 = type_of(row_major(1, 1, Idx[3]))
comptime LayoutCN = type_of(row_major(1, 1))
comptime LayoutCN2 = type_of(row_major(1, 1, Idx[2]))
comptime LayoutCN3 = type_of(row_major(1, 1, Idx[3]))
comptime LayoutCN4 = type_of(row_major(1, 1, Idx[4]))
comptime LayoutC33 = type_of(row_major(1, Idx[3], Idx[3]))
comptime LayoutC44 = type_of(row_major(1, Idx[4], Idx[4]))
comptime LayoutCHW = type_of(row_major(1, 1, 1))  # one value per pixel or tile
comptime LayoutCHW3 = type_of(row_major(1, 1, 1, Idx[CDIM]))
