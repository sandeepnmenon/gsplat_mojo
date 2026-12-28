"""A scene on the device, and rendered images on the host, for the tests."""

from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, TileTensor, row_major

from gsplat_kernels.config import CDIM, DTYPE, IDTYPE
from gsplat_kernels.intersect import TileBins, bin_gaussians
from gsplat_kernels.rasterize import rasterize
from gsplat_kernels.render import render, render_backward
from scene import HostScene

comptime GUARD = 256  # values past each output that must stay untouched
# Gradients are added to what a buffer holds, so the tests start from this.
comptime ALREADY_THERE: Float32 = 0.5
comptime UNWRITTEN: Float32 = -1.0  # no kernel produces a negative value


def upload[
    dtype: DType
](ctx: DeviceContext, values: List[Scalar[dtype]]) raises -> DeviceBuffer[
    dtype
]:
    var buf = ctx.enqueue_create_buffer[dtype](len(values))
    with buf.map_to_host() as host:
        for i in range(len(values)):
            host[i] = values[i]
    return buf^


@fieldwise_init
struct Image(Movable):
    """Host copy of a render: [C, H, W, 3] colours and [C, H, W] alphas."""

    var width: Int
    var height: Int
    var colors: List[Float32]
    var alphas: List[Float32]

    def __init__(
        out self,
        width: Int,
        height: Int,
        n_cameras: Int,
        colors: DeviceBuffer[DTYPE],
        alphas: DeviceBuffer[DTYPE],
    ) raises:
        """Copy a render back, checking it filled exactly its own pixels."""
        self.width = width
        self.height = height
        var n_pixels = n_cameras * height * width
        self.colors = _read_output(colors, n_pixels * CDIM)
        self.alphas = _read_output(alphas, n_pixels)


def _read_output(buf: DeviceBuffer[DTYPE], size: Int) raises -> List[Float32]:
    var values = List[Float32](capacity=size)
    with buf.map_to_host() as host:
        for i in range(size):
            if host[i] == UNWRITTEN:
                raise Error(t"output value {i} was never written")
            values.append(host[i])
        for i in range(size, len(buf)):
            if host[i] != UNWRITTEN:
                raise Error(t"wrote past the end of the output, at {i}")
    return values^


def _started(ctx: DeviceContext, size: Int) raises -> DeviceBuffer[DTYPE]:
    var buf = ctx.enqueue_create_buffer[DTYPE](size)
    buf.enqueue_fill(ALREADY_THERE)
    return buf^


def _sum_cameras(
    buf: DeviceBuffer[DTYPE], n_cameras: Int
) raises -> List[Float32]:
    var size = len(buf) // n_cameras
    var values = List[Float32](length=size, fill=0.0)
    with buf.map_to_host() as host:
        for i in range(len(buf)):
            values[i % size] += host[i] - ALREADY_THERE
    return values^


@fieldwise_init
struct Gradients(Movable):
    """Host copy of a backward pass: one list per kind of parameter."""

    var kinds: List[List[Float32]]  # means, quats, scales, colours, opacities

    def get(self, kind: Int, index: Int) -> Float64:
        return Float64(self.kinds[kind][index])


struct DeviceScene(Movable):
    var n: Int
    var n_cameras: Int
    var means: DeviceBuffer[DTYPE]
    var quats: DeviceBuffer[DTYPE]
    var scales: DeviceBuffer[DTYPE]
    var colors: DeviceBuffer[DTYPE]
    var opacities: DeviceBuffer[DTYPE]
    var viewmats: DeviceBuffer[DTYPE]
    var ks: DeviceBuffer[DTYPE]

    def __init__(
        out self,
        ctx: DeviceContext,
        host: HostScene,
        viewmats: List[Float32],  # [C, 4, 4]
        ks: List[Float32],  # [C, 3, 3]
    ) raises:
        """Every camera sees the same colours and opacities."""
        self.n = len(host.opacities)
        self.n_cameras = len(viewmats) // 16
        var colors: List[Float32] = []  # [C, N, 3]
        var opacities: List[Float32] = []  # [C, N]
        for _ in range(self.n_cameras):
            colors.extend(host.colors.copy())
            opacities.extend(host.opacities.copy())
        self.means = upload(ctx, host.means)
        self.quats = upload(ctx, host.quats)
        self.scales = upload(ctx, host.scales)
        self.colors = upload(ctx, colors)
        self.opacities = upload(ctx, opacities)
        self.viewmats = upload(ctx, viewmats)
        self.ks = upload(ctx, ks)

    def bin(
        self, ctx: DeviceContext, width: Int, height: Int
    ) raises -> TileBins:
        return bin_gaussians(
            ctx,
            TileTensor(self.means, row_major(self.n, Idx[3])),
            TileTensor(self.quats, row_major(self.n, Idx[4])),
            TileTensor(self.scales, row_major(self.n, Idx[3])),
            TileTensor(self.opacities, row_major(self.n_cameras, self.n)),
            TileTensor(
                self.viewmats, row_major(self.n_cameras, Idx[4], Idx[4])
            ),
            TileTensor(self.ks, row_major(self.n_cameras, Idx[3], Idx[3])),
            width,
            height,
        )

    def _outputs(
        self, ctx: DeviceContext, n_pixels: Int
    ) raises -> Tuple[DeviceBuffer[DTYPE], DeviceBuffer[DTYPE]]:
        var colors = ctx.enqueue_create_buffer[DTYPE](n_pixels * CDIM + GUARD)
        var alphas = ctx.enqueue_create_buffer[DTYPE](n_pixels + GUARD)
        colors.enqueue_fill(UNWRITTEN)
        alphas.enqueue_fill(UNWRITTEN)
        return (colors^, alphas^)

    def render(
        self, ctx: DeviceContext, width: Int, height: Int
    ) raises -> Image:
        """The library entry point, end to end."""
        var c = self.n_cameras
        var colors, alphas = self._outputs(ctx, c * height * width)
        _ = render(
            ctx,
            TileTensor(self.means, row_major(self.n, Idx[3])),
            TileTensor(self.quats, row_major(self.n, Idx[4])),
            TileTensor(self.scales, row_major(self.n, Idx[3])),
            TileTensor(self.colors, row_major(c, self.n, Idx[3])),
            TileTensor(self.opacities, row_major(c, self.n)),
            TileTensor(self.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(self.ks, row_major(c, Idx[3], Idx[3])),
            TileTensor(colors, row_major(c, height, width, Idx[CDIM])),
            TileTensor(alphas, row_major(c, height, width)),
        )
        ctx.synchronize()
        return Image(width, height, c, colors, alphas)

    def gradients(
        self,
        ctx: DeviceContext,
        width: Int,
        height: Int,
        grad_image: List[Float32],  # [C, H, W, 3]
        grad_alphas: List[Float32],  # [C, H, W]
    ) raises -> Gradients:
        """Render, then carry a loss's gradient back to the gaussians."""
        var c = self.n_cameras
        var colors, alphas = self._outputs(ctx, c * height * width)
        var colors_view = TileTensor(
            colors, row_major(c, height, width, Idx[CDIM])
        )
        var alphas_view = TileTensor(alphas, row_major(c, height, width))
        var bins = render(
            ctx,
            TileTensor(self.means, row_major(self.n, Idx[3])),
            TileTensor(self.quats, row_major(self.n, Idx[4])),
            TileTensor(self.scales, row_major(self.n, Idx[3])),
            TileTensor(self.colors, row_major(c, self.n, Idx[3])),
            TileTensor(self.opacities, row_major(c, self.n)),
            TileTensor(self.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(self.ks, row_major(c, Idx[3], Idx[3])),
            colors_view,
            alphas_view,
        )
        var d_image = upload(ctx, grad_image)
        var d_alphas = upload(ctx, grad_alphas)
        var d_means = _started(ctx, self.n * 3)
        var d_quats = _started(ctx, self.n * 4)
        var d_scales = _started(ctx, self.n * 3)
        var d_colors = _started(ctx, c * self.n * 3)
        var d_opacities = _started(ctx, c * self.n)
        _ = render_backward(
            ctx,
            bins,
            TileTensor(self.means, row_major(self.n, Idx[3])),
            TileTensor(self.quats, row_major(self.n, Idx[4])),
            TileTensor(self.scales, row_major(self.n, Idx[3])),
            TileTensor(self.colors, row_major(c, self.n, Idx[3])),
            TileTensor(self.opacities, row_major(c, self.n)),
            TileTensor(self.viewmats, row_major(c, Idx[4], Idx[4])),
            TileTensor(self.ks, row_major(c, Idx[3], Idx[3])),
            colors_view.as_imm(),
            alphas_view.as_imm(),
            TileTensor(d_image, row_major(c, height, width, Idx[CDIM])),
            TileTensor(d_alphas, row_major(c, height, width)),
            TileTensor(d_means, row_major(self.n, Idx[3])),
            TileTensor(d_quats, row_major(self.n, Idx[4])),
            TileTensor(d_scales, row_major(self.n, Idx[3])),
            TileTensor(d_colors, row_major(c, self.n, Idx[3])),
            TileTensor(d_opacities, row_major(c, self.n)),
        )
        ctx.synchronize()
        # Every camera has its own copy of the colours and opacities, but a
        # `HostScene` has one, whose gradient is their sum.
        return Gradients(
            [
                _sum_cameras(d_means, 1),
                _sum_cameras(d_quats, 1),
                _sum_cameras(d_scales, 1),
                _sum_cameras(d_colors, c),
                _sum_cameras(d_opacities, c),
            ]
        )

    def rasterize(
        self,
        ctx: DeviceContext,
        bins: TileBins,
        backgrounds: List[Float32],  # [C, 3]
        tile_offsets: DeviceBuffer[IDTYPE],
        ids: DeviceBuffer[IDTYPE],
        width: Int,
        height: Int,
    ) raises -> Image:
        """The rasterizer alone: ellipses from `bins`, tile lists as given."""
        var c = self.n_cameras
        var colors, alphas = self._outputs(ctx, c * height * width)
        var bg_buf = upload(ctx, backgrounds)
        rasterize(
            ctx,
            TileTensor(bins.means2d, row_major(c, self.n, Idx[2])),
            TileTensor(bins.ellipses, row_major(c, self.n, Idx[3])),
            TileTensor(self.colors, row_major(c, self.n, Idx[3])),
            TileTensor(self.opacities, row_major(c, self.n)),
            TileTensor(bg_buf, row_major(c, Idx[CDIM])),
            TileTensor(tile_offsets, row_major(len(tile_offsets))),
            TileTensor(ids, row_major(len(ids))),
            TileTensor(colors, row_major(c, height, width, Idx[CDIM])),
            TileTensor(alphas, row_major(c, height, width)),
        )
        ctx.synchronize()
        return Image(width, height, c, colors, alphas)
