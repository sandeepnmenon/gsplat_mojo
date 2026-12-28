"""Image losses: L1, SSIM and the mix of both that 3DGS trains with.

Written like their PyTorch counterparts, except that there is no autograd: each
function also adds its gradient to `grad`, times `weight`, the derivative of
the final loss by this one. Images are [C, H, W, 3] with values in [0, 1], and
every loss is a mean over all values. PSNR, which only measures, is here too.
"""

from std.math import ceildiv, exp, log10
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import Idx, ImmTileTensor, MutTileTensor, TileTensor, row_major

from gsplat_kernels.config import CDIM, DTYPE, TPB, LayoutCHW3, LayoutN

# SSIM's local window and stabilizers, as in Wang et al. 2004.
comptime WINDOW_SIZE = 11
comptime WINDOW_SIGMA: Float32 = 1.5
comptime SSIM_C1: Float32 = 0.01 * 0.01
comptime SSIM_C2: Float32 = 0.03 * 0.03

comptime KernelInput = ImmTileTensor[
    DTYPE, LayoutCHW3, ImmUnsafeUntrackedOrigin
]
comptime KernelOutput = MutTileTensor[
    DTYPE, LayoutCHW3, MutUnsafeUntrackedOrigin
]


def image_loss(
    ctx: DeviceContext,
    image: ImmTileTensor[DTYPE, LayoutCHW3, _],
    target: ImmTileTensor[DTYPE, LayoutCHW3, _],
    grad: MutTileTensor[DTYPE, LayoutCHW3, _],
    lambda_dssim: Float32 = 0.2,
) raises -> Float32:
    """(1 - lambda) * L1 + lambda * (1 - SSIM)."""
    var l1 = l1_loss(ctx, image, target, grad, weight=1.0 - lambda_dssim)
    var similarity = ssim(ctx, image, target, grad, weight=-lambda_dssim)
    return (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - similarity)


def l1_loss(
    ctx: DeviceContext,
    image: ImmTileTensor[DTYPE, LayoutCHW3, _],
    target: ImmTileTensor[DTYPE, LayoutCHW3, _],
    grad: MutTileTensor[DTYPE, LayoutCHW3, _],
    weight: Float32 = 1.0,
) raises -> Float32:
    """abs(image - target).mean()."""
    _check_shapes(image, target, grad)
    var shape = _shape_of(image)
    var n_pixels = _count_pixels(image)
    var difference = ctx.enqueue_create_buffer[DTYPE](n_pixels * CDIM)
    ctx.enqueue_function[l1_kernel](
        image,
        target,
        TileTensor(difference, shape),
        grad,
        weight / Float32(n_pixels * CDIM),
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )
    return mean(ctx, TileTensor(difference, shape).as_imm())


def ssim(
    ctx: DeviceContext,
    image: ImmTileTensor[DTYPE, LayoutCHW3, _],
    target: ImmTileTensor[DTYPE, LayoutCHW3, _],
    grad: MutTileTensor[DTYPE, LayoutCHW3, _],
    weight: Float32 = 1.0,
) raises -> Float32:
    """Mean structural similarity: 1 for identical images."""
    _check_shapes(image, target, grad)
    var shape = _shape_of(image)
    var n_pixels = _count_pixels(image)
    var n_values = n_pixels * CDIM

    # Local averages, called E[...] below.
    var e_x = blur(ctx, image)
    var e_y = blur(ctx, target)
    var e_xx = blur_product(ctx, image, image)
    var e_yy = blur_product(ctx, target, target)
    var e_xy = blur_product(ctx, image, target)

    var ssim_map = ctx.enqueue_create_buffer[DTYPE](n_values)
    var d_x = ctx.enqueue_create_buffer[DTYPE](n_values)
    var d_xx = ctx.enqueue_create_buffer[DTYPE](n_values)
    var d_xy = ctx.enqueue_create_buffer[DTYPE](n_values)
    ctx.enqueue_function[ssim_kernel](
        TileTensor(e_x, shape).as_imm(),
        TileTensor(e_y, shape).as_imm(),
        TileTensor(e_xx, shape).as_imm(),
        TileTensor(e_yy, shape).as_imm(),
        TileTensor(e_xy, shape).as_imm(),
        TileTensor(ssim_map, shape),
        TileTensor(d_x, shape),
        TileTensor(d_xx, shape),
        TileTensor(d_xy, shape),
        weight / Float32(n_values),
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )

    # The window is symmetric, so the blur is also its own derivative.
    var blurred_d_x = blur(ctx, TileTensor(d_x, shape).as_imm())
    var blurred_d_xx = blur(ctx, TileTensor(d_xx, shape).as_imm())
    var blurred_d_xy = blur(ctx, TileTensor(d_xy, shape).as_imm())
    ctx.enqueue_function[ssim_grad_kernel](
        image,
        target,
        TileTensor(blurred_d_x, shape).as_imm(),
        TileTensor(blurred_d_xx, shape).as_imm(),
        TileTensor(blurred_d_xy, shape).as_imm(),
        grad,
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )
    return mean(ctx, TileTensor(ssim_map, shape).as_imm())


def psnr(
    ctx: DeviceContext,
    image: ImmTileTensor[DTYPE, LayoutCHW3, _],
    target: ImmTileTensor[DTYPE, LayoutCHW3, _],
) raises -> Float64:
    """Peak signal-to-noise ratio in dB, for values in [0, 1]. No gradient."""
    _check_shapes(image, target, target)
    var n_pixels = _count_pixels(image)
    var squares = ctx.enqueue_create_buffer[DTYPE](n_pixels * CDIM)
    ctx.enqueue_function[squared_difference_kernel](
        image,
        target,
        TileTensor(squares, _shape_of(image)),
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )
    var squared_error = mean(
        ctx, TileTensor(squares, _shape_of(image)).as_imm()
    )
    return -10.0 * log10(Float64(squared_error))


def clamp_image(
    ctx: DeviceContext, image: MutTileTensor[DTYPE, LayoutCHW3, _]
) raises:
    """Limit a render to [0, 1], in place, as saving it to a file would."""
    var n_pixels = _count_pixels(image)
    ctx.enqueue_function[clamp_kernel](
        image, grid_dim=ceildiv(n_pixels, TPB), block_dim=TPB
    )


def l1_kernel(
    image: KernelInput,
    target: KernelInput,
    difference: KernelOutput,
    grad: KernelOutput,
    scale: Float32,
):
    comptime assert image.flat_rank == 4
    comptime assert target.flat_rank == 4
    comptime assert difference.flat_rank == 4
    comptime assert grad.flat_rank == 4
    if global_idx.x >= _count_pixels(image):
        return
    var c, i, j = _pixel(image)
    comptime for k in range(CDIM):
        var d: Float32 = image[c, i, j, k] - target[c, i, j, k]
        difference[c, i, j, k] = abs(d)
        if d > 0.0:
            grad[c, i, j, k] += scale
        elif d < 0.0:
            grad[c, i, j, k] -= scale


def ssim_kernel(
    e_x: KernelInput,
    e_y: KernelInput,
    e_xx: KernelInput,
    e_yy: KernelInput,
    e_xy: KernelInput,
    ssim_map: KernelOutput,
    d_x: KernelOutput,
    d_xx: KernelOutput,
    d_xy: KernelOutput,
    scale: Float32,
):
    """SSIM at each pixel, and its derivatives by E[x], E[x x] and E[x y]."""
    comptime assert e_x.flat_rank == 4
    comptime assert e_y.flat_rank == 4
    comptime assert e_xx.flat_rank == 4
    comptime assert e_yy.flat_rank == 4
    comptime assert e_xy.flat_rank == 4
    comptime assert ssim_map.flat_rank == 4
    comptime assert d_x.flat_rank == 4
    comptime assert d_xx.flat_rank == 4
    comptime assert d_xy.flat_rank == 4
    if global_idx.x >= _count_pixels(e_x):
        return
    var c, i, j = _pixel(e_x)
    comptime for k in range(CDIM):
        var mu_x: Float32 = e_x[c, i, j, k]
        var mu_y: Float32 = e_y[c, i, j, k]
        var var_x: Float32 = e_xx[c, i, j, k] - mu_x * mu_x
        var var_y: Float32 = e_yy[c, i, j, k] - mu_y * mu_y
        var cov: Float32 = e_xy[c, i, j, k] - mu_x * mu_y

        var a1 = 2.0 * mu_x * mu_y + SSIM_C1
        var a2 = 2.0 * cov + SSIM_C2
        var b1 = mu_x * mu_x + mu_y * mu_y + SSIM_C1
        var b2 = var_x + var_y + SSIM_C2
        var value = (a1 * a2) / (b1 * b2)
        ssim_map[c, i, j, k] = value

        var d_var = -value / b2
        var d_cov = 2.0 * a1 / (b1 * b2)
        # E[x] acts directly, and through var_x and cov.
        var d_mu = 2.0 * (mu_y * a2 / (b1 * b2) - mu_x * value / b1)
        d_mu -= 2.0 * mu_x * d_var + mu_y * d_cov
        d_x[c, i, j, k] = scale * d_mu
        d_xx[c, i, j, k] = scale * d_var
        d_xy[c, i, j, k] = scale * d_cov


def ssim_grad_kernel(
    image: KernelInput,
    target: KernelInput,
    d_x: KernelInput,
    d_xx: KernelInput,
    d_xy: KernelInput,
    grad: KernelOutput,
):
    """The chain rule through x, x * x and x * y."""
    comptime assert image.flat_rank == 4
    comptime assert target.flat_rank == 4
    comptime assert d_x.flat_rank == 4
    comptime assert d_xx.flat_rank == 4
    comptime assert d_xy.flat_rank == 4
    comptime assert grad.flat_rank == 4
    if global_idx.x >= _count_pixels(image):
        return
    var c, i, j = _pixel(image)
    comptime for k in range(CDIM):
        grad[c, i, j, k] += (
            d_x[c, i, j, k]
            + 2.0 * image[c, i, j, k] * d_xx[c, i, j, k]
            + target[c, i, j, k] * d_xy[c, i, j, k]
        )


def squared_difference_kernel(
    image: KernelInput, target: KernelInput, squares: KernelOutput
):
    comptime assert image.flat_rank == 4
    comptime assert target.flat_rank == 4
    comptime assert squares.flat_rank == 4
    if global_idx.x >= _count_pixels(image):
        return
    var c, i, j = _pixel(image)
    comptime for k in range(CDIM):
        var d: Float32 = image[c, i, j, k] - target[c, i, j, k]
        squares[c, i, j, k] = d * d


def clamp_kernel(image: KernelOutput):
    comptime assert image.flat_rank == 4
    if global_idx.x >= _count_pixels(image):
        return
    var c, i, j = _pixel(image)
    comptime for k in range(CDIM):
        image[c, i, j, k] = image[c, i, j, k].clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Small tensor operations.
# ---------------------------------------------------------------------------
def blur(
    ctx: DeviceContext, image: ImmTileTensor[DTYPE, LayoutCHW3, _]
) raises -> DeviceBuffer[DTYPE]:
    """`conv2d` with the Gaussian window, zero padded to the same size.

    The window is a product of two 1D ones, so this is two cheap passes.
    """
    var shape = _shape_of(image)
    var n_pixels = _count_pixels(image)
    var rows = ctx.enqueue_create_buffer[DTYPE](n_pixels * CDIM)
    var result = ctx.enqueue_create_buffer[DTYPE](n_pixels * CDIM)
    ctx.enqueue_function[blur_kernel[vertical=False]](
        image,
        TileTensor(rows, shape),
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )
    ctx.enqueue_function[blur_kernel[vertical=True]](
        TileTensor(rows, shape).as_imm(),
        TileTensor(result, shape),
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )
    return result^


def blur_product(
    ctx: DeviceContext,
    a: ImmTileTensor[DTYPE, LayoutCHW3, _],
    b: ImmTileTensor[DTYPE, LayoutCHW3, _],
) raises -> DeviceBuffer[DTYPE]:
    """`blur(a * b)`."""
    var shape = _shape_of(a)
    var n_pixels = _count_pixels(a)
    var product = ctx.enqueue_create_buffer[DTYPE](n_pixels * CDIM)
    ctx.enqueue_function[multiply_kernel](
        a,
        b,
        TileTensor(product, shape),
        grid_dim=ceildiv(n_pixels, TPB),
        block_dim=TPB,
    )
    return blur(ctx, TileTensor(product, shape).as_imm())


def mean(
    ctx: DeviceContext, values: ImmTileTensor[DTYPE, LayoutCHW3, _]
) raises -> Float32:
    """Waits for the device, like `tensor.mean().item()`."""
    var n_rows = Int(values.dim[0]()) * Int(values.dim[1]())
    var row_sums = ctx.enqueue_create_buffer[DTYPE](n_rows)
    ctx.enqueue_function[row_sum_kernel](
        values,
        TileTensor(row_sums, row_major(n_rows)),
        grid_dim=ceildiv(n_rows, TPB),
        block_dim=TPB,
    )
    var total: Float64 = 0.0
    with row_sums.map_to_host() as host:
        for i in range(n_rows):
            total += Float64(host[i])
    return Float32(total / Float64(_count_pixels(values) * CDIM))


def gaussian_window() -> SIMD[DTYPE, 16]:
    """WINDOW_SIZE weights that add up to one."""
    var window = SIMD[DTYPE, 16](0.0)
    for i in range(WINDOW_SIZE):
        var x = Float32(i - WINDOW_SIZE // 2)
        window[i] = exp(-x * x / (2.0 * WINDOW_SIGMA * WINDOW_SIGMA))
    return window / window.reduce_add()


def blur_kernel[vertical: Bool](image: KernelInput, result: KernelOutput):
    comptime assert image.flat_rank == 4
    comptime assert result.flat_rank == 4
    comptime window = gaussian_window()
    if global_idx.x >= _count_pixels(image):
        return
    var c, i, j = _pixel(image)
    comptime for k in range(CDIM):
        var total: Float32 = 0.0
        comptime for w in range(WINDOW_SIZE):
            var y = i
            var x = j
            comptime if vertical:
                y += w - WINDOW_SIZE // 2
            else:
                x += w - WINDOW_SIZE // 2
            if 0 <= y < Int(image.dim[1]()) and 0 <= x < Int(image.dim[2]()):
                total += window[w] * image[c, y, x, k]
        result[c, i, j, k] = total


def multiply_kernel(a: KernelInput, b: KernelInput, product: KernelOutput):
    comptime assert a.flat_rank == 4
    comptime assert b.flat_rank == 4
    comptime assert product.flat_rank == 4
    if global_idx.x >= _count_pixels(a):
        return
    var c, i, j = _pixel(a)
    comptime for k in range(CDIM):
        product[c, i, j, k] = a[c, i, j, k] * b[c, i, j, k]


def row_sum_kernel(
    values: KernelInput,
    row_sums: MutTileTensor[DTYPE, LayoutN, MutUnsafeUntrackedOrigin],
):
    comptime assert values.flat_rank == 4
    comptime assert row_sums.flat_rank == 1
    var row = global_idx.x
    if row >= Int(row_sums.dim[0]()):
        return
    var c, i = divmod(row, Int(values.dim[1]()))
    var total: Float32 = 0.0
    for j in range(Int(values.dim[2]())):
        comptime for k in range(CDIM):
            total += values[c, i, j, k]
    row_sums[row] = total


def _shape_of(image: TileTensor[DTYPE, LayoutCHW3, _]) -> LayoutCHW3:
    return row_major(
        Int(image.dim[0]()), Int(image.dim[1]()), Int(image.dim[2]()), Idx[CDIM]
    )


def _count_pixels(image: TileTensor[DTYPE, LayoutCHW3, _]) -> Int:
    return Int(image.dim[0]()) * Int(image.dim[1]()) * Int(image.dim[2]())


def _pixel(image: TileTensor[DTYPE, LayoutCHW3, _]) -> Tuple[Int, Int, Int]:
    """This thread's (camera, row, column)."""
    var rest, j = divmod(global_idx.x, Int(image.dim[2]()))
    var c, i = divmod(rest, Int(image.dim[1]()))
    return (c, i, j)


def _check_shapes(
    image: TileTensor[DTYPE, LayoutCHW3, _],
    target: TileTensor[DTYPE, LayoutCHW3, _],
    grad: TileTensor[DTYPE, LayoutCHW3, _],
) raises:
    comptime for axis in range(3):
        if Int(image.dim[axis]()) != Int(target.dim[axis]()) or Int(
            image.dim[axis]()
        ) != Int(grad.dim[axis]()):
            raise Error("loss: image, target and gradient differ in shape")
