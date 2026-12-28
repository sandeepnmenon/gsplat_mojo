"""Self-checking test for the image losses.

L1 and SSIM are compared with a plain float64 version that averages over the
full 11 x 11 window at every pixel, and their gradients with finite differences
of it. One case is also compared with values from PyTorch.
"""

from std.math import exp, log10
from max.gpu.host import DeviceContext
from layout import Idx, TileTensor, row_major

from gsplat_kernels.config import CDIM
from gsplat_kernels.losses import (
    clamp_image,
    image_loss,
    l1_loss,
    psnr,
    ssim,
)
from gsplat_kernels.optim import upload
from device_scene import ALREADY_THERE
from refmath import widen
from scene import rnd

comptime VALUE_TOLERANCE = 5e-6
comptime GRADIENT_TOLERANCE = 5e-5  # of the largest gradient
comptime NUDGE = 1e-5

# From PyTorch 2 in float64, for `Images(1, 23, 37)`.
comptime TORCH_L1 = 0.1422954922479915
comptime TORCH_SSIM = 0.6328333159090362


struct Images(Movable):
    """An image and its target, [C, H, W, 3]."""

    var c: Int
    var h: Int
    var w: Int
    var image: List[Float32]
    var target: List[Float32]

    def __init__(out self, c: Int, h: Int, w: Int):
        """Noise on the left, a flat patch on the right, where the variances
        vanish, and a few pixels that already match."""
        self.c = c
        self.h = h
        self.w = w
        self.image = []
        self.target = []
        for i in range(c * h * w * CDIM):
            var x = (i // CDIM) % w
            var target = rnd(i, 1)
            var image = 0.6 * target + 0.4 * rnd(i, 2)
            if x > w // 2:
                target = 0.25
                image = 0.5
            if i % 7 == 0:
                image = target
            self.image.append(image)
            self.target.append(target)


def reference_l1(x: List[Float64], y: List[Float64]) -> Float64:
    var total: Float64 = 0.0
    for i in range(len(x)):
        total += abs(x[i] - y[i])
    return total / Float64(len(x))


def reference_ssim_at(
    images: Images, x: List[Float64], y: List[Float64], index: Int
) -> Float64:
    """SSIM of the window centred on value `index`."""
    var k = index % CDIM
    var col = (index // CDIM) % images.w
    var row = (index // CDIM // images.w) % images.h
    var first = index - (row * images.w + col) * CDIM - k  # of this camera
    var total: Float64 = 0.0
    var mx: Float64 = 0.0
    var my: Float64 = 0.0
    var xx: Float64 = 0.0
    var yy: Float64 = 0.0
    var xy: Float64 = 0.0
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            var weight = exp(-Float64(dx * dx + dy * dy) / 4.5)
            total += weight
            var r = row + dy
            var c = col + dx
            if not (0 <= r < images.h and 0 <= c < images.w):
                continue  # zeros, which still count in `total`
            var i = first + (r * images.w + c) * CDIM + k
            mx += weight * x[i]
            my += weight * y[i]
            xx += weight * x[i] * x[i]
            yy += weight * y[i] * y[i]
            xy += weight * x[i] * y[i]
    mx /= total
    my /= total
    var var_x = xx / total - mx * mx
    var var_y = yy / total - my * my
    var cov = xy / total - mx * my
    return (
        (2.0 * mx * my + 1e-4)
        * (2.0 * cov + 9e-4)
        / ((mx * mx + my * my + 1e-4) * (var_x + var_y + 9e-4))
    )


def reference_ssim(
    images: Images, x: List[Float64], y: List[Float64]
) -> Float64:
    var total: Float64 = 0.0
    for i in range(len(x)):
        total += reference_ssim_at(images, x, y, i)
    return total / Float64(len(x))


def ssim_slope(
    images: Images, mut x: List[Float64], y: List[Float64], index: Int
) -> Float64:
    """Finite difference by one value, over the windows that contain it."""
    var col = (index // CDIM) % images.w
    var row = (index // CDIM // images.w) % images.h
    var before = x[index]
    var change: Float64 = 0.0
    for r in range(max(row - 5, 0), min(row + 6, images.h)):
        for c in range(max(col - 5, 0), min(col + 6, images.w)):
            var i = index + ((r - row) * images.w + c - col) * CDIM
            x[index] = before + NUDGE
            change += reference_ssim_at(images, x, y, i)
            x[index] = before - NUDGE
            change -= reference_ssim_at(images, x, y, i)
    x[index] = before
    return change / (2.0 * NUDGE * Float64(len(x)))


def check(what: String, got: Float32, expected: Float64) raises:
    var error = abs(Float64(got) - expected)
    print(t"  {what}: {got}, expected {expected}")
    if not error <= VALUE_TOLERANCE:
        raise Error(t"{what} is off by {error}")


def check_gradient(
    what: String, got: List[Float32], expected: List[Float64]
) raises:
    var largest: Float64 = 0.0
    var worst: Float64 = 0.0
    for i in range(len(expected)):
        largest = max(largest, abs(expected[i]))
        var error = abs(Float64(got[i]) - expected[i])
        if not error <= worst:
            worst = error
    print(t"  {what} gradient: largest error {worst / largest} of the largest")
    if not worst <= GRADIENT_TOLERANCE * largest:
        raise Error(t"{what}: the gradient is wrong")


struct Losses(Movable):
    """Every loss of a pair of images, from the device."""

    var l1: Float32
    var ssim: Float32
    var mixed: Float32
    var grad_l1: List[Float32]
    var grad_ssim: List[Float32]
    var grad_mixed: List[Float32]

    def __init__(out self, ctx: DeviceContext, images: Images) raises:
        var shape = row_major(images.c, images.h, images.w, Idx[CDIM])
        var image = upload(ctx, images.image)
        var target = upload(ctx, images.target)
        var grads: List[List[Float32]] = []
        var values: List[Float32] = []
        for which in range(3):
            # The last one starts from something, to see that it is kept.
            var grad = ctx.enqueue_create_buffer[DType.float32](
                len(images.image)
            )
            grad.enqueue_fill(ALREADY_THERE if which == 2 else 0.0)
            var x = TileTensor(image, shape).as_imm()
            var y = TileTensor(target, shape).as_imm()
            var g = TileTensor(grad, shape)
            if which == 0:
                values.append(l1_loss(ctx, x, y, g))
            elif which == 1:
                values.append(ssim(ctx, x, y, g))
            else:
                values.append(image_loss(ctx, x, y, g, lambda_dssim=0.2))
            var host_grad: List[Float32] = []
            with grad.map_to_host() as host:
                for i in range(len(images.image)):
                    host_grad.append(host[i])
            grads.append(host_grad^)
        self.l1 = values[0]
        self.ssim = values[1]
        self.mixed = values[2]
        self.grad_l1 = grads[0].copy()
        self.grad_ssim = grads[1].copy()
        self.grad_mixed = grads[2].copy()


def check_images(ctx: DeviceContext, c: Int, h: Int, w: Int) raises -> Losses:
    print(t"{c} x {h} x {w}")
    var images = Images(c, h, w)
    var x = widen(images.image)
    var y = widen(images.target)
    var losses = Losses(ctx, images)

    var l1 = reference_l1(x, y)
    var similarity = reference_ssim(images, x, y)
    check("L1", losses.l1, l1)
    check("SSIM", losses.ssim, similarity)
    check("mixed", losses.mixed, 0.8 * l1 + 0.2 * (1.0 - similarity))

    var slope_l1: List[Float64] = []
    var slope_ssim: List[Float64] = []
    for i in range(len(x)):
        var sign = Float64(Int(x[i] > y[i]) - Int(x[i] < y[i]))
        slope_l1.append(sign / Float64(len(x)))
        slope_ssim.append(ssim_slope(images, x, y, i))
    check_gradient("L1", losses.grad_l1, slope_l1)
    check_gradient("SSIM", losses.grad_ssim, slope_ssim)

    # The mix adds both to what the buffer held, rounded to its precision.
    for i in range(len(x)):
        var expected = (
            Float64(ALREADY_THERE) + 0.8 * slope_l1[i] - 0.2 * slope_ssim[i]
        )
        if not abs(Float64(losses.grad_mixed[i]) - expected) < 2e-7:
            raise Error(t"mixed loss: gradient {i} is wrong")
    return losses^


def check_psnr(ctx: DeviceContext) raises:
    """Of a render with values outside [0, 1], limited to that first."""
    var images = Images(2, 23, 37)
    var squares = 0.0
    var n_outside = 0
    for i in range(len(images.image)):
        images.image[i] = 1.4 * images.image[i] - 0.2
        n_outside += Int(not 0.0 <= images.image[i] <= 1.0)
        var x = Float64(images.image[i]).clamp(0.0, 1.0)
        squares += (x - Float64(images.target[i])) ** 2
    if n_outside < 100:
        raise Error("PSNR: the image has too few values to limit")
    var shape = row_major(2, 23, 37, Idx[CDIM])
    var image = upload(ctx, images.image)
    var target = upload(ctx, images.target)
    clamp_image(ctx, TileTensor(image, shape))
    var got = psnr(ctx, TileTensor(image, shape), TileTensor(target, shape))
    check(
        "PSNR",
        Float32(got),
        -10.0 * log10(squares / Float64(len(images.image))),
    )


def main() raises:
    var ctx = DeviceContext()
    var losses = check_images(ctx, 1, 23, 37)
    check("L1, PyTorch", losses.l1, TORCH_L1)
    check("SSIM, PyTorch", losses.ssim, TORCH_SSIM)
    _ = check_images(ctx, 3, 14, 19)
    _ = check_images(ctx, 2, 4, 7)  # smaller than the window
    check_psnr(ctx)
    print("PASS: losses and gradients match the float64 reference")
