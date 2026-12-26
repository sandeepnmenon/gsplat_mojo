"""Self-checking test for the optimizer and the whole training step.

Adam is compared with values from PyTorch. The gradient of the loss by every
kind of parameter must predict how the loss really changes. Then a scene is
rendered from a few cameras, and a rough start is trained on those images until
it also matches a view it never saw.
"""

from std.math import cos, log, log10, sin
from std.time import perf_counter
from max.gpu.host import DeviceBuffer, DeviceContext
from layout import TileTensor

from gsplat_kernels.config import DTYPE
from gsplat_kernels.losses import image_loss
from gsplat_kernels.model import Cameras, GaussianModel
from gsplat_kernels.optim import (
    Adam,
    Parameter,
    ParamGroup,
    exponential_lr,
)
from gsplat_kernels.spherical_harmonics import SH_C0
from device_scene import upload
from scene import intrinsics, rnd, spread_scene

comptime N = 400
comptime WIDTH = 160
comptime HEIGHT = 120
comptime SH_DEGREE = 1
comptime N_COEFFS = (SH_DEGREE + 1) * (SH_DEGREE + 1)
comptime STEPS = 1000
comptime LOSS_CHANGE = 3e-4  # predicted, in the gradient check
comptime ORBIT_DEPTH: Float32 = 3.5  # the cameras turn around this point


def check_adam(ctx: DeviceContext) raises:
    """Six steps with changing gradients and one decaying learning rate."""
    var p = Parameter(ctx, [Float32(1.0), -2.0, 0.5, 3.0])
    var q = Parameter(ctx, [Float32(0.25), 4.0])
    var optimizer = Adam(
        ctx, [ParamGroup(p.copy(), 0.1), ParamGroup(q.copy(), 0.01)], eps=1e-15
    )
    for step in range(6):
        optimizer.zero_grad()
        with p.grad.map_to_host() as host:
            for i in range(4):
                host[i] += Float32(
                    sin(Float64(step + i)) * 10.0 ** Float64(i - 2)
                )
        with q.grad.map_to_host() as host:
            for i in range(2):
                host[i] += Float32(cos(Float64(step + i)))
        optimizer.param_groups[1].lr = 0.01 * 0.5 ** Float64(step)
        optimizer.step(ctx)

    # From `torch.optim.Adam` with the same settings.
    var expected: List[Float32] = [
        0.745441079,
        -2.28672194,
        0.39563328,
        3.14093876,
        0.234424978,
        3.99189615,
    ]
    var got: List[Float32] = []
    with p.data.map_to_host() as host:
        for i in range(4):
            got.append(host[i])
    with q.data.map_to_host() as host:
        for i in range(2):
            got.append(host[i])
    for i in range(6):
        if not abs(got[i] - expected[i]) <= 1e-6:
            raise Error(t"Adam: {got[i]} where PyTorch has {expected[i]}")
    print("Adam: matches PyTorch over 6 steps")


def check_schedule() raises:
    # Halfway through, the rate is the geometric mean of the two ends.
    for step, expected in [(0, 1e-2), (50, 1e-3), (100, 1e-4), (200, 1e-4)]:
        var got = exponential_lr(step, 1e-2, 1e-4, max_steps=100)
        if not abs(got / expected - 1.0) < 1e-12:
            raise Error(t"exponential_lr: {got} at step {step}")


def orbit_cameras(ctx: DeviceContext, yaws: List[Float32]) raises -> Cameras:
    var viewmats: List[Float32] = []
    var ks: List[Float32] = []
    for yaw in yaws:
        var c = cos(yaw)
        var s = sin(yaw)
        # x_cam = R (x - p) + p, for p on the optical axis.
        viewmats.extend([c, 0.0, s, -s * ORBIT_DEPTH])
        viewmats.extend([Float32(0.0), 1.0, 0.0, 0.0])
        viewmats.extend([-s, 0.0, c, (1.0 - c) * ORBIT_DEPTH])
        viewmats.extend([Float32(0.0), 0.0, 0.0, 1.0])
        ks.extend(intrinsics(140.0, WIDTH / 2, HEIGHT / 2))
    return Cameras(
        len(yaws), WIDTH, HEIGHT, upload(ctx, viewmats), upload(ctx, ks)
    )


def true_model(ctx: DeviceContext) raises -> GaussianModel:
    var scene = spread_scene(N)
    var log_scales: List[Float32] = []
    var logits: List[Float32] = []
    var sh: List[Float32] = []
    for g in range(N):
        for a in range(3):
            log_scales.append(log(scene.scales[g * 3 + a]))
        var o = scene.opacities[g]
        logits.append(log(o / (1.0 - o)))
        for i in range(N_COEFFS):
            for k in range(3):
                if i == 0:
                    sh.append((scene.colors[g * 3 + k] - 0.5) / SH_C0)
                else:
                    sh.append(0.4 * (rnd(g, 100 + 3 * i + k) - 0.5))
    return GaussianModel(
        N,
        SH_DEGREE,
        Parameter(ctx, scene.means),
        Parameter(ctx, scene.quats),
        Parameter(ctx, log_scales),
        Parameter(ctx, logits),
        Parameter(ctx, sh),
    )


def rough_start(ctx: DeviceContext) raises -> GaussianModel:
    """Displaced grey balls: what a sparse point cloud would give."""
    var scene = spread_scene(N)
    var means: List[Float32] = []
    var quats: List[Float32] = []
    for g in range(N):
        for a in range(3):
            means.append(scene.means[g * 3 + a] + 0.1 * (rnd(g, 200 + a) - 0.5))
        quats.extend([Float32(0.0), 0.0, 0.0, 1.0])
    return GaussianModel(
        N,
        SH_DEGREE,
        Parameter(ctx, means),
        Parameter(ctx, quats),
        Parameter(ctx, List[Float32](length=N * 3, fill=log(Float32(0.08)))),
        Parameter(ctx, List[Float32](length=N, fill=0.0)),
        Parameter(ctx, List[Float32](length=N * N_COEFFS * 3, fill=0.0)),
    )


def psnr(
    ctx: DeviceContext,
    model: GaussianModel,
    cameras: Cameras,
    target: DeviceBuffer[DTYPE],
) raises -> Float64:
    var output = model.render(ctx, cameras)
    var total: Float64 = 0.0
    with output.image.data.map_to_host() as x, target.map_to_host() as y:
        for i in range(len(target)):
            total += Float64(x[i] - y[i]) ** 2
    return -10.0 * log10(total / Float64(len(target)))


def loss_and_gradient(
    ctx: DeviceContext,
    mut model: GaussianModel,
    cameras: Cameras,
    target: DeviceBuffer[DTYPE],
) raises -> Float32:
    var shape = cameras.image_shape()
    var output = model.render(ctx, cameras)
    var loss = image_loss(
        ctx,
        TileTensor(output.image.data, shape),
        TileTensor(target, shape),
        TileTensor(output.image.grad, shape),
    )
    model.backward(ctx, output)
    return loss


def move_along(param: Parameter, slopes: List[Float32], step: Float64) raises:
    with param.data.map_to_host() as host:
        for i in range(len(slopes)):
            host[i] += Float32(step * Float64(slopes[i]))


def check_gradients(ctx: DeviceContext) raises:
    """Move each parameter along its gradient. The loss must change by the
    gradient's squared length times the step.

    Up to a few percent: a gaussian ends abruptly where it falls to MIN_ALPHA,
    and gradients leave out that this edge moves too. With a MIN_ALPHA of 1e-5
    all five agree to 0.1%.
    """
    var model = true_model(ctx)
    var cameras = orbit_cameras(ctx, [-0.2, 0.3])
    var target = rough_start(ctx).render(ctx, cameras).image.data.copy()
    _ = loss_and_gradient(ctx, model, cameras, target)

    var names = ["means", "quats", "log_scales", "logit_opacities", "sh"]
    var params = [
        model.means.copy(),
        model.quats.copy(),
        model.log_scales.copy(),
        model.logit_opacities.copy(),
        model.sh.copy(),
    ]
    var all_slopes: List[List[Float32]] = []
    for param in params:
        var slopes: List[Float32] = []
        with param.grad.map_to_host() as host:
            for i in range(len(param.grad)):
                slopes.append(host[i])
        all_slopes.append(slopes^)

    for p in range(len(params)):
        var squared: Float64 = 0.0
        for slope in all_slopes[p]:
            squared += Float64(slope) ** 2
        var step = LOSS_CHANGE / squared
        move_along(params[p], all_slopes[p], step)
        var above = loss_and_gradient(ctx, model, cameras, target)
        move_along(params[p], all_slopes[p], -2.0 * step)
        var below = loss_and_gradient(ctx, model, cameras, target)
        move_along(params[p], all_slopes[p], step)
        var ratio = Float64(above - below) / (2.0 * LOSS_CHANGE)
        print(t"  {names[p]}: the loss changes {ratio} times as predicted")
        if not abs(ratio - 1.0) < 0.05:
            raise Error(t"the gradient by {names[p]} is wrong")


def check_training(ctx: DeviceContext) raises:
    var truth = true_model(ctx)
    var cameras: List[Cameras] = []
    var targets: List[DeviceBuffer[DTYPE]] = []
    for yaw in [Float32(-0.45), -0.27, -0.09, 0.09, 0.27, 0.45]:
        cameras.append(orbit_cameras(ctx, [yaw]))
        targets.append(
            truth.render(ctx, cameras[len(cameras) - 1]).image.data.copy()
        )
    var unseen = orbit_cameras(ctx, [0.18])
    var unseen_target = truth.render(ctx, unseen).image.data.copy()

    var model = rough_start(ctx)
    # The reference trainer's learning rates, for a scene 10 units across.
    var optimizer = Adam(
        ctx,
        [
            ParamGroup(model.means.copy(), lr=1.6e-3),
            ParamGroup(model.quats.copy(), lr=1e-3),
            ParamGroup(model.log_scales.copy(), lr=5e-3),
            ParamGroup(model.logit_opacities.copy(), lr=2.5e-2),
            ParamGroup(model.sh.copy(), lr=2.5e-3),
        ],
        eps=1e-15,
    )
    var psnr_before = psnr(ctx, model, unseen, unseen_target)
    var first_loss: Float32 = 0.0
    var last_loss: Float32 = 0.0
    var start = perf_counter()
    for step in range(STEPS):
        optimizer.param_groups[0].lr = exponential_lr(
            step, 1.6e-3, 1.6e-5, max_steps=STEPS
        )
        var view = step % len(cameras)
        optimizer.zero_grad()
        var loss = loss_and_gradient(ctx, model, cameras[view], targets[view])
        optimizer.step(ctx)
        if step < len(cameras):
            first_loss += loss / Float32(len(cameras))
        if step >= STEPS - len(cameras):
            last_loss += loss / Float32(len(cameras))
        if step % 100 == 0:
            print(t"  step {step}: loss {loss}")
    var seconds = perf_counter() - start
    var psnr_after = psnr(ctx, model, unseen, unseen_target)
    print(t"  {STEPS} steps in {seconds} s")
    print(t"  loss {first_loss} -> {last_loss}")
    print(t"  unseen view, PSNR {psnr_before} -> {psnr_after} dB")
    if not (last_loss < 0.05 * first_loss and psnr_before < 25.0):
        raise Error("training did not reduce the loss as expected")
    if not psnr_after > 40.0:
        raise Error("the trained scene does not match the unseen view")


def main() raises:
    var ctx = DeviceContext()
    check_adam(ctx)
    check_schedule()
    print("Gradients of the loss:")
    check_gradients(ctx)
    print("Training:")
    check_training(ctx)
    print("PASS: optimizer, gradients and training")
